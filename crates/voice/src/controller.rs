//! Push-to-talk, hands-free and mute on top of mic, VAD and transcriber.
//! The overlay's hotkey hook calls the methods; events go out on one channel.
//! Relevance gating of hands-free speech is the orchestrator's job, not this crate's.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::Result;
use opal_core::VoiceStatus;
use serde::{Deserialize, Serialize};
use tokio::sync::mpsc::{UnboundedSender, unbounded_channel};

use crate::capture::{LevelMeter, MicCapture};
use crate::parakeet::Transcriber;
use crate::vad::Vad;

/// Push-to-talk keeps at most this much audio (about 4 MB).
const PTT_MAX_SAMPLES: usize = 60 * 16_000;
/// Shorter push-to-talk presses are accidental and not transcribed.
const PTT_MIN_SAMPLES: usize = 16_000 / 5;
/// Words still trailing out right after another app's dictation key is released belong to it.
const EXTERNAL_DICTATION_TAIL: Duration = Duration::from_millis(350);
/// First mid-speech transcript once 1.1 s is buffered (pre-roll included), then every further 0.95 s.
const PARTIAL_FIRST_SAMPLES: usize = 17_600;
const PARTIAL_EVERY_SAMPLES: usize = 15_200;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", content = "data", rename_all = "snake_case")]
pub enum VoiceEvent {
    /// About 30 per second while listening, and once on every mode change.
    Status(VoiceStatus),
    /// Emitted once VAD confirms speech onset for a new utterance ID.
    SpeechStarted { utterance_id: u64 },
    /// Incremental transcript emitted while the user is still speaking so Opal can start
    /// safe head-start actions (e.g. opening Chrome or stopping) before the sentence ends.
    /// Hands-free only. The same `utterance_id` covers every partial of one utterance; its
    /// final `Utterance` or `UtteranceDiscarded` always follows and supersedes them.
    PartialUtterance { utterance_id: u64, text: String },
    /// One finished utterance carrying the matching `utterance_id`.
    /// Hands-free text still needs the orchestrator's relevance check.
    Utterance { utterance_id: u64, text: String, is_hands_free: bool },
    /// Emitted whenever an utterance with an active `utterance_id` is discarded or cancelled
    /// (external dictation, mute, stop, empty/failed STT, or too-short speech after onset),
    /// so runtime always clears any speculative state cleanly.
    UtteranceDiscarded { utterance_id: u64 },
}

/// One transcription: a finished utterance, or a mid-speech snapshot when `is_partial` is set.
struct Job {
    utterance_id: u64,
    pcm: Vec<f32>,
    /// Hands-free generation the audio belongs to; `None` for push-to-talk.
    generation: Option<u64>,
    /// True for a mid-speech partial snapshot; false for a final utterance.
    is_partial: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VoiceMode {
    /// Mic closed.
    Off,
    /// Recording while the chord is held; transcribed on release.
    PushToTalk,
    /// Mic open, VAD cuts utterances and each one is transcribed.
    HandsFree,
    /// Mic closed and bars at zero until unmuted. Push-to-talk still works: holding the chord is explicit.
    Muted,
}

#[derive(Default)]
struct State {
    hands_free: bool,
    generation: u64,
    muted: bool,
    ptt: bool,
    /// Utterances queued or running in the transcriber.
    transcribing: u32,
    /// A mid-speech snapshot is queued or running. At most one, so partials never pile up.
    partial_queued: bool,
    /// Monotonic counter for assigning utterance IDs (starting at 1).
    next_utterance_id: u64,
    /// Active speech segment ID currently open in VAD/PTT (has emitted `SpeechStarted` and not
    /// yet ended with a queued final job or `UtteranceDiscarded`).
    active_utterance_id: Option<u64>,
    /// Buffered samples at which the next mid-speech snapshot is due.
    next_partial: usize,
    mic_open: bool,
    model_ready: bool,
    /// Another app's dictation key (Wispr Flow `Ctrl+Win`) is held.
    dictation: bool,
    dictation_tail_until: Option<Instant>,
    vad: Vad,
    meter: LevelMeter,
    ptt_buf: Vec<f32>,
    rms: f32,
    bars: [f32; 5],
}

impl State {
    fn alloc_utterance_id(&mut self) -> u64 {
        self.next_utterance_id += 1;
        self.next_utterance_id
    }

    fn wants_mic(&self) -> bool {
        self.ptt || (self.hands_free && !self.muted)
    }

    /// Another app takes dictation (Wispr Flow), or its trailing words are still coming in.
    fn suppressed(&self) -> bool {
        self.dictation || self.dictation_tail_until.is_some_and(|t| Instant::now() < t)
    }

    fn mode(&self) -> VoiceMode {
        match (self.ptt, self.muted, self.hands_free) {
            (true, _, _) => VoiceMode::PushToTalk,
            (_, true, _) => VoiceMode::Muted,
            (_, _, true) => VoiceMode::HandsFree,
            _ => VoiceMode::Off,
        }
    }

    fn status(&self) -> VoiceStatus {
        let listening = self.mic_open && self.wants_mic();
        VoiceStatus {
            listening,
            hands_free: self.hands_free,
            muted: self.muted,
            speaking: listening && self.vad.is_speaking(),
            rms: if listening { self.rms } else { 0.0 },
            bars: if listening { self.bars } else { [0.0; 5] },
            model_ready: self.model_ready,
            transcribing: self.transcribing > 0,
        }
    }
}

struct Shared {
    state: Mutex<State>,
    events: UnboundedSender<VoiceEvent>,
    /// Utterances waiting for the transcriber, in order, one at a time.
    jobs: UnboundedSender<Job>,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn emit(&self, s: &State) {
        let _ = self.events.send(VoiceEvent::Status(s.status()));
    }

    fn start_utterance(&self, s: &mut State) -> u64 {
        let utterance_id = s.alloc_utterance_id();
        s.active_utterance_id = Some(utterance_id);
        s.next_partial = PARTIAL_FIRST_SAMPLES;
        let _ = self.events.send(VoiceEvent::SpeechStarted { utterance_id });
        utterance_id
    }

    fn discard_active(&self, s: &mut State) {
        if let Some(utterance_id) = s.active_utterance_id.take() {
            let _ = self.events.send(VoiceEvent::UtteranceDiscarded { utterance_id });
        }
    }

    /// 16 kHz mono from the mic thread, already echo-cancelled; `playback_rms` is the speaker bleed
    /// still expected in it (0 when nothing plays), so music never passes as speech.
    fn feed(&self, pcm: &[f32], playback_rms: f32) {
        let mut s = self.lock();
        if !s.mic_open || !s.wants_mic() {
            return; // callbacks still in flight after mute or stop
        }
        if s.suppressed() {
            return; // speech dictated into another app never reaches Opal
        }
        // Process VAD in single-frame slices (20 ms = 320 samples) so even bulk feeds emit
        // SpeechStarted, Utterance, and UtteranceDiscarded in exact chronological order.
        const VAD_FRAME: usize = crate::vad::FRAME_MS * 16;
        for chunk in pcm.chunks(VAD_FRAME) {
            let utterances = s.vad.push_with_playback(chunk, playback_rms);
            if s.ptt {
                let room = PTT_MAX_SAMPLES.saturating_sub(s.ptt_buf.len());
                s.ptt_buf.extend_from_slice(&chunk[..chunk.len().min(room)]);
                if s.vad.is_speaking() && s.active_utterance_id.is_none() {
                    self.start_utterance(&mut s);
                }
                continue;
            }
            for u_pcm in utterances {
                if playback_rms > 0.0 {
                    // Levels only, never text: tuning data for the playback guard in opal.log.
                    let rms = |x: &[f32]| (x.iter().map(|s| s * s).sum::<f32>() / x.len().max(1) as f32).sqrt();
                    let peak_rms = u_pcm.chunks(VAD_FRAME).map(rms).fold(0.0, f32::max);
                    tracing::info!(playback_rms, mic_rms = rms(&u_pcm), peak_rms, audio_ms = u_pcm.len() / 16, "utterance during playback");
                }
                let utterance_id = s.active_utterance_id.take().unwrap_or_else(|| {
                    let id = s.alloc_utterance_id();
                    let _ = self.events.send(VoiceEvent::SpeechStarted { utterance_id: id });
                    id
                });
                let job = Job {
                    utterance_id,
                    pcm: u_pcm,
                    generation: Some(s.generation),
                    is_partial: false,
                };
                if self.jobs.send(job).is_ok() {
                    s.transcribing += 1;
                } else {
                    let _ = self.events.send(VoiceEvent::UtteranceDiscarded { utterance_id });
                }
            }
            if s.vad.is_speaking() {
                if s.active_utterance_id.is_none() {
                    self.start_utterance(&mut s);
                }
                // Only into an idle transcriber: a final never waits behind a backlog of partials.
                if s.transcribing == 0
                    && !s.partial_queued
                    && let Some(utterance_id) = s.active_utterance_id
                    && let Some(snapshot) = s
                        .vad
                        .peek_current_speech()
                        .filter(|p| p.len() >= s.next_partial)
                        .map(<[f32]>::to_vec)
                {
                    s.next_partial = snapshot.len() + PARTIAL_EVERY_SAMPLES;
                    let job = Job {
                        utterance_id,
                        pcm: snapshot,
                        generation: Some(s.generation),
                        is_partial: true,
                    };
                    s.partial_queued = self.jobs.send(job).is_ok();
                }
            } else if s.active_utterance_id.is_some() {
                // Speech onset was confirmed, then ended below MIN_SPEECH_MS (too short).
                self.discard_active(&mut s);
            }
        }
        if let Some((rms, bars)) = s.meter.push(pcm) {
            (s.rms, s.bars) = (rms, bars);
            self.emit(&s);
        }
    }
}

struct MicDesired {
    should_capture: bool,
    /// Bumped whenever the caller needs the supervisor to open or resync the mic.
    sync_seq: u64,
    shutdown: bool,
}

/// Dedicated background supervisor that serializes blocking WASAPI mic open/close transitions
/// off Tokio's hotkey loop. Parks on a condvar at 0% CPU when idle or steady-state.
struct MicSupervisor {
    ctrl: Arc<(Mutex<MicDesired>, Condvar)>,
    thread: Option<JoinHandle<()>>,
}

impl MicSupervisor {
    fn spawn<M, F>(shared: Arc<Shared>, open_mic: F) -> Self
    where
        M: Send + 'static,
        F: Fn(Arc<Shared>, Arc<AtomicBool>) -> Result<M> + Send + 'static,
    {
        let ctrl = Arc::new((
            Mutex::new(MicDesired {
                should_capture: false,
                sync_seq: 0,
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let worker_ctrl = ctrl.clone();
        let thread = std::thread::Builder::new()
            .name("opal-mic-supervisor".into())
            .spawn(move || run_mic_supervisor(worker_ctrl, shared, open_mic))
            .map_err(|e| tracing::warn!(error = %e, "failed to spawn mic supervisor thread"))
            .ok();
        Self { ctrl, thread }
    }

    fn set_desired(&self, should_capture: bool, needs_sync: bool) {
        let (lock, cvar) = &*self.ctrl;
        let mut d = lock.lock().unwrap_or_else(|e| e.into_inner());
        let changed = d.should_capture != should_capture;
        d.should_capture = should_capture;
        if needs_sync {
            d.sync_seq = d.sync_seq.wrapping_add(1);
        }
        if changed || needs_sync {
            cvar.notify_one();
        }
    }
}

impl Drop for MicSupervisor {
    fn drop(&mut self) {
        {
            let (lock, cvar) = &*self.ctrl;
            let mut d = lock.lock().unwrap_or_else(|e| e.into_inner());
            d.should_capture = false;
            d.shutdown = true;
            cvar.notify_one();
        }
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

fn run_mic_supervisor<M, F>(
    ctrl: Arc<(Mutex<MicDesired>, Condvar)>,
    shared: Arc<Shared>,
    open_mic: F,
) where
    M: Send + 'static,
    F: Fn(Arc<Shared>, Arc<AtomicBool>) -> Result<M> + Send + 'static,
{
    let (lock, cvar) = &*ctrl;
    let hardware_live = Arc::new(AtomicBool::new(false));
    let mut mic: Option<M> = None;
    let mut last_seq = 0u64;

    loop {
        let (should_capture, sync_seq, shutdown) = {
            let mut d = lock.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                let need_open = d.should_capture && mic.is_none() && d.sync_seq != last_seq;
                let need_resync = d.should_capture && mic.is_some() && d.sync_seq != last_seq;
                let need_close = !d.should_capture && mic.is_some();
                if d.shutdown || need_open || need_resync || need_close {
                    break (d.should_capture, d.sync_seq, d.shutdown);
                }
                d = cvar.wait(d).unwrap_or_else(|e| e.into_inner());
            }
        };

        if shutdown {
            hardware_live.store(false, Ordering::Release);
            drop(mic);
            return;
        }

        if !should_capture {
            if let Some(m) = mic.take() {
                hardware_live.store(false, Ordering::Release);
                let started = Instant::now();
                drop(m);
                tracing::info!(ms = started.elapsed().as_millis() as u64, "mic closed");
            }
            continue;
        }

        last_seq = sync_seq;
        if mic.is_some() {
            // Rapid mute->unmute coalesced while the mic stayed open: restore `mic_open` immediately.
            let mut s = shared.lock();
            let next_open = hardware_live.load(Ordering::Acquire) && s.wants_mic();
            if s.mic_open != next_open {
                s.mic_open = next_open;
                shared.emit(&s);
            }
            continue;
        }

        hardware_live.store(true, Ordering::Release);
        let started = Instant::now();
        let opened = open_mic(shared.clone(), hardware_live.clone());
        let ms = started.elapsed().as_millis() as u64;
        match opened {
            Ok(m) => {
                let still_wanted = {
                    let d = lock.lock().unwrap_or_else(|e| e.into_inner());
                    d.should_capture && !d.shutdown
                };
                if still_wanted {
                    tracing::info!(ms, "mic opened");
                    mic = Some(m);
                    let mut s = shared.lock();
                    s.mic_open = hardware_live.load(Ordering::Acquire) && s.wants_mic();
                    shared.emit(&s);
                } else {
                    tracing::info!(ms, "mic opened after stop; closing immediately");
                    hardware_live.store(false, Ordering::Release);
                    drop(m);
                }
            }
            Err(e) => {
                hardware_live.store(false, Ordering::Release);
                tracing::warn!(ms, error = %e, "mic failed to open");
                let mut s = shared.lock();
                s.mic_open = false;
                shared.emit(&s);
            }
        }
    }
}

fn open_live_mic(shared: Arc<Shared>, hardware_live: Arc<AtomicBool>) -> Result<MicCapture> {
    let feed_shared = shared.clone();
    MicCapture::start_with_status(
        move |pcm, playback_rms| feed_shared.feed(pcm, playback_rms),
        move |live| {
            hardware_live.store(live, Ordering::Release);
            let mut s = shared.lock();
            s.mic_open = live && s.wants_mic();
            if !s.mic_open {
                s.vad.take_buffered();
                s.ptt_buf.clear();
                shared.discard_active(&mut s);
                s.meter.reset();
                (s.rms, s.bars) = (0.0, [0.0; 5]);
            }
            shared.emit(&s);
        },
    )
}

/// One per app. Dropping it closes the mic and ends the transcription task.
pub struct VoiceController<T: Transcriber> {
    /// Declared before `shared` so dropping stops the supervisor and closes the mic first.
    supervisor: Option<MicSupervisor>,
    shared: Arc<Shared>,
    live_mic: bool,
    transcriber: Arc<T>,
    /// Hotkey hooks call in from plain threads; warm-up needs the runtime this controller was made in.
    runtime: tokio::runtime::Handle,
}

impl<T: Transcriber + 'static> VoiceController<T> {
    /// Stops any resident STT background server immediately (called when Opal exits to full idle).
    pub fn cool_down(&self) {
        let _guard = self.runtime.enter();
        self.transcriber.cool_down();
    }

    /// Must be called inside a Tokio runtime: transcription runs as a task on it.
    pub fn new(transcriber: Arc<T>, events: UnboundedSender<VoiceEvent>) -> Self {
        Self::with_mic(transcriber, events, true)
    }

    /// Headless controller that never opens hardware; feed 16 kHz PCM via [`feed`](Self::feed).
    pub fn new_without_mic(transcriber: Arc<T>, events: UnboundedSender<VoiceEvent>) -> Self {
        Self::with_mic(transcriber, events, false)
    }

    /// `live_mic: false` never opens hardware; audio comes only from [`feed`](Self::feed). For tests.
    fn with_mic(transcriber: Arc<T>, events: UnboundedSender<VoiceEvent>, live_mic: bool) -> Self {
        let shared = Self::spawn_transcriber(&transcriber, events);
        let supervisor = live_mic.then(|| MicSupervisor::spawn(shared.clone(), open_live_mic));
        Self {
            supervisor,
            shared,
            live_mic,
            transcriber,
            runtime: tokio::runtime::Handle::current(),
        }
    }

    #[cfg(test)]
    fn with_mic_opener<M, F>(
        transcriber: Arc<T>,
        events: UnboundedSender<VoiceEvent>,
        open_mic: F,
    ) -> Self
    where
        M: Send + 'static,
        F: Fn(Arc<Shared>, Arc<AtomicBool>) -> Result<M> + Send + 'static,
    {
        let shared = Self::spawn_transcriber(&transcriber, events);
        let supervisor = Some(MicSupervisor::spawn(shared.clone(), open_mic));
        Self {
            supervisor,
            shared,
            live_mic: true,
            transcriber,
            runtime: tokio::runtime::Handle::current(),
        }
    }

    fn spawn_transcriber(transcriber: &Arc<T>, events: UnboundedSender<VoiceEvent>) -> Arc<Shared> {
        let (jobs, mut rx) = unbounded_channel::<Job>();
        let state = State { model_ready: transcriber.is_ready(), ..State::default() };
        let shared = Arc::new(Shared { state: Mutex::new(state), events, jobs });
        let t = transcriber.clone();
        let weak = Arc::downgrade(&shared);
        tokio::spawn(async move {
            while let Some(Job { utterance_id, pcm, generation, is_partial }) = rx.recv().await {
                let Some(shared) = weak.upgrade() else { break };
                let valid = |state: &State| {
                    generation.is_none_or(|epoch| {
                        state.hands_free && !state.muted && state.generation == epoch
                    })
                };
                if is_partial {
                    // Stale once muted, PTT started, dictation cut in, speech was discarded, or a final waits.
                    let live = |s: &State| {
                        valid(s)
                            && !s.suppressed()
                            && !s.ptt
                            && s.transcribing == 0
                            && s.active_utterance_id == Some(utterance_id)
                            && s.vad.is_speaking()
                    };
                    let ready = live(&shared.lock());
                    let text = if ready {
                        match t.try_transcribe_partial(&pcm).await {
                            Ok(text) => text,
                            Err(e) => {
                                tracing::debug!(error = %e, "partial transcription skipped");
                                None
                            }
                        }
                    } else {
                        None
                    };
                    let mut state = shared.lock();
                    state.partial_queued = false;
                    if let Some(text) = text.map(|x| x.trim().to_string()).filter(|x| !x.is_empty())
                        && live(&state)
                    {
                        let _ = shared.events.send(VoiceEvent::PartialUtterance { utterance_id, text });
                    }
                    continue;
                }
                {
                    let mut state = shared.lock();
                    if !valid(&state) {
                        state.transcribing = state.transcribing.saturating_sub(1);
                        let _ = shared.events.send(VoiceEvent::UtteranceDiscarded { utterance_id });
                        shared.emit(&state);
                        continue;
                    }
                }
                let started = std::time::Instant::now();
                let result = t.transcribe(&pcm).await;
                let ms = started.elapsed().as_millis() as u64;
                let audio_ms = pcm.len() as u64 / 16;
                let ptt = generation.is_none();
                let mut state = shared.lock();
                match result {
                    Ok(text) if !text.trim().is_empty() => {
                        let delivered = valid(&state);
                        // Length only: transcripts never reach the log.
                        tracing::info!(ptt, audio_ms, ms, chars = text.trim().chars().count(), delivered, "transcribed");
                        if delivered {
                            let _ = shared.events.send(VoiceEvent::Utterance {
                                utterance_id,
                                text: text.trim().to_string(),
                                is_hands_free: !ptt,
                            });
                        } else {
                            let _ = shared.events.send(VoiceEvent::UtteranceDiscarded { utterance_id });
                        }
                    }
                    Ok(_) => {
                        tracing::info!(ptt, audio_ms, ms, "transcribed nothing");
                        let _ = shared.events.send(VoiceEvent::UtteranceDiscarded { utterance_id });
                    }
                    Err(e) => {
                        tracing::warn!(ptt, audio_ms, ms, error = %e, "transcription failed");
                        let _ = shared.events.send(VoiceEvent::UtteranceDiscarded { utterance_id });
                    }
                }
                // After the utterance, so the UI drops the badge only once the task has taken over.
                state.transcribing = state.transcribing.saturating_sub(1);
                shared.emit(&state);
            }
        });
        shared
    }

    /// Enable Always-On Voice Mode and clear mute in a single state update.
    pub fn enable_hands_free_unmuted(&self) -> Result<()> {
        self.update(|s| {
            s.muted = false;
            s.hands_free = true;
        })
    }

    /// Always-On Voice Mode on or off. Off drops the partial utterance and any queued one.
    pub fn set_hands_free(&self, on: bool) -> Result<()> {
        self.update(|s| s.hands_free = on)
    }

    /// Tray menu toggle of Always-On Voice Mode.
    pub fn toggle_hands_free(&self) -> Result<()> {
        self.update(|s| s.hands_free = !s.hands_free)
    }

    /// Another app's dictation key went down (`true`) or up (`false`). While it is held and for
    /// a short tail after release, mic audio is dropped; going down also discards the partial utterance.
    pub fn set_external_dictation(&self, active: bool) -> Result<()> {
        self.update(|s| {
            if active {
                s.vad.take_buffered();
                s.ptt_buf.clear();
                self.shared.discard_active(s);
            } else if s.dictation {
                s.dictation_tail_until = Some(Instant::now() + EXTERNAL_DICTATION_TAIL);
            }
            s.dictation = active;
        })
    }

    /// Clicking the badge bars. Mute zeroes the bars and pauses the VAD at once.
    pub fn toggle_mute(&self) -> Result<()> {
        self.update(|s| s.muted = !s.muted)
    }

    /// Set mute explicitly (`true` zeroes the bars and closes the mic unless push-to-talk is held).
    pub fn set_muted(&self, muted: bool) -> Result<()> {
        self.update(|s| s.muted = muted)
    }

    /// Chord held (`true`) or released (`false`). Release sends the recording to the transcriber.
    pub fn push_to_talk(&self, held: bool) -> Result<()> {
        self.update(|s| {
            if held && !s.ptt {
                // Mic already open in hands-free: keep what was just said, so the first word survives the hold delay.
                s.ptt_buf = if s.mic_open { s.vad.take_buffered() } else { Vec::new() };
            } else if !held && s.ptt {
                let pcm = std::mem::take(&mut s.ptt_buf);
                let queued = pcm.len() >= PTT_MIN_SAMPLES;
                tracing::info!(audio_ms = pcm.len() / 16, queued, "push-to-talk released");
                if queued {
                    let utterance_id = s.active_utterance_id.take().unwrap_or_else(|| {
                        let id = s.alloc_utterance_id();
                        let _ = self.shared.events.send(VoiceEvent::SpeechStarted { utterance_id: id });
                        id
                    });
                    let job = Job { utterance_id, pcm, generation: None, is_partial: false };
                    if self.shared.jobs.send(job).is_ok() {
                        s.transcribing += 1;
                    } else {
                        let _ = self.shared.events.send(VoiceEvent::UtteranceDiscarded { utterance_id });
                    }
                } else {
                    self.shared.discard_active(s);
                }
                s.vad.take_buffered();
            }
            s.ptt = held;
        })
    }

    /// Cancel an active push-to-talk press without transcribing (e.g. another key turned the chord into a shortcut).
    pub fn cancel_push_to_talk(&self) -> Result<()> {
        self.update(|s| {
            if s.ptt {
                s.ptt_buf.clear();
                s.vad.take_buffered();
                self.shared.discard_active(s);
                s.ptt = false;
            }
        })
    }

    /// Re-check `transcriber.is_ready()` (e.g. after model download completes) and emit a status update.
    pub fn refresh_status(&self) -> Result<()> {
        self.update(|_| {})
    }

    pub fn mode(&self) -> VoiceMode {
        self.shared.lock().mode()
    }

    pub fn status(&self) -> VoiceStatus {
        self.shared.lock().status()
    }

    /// 16 kHz mono audio, as the mic delivers it. Public for file input and tests.
    pub fn feed(&self, pcm_16khz: &[f32]) {
        self.shared.feed(pcm_16khz, 0.0);
    }

    fn update(&self, change: impl FnOnce(&mut State)) -> Result<()> {
        // Check model readiness BEFORE acquiring `shared.state` so filesystem `stat` calls never
        // contend with the 10-20 ms WASAPI audio callback.
        let model_ready = self.transcriber.is_ready();
        let start_warm_up = {
            let mut s = self.shared.lock();
            let previous = (s.hands_free, s.muted);
            let was_wanting = s.wants_mic();
            change(&mut s);
            if previous != (s.hands_free, s.muted) {
                s.generation = s.generation.wrapping_add(1);
            }
            s.model_ready = model_ready;
            let wants = s.wants_mic();
            if !self.live_mic {
                s.mic_open = wants;
            } else if !wants {
                s.mic_open = false;
            }
            if !wants || (s.muted && !s.ptt) || s.dictation {
                (s.rms, s.bars) = (0.0, [0.0; 5]);
                s.meter.reset();
            }
            if !wants {
                s.vad.take_buffered();
                self.shared.discard_active(&mut s);
            }
            self.shared.emit(&s);
            // Under the state lock, so concurrent enable and disable reach the supervisor in the
            // order they changed the state; the supervisor never takes this lock while holding its own.
            if let Some(supervisor) = &self.supervisor {
                supervisor.set_desired(wants, wants && !s.mic_open);
            }
            wants && !was_wanting
        };
        if start_warm_up {
            // The model loads while the user starts talking, not after they finish.
            let _rt = self.runtime.enter();
            self.transcriber.warm_up();
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parakeet::MockTranscriber;
    use std::time::Duration;
    use tokio::sync::mpsc::UnboundedReceiver;

    fn voice(ms: usize) -> Vec<f32> {
        (0..ms * 16)
            .map(|i| {
                let w = 2.0 * std::f32::consts::PI * 150.0 * i as f32 / 16_000.0;
                0.15 * w.sin() + 0.08 * (2.0 * w).sin()
            })
            .collect()
    }

    fn setup(reply: &str) -> (VoiceController<MockTranscriber>, Arc<MockTranscriber>, UnboundedReceiver<VoiceEvent>) {
        let (tx, rx) = unbounded_channel();
        let mock = Arc::new(MockTranscriber::new(reply));
        (VoiceController::with_mic(mock.clone(), tx, false), mock, rx)
    }

    fn feed_ms(c: &VoiceController<MockTranscriber>, pcm: &[f32]) {
        for chunk in pcm.chunks(160) {
            c.feed(chunk);
        }
    }

    async fn next_utterance(rx: &mut UnboundedReceiver<VoiceEvent>) -> Option<(String, bool)> {
        tokio::time::timeout(Duration::from_secs(2), async {
            while let Some(e) = rx.recv().await {
                if let VoiceEvent::Utterance { text, is_hands_free, .. } = e {
                    return Some((text, is_hands_free));
                }
            }
            None
        })
        .await
        .ok()
        .flatten()
    }

    /// Live mic pace: the transcriber task gets a turn after every 10 ms chunk.
    async fn feed_live<T: Transcriber + 'static>(c: &VoiceController<T>, pcm: &[f32]) {
        for chunk in pcm.chunks(160) {
            c.feed(chunk);
            tokio::task::yield_now().await;
        }
    }

    /// Partial and final transcripts so far, once the transcriber has caught up.
    async fn transcripts(rx: &mut UnboundedReceiver<VoiceEvent>) -> Vec<VoiceEvent> {
        tokio::time::sleep(Duration::from_millis(50)).await;
        std::iter::from_fn(|| rx.try_recv().ok()).filter(|e| !matches!(e, VoiceEvent::Status(_))).collect()
    }

    /// A transcriber kept busy until the test opens the gate.
    struct Gated {
        calls: Mutex<Vec<usize>>,
        gate: tokio::sync::Semaphore,
    }

    impl Gated {
        fn setup() -> (VoiceController<Gated>, Arc<Gated>, UnboundedReceiver<VoiceEvent>) {
            let (tx, rx) = unbounded_channel();
            let gated = Arc::new(Gated { calls: Mutex::default(), gate: tokio::sync::Semaphore::new(0) });
            (VoiceController::with_mic(gated.clone(), tx, false), gated, rx)
        }

        fn calls(&self) -> Vec<usize> {
            self.calls.lock().unwrap().clone()
        }
    }

    impl Transcriber for Gated {
        fn is_ready(&self) -> bool {
            true
        }

        async fn transcribe(&self, pcm: &[f32]) -> Result<String> {
            self.calls.lock().unwrap().push(pcm.len());
            self.gate.acquire().await?.forget();
            Ok("Öffne Chrome".into())
        }

        async fn try_transcribe_partial(&self, pcm: &[f32]) -> Result<Option<String>> {
            self.transcribe(pcm).await.map(Some)
        }
    }

    fn statuses(rx: &mut UnboundedReceiver<VoiceEvent>) -> Vec<VoiceStatus> {
        std::iter::from_fn(|| rx.try_recv().ok())
            .filter_map(|e| match e {
                VoiceEvent::Status(s) => Some(s),
                _ => None,
            })
            .collect()
    }

    #[tokio::test]
    async fn hands_free_segments_and_transcribes() {
        let (c, mock, mut rx) = setup(" Öffne den Browser ");
        c.set_hands_free(true).unwrap();
        assert_eq!(c.mode(), VoiceMode::HandsFree);
        feed_ms(&c, &[vec![0.0; 500 * 16], voice(800), vec![0.0; 600 * 16]].concat());
        assert_eq!(next_utterance(&mut rx).await, Some(("Öffne den Browser".into(), true)));
        assert_eq!(mock.calls(), [(250 + 800 + crate::vad::HANGOVER_MS) * 16]);
    }

    #[tokio::test]
    async fn external_dictation_is_never_captured_even_in_its_tail() {
        let (c, mock, mut rx) = setup("Öffne LinkedIn");
        c.set_hands_free(true).unwrap();
        // Speech already under way when Ctrl+Win goes down is dropped, not finished later.
        feed_ms(&c, &[vec![0.0; 300 * 16], voice(300)].concat());
        c.set_external_dictation(true).unwrap();
        let s = statuses(&mut rx).pop().unwrap();
        assert!(s.listening && !s.speaking && s.bars == [0.0; 5], "{s:?}");
        feed_ms(&c, &[voice(800), vec![0.0; 600 * 16]].concat());
        assert!(statuses(&mut rx).is_empty());
        // Words trailing out right after the release still belong to the dictation.
        c.set_external_dictation(false).unwrap();
        feed_ms(&c, &[voice(300), vec![0.0; 600 * 16]].concat());

        // After the tail, Always-On Voice Mode hears the next command normally.
        tokio::time::sleep(EXTERNAL_DICTATION_TAIL + Duration::from_millis(50)).await;
        feed_ms(&c, &[vec![0.0; 300 * 16], voice(800), vec![0.0; 600 * 16]].concat());
        assert_eq!(next_utterance(&mut rx).await, Some(("Öffne LinkedIn".into(), true)));
        assert_eq!(mock.calls(), [(250 + 800 + crate::vad::HANGOVER_MS) * 16]);
    }

    #[tokio::test]
    async fn status_streams_at_30hz_with_live_bars() {
        let (c, _, mut rx) = setup("x");
        c.set_hands_free(true).unwrap();
        let first = statuses(&mut rx);
        assert_eq!(first.len(), 1);
        assert!(first[0].listening && first[0].hands_free && first[0].model_ready);
        feed_ms(&c, &voice(1_000));
        let live = statuses(&mut rx);
        assert_eq!(live.len(), 30);
        let last = live.last().unwrap();
        assert!(last.speaking && last.rms > 0.5 && last.bars[0] > 0.3, "{last:?}");
    }

    #[tokio::test]
    async fn push_to_talk_transcribes_on_release() {
        let (c, mock, mut rx) = setup("Neuer Tab");
        c.push_to_talk(true).unwrap();
        assert_eq!(c.mode(), VoiceMode::PushToTalk);
        assert_eq!(mock.warm_ups(), 1, "the model loads while the chord is held");
        feed_ms(&c, &voice(700));
        c.push_to_talk(false).unwrap();
        assert_eq!(c.mode(), VoiceMode::Off);
        assert_eq!(next_utterance(&mut rx).await, Some(("Neuer Tab".into(), false)));
        assert_eq!(mock.calls(), [700 * 16]);
    }

    #[tokio::test]
    async fn push_to_talk_inside_hands_free_keeps_the_first_word() {
        let (c, mock, mut rx) = setup("Stopp");
        c.set_hands_free(true).unwrap();
        feed_ms(&c, &[vec![0.0; 400 * 16], voice(300)].concat());
        c.push_to_talk(true).unwrap();
        feed_ms(&c, &voice(400));
        c.push_to_talk(false).unwrap();
        assert_eq!(next_utterance(&mut rx).await, Some(("Stopp".into(), false)));
        // Pre-roll + the 300 ms said before the hold registered + the held part.
        assert_eq!(mock.calls(), [(250 + 300 + 400) * 16]);
        assert_eq!(c.mode(), VoiceMode::HandsFree);
    }

    #[tokio::test]
    async fn mute_zeroes_bars_and_ignores_speech() {
        let (c, mock, mut rx) = setup("geheim");
        c.set_hands_free(true).unwrap();
        feed_ms(&c, &voice(300));
        c.toggle_mute().unwrap();
        let s = statuses(&mut rx).pop().unwrap();
        assert!(s.muted && !s.listening && !s.speaking && s.rms == 0.0 && s.bars == [0.0; 5], "{s:?}");
        assert_eq!(c.mode(), VoiceMode::Muted);
        feed_ms(&c, &[voice(800), vec![0.0; 600 * 16]].concat());
        assert!(statuses(&mut rx).is_empty());
        assert_eq!(next_utterance(&mut rx).await, None);
        assert!(mock.calls().is_empty());
        assert_eq!(mock.warm_ups(), 1);
        c.toggle_mute().unwrap();
        assert_eq!(c.mode(), VoiceMode::HandsFree);
        assert_eq!(mock.warm_ups(), 2, "reopening the mic warms the model again");
    }

    #[tokio::test]
    async fn mute_invalidates_queued_speech_even_after_unmute() {
        let (c, mock, mut rx) = setup("discard");
        c.set_hands_free(true).unwrap();
        feed_ms(&c, &[voice(800), vec![0.0; 600 * 16]].concat());
        c.set_muted(true).unwrap();
        c.set_muted(false).unwrap();
        tokio::task::yield_now().await;
        assert!(mock.calls().is_empty());
        assert!(!std::iter::from_fn(|| rx.try_recv().ok()).any(|e| matches!(e, VoiceEvent::Utterance { .. })));
    }

    #[tokio::test]
    async fn off_ignores_audio_and_short_presses() {
        let (c, mock, mut rx) = setup("x");
        feed_ms(&c, &voice(1_000));
        assert!(statuses(&mut rx).is_empty());
        c.push_to_talk(true).unwrap();
        feed_ms(&c, &voice(100));
        c.push_to_talk(false).unwrap();
        assert_eq!(next_utterance(&mut rx).await, None);
        assert!(mock.calls().is_empty());
    }

    #[tokio::test]
    async fn hands_free_reports_transcribing_until_the_utterance_is_out_or_dropped() {
        let (c, _, mut rx) = setup("Öffne Chrome");
        c.set_hands_free(true).unwrap();
        feed_ms(&c, &[vec![0.0; 300 * 16], voice(800), vec![0.0; 600 * 16]].concat());
        assert!(c.status().transcribing);
        assert_eq!(next_utterance(&mut rx).await, Some(("Öffne Chrome".into(), true)));
        assert!(!c.status().transcribing);

        // Leaving Voice Mode drops the queued sentence and clears the flag.
        feed_ms(&c, &[voice(800), vec![0.0; 600 * 16]].concat());
        c.set_hands_free(false).unwrap();
        for _ in 0..5 {
            tokio::task::yield_now().await;
        }
        assert!(!c.status().transcribing);
    }

    #[tokio::test]
    async fn push_to_talk_reports_transcribing_until_the_utterance_is_out() {
        let (c, _, mut rx) = setup("Neuer Tab");
        c.push_to_talk(true).unwrap();
        feed_ms(&c, &voice(700));
        c.push_to_talk(false).unwrap();
        assert!(c.status().transcribing);
        assert_eq!(next_utterance(&mut rx).await, Some(("Neuer Tab".into(), false)));
        assert!(!c.status().transcribing);
        assert!(!statuses(&mut rx).last().unwrap().transcribing);

        // Too short to transcribe: never reports transcribing.
        c.push_to_talk(true).unwrap();
        feed_ms(&c, &voice(100));
        c.push_to_talk(false).unwrap();
        assert!(!c.status().transcribing);
    }

    #[tokio::test]
    async fn cancel_push_to_talk_discards_without_transcribing() {
        let (c, mock, mut rx) = setup("should not fire");
        c.push_to_talk(true).unwrap();
        feed_ms(&c, &voice(700));
        c.cancel_push_to_talk().unwrap();
        assert_eq!(c.mode(), VoiceMode::Off);
        assert_eq!(next_utterance(&mut rx).await, None);
        assert!(mock.calls().is_empty());
    }

    #[tokio::test]
    async fn toggle_hands_free_and_set_muted_emit_status() {
        let (c, _, mut rx) = setup("ok");
        assert_eq!(c.mode(), VoiceMode::Off);
        c.toggle_hands_free().unwrap();
        assert_eq!(c.mode(), VoiceMode::HandsFree);
        c.set_muted(true).unwrap();
        assert_eq!(c.mode(), VoiceMode::Muted);
        c.set_muted(false).unwrap();
        assert_eq!(c.mode(), VoiceMode::HandsFree);
        c.refresh_status().unwrap();
        c.toggle_hands_free().unwrap();
        assert_eq!(c.mode(), VoiceMode::Off);
        assert_eq!(statuses(&mut rx).len(), 5);
    }

    #[tokio::test]
    async fn long_speech_streams_partials_before_the_final() {
        let (c, mock, mut rx) = setup("Öffne Chrome und suche Jobs");
        c.set_hands_free(true).unwrap();
        feed_live(&c, &[vec![0.0; 300 * 16], voice(3_000)].concat()).await;
        // Still talking: SpeechStarted then partials at about 1.1, 2.05 and 3.0 s buffered, and no final yet.
        let partial = VoiceEvent::PartialUtterance { utterance_id: 1, text: "Öffne Chrome und suche Jobs".into() };
        assert_eq!(
            transcripts(&mut rx).await,
            vec![VoiceEvent::SpeechStarted { utterance_id: 1 }, partial.clone(), partial.clone(), partial]
        );
        feed_live(&c, &[0.0; 600 * 16]).await;
        let final_ = VoiceEvent::Utterance {
            utterance_id: 1,
            text: "Öffne Chrome und suche Jobs".into(),
            is_hands_free: true,
        };
        assert_eq!(transcripts(&mut rx).await, [final_]);
        let calls = mock.calls();
        assert_eq!(calls.len(), 4, "{calls:?}");
        assert!(calls[0] >= PARTIAL_FIRST_SAMPLES && calls[1] - calls[0] >= PARTIAL_EVERY_SAMPLES, "{calls:?}");
        assert_eq!(calls[3], (250 + 3_000 + crate::vad::HANGOVER_MS) * 16);

        // The next sentence is a new utterance id.
        feed_live(&c, &[vec![0.0; 300 * 16], voice(1_000)].concat()).await;
        let next = transcripts(&mut rx).await;
        assert!(
            matches!(
                next.as_slice(),
                [
                    VoiceEvent::SpeechStarted { utterance_id: 2 },
                    VoiceEvent::PartialUtterance { utterance_id: 2, .. }
                ]
            ),
            "{next:?}"
        );
    }

    #[tokio::test]
    async fn busy_transcriber_skips_partials_and_never_the_final() {
        let (c, gated, mut rx) = Gated::setup();
        c.set_hands_free(true).unwrap();
        // The first partial holds the transcriber for the whole sentence.
        feed_live(&c, &[vec![0.0; 300 * 16], voice(3_000), vec![0.0; 600 * 16]].concat()).await;
        assert_eq!(gated.calls().len(), 1, "no backlog of stale partials");
        gated.gate.add_permits(10);
        // The blocked partial loses to the final queued behind it, sharing utterance_id 1.
        assert_eq!(
            transcripts(&mut rx).await,
            [
                VoiceEvent::SpeechStarted { utterance_id: 1 },
                VoiceEvent::Utterance { utterance_id: 1, text: "Öffne Chrome".into(), is_hands_free: true },
            ]
        );
        assert_eq!(gated.calls()[1..], [(250 + 3_000 + crate::vad::HANGOVER_MS) * 16]);
    }

    #[tokio::test]
    async fn mute_or_external_dictation_drops_the_partial_in_flight() {
        for dictation in [false, true] {
            let (c, gated, mut rx) = Gated::setup();
            c.set_hands_free(true).unwrap();
            feed_live(&c, &[vec![0.0; 300 * 16], voice(1_200)].concat()).await;
            assert_eq!(gated.calls().len(), 1, "a partial is in flight");
            if dictation { c.set_external_dictation(true) } else { c.set_muted(true) }.unwrap();
            gated.gate.add_permits(10);
            let events = transcripts(&mut rx).await;
            assert_eq!(
                events,
                [
                    VoiceEvent::SpeechStarted { utterance_id: 1 },
                    VoiceEvent::UtteranceDiscarded { utterance_id: 1 },
                ],
                "{events:?}"
            );
            assert_eq!(gated.calls().len(), 1);
        }
    }

    #[tokio::test]
    async fn utterance_discarded_fires_for_too_short_empty_error_and_stop() {
        // 1. Speech onset confirmed (~100 ms >= MIN_RUN_MS 70 ms) but too short (< MIN_SPEECH_MS 160 ms).
        let (c, mock, mut rx) = setup("ok");
        c.set_hands_free(true).unwrap();
        feed_live(&c, &[vec![0.0; 300 * 16], voice(100), vec![0.0; 500 * 16]].concat()).await;
        assert_eq!(
            transcripts(&mut rx).await,
            [
                VoiceEvent::SpeechStarted { utterance_id: 1 },
                VoiceEvent::UtteranceDiscarded { utterance_id: 1 },
            ]
        );
        assert!(mock.calls().is_empty());

        // 2. Empty STT result emits UtteranceDiscarded with the matching utterance_id.
        let (c_empty, _, mut rx_empty) = setup("   ");
        c_empty.set_hands_free(true).unwrap();
        feed_live(&c_empty, &[vec![0.0; 300 * 16], voice(400), vec![0.0; 500 * 16]].concat()).await;
        assert_eq!(
            transcripts(&mut rx_empty).await,
            [
                VoiceEvent::SpeechStarted { utterance_id: 1 },
                VoiceEvent::UtteranceDiscarded { utterance_id: 1 },
            ]
        );

        // 3. Failed STT emits UtteranceDiscarded with the matching utterance_id.
        struct FailingTranscriber;
        impl Transcriber for FailingTranscriber {
            fn is_ready(&self) -> bool { true }
            async fn transcribe(&self, _: &[f32]) -> Result<String> {
                anyhow::bail!("simulated stt failure")
            }
        }
        let (tx_err, mut rx_err) = unbounded_channel();
        let c_err = VoiceController::new_without_mic(Arc::new(FailingTranscriber), tx_err);
        c_err.set_hands_free(true).unwrap();
        feed_live(&c_err, &[vec![0.0; 300 * 16], voice(400), vec![0.0; 500 * 16]].concat()).await;
        assert_eq!(
            transcripts(&mut rx_err).await,
            [
                VoiceEvent::SpeechStarted { utterance_id: 1 },
                VoiceEvent::UtteranceDiscarded { utterance_id: 1 },
            ]
        );

        // 4. Stopping hands-free mid-speech emits UtteranceDiscarded with the matching utterance_id.
        let (c_stop, _, mut rx_stop) = setup("ok");
        c_stop.set_hands_free(true).unwrap();
        feed_live(&c_stop, &[vec![0.0; 300 * 16], voice(300)].concat()).await;
        c_stop.set_hands_free(false).unwrap();
        assert_eq!(
            transcripts(&mut rx_stop).await,
            [
                VoiceEvent::SpeechStarted { utterance_id: 1 },
                VoiceEvent::UtteranceDiscarded { utterance_id: 1 },
            ]
        );
    }

    #[tokio::test]
    async fn partial_returning_none_does_not_block_or_discard_final() {
        struct PartialSkippedTranscriber {
            final_calls: Mutex<Vec<usize>>,
            partial_calls: Mutex<Vec<usize>>,
        }
        impl Transcriber for PartialSkippedTranscriber {
            fn is_ready(&self) -> bool { true }
            async fn transcribe(&self, pcm: &[f32]) -> Result<String> {
                self.final_calls.lock().unwrap().push(pcm.len());
                Ok("Fertig".into())
            }
            async fn try_transcribe_partial(&self, pcm: &[f32]) -> Result<Option<String>> {
                self.partial_calls.lock().unwrap().push(pcm.len());
                Ok(None)
            }
        }
        let (tx, mut rx) = unbounded_channel();
        let t = Arc::new(PartialSkippedTranscriber {
            final_calls: Mutex::default(),
            partial_calls: Mutex::default(),
        });
        let c = VoiceController::new_without_mic(t.clone(), tx);
        c.set_hands_free(true).unwrap();
        feed_live(&c, &[vec![0.0; 300 * 16], voice(1_500), vec![0.0; 600 * 16]].concat()).await;
        assert_eq!(
            transcripts(&mut rx).await,
            [
                VoiceEvent::SpeechStarted { utterance_id: 1 },
                VoiceEvent::Utterance { utterance_id: 1, text: "Fertig".into(), is_hands_free: true },
            ]
        );
        assert_eq!(t.partial_calls.lock().unwrap().len(), 1);
        assert_eq!(t.final_calls.lock().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn enable_hands_free_unmuted_updates_in_one_step() {
        let (c, mock, mut rx) = setup("ok");
        c.set_muted(true).unwrap();
        let _ = statuses(&mut rx);
        c.enable_hands_free_unmuted().unwrap();
        let st = statuses(&mut rx);
        assert_eq!(st.len(), 1, "expected a single status update: {st:?}");
        assert!(st[0].hands_free && !st[0].muted && st[0].listening);
        assert_eq!(c.mode(), VoiceMode::HandsFree);
        assert_eq!(mock.warm_ups(), 1);
    }

    #[tokio::test]
    async fn mic_supervisor_is_non_blocking_coalesces_and_drops_cleanly() {
        use std::sync::atomic::AtomicUsize;

        struct FakeMic {
            drops: Arc<AtomicUsize>,
        }
        impl Drop for FakeMic {
            fn drop(&mut self) {
                self.drops.fetch_add(1, Ordering::SeqCst);
            }
        }

        let opens = Arc::new(AtomicUsize::new(0));
        let drops = Arc::new(AtomicUsize::new(0));
        let (entered_tx, entered_rx) = std::sync::mpsc::channel::<()>();
        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
        let release_rx = Mutex::new(release_rx);
        let opens_bg = opens.clone();
        let drops_bg = drops.clone();

        let (tx, _rx) = unbounded_channel();
        let mock = Arc::new(MockTranscriber::new("ok"));
        let c = VoiceController::with_mic_opener(mock, tx, move |_shared, _hw| {
            opens_bg.fetch_add(1, Ordering::SeqCst);
            let _ = entered_tx.send(());
            let _ = release_rx.lock().unwrap().recv();
            Ok(FakeMic { drops: drops_bg.clone() })
        });

        let started = Instant::now();
        c.enable_hands_free_unmuted().unwrap();
        assert!(started.elapsed() < Duration::from_millis(50), "enable must not block on WASAPI open");

        // Wait until the supervisor is actively inside open_mic, then disable while open is in flight.
        entered_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        c.set_hands_free(false).unwrap();
        release_tx.send(()).unwrap();
        let deadline = Instant::now() + Duration::from_secs(2);
        while drops.load(Ordering::SeqCst) < 1 {
            assert!(Instant::now() < deadline, "opened mic was not dropped after stop");
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert_eq!(opens.load(Ordering::SeqCst), 1);
        assert_eq!(drops.load(Ordering::SeqCst), 1);
        assert!(!c.status().listening);

        // Enable again and let open_mic finish: mic becomes live and listening.
        c.enable_hands_free_unmuted().unwrap();
        entered_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        release_tx.send(()).unwrap();
        let deadline = Instant::now() + Duration::from_secs(2);
        while !c.status().listening {
            assert!(Instant::now() < deadline, "mic did not become listening");
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert_eq!(opens.load(Ordering::SeqCst), 2);

        // Rapid mute -> unmute coalescing must never leave mic_open stuck false.
        c.set_muted(true).unwrap();
        c.set_muted(false).unwrap();
        // If supervisor started reopening after a close, unblock it; if coalesced in place, resync restores listening.
        let deadline = Instant::now() + Duration::from_secs(2);
        while !c.status().listening {
            if entered_rx.try_recv().is_ok() {
                let _ = release_tx.send(());
            }
            assert!(Instant::now() < deadline, "mic stayed stuck non-listening after mute->unmute");
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert!(c.status().listening);

        // Drop joins supervisor and drops the active mic handle cleanly.
        drop(c);
        assert_eq!(drops.load(Ordering::SeqCst), opens.load(Ordering::SeqCst));
    }

    #[tokio::test]
    async fn racing_voice_mode_toggles_leave_mic_demand_matching_the_final_state() {
        let (tx, _rx) = unbounded_channel();
        let c = VoiceController::with_mic_opener(Arc::new(MockTranscriber::new("ok")), tx, |_shared, _hw| Ok(()));
        for round in 0..200 {
            std::thread::scope(|s| {
                s.spawn(|| c.enable_hands_free_unmuted().unwrap());
                s.spawn(|| c.set_hands_free(false).unwrap());
            });
            let wants = c.shared.lock().wants_mic();
            let desired = c.supervisor.as_ref().unwrap().ctrl.0.lock().unwrap().should_capture;
            assert_eq!(desired, wants, "round {round}: mic left open while Voice Mode is off, or the reverse");
        }
    }

    #[tokio::test]
    async fn is_ready_runs_outside_state_mutex() {
        struct LockCheckTranscriber {
            shared: Mutex<Option<Arc<Shared>>>,
            checked_outside_lock: AtomicBool,
        }
        impl Transcriber for LockCheckTranscriber {
            fn is_ready(&self) -> bool {
                if let Some(shared) = self.shared.lock().unwrap().as_ref() {
                    assert!(
                        shared.state.try_lock().is_ok(),
                        "transcriber.is_ready() must not run while shared.state is locked"
                    );
                    self.checked_outside_lock.store(true, Ordering::SeqCst);
                }
                true
            }
            async fn transcribe(&self, _: &[f32]) -> Result<String> {
                Ok(String::new())
            }
        }
        let t = Arc::new(LockCheckTranscriber {
            shared: Mutex::new(None),
            checked_outside_lock: AtomicBool::new(false),
        });
        let (tx, _rx) = unbounded_channel();
        let c = VoiceController::new_without_mic(t.clone(), tx);
        *t.shared.lock().unwrap() = Some(c.shared.clone());
        c.enable_hands_free_unmuted().unwrap();
        assert!(t.checked_outside_lock.load(Ordering::SeqCst));
    }

    #[test]
    fn event_wire_shape() {
        let start = VoiceEvent::SpeechStarted { utterance_id: 7 };
        assert_eq!(
            serde_json::to_string(&start).unwrap(),
            r#"{"type":"speech_started","data":{"utterance_id":7}}"#
        );
        let p = VoiceEvent::PartialUtterance { utterance_id: 7, text: "Öffne".into() };
        assert_eq!(
            serde_json::to_string(&p).unwrap(),
            r#"{"type":"partial_utterance","data":{"utterance_id":7,"text":"Öffne"}}"#
        );
        let e = VoiceEvent::Utterance { utterance_id: 7, text: "hi".into(), is_hands_free: true };
        assert_eq!(
            serde_json::to_string(&e).unwrap(),
            r#"{"type":"utterance","data":{"utterance_id":7,"text":"hi","is_hands_free":true}}"#
        );
        let d = VoiceEvent::UtteranceDiscarded { utterance_id: 7 };
        assert_eq!(
            serde_json::to_string(&d).unwrap(),
            r#"{"type":"utterance_discarded","data":{"utterance_id":7}}"#
        );
        let s = serde_json::to_string(&VoiceEvent::Status(VoiceStatus::default())).unwrap();
        assert!(s.starts_with(r#"{"type":"status","data":{"listening":false"#), "{s}");
    }
}
