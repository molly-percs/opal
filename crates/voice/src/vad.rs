//! Energy + zero-crossing voice activity detector for 16 kHz mono audio.
//! About 600 multiply-adds per 20 ms frame, so always-on hands-free listening stays far below 0.5 % CPU.

use std::collections::VecDeque;

const RATE_PER_MS: usize = 16;
pub const FRAME_MS: usize = 20;
const FRAME: usize = FRAME_MS * RATE_PER_MS;
/// Audio kept before speech starts, so the first syllable is never clipped.
pub const PREROLL_MS: usize = 250;
/// Silence after speech that ends the utterance. Short enough that Opal acts right as a sentence
/// ends, long enough that pauses between words and syllables (about 150 ms) never split it.
pub const HANGOVER_MS: usize = 320;
/// Speech frames an utterance needs in total; shorter bursts are dropped. Low enough for a quick
/// "Ja", "Nein", "Ok" or "Stopp" (about 180 ms), while the RMS/ZCR/ratio gates reject breath puffs.
pub const MIN_SPEECH_MS: usize = 160;
/// Longest unbroken speech run an utterance needs. Key clicks, breath puffs and taps never last this long.
pub const MIN_RUN_MS: usize = 80;
/// Longer speech is cut and sent in pieces.
pub const MAX_UTTERANCE_MS: usize = 20_000;

/// Speech must be this many times the noise floor RMS (about +11.6 dB) to reject heater/fan hum.
const RATIO: f32 = 3.8;
/// Absolute gate, about -39 dBFS, so breathing and heater hum stay silent while normal speech clears it easily.
const MIN_RMS: f32 = 0.011;
/// White noise, heater airflow and breathing have high zero-crossing rates; voiced speech is much lower.
const MAX_ZCR: f32 = 0.36;
/// First frame seeds the noise floor, capped so talking right at mic start still counts as speech.
const MAX_INITIAL_FLOOR: f32 = 0.015;
/// Floor follows quieter frames fast, louder non-speech frames briskly (~1.3 s so a heater turning on
/// adapts quickly), and speech frames ultra-slowly so long continuous utterances never adapt away.
const FLOOR_DOWN: f32 = 0.2;
const FLOOR_UP: f32 = 0.015;
const FLOOR_UP_SPEECH: f32 = 0.0002;
/// While speakers play, speech must also be this many times the expected speaker bleed (+12 dB),
/// so music, sung lyrics and video speech never open an utterance but a voice over them still does.
const PLAYBACK_RATIO: f32 = 4.0;
/// From this expected bleed on, speech must also reach -32 dBFS: the residual of a loud video
/// after the APO stays below it, a person talking at the laptop (-24 to -10 dBFS) clears it.
const PLAYBACK_LOUD: f32 = 0.002;
const PLAYBACK_MIN_RMS: f32 = 0.025;
/// Unbroken speech run an utterance needs while speakers play: syllables leaking through the
/// APO before it re-adapts last under 100 ms.
pub const PLAYBACK_MIN_RUN_MS: usize = 120;

#[derive(Debug, Clone, Default)]
pub struct Vad {
    pending: Vec<f32>,
    preroll: VecDeque<f32>,
    utterance: Vec<f32>,
    active: bool,
    voiced: usize,
    silent: usize,
    run: usize,
    max_run: usize,
    /// Run this utterance needs: the longer one once speakers played during it.
    min_run_ms: usize,
    floor: Option<f32>,
    playback: f32,
}

impl Vad {
    /// Feed 16 kHz mono audio of any length. Returns every utterance that finished in it.
    pub fn push(&mut self, pcm: &[f32]) -> Vec<Vec<f32>> {
        self.push_with_playback(pcm, 0.0)
    }

    /// Like [`push`](Self::push), with `playback_rms`: the speaker bleed the echo canceller
    /// expects left in `pcm` (0 when nothing plays).
    pub fn push_with_playback(&mut self, pcm: &[f32], playback_rms: f32) -> Vec<Vec<f32>> {
        self.playback = playback_rms;
        let mut done = Vec::new();
        self.pending.extend_from_slice(pcm);
        let mut frame = [0.0; FRAME];
        let mut at = 0;
        while self.pending.len() - at >= FRAME {
            frame.copy_from_slice(&self.pending[at..at + FRAME]);
            done.extend(self.frame(&frame));
            at += FRAME;
        }
        self.pending.drain(..at);
        done
    }

    /// Inside an utterance that already has a real speech run (clicks don't count).
    pub fn is_speaking(&self) -> bool {
        self.active && self.max_run * FRAME_MS >= self.min_run_ms
    }

    /// The open utterance so far, pre-roll included, without consuming it. `None` when not speaking
    /// or during a pause, so a mid-speech snapshot never lands in the hangover right before the final.
    pub fn peek_current_speech(&self) -> Option<&[f32]> {
        (self.is_speaking() && self.silent == 0).then_some(&self.utterance[..])
    }

    /// Hands back the audio heard so far (open utterance, else the pre-roll) and starts over.
    /// The noise floor survives. Push-to-talk starts from this so its first word is kept.
    pub fn take_buffered(&mut self) -> Vec<f32> {
        let mut out = if self.active { std::mem::take(&mut self.utterance) } else { self.preroll.drain(..).collect() };
        out.append(&mut self.pending);
        *self = Self { floor: self.floor, ..Self::default() };
        out
    }

    fn frame(&mut self, f: &[f32; FRAME]) -> Option<Vec<f32>> {
        let rms = (f.iter().map(|s| s * s).sum::<f32>() / FRAME as f32).sqrt();
        let zcr = f.windows(2).filter(|w| (w[0] >= 0.0) != (w[1] >= 0.0)).count() as f32 / (FRAME - 1) as f32;
        let floor = *self.floor.get_or_insert(rms.min(MAX_INITIAL_FLOOR));
        let mut gate = (floor * RATIO).max(MIN_RMS).max(self.playback * PLAYBACK_RATIO);
        if self.playback >= PLAYBACK_LOUD {
            gate = gate.max(PLAYBACK_MIN_RMS);
        }
        let speech = rms > gate && zcr < MAX_ZCR;
        let min_run_ms = if self.playback > 0.0 { PLAYBACK_MIN_RUN_MS } else { MIN_RUN_MS };
        let alpha = if rms < floor {
            FLOOR_DOWN
        } else if speech {
            FLOOR_UP_SPEECH
        } else {
            FLOOR_UP
        };
        self.floor = Some(floor + (rms - floor) * alpha);

        if !self.active {
            if speech {
                self.active = true;
                self.utterance = self.preroll.drain(..).collect();
                self.utterance.extend_from_slice(f);
                (self.voiced, self.silent, self.run, self.max_run, self.min_run_ms) = (1, 0, 1, 1, min_run_ms);
            } else {
                self.preroll.extend(f);
                let excess = self.preroll.len().saturating_sub(PREROLL_MS * RATE_PER_MS);
                self.preroll.drain(..excess);
            }
            return None;
        }

        self.utterance.extend_from_slice(f);
        self.min_run_ms = self.min_run_ms.max(min_run_ms);
        if speech {
            self.voiced += 1;
            self.run += 1;
            self.max_run = self.max_run.max(self.run);
            // Once silence hangover has started (>= 40 ms), require two consecutive speech frames
            // (40 ms) before resetting the silence timer so a single breath or room-noise blip
            // never keeps an utterance open forever after the user stopped speaking.
            if self.silent < 2 || self.run >= 2 {
                self.silent = 0;
            } else {
                self.silent += 1;
            }
        } else {
            self.run = 0;
            self.silent += 1;
        }
        if self.silent * FRAME_MS < HANGOVER_MS && self.utterance.len() < MAX_UTTERANCE_MS * RATE_PER_MS {
            return None;
        }
        self.active = false;
        let utterance = std::mem::take(&mut self.utterance);
        if self.silent * FRAME_MS >= HANGOVER_MS {
            // The hangover is non-speech, so it doubles as the next pre-roll: a sentence that follows
            // right away keeps its unvoiced onset. Not after the length cap, which cuts mid-speech.
            self.preroll.extend(&utterance[utterance.len() - PREROLL_MS * RATE_PER_MS..]);
        }
        (self.voiced * FRAME_MS >= MIN_SPEECH_MS && self.max_run * FRAME_MS >= self.min_run_ms).then_some(utterance)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SR: f32 = 16_000.0;

    fn silence(ms: usize) -> Vec<f32> {
        vec![0.0; ms * RATE_PER_MS]
    }

    /// Deterministic low-level hiss, like a laptop fan (about -46 dBFS).
    fn hiss(ms: usize, seed: &mut u32) -> Vec<f32> {
        (0..ms * RATE_PER_MS)
            .map(|_| {
                *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (*seed >> 8) as f32 / (1 << 24) as f32 * 0.016 - 0.008
            })
            .collect()
    }

    /// Voiced, speech-like: 150 Hz fundamental with two harmonics.
    fn voice(ms: usize) -> Vec<f32> {
        (0..ms * RATE_PER_MS)
            .map(|i| {
                let t = i as f32 / SR;
                let w = 2.0 * std::f32::consts::PI * 150.0 * t;
                0.15 * w.sin() + 0.08 * (2.0 * w).sin() + 0.04 * (3.0 * w).sin()
            })
            .collect()
    }

    fn run(chunks: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let mut vad = Vad::default();
        // Feed in mic-sized 10 ms pieces, as WASAPI would.
        chunks.concat().chunks(160).flat_map(|c| vad.push(c)).collect()
    }

    #[test]
    fn silence_and_hiss_stay_quiet() {
        assert!(run(&[silence(5_000)]).is_empty());
        let mut seed = 7;
        assert!(run(&[hiss(5_000, &mut seed)]).is_empty());
    }

    #[test]
    fn clicks_and_key_taps_are_dropped() {
        let mut click = silence(5);
        click[3] = 0.9;
        click[4] = -0.6;
        // One click, then typing: 12 keys at 8 per second.
        let mut audio = vec![silence(500), click.clone(), silence(1_000)];
        for _ in 0..12 {
            audio.push(click.clone());
            audio.push(silence(120));
        }
        audio.push(silence(1_000));
        assert!(run(&audio).is_empty());
    }

    #[test]
    fn speech_burst_is_one_utterance_with_preroll() {
        let mut seed = 1;
        let out = run(&[hiss(600, &mut seed), voice(800), hiss(1_000, &mut seed)]);
        assert_eq!(out.len(), 1);
        let ms = out[0].len() / RATE_PER_MS;
        // 250 pre-roll + 800 speech + 320 hangover, within one frame each way.
        assert!((PREROLL_MS + 800 + HANGOVER_MS).abs_diff(ms) <= FRAME_MS, "{ms} ms");
        // The pre-roll is the quiet lead-in, and the voice onset is inside the utterance.
        let onset = PREROLL_MS * RATE_PER_MS;
        assert!(out[0][..onset - FRAME].iter().all(|s| s.abs() < 0.01));
        assert!(out[0][onset..onset + FRAME].iter().any(|s| s.abs() > 0.05));
    }

    #[test]
    fn syllables_with_short_gaps_stay_one_utterance() {
        let mut audio = vec![silence(300)];
        for _ in 0..6 {
            audio.push(voice(180));
            audio.push(silence(150));
        }
        audio.push(silence(600));
        assert_eq!(run(&audio).len(), 1);
    }

    #[test]
    fn only_a_pause_past_the_hangover_ends_the_sentence() {
        let gap = |ms| run(&[silence(300), voice(400), silence(ms), voice(400), silence(600)]).len();
        assert_eq!(gap(HANGOVER_MS - 2 * FRAME_MS), 1);
        assert_eq!(gap(HANGOVER_MS + 2 * FRAME_MS), 2);
    }

    #[test]
    fn back_to_back_sentences_keep_a_full_preroll() {
        let out = run(&[silence(300), voice(400), silence(HANGOVER_MS + 2 * FRAME_MS), voice(400), silence(600)]);
        assert_eq!(out.len(), 2);
        let ms = out[1].len() / RATE_PER_MS;
        assert!((PREROLL_MS + 400 + HANGOVER_MS).abs_diff(ms) <= FRAME_MS, "{ms} ms");
    }

    #[test]
    fn short_burst_below_min_speech_is_dropped() {
        assert!(run(&[silence(300), voice(MIN_SPEECH_MS - 2 * FRAME_MS), silence(600)]).is_empty());
    }

    #[test]
    fn short_words_pass_but_key_taps_do_not() {
        // "Ja" or "Stopp": about 180 ms of voice.
        assert_eq!(run(&[silence(300), voice(180), silence(600)]).len(), 1);
        // 30 ms taps as loud as speech, fast enough to share one hangover: plenty of voiced frames, no real run.
        let mut taps = vec![silence(300)];
        for _ in 0..10 {
            taps.push(voice(30));
            taps.push(silence(100));
        }
        taps.push(silence(600));
        assert!(run(&taps).is_empty());
    }

    #[test]
    fn long_speech_is_capped_at_20s() {
        // 25 s of syllables with 100 ms gaps, like a long dictation.
        let mut audio = vec![silence(300)];
        for _ in 0..84 {
            audio.push(voice(200));
            audio.push(silence(100));
        }
        audio.push(silence(800));
        let out = run(&audio);
        assert_eq!(out.len(), 2);
        let cap = MAX_UTTERANCE_MS * RATE_PER_MS;
        assert!((cap..cap + FRAME).contains(&out[0].len()), "{}", out[0].len());
    }

    #[test]
    fn continuous_speech_does_not_adapt_away() {
        let out = run(&[silence(400), voice(5_000), silence(800)]);
        assert_eq!(out.len(), 1);
        let ms = out[0].len() / RATE_PER_MS;
        assert!((PREROLL_MS + 5_000 + HANGOVER_MS).abs_diff(ms) <= FRAME_MS, "{ms} ms");

        // 25 s of uninterrupted continuous voice still splits cleanly at the 20 s cap.
        let capped = run(&[silence(400), voice(25_000), silence(800)]);
        assert_eq!(capped.len(), 2);
        let cap = MAX_UTTERANCE_MS * RATE_PER_MS;
        assert!((cap..cap + FRAME).contains(&capped[0].len()), "{}", capped[0].len());
    }

    /// Speaker bleed left after echo cancellation: a sung two-note melody, about -34 dBFS.
    fn bleed(ms: usize) -> Vec<f32> {
        (0..ms * RATE_PER_MS)
            .map(|i| {
                let t = i as f32 / SR;
                let w = 2.0 * std::f32::consts::PI * [220.0, 261.6][(t * 4.0) as usize % 2] * t;
                0.025 * w.sin() + 0.01 * (2.0 * w).sin()
            })
            .collect()
    }

    #[test]
    fn playback_level_keeps_music_out_but_lets_a_voice_over_it_in() {
        let count = |pcm: &[f32], playback_rms: f32| {
            let mut vad = Vad::default();
            pcm.chunks(160).map(|c| vad.push_with_playback(c, playback_rms).len()).sum::<usize>()
        };
        let music = [silence(500), bleed(4_000), silence(600)].concat();
        assert!(count(&music, 0.0) > 0, "without the playback level the bleed passes as speech");
        let level = 0.019;
        assert_eq!(count(&music, level), 0);

        let mut talk = [silence(500), bleed(4_000), silence(600)].concat();
        for (s, v) in talk[1_500 * RATE_PER_MS..].iter_mut().zip(voice(800)) {
            *s += v;
        }
        assert_eq!(count(&talk, level), 1);
    }

    #[test]
    fn while_speakers_play_short_or_faint_bleed_stays_out_but_a_voice_gets_in() {
        let count = |pcm: &[f32], playback_rms: f32| {
            let mut vad = Vad::default();
            pcm.chunks(160).map(|c| vad.push_with_playback(c, playback_rms).len()).sum::<usize>()
        };
        // Syllables leaking through the APO before it re-adapts: 100 ms each, loud enough on their own.
        let mut leaks = vec![silence(300)];
        for _ in 0..6 {
            leaks.push(voice(100));
            leaks.push(silence(100));
        }
        leaks.push(silence(600));
        let leaks = leaks.concat();
        assert_eq!(count(&leaks, 0.0), 1, "with nothing playing they pass, as before");
        assert_eq!(count(&leaks, 0.005), 0);

        // A faint residual at -34 dBFS: far above the expected bleed, under the -32 dBFS floor.
        let faint: Vec<f32> = [silence(300), voice(800), silence(600)].concat().iter().map(|s| s * 0.16).collect();
        assert_eq!(count(&faint, 0.0), 1, "with nothing playing a quiet voice passes, as before");
        assert_eq!(count(&faint, PLAYBACK_LOUD), 0);

        // A person talking over the same playback: a sentence, and a short "Stopp".
        assert_eq!(count(&[silence(300), voice(800), silence(600)].concat(), 0.005), 1);
        assert_eq!(count(&[silence(300), voice(180), silence(600)].concat(), 0.005), 1);
    }

    #[test]
    fn speaking_flag_and_take_buffered() {
        let mut vad = Vad::default();
        vad.push(&silence(400));
        assert!(!vad.is_speaking());
        assert_eq!(vad.take_buffered().len(), PREROLL_MS * RATE_PER_MS);
        assert_eq!(vad.peek_current_speech(), None);
        vad.push(&voice(200));
        assert!(vad.is_speaking());
        assert_eq!(vad.peek_current_speech().map(<[f32]>::len), Some(200 * RATE_PER_MS));
        vad.push(&silence(2 * FRAME_MS));
        assert!(vad.is_speaking() && vad.peek_current_speech().is_none(), "no snapshot inside a pause");
        let buf = vad.take_buffered();
        assert_eq!(buf.len(), (200 + 2 * FRAME_MS) * RATE_PER_MS);
        assert!(!vad.is_speaking());
        assert_eq!(vad.peek_current_speech(), None);
    }
}
