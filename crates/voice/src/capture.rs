//! Default microphone, turned into echo-cancelled 16 kHz mono `f32`, plus the live level meter
//! that drives the prism ring and the five sound bars. On Windows the mic opens natively in the
//! Communications category with the speakers' loopback as echo reference; cpal is the fallback.

use std::sync::mpsc;
use std::thread::JoinHandle;

use anyhow::{Context, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, Sample, SampleFormat, SizedSample};

pub const SAMPLE_RATE: u32 = 16_000;

/// Downmix to mono, then linear interpolation to 16 kHz. Keeps state across callbacks.
/// shortcut: no anti-alias filter, so content above 8 kHz folds back; fine for speech, add a low-pass if ASR quality suffers.
#[derive(Debug, Clone)]
pub struct Resampler {
    channels: usize,
    /// Input samples per output sample.
    step: f64,
    /// Position of the next output between `prev` (0) and the next input (1).
    t: f64,
    prev: f32,
    acc: f32,
    n: usize,
}

impl Resampler {
    pub fn new(in_rate: u32, channels: usize) -> Self {
        Self {
            channels: channels.max(1),
            step: in_rate.max(1) as f64 / SAMPLE_RATE as f64,
            t: 0.0,
            prev: 0.0,
            acc: 0.0,
            n: 0,
        }
    }

    /// Interleaved input samples in, 16 kHz mono samples appended to `out`.
    pub fn process(&mut self, interleaved: impl IntoIterator<Item = f32>, out: &mut Vec<f32>) {
        for s in interleaved {
            self.acc += s;
            self.n += 1;
            if self.n < self.channels {
                continue;
            }
            let cur = self.acc / self.channels as f32;
            (self.acc, self.n) = (0.0, 0);
            while self.t < 1.0 {
                out.push(self.prev + (cur - self.prev) * self.t as f32);
                self.t += self.step;
            }
            self.t -= 1.0;
            self.prev = cur;
        }
    }
}

/// Samples per level reading: about 33 ms, so readings arrive at 30 Hz.
pub const LEVEL_WINDOW: usize = SAMPLE_RATE as usize / 30;
/// Band edges of the five bars. One-pole low-pass differences: soft edges, but cheap and good enough for a meter.
const BAND_EDGES_HZ: [f32; 4] = [250.0, 600.0, 1400.0, 3000.0];

/// RMS and five band levels, each on a 0..=1 scale where -60 dBFS is 0 and 0 dBFS is 1.
#[derive(Debug, Clone)]
pub struct LevelMeter {
    coef: [f32; 4],
    lp: [f32; 4],
    sums: [f32; 5],
    total: f32,
    n: usize,
    bars: [f32; 5],
}

impl Default for LevelMeter {
    fn default() -> Self {
        let coef = BAND_EDGES_HZ.map(|f| 1.0 - (-2.0 * std::f32::consts::PI * f / SAMPLE_RATE as f32).exp());
        Self { coef, lp: [0.0; 4], sums: [0.0; 5], total: 0.0, n: 0, bars: [0.0; 5] }
    }
}

impl LevelMeter {
    /// Feed 16 kHz samples. Returns the newest `(rms, bars)` if a 30 Hz window completed.
    pub fn push(&mut self, pcm: &[f32]) -> Option<(f32, [f32; 5])> {
        let mut reading = None;
        for &x in pcm {
            let mut below = 0.0;
            for k in 0..4 {
                self.lp[k] += self.coef[k] * (x - self.lp[k]);
                let band = self.lp[k] - below;
                self.sums[k] += band * band;
                below = self.lp[k];
            }
            self.sums[4] += (x - below) * (x - below);
            self.total += x * x;
            self.n += 1;
            if self.n == LEVEL_WINDOW {
                reading = Some(self.flush());
            }
        }
        reading
    }

    fn flush(&mut self) -> (f32, [f32; 5]) {
        let n = self.n as f32;
        let rms = level(self.total / n);
        for (bar, sum) in self.bars.iter_mut().zip(self.sums) {
            let target = level(sum / n);
            // Fast attack, slower release: bars jump with the voice and fall back smoothly.
            *bar += (target - *bar) * if target > *bar { 0.6 } else { 0.2 };
        }
        (self.sums, self.total, self.n) = ([0.0; 5], 0.0, 0);
        (rms, self.bars)
    }

    /// Mute or stop: bars drop to zero at once.
    pub fn reset(&mut self) {
        *self = Self::default();
    }
}

/// Mean square to the 0..=1 loudness scale (-60 dBFS -> 0, 0 dBFS -> 1).
fn level(mean_square: f32) -> f32 {
    ((10.0 * mean_square.max(1e-12).log10() + 60.0) / 60.0).clamp(0.0, 1.0)
}

/// Open default input device. Dropping it closes the stream, so a closed mic costs no CPU
/// and the Windows mic indicator goes off.
pub struct MicCapture {
    stop: mpsc::Sender<MicSignal>,
    thread: Option<JoinHandle<()>>,
}

#[derive(Clone, Copy)]
enum MicSignal {
    Stop,
    Failed,
}

// The owner blocks on a channel during healthy capture. Only device loss
// starts a retry timer, and Stop interrupts that timer immediately.
fn supervise<S>(
    rx: mpsc::Receiver<MicSignal>,
    ready: mpsc::Sender<Result<()>>,
    mut open: impl FnMut() -> Result<S>,
    status: impl Fn(bool),
    delay: std::time::Duration,
) {
    let mut stream = match open() {
        Ok(stream) => stream,
        Err(e) => {
            let _ = ready.send(Err(e));
            return;
        }
    };
    if ready.send(Ok(())).is_err() {
        return;
    }
    while let Ok(MicSignal::Failed) = rx.recv() {
        drop(stream);
        status(false);
        loop {
            match rx.recv_timeout(delay) {
                Ok(MicSignal::Stop) | Err(mpsc::RecvTimeoutError::Disconnected) => return,
                Ok(MicSignal::Failed) => continue,
                Err(mpsc::RecvTimeoutError::Timeout) => {}
            }
            if let Ok(reopened) = open() {
                stream = reopened;
                status(true);
                break;
            }
        }
    }
}

impl MicCapture {
    /// `on_pcm` gets echo-cancelled 16 kHz mono chunks on the audio thread, every 10 to 20 ms. Keep it short.
    pub fn start(on_pcm: impl FnMut(&[f32]) + Send + 'static) -> Result<Self> {
        let callback = std::sync::Arc::new(std::sync::Mutex::new(on_pcm));
        Self::start_with_status(move |pcm, _| callback.lock().unwrap_or_else(|e| e.into_inner())(pcm), |_| {})
    }

    /// `on_pcm` also gets the speaker bleed still expected in the chunk (0 when nothing plays).
    pub(crate) fn start_with_status(
        on_pcm: impl FnMut(&[f32], f32) + Send + Clone + 'static,
        status: impl Fn(bool) + Send + 'static,
    ) -> Result<Self> {
        let (ready_tx, ready_rx) = mpsc::channel();
        let (stop, rx) = mpsc::channel();
        let errors = stop.clone();
        let thread = std::thread::Builder::new().name("opal-mic".into()).spawn(move || {
            supervise(rx, ready_tx, || open_default(on_pcm.clone(), errors.clone()),
                status, std::time::Duration::from_secs(1));
        })?;
        ready_rx.recv().context("mic thread died")??;
        Ok(Self { stop, thread: Some(thread) })
    }
}

impl Drop for MicCapture {
    fn drop(&mut self) {
        let _ = self.stop.send(MicSignal::Stop);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// Keeps a stream open until dropped.
type Stream = Box<dyn std::any::Any>;

fn open_default(on_pcm: impl FnMut(&[f32], f32) + Send + Clone + 'static, errors: mpsc::Sender<MicSignal>) -> Result<Stream> {
    #[cfg(windows)]
    match wasapi::open(on_pcm.clone(), errors.clone()) {
        Ok(capture) => {
            tracing::info!(echo_reference = capture.echo_reference, "mic open: native WASAPI, Communications category");
            return Ok(Box::new(capture));
        }
        Err(e) => tracing::warn!(error = %e, "native WASAPI mic failed; falling back to cpal without echo cancellation"),
    }
    Ok(Box::new(open_cpal(on_pcm, errors)?))
}

fn open_cpal(on_pcm: impl FnMut(&[f32], f32) + Send + 'static, errors: mpsc::Sender<MicSignal>) -> Result<cpal::Stream> {
    let started = std::time::Instant::now();
    let device = cpal::default_host().default_input_device().context("no microphone found")?;
    let supported = device.default_input_config().context("microphone has no input format")?;
    let config = supported.config();
    tracing::info!(device = ?device.name().ok(), rate = config.sample_rate.0, channels = config.channels, format = ?supported.sample_format(), config_ms = started.elapsed().as_millis() as u64, "mic open: cpal");
    let stream = match supported.sample_format() {
        SampleFormat::F32 => build::<f32>(&device, &config, on_pcm, errors)?,
        SampleFormat::I16 => build::<i16>(&device, &config, on_pcm, errors)?,
        SampleFormat::U16 => build::<u16>(&device, &config, on_pcm, errors)?,
        SampleFormat::I32 => build::<i32>(&device, &config, on_pcm, errors)?,
        other => anyhow::bail!("unsupported microphone sample format {other:?}"),
    };
    stream.play()?;
    tracing::info!(total_ms = started.elapsed().as_millis() as u64, "mic stream playing");
    Ok(stream)
}

fn build<S>(device: &cpal::Device, config: &cpal::StreamConfig, mut on_pcm: impl FnMut(&[f32], f32) + Send + 'static, errors: mpsc::Sender<MicSignal>) -> Result<cpal::Stream>
where
    S: SizedSample,
    f32: FromSample<S>,
{
    let mut rs = Resampler::new(config.sample_rate.0, config.channels as usize);
    let mut out = Vec::with_capacity(1024);
    let stream = device.build_input_stream(
        config,
        move |data: &[S], _: &cpal::InputCallbackInfo| {
            out.clear();
            rs.process(data.iter().map(|&s| f32::from_sample(s)), &mut out);
            if !out.is_empty() {
                on_pcm(&out, 0.0);
            }
        },
        move |_| { let _ = errors.send(MicSignal::Failed); },
        None,
    )?;
    Ok(stream)
}

/// Native WASAPI: the mic in the Communications category, which runs the endpoint's voice
/// processing (echo cancellation, noise suppression, beamforming on the Surface's Aqstic array),
/// and the default speakers' loopback as reference for our own echo canceller. One thread drives
/// both and owns every COM object; dropping [`Capture`](wasapi::Capture) stops and joins it.
#[cfg(windows)]
mod wasapi {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::mpsc;
    use std::thread::JoinHandle;

    use anyhow::{Context, Result};
    use windows::Win32::Foundation::{CloseHandle, HANDLE};
    use windows::Win32::Media::Audio::{
        AUDCLNT_BUFFERFLAGS_SILENT, AUDCLNT_SHAREMODE_SHARED, AUDCLNT_STREAMFLAGS_EVENTCALLBACK,
        AUDCLNT_STREAMFLAGS_LOOPBACK, AUDCLNT_STREAMOPTIONS_NONE, AudioCategory_Communications,
        AudioClientProperties, IAudioCaptureClient, IAudioClient, IAudioClient2, IAudioSessionControl,
        IAudioSessionControl2, IMMDevice, IMMDeviceEnumerator, MMDeviceEnumerator, WAVE_FORMAT_PCM, WAVEFORMATEX,
        WAVEFORMATEXTENSIBLE, eCapture, eCommunications, eConsole, eMultimedia, eRender,
    };
    use windows::Win32::Media::KernelStreaming::{KSDATAFORMAT_SUBTYPE_PCM, WAVE_FORMAT_EXTENSIBLE};
    use windows::Win32::Media::Multimedia::{KSDATAFORMAT_SUBTYPE_IEEE_FLOAT, WAVE_FORMAT_IEEE_FLOAT};
    use windows::Win32::System::Com::{
        CLSCTX_ALL, COINIT_MULTITHREADED, CoCreateInstance, CoInitializeEx, CoTaskMemFree, CoUninitialize,
    };
    use windows::Win32::System::Threading::WaitForSingleObject;
    use windows::core::{BOOL, GUID, Interface, PCWSTR};

    // shortcut: own binding, because the workspace `windows` features lack Win32_Security, which
    // gates the crate's CreateEventW; switch to the crate's once that feature is enabled.
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateEventW(attributes: *const core::ffi::c_void, manual_reset: BOOL, initial_state: BOOL, name: PCWSTR) -> HANDLE;
    }

    use super::{MicSignal, Resampler, SAMPLE_RATE};
    use crate::aec::EchoCanceller;

    /// 200 ms engine buffers: the thread drains every ~10 ms, the rest absorbs scheduling hiccups.
    const BUFFER_HNS: i64 = 2_000_000;
    /// How often (in mic samples, 2 s) to check whether the default speakers changed.
    const SPEAKER_CHECK: usize = 2 * SAMPLE_RATE as usize;

    pub struct Capture {
        stop: Arc<AtomicBool>,
        thread: Option<JoinHandle<()>>,
        /// The speaker loopback opened, so echo cancellation runs whenever something plays.
        pub echo_reference: bool,
    }

    impl Drop for Capture {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::Release);
            if let Some(t) = self.thread.take() {
                let _ = t.join();
            }
        }
    }

    pub fn open(mut on_pcm: impl FnMut(&[f32], f32) + Send + 'static, errors: mpsc::Sender<MicSignal>) -> Result<Capture> {
        let stop = Arc::new(AtomicBool::new(false));
        let (ready_tx, ready_rx) = mpsc::channel();
        let flag = stop.clone();
        let thread = std::thread::Builder::new().name("opal-mic-wasapi".into()).spawn(move || {
            // MTA: the audio objects need no message pump, and all of them live and die on this thread.
            if let Err(e) = unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) }.ok() {
                let _ = ready_tx.send(Err(e.into()));
                return;
            }
            run(&flag, &ready_tx, &mut on_pcm, &errors);
            unsafe { CoUninitialize() };
        })?;
        match ready_rx.recv().unwrap_or_else(|_| Err(anyhow::anyhow!("native mic thread died"))) {
            Ok(echo_reference) => Ok(Capture { stop, thread: Some(thread), echo_reference }),
            Err(e) => {
                let _ = thread.join();
                Err(e)
            }
        }
    }

    /// Everything COM is a local here, so it is all released before the caller uninitializes COM.
    fn run(stop: &AtomicBool, ready: &mpsc::Sender<Result<bool>>, on_pcm: &mut impl FnMut(&[f32], f32), errors: &mpsc::Sender<MicSignal>) {
        let opened = (|| -> Result<_> {
            let devices: IMMDeviceEnumerator = unsafe { CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL)? };
            let mic = open_mic(&devices)?;
            let wake = mic.event.as_ref().context("mic stream has no event")?.0;
            Ok((devices, mic, wake))
        })();
        let (devices, mut mic, wake) = match opened {
            Ok(opened) => opened,
            Err(e) => {
                let _ = ready.send(Err(e));
                return;
            }
        };
        let mut speakers = Speakers::open(&devices);
        if ready.send(Ok(speakers.client.is_some())).is_err() {
            return;
        }
        let mut aec = EchoCanceller::default();
        let (mut pcm, mut reference, mut clean) = (Vec::new(), Vec::new(), Vec::new());
        while !stop.load(Ordering::Acquire) {
            // Signalled every ~10 ms while healthy; the timeout only bounds how long a stop waits.
            unsafe { WaitForSingleObject(wake, 100) };
            // Reference first: it plays out before the mic can hear it.
            speakers.read(&mut reference);
            aec.push_reference(&reference);
            if let Err(e) = mic.read(&mut pcm) {
                tracing::warn!(error = %e, "native mic capture lost");
                let _ = errors.send(MicSignal::Failed);
                return;
            }
            if !pcm.is_empty() {
                let stats = aec.process(&pcm, &mut clean);
                on_pcm(&clean, stats.playback_rms);
                speakers.follow_default(&devices, pcm.len());
            }
        }
    }

    fn open_mic(devices: &IMMDeviceEnumerator) -> Result<Client> {
        let device = unsafe { devices.GetDefaultAudioEndpoint(eCapture, eCommunications) }
            .or_else(|_| unsafe { devices.GetDefaultAudioEndpoint(eCapture, eConsole) })
            .context("no microphone found")?;
        let client: IAudioClient2 = unsafe { device.Activate(CLSCTX_ALL, None)? };
        let props = AudioClientProperties {
            cbSize: size_of::<AudioClientProperties>() as u32,
            bIsOffload: false.into(),
            eCategory: AudioCategory_Communications,
            Options: AUDCLNT_STREAMOPTIONS_NONE,
        };
        unsafe { client.SetClientProperties(&props)? };
        let event = Event(unsafe { CreateEventW(std::ptr::null(), false.into(), false.into(), PCWSTR::null()) });
        anyhow::ensure!(!event.0.is_invalid(), "CreateEventW failed: {}", windows::core::Error::from_thread());
        let mic = Client::new(client.cast()?, AUDCLNT_STREAMFLAGS_EVENTCALLBACK, Some(event), "mic")?;
        // A listening assistant is not a call: Windows must not turn Spotify down while it listens.
        if let Ok(session) = unsafe { mic.client.GetService::<IAudioSessionControl>() }
            && let Ok(session) = session.cast::<IAudioSessionControl2>()
        {
            let _ = unsafe { session.SetDuckingPreference(true) };
        }
        unsafe { mic.client.Start()? };
        Ok(mic)
    }

    /// The default speakers' mix. Optional: without speakers, or after an error, the mic keeps
    /// working and the echo canceller sees silence and passes audio through.
    struct Speakers {
        client: Option<Client>,
        id: Option<String>,
        since_check: usize,
    }

    impl Speakers {
        fn open(devices: &IMMDeviceEnumerator) -> Self {
            let client = (|| -> Result<Client> {
                let device = default_speakers(devices)?;
                let client = Client::new(unsafe { device.Activate(CLSCTX_ALL, None)? }, AUDCLNT_STREAMFLAGS_LOOPBACK, None, "speaker loopback")?;
                unsafe { client.client.Start()? };
                Ok(client)
            })();
            let client = client.map_err(|e| tracing::info!(error = %e, "speaker loopback unavailable; echo cancellation off")).ok();
            Self { client, id: default_speakers_id(devices), since_check: 0 }
        }

        fn read(&mut self, out: &mut Vec<f32>) {
            out.clear();
            if let Some(client) = &mut self.client
                && let Err(e) = client.read(out)
            {
                tracing::info!(error = %e, "speaker loopback lost; echo cancellation off");
                (self.client, self.id) = (None, None);
                out.clear();
            }
        }

        /// Headphones in or out, Bluetooth, a new default: the echo now comes from other speakers.
        fn follow_default(&mut self, devices: &IMMDeviceEnumerator, samples: usize) {
            self.since_check += samples;
            if self.since_check < SPEAKER_CHECK {
                return;
            }
            self.since_check = 0;
            let id = default_speakers_id(devices);
            if id != self.id {
                tracing::info!("default speakers changed; reopening loopback");
                self.client = None;
                *self = Self::open(devices);
            }
        }
    }

    /// Browsers and players render to the multimedia default, which is the console one unless a
    /// user set them apart; the device check below must resolve the same role.
    fn default_speakers(devices: &IMMDeviceEnumerator) -> windows::core::Result<IMMDevice> {
        unsafe { devices.GetDefaultAudioEndpoint(eRender, eMultimedia) }.or_else(|_| unsafe { devices.GetDefaultAudioEndpoint(eRender, eConsole) })
    }

    fn default_speakers_id(devices: &IMMDeviceEnumerator) -> Option<String> {
        unsafe {
            let id = default_speakers(devices).ok()?.GetId().ok()?;
            let text = id.to_string().ok();
            CoTaskMemFree(Some(id.0 as _));
            text
        }
    }

    #[derive(Debug, Clone, Copy)]
    enum Sample {
        F32,
        I16,
        I32,
    }

    struct Event(HANDLE);

    impl Drop for Event {
        fn drop(&mut self) {
            let _ = unsafe { CloseHandle(self.0) };
        }
    }

    /// One shared-mode WASAPI capture stream, resampled to 16 kHz mono.
    struct Client {
        client: IAudioClient,
        capture: IAudioCaptureClient,
        sample: Sample,
        channels: usize,
        resampler: Resampler,
        /// Declared last, so it is closed only after the stream that signals it is released.
        event: Option<Event>,
    }

    impl Drop for Client {
        fn drop(&mut self) {
            let _ = unsafe { self.client.Stop() };
        }
    }

    impl Client {
        /// Initialized on the endpoint's own mix format, not started.
        fn new(client: IAudioClient, flags: u32, event: Option<Event>, what: &str) -> Result<Self> {
            let mix = unsafe { client.GetMixFormat()? };
            let format = unsafe { mix_format(mix) }.and_then(|format| {
                unsafe { client.Initialize(AUDCLNT_SHAREMODE_SHARED, flags, BUFFER_HNS, 0, mix, None)? };
                Ok(format)
            });
            unsafe { CoTaskMemFree(Some(mix as _)) };
            let (sample, rate, channels) = format?;
            if let Some(event) = &event {
                unsafe { client.SetEventHandle(event.0)? };
            }
            let capture = unsafe { client.GetService()? };
            tracing::info!(stream = what, rate, channels, ?sample, "wasapi stream ready");
            Ok(Self { client, capture, sample, channels, resampler: Resampler::new(rate, channels), event })
        }

        /// Everything captured so far, as 16 kHz mono in `out` (overwritten).
        fn read(&mut self, out: &mut Vec<f32>) -> windows::core::Result<()> {
            out.clear();
            while unsafe { self.capture.GetNextPacketSize()? } > 0 {
                let (mut data, mut frames, mut flags) = (std::ptr::null_mut(), 0u32, 0u32);
                unsafe { self.capture.GetBuffer(&mut data, &mut frames, &mut flags, None, None)? };
                let samples = frames as usize * self.channels;
                if data.is_null() || flags & AUDCLNT_BUFFERFLAGS_SILENT.0 as u32 != 0 {
                    self.resampler.process(std::iter::repeat_n(0.0, samples), out);
                } else {
                    let width = if let Sample::I16 = self.sample { 2 } else { 4 };
                    // SAFETY: WASAPI hands out `frames` whole frames of the format it was initialized with.
                    let bytes = unsafe { std::slice::from_raw_parts(data, samples * width) };
                    let rs = &mut self.resampler;
                    match self.sample {
                        Sample::F32 => rs.process(bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])), out),
                        Sample::I16 => rs.process(bytes.chunks_exact(2).map(|b| f32::from(i16::from_le_bytes([b[0], b[1]])) / 32_768.0), out),
                        Sample::I32 => rs.process(bytes.chunks_exact(4).map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32 / 2_147_483_648.0), out),
                    }
                }
                unsafe { self.capture.ReleaseBuffer(frames)? };
            }
            Ok(())
        }
    }

    /// Sample type, rate and channels of a WASAPI mix format: float or 16/32-bit integer PCM,
    /// plain or `WAVEFORMATEXTENSIBLE`.
    unsafe fn mix_format(format: *const WAVEFORMATEX) -> Result<(Sample, u32, usize)> {
        let f = unsafe { format.read_unaligned() };
        let (tag, bits, rate, channels, extra) = (u32::from(f.wFormatTag), f.wBitsPerSample, f.nSamplesPerSec, f.nChannels, f.cbSize);
        let sub = (tag == WAVE_FORMAT_EXTENSIBLE && extra >= 22)
            .then(|| unsafe { format.cast::<WAVEFORMATEXTENSIBLE>().read_unaligned() }.SubFormat);
        let is = |plain: u32, extensible: GUID| tag == plain || sub == Some(extensible);
        let sample = match bits {
            32 if is(WAVE_FORMAT_IEEE_FLOAT, KSDATAFORMAT_SUBTYPE_IEEE_FLOAT) => Sample::F32,
            16 if is(WAVE_FORMAT_PCM, KSDATAFORMAT_SUBTYPE_PCM) => Sample::I16,
            32 if is(WAVE_FORMAT_PCM, KSDATAFORMAT_SUBTYPE_PCM) => Sample::I32,
            _ => anyhow::bail!("unsupported mix format (tag {tag:#x}, {bits} bit)"),
        };
        anyhow::ensure!(channels > 0 && rate > 0, "empty mix format");
        Ok((sample, rate, usize::from(channels)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lost_device_retries_without_polling_healthy_stream() {
        let (tx, rx) = mpsc::channel();
        let (ready, started) = mpsc::channel();
        let (events, statuses) = mpsc::channel();
        tx.send(MicSignal::Failed).unwrap();
        let mut attempts = 0;
        supervise(rx, ready, || {
            attempts += 1;
            anyhow::ensure!(attempts != 2, "device still offline");
            Ok(())
        }, |live| {
            events.send(live).unwrap();
            if live { tx.send(MicSignal::Stop).unwrap(); }
        }, std::time::Duration::ZERO);
        started.recv().unwrap().unwrap();
        assert_eq!(attempts, 3);
        assert_eq!(statuses.try_iter().collect::<Vec<_>>(), [false, true]);
    }

    fn sine(freq: f32, rate: u32, secs: f32, amp: f32) -> Vec<f32> {
        (0..(rate as f32 * secs) as usize).map(|i| amp * (2.0 * std::f32::consts::PI * freq * i as f32 / rate as f32).sin()).collect()
    }

    fn zero_crossings(x: &[f32]) -> usize {
        x.windows(2).filter(|w| (w[0] >= 0.0) != (w[1] >= 0.0)).count()
    }

    #[test]
    fn stereo_48k_downmixes_and_decimates() {
        // Left 0.2, right 0.6 -> mono 0.4.
        let input: Vec<f32> = (0..48_000).flat_map(|_| [0.2, 0.6]).collect();
        let mut out = Vec::new();
        Resampler::new(48_000, 2).process(input, &mut out);
        assert_eq!(out.len(), 16_000);
        assert!(out[1..].iter().all(|&s| (s - 0.4).abs() < 1e-6));
    }

    #[test]
    fn resample_44k1_keeps_pitch_and_chunking_is_seamless() {
        let input = sine(440.0, 44_100, 1.0, 0.5);
        let mut whole = Vec::new();
        Resampler::new(44_100, 1).process(input.iter().copied(), &mut whole);
        assert!((whole.len() as i32 - 16_000).abs() <= 1, "{}", whole.len());
        // 440 Hz crosses zero 880 times per second.
        assert!((zero_crossings(&whole) as i32 - 880).abs() <= 2, "{}", zero_crossings(&whole));

        let mut chunked = Vec::new();
        let mut rs = Resampler::new(44_100, 1);
        for c in input.chunks(441) {
            rs.process(c.iter().copied(), &mut chunked);
        }
        assert_eq!(whole, chunked);
    }

    #[test]
    fn meter_reads_at_30hz_and_splits_bands() {
        let mut m = LevelMeter::default();
        let readings = sine(100.0, SAMPLE_RATE, 1.0, 0.3).chunks(160).filter_map(|c| m.push(c)).count();
        assert_eq!(readings, 30);

        let last = |freq| {
            let mut m = LevelMeter::default();
            sine(freq, SAMPLE_RATE, 0.5, 0.3).chunks(160).filter_map(|c| m.push(c)).last().unwrap()
        };
        let (rms, low) = last(100.0);
        assert!((0.72..0.83).contains(&rms), "{rms}"); // 0.3 amplitude sine: RMS 0.21, -13.5 dBFS, 0.775
        assert_eq!(argmax(&low), 0, "{low:?}");
        let (_, high) = last(6_000.0);
        assert_eq!(argmax(&high), 4, "{high:?}");
        let (_, mid) = last(900.0);
        assert_eq!(argmax(&mid), 2, "{mid:?}");
    }

    #[test]
    fn meter_silence_and_reset() {
        let mut m = LevelMeter::default();
        assert_eq!(m.push(&[0.0; LEVEL_WINDOW]), Some((0.0, [0.0; 5])));
        m.push(&sine(300.0, SAMPLE_RATE, 0.2, 0.5));
        m.reset();
        assert_eq!(m.push(&[0.0; LEVEL_WINDOW]), Some((0.0, [0.0; 5])));
    }

    fn argmax(x: &[f32; 5]) -> usize {
        (0..5).max_by(|&a, &b| x[a].total_cmp(&x[b])).unwrap()
    }

    /// On real hardware: `cargo test -p opal-voice -- --ignored live_`
    #[cfg(windows)]
    #[test]
    #[ignore = "opens the real microphone and speaker loopback"]
    fn live_native_capture_and_loopback_open_and_close() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::time::{Duration, Instant};
        let samples = std::sync::Arc::new(AtomicUsize::new(0));
        let counter = samples.clone();
        let (errors, _failures) = mpsc::channel();
        let started = Instant::now();
        let capture = wasapi::open(move |pcm, _| { counter.fetch_add(pcm.len(), Ordering::Relaxed); }, errors)
            .expect("native WASAPI Communications capture opens");
        let open_ms = started.elapsed().as_millis();
        std::thread::sleep(Duration::from_millis(200));
        let echo_reference = capture.echo_reference;
        let started = Instant::now();
        drop(capture);
        let close_ms = started.elapsed().as_millis();
        let heard = samples.load(Ordering::Relaxed);
        std::thread::sleep(Duration::from_millis(50));
        eprintln!("native mic: open {open_ms} ms, {heard} samples in 200 ms, loopback {echo_reference}, close {close_ms} ms");
        assert!(echo_reference, "speaker loopback did not open");
        assert!(heard >= 1_600, "only {heard} samples in 200 ms");
        assert_eq!(samples.load(Ordering::Relaxed), heard, "callbacks after drop");

        // The public path takes the same native route, and reopening leaks no handles.
        let handles = || {
            use windows::Win32::System::Threading::{GetCurrentProcess, GetProcessHandleCount};
            let mut n = 0;
            unsafe { GetProcessHandleCount(GetCurrentProcess(), &mut n) }.unwrap();
            n
        };
        let cycle = || drop(MicCapture::start(|_| {}).expect("MicCapture opens"));
        cycle();
        let before = handles();
        for _ in 0..3 {
            cycle();
        }
        let after = handles();
        eprintln!("process handles after 3 more open/close cycles: {before} -> {after}");
        assert!(after <= before + 2, "handle leak: {before} -> {after}");
    }
}
