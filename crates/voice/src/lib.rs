//! Local Windows WASAPI mic capture (Communications category, so the endpoint's own voice
//! processing runs), speaker-loopback echo cancellation, ultra-low-CPU energy+ZCR VAD,
//! local NVIDIA Parakeet TDT 0.6B v3 INT8 transcription via `sherpa-onnx`,
//! and 30 Hz live RMS / 5-band level metering.

pub mod aec;
pub mod capture;
pub mod controller;
pub mod parakeet;
pub mod vad;

pub use aec::{EchoCanceller, EchoFrameStats};
pub use capture::{LevelMeter, MicCapture, Resampler, SAMPLE_RATE};
pub use controller::{VoiceController, VoiceEvent, VoiceMode};
pub use parakeet::{
    DownloadProgress, IDLE_TIMEOUT, MockTranscriber, ModelManager, ModelStatus, ParakeetEngine,
    Transcriber, write_wav_16khz,
};
pub use vad::Vad;
