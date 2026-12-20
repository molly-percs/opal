//! Echo canceller for what the speakers play (YouTube, Spotify, system sounds, Opal's own voice)
//! and the microphone hears again. The reference is the 16 kHz mono WASAPI loopback of the speakers.
//!
//! Per 10 ms block: a loopback silent for 300 ms passes the mic through bit for bit. Otherwise a
//! cross-correlation tracks the bulk speaker-to-mic delay (0 to 200 ms), and two 256-tap NLMS
//! filters model the 16 ms of echo path around it. Two-path (Ochiai): a shadow filter adapts, the
//! output filter only takes its weights while it cancels clearly better and nobody talks, so the
//! user's voice never trains the output filter.
//!
//! The Surface's mic arrives through the Communications APO (its own echo canceller, noise
//! suppression, AGC), so what is left of the echo is no longer linear in the loopback and comes in
//! bursts. So the leak is learned against the 300 ms loopback envelope instead of the waveform,
//! rises fast, releases slowly and never drops below -23 dB. Every block without near-end speech
//! loses 22 dB, and `playback_rms` tells the VAD how much speaker bleed to expect.

/// History of reference and mic, by sample index. Covers lag search + max lag + reference lead.
const RING: usize = 16384;
/// Echo path model: 16 ms, the direct path and first reflections around a laptop or tablet.
pub const TAPS: usize = 256;
/// Longest speaker-to-mic delay searched: 200 ms (browser and shared-mode buffers plus the room).
pub const MAX_LAG: usize = 3200;
/// Taps kept ahead of the correlation peak, for its precursor and the search's 4-sample grid.
const PRE: usize = 16;
/// Decision block: 10 ms, one WASAPI packet.
const BLOCK: usize = 160;
/// Loudest 10 ms of loopback over the last 300 ms: the longest delay plus the room's reverb tail.
const ENV: u64 = 4800;
/// Loopback envelope under this (-55 dBFS) counts as silent: bit-exact bypass.
pub const BYPASS_RMS: f32 = 0.0018;
/// Mic further ahead than 50 ms: nothing renders and loopback sends no packets, so that time was silent.
const MAX_BEHIND: u64 = 800;
/// Reference further ahead than 200 ms: the mic lost time in a glitch; pair with the newest reference.
const MAX_AHEAD: u64 = MAX_LAG as u64;
const LAG_WINDOW: usize = 2048;
const LAG_DECIMATE: usize = 4;
/// Lag search cadence: every 128 ms until the first lock, then every 0.5 s.
const LAG_EVERY: usize = 2048;
const LAG_EVERY_LOCKED: usize = 8000;
const LAG_MIN_RHO: f32 = 0.3;
/// Once locked, a new delay must correlate this much better than the one the filter covers.
const LAG_SWITCH: f32 = 1.25;
const LAG_MIN_REF_RMS: f32 = 0.005;
/// Shadow filter step size; a tenth while near-end speech is present.
const MU: f32 = 0.5;
const MU_DOUBLE_TALK: f32 = 0.05;
const DELTA: f32 = TAPS as f32 * BYPASS_RMS * BYPASS_RMS;
/// Shadow weights go live after two blocks in a row with under 80 % of the live residual.
const TRANSFER: f32 = 0.8;
const TRANSFER_BLOCKS: u32 = 2;
/// Shadow residual 9 dB above the live one: it diverged, restart it from the live weights.
const RESET: f32 = 8.0;
/// Residual 6 dB above the learned echo leak (and above -50 dBFS) is near-end speech: double talk.
const NEAR_END: f32 = 4.0;
const NEAR_END_MIN_RMS: f32 = 0.003;
/// Residual-to-envelope energy never assumed below this (-23 dB) while the speakers play: the APO's
/// nonlinear residual is quiet most of the time, then leaks a syllable before it re-adapts.
const MIN_LEAK: f32 = 0.005;
/// Leak climbs fast toward louder echo (30 % of the way, in dB, per block), falls at most 2 % per block.
const LEAK_RISE: f32 = 0.3;
const LEAK_RISE_DOUBLE_TALK: f32 = 0.0005;
const LEAK_RELEASE: f32 = 0.98;
/// Smoothing of the filter-helps test: about 40 ms.
const FILTER_SMOOTH: f32 = 0.25;
/// Gain on blocks without near-end speech while the speakers play: -22 dB.
const SUPPRESS: f32 = 0.08;
/// Per-block decay of the playback level (half in about 120 ms), so reverb and bleed after a word
/// or after the loopback falls silent stay covered.
const PLAYBACK_RELEASE: f32 = 0.945;
/// Below this the playback tail is over and the VAD is back to its sensitive self.
const PLAYBACK_OFF: f32 = 1e-4;

/// One `process` call, for logs and the VAD. Levels are RMS on the 0..=1 sample scale.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct EchoFrameStats {
    /// Loudest 10 ms of loopback over the last 300 ms; below `BYPASS_RMS` the mic passed through untouched.
    pub ref_rms: f32,
    pub mic_rms: f32,
    /// After the adaptive filter (skipped while it hurts), before residual suppression.
    pub residual_rms: f32,
    pub echo_suppressed: bool,
    /// Speaker bleed expected in the output when echo is not suppressed; 0 when nothing plays.
    pub playback_rms: f32,
}

#[derive(Debug, Clone)]
pub struct EchoCanceller {
    reference: Vec<f32>,
    /// Mic samples by the reference index they pair with, for the lag search.
    mic: Vec<f32>,
    written: u64,
    /// Reference index paired with the next mic sample.
    read: Option<u64>,
    /// Weight `m` models the echo at lag `base + TAPS - 1 - m` samples.
    base: usize,
    locked: bool,
    live: [f32; TAPS],
    shadow: [f32; TAPS],
    better: u32,
    near_end: bool,
    /// Residual-to-envelope energy ratio of pure echo, learned while nobody talks.
    leak: f32,
    playback: f32,
    gain: f32,
    /// How much of the live filter's echo estimate the output subtracts (1 or 0, crossfaded per block).
    filter: f32,
    /// Live residual and mic energy per block, smoothed, to tell whether the filter helps.
    live_avg: f32,
    mic_avg: f32,
    since_lag: usize,
    since_near_end: usize,
    xs: Vec<f32>,
}

impl Default for EchoCanceller {
    fn default() -> Self {
        Self {
            reference: vec![0.0; RING],
            mic: vec![0.0; RING],
            // The time before the first packet counts as silence.
            written: RING as u64,
            read: None,
            base: 0,
            locked: false,
            live: [0.0; TAPS],
            shadow: [0.0; TAPS],
            better: 0,
            near_end: false,
            // Until measured, assume the mic hears the speakers as loud as they play.
            leak: 1.0,
            playback: 0.0,
            gain: 1.0,
            filter: 1.0,
            live_avg: 0.0,
            mic_avg: 0.0,
            since_lag: 0,
            since_near_end: 0,
            xs: Vec::with_capacity(BLOCK + TAPS),
        }
    }
}

impl EchoCanceller {
    /// 16 kHz mono loopback, in arrival order. Push what arrived before the mic packet it plays into.
    pub fn push_reference(&mut self, pcm: &[f32]) {
        for &s in pcm {
            self.reference[slot(self.written)] = s;
            self.written += 1;
        }
    }

    /// 16 kHz mono mic in, echo-cancelled mic out (same length, `out` is overwritten).
    pub fn process(&mut self, mic: &[f32], out: &mut Vec<f32>) -> EchoFrameStats {
        out.clear();
        // The first packet (often a backlog from stream start) ends with the newest reference sample.
        self.read.get_or_insert(self.written.saturating_sub(mic.len() as u64));
        let (mut stats, mut mic_e, mut res_e) = (EchoFrameStats::default(), 0.0, 0.0);
        for block in mic.chunks(BLOCK) {
            let (ref_rms, m, r) = self.block(block, out);
            (mic_e, res_e) = (mic_e + m, res_e + r);
            stats.ref_rms = stats.ref_rms.max(ref_rms);
            stats.playback_rms = stats.playback_rms.max(self.playback);
            stats.echo_suppressed |= self.gain < 1.0;
        }
        let n = mic.len().max(1) as f32;
        (stats.mic_rms, stats.residual_rms) = ((mic_e / n).sqrt(), (res_e / n).sqrt());
        stats
    }

    fn at(&self, i: u64) -> f32 {
        if i < self.written && self.written - i <= RING as u64 { self.reference[slot(i)] } else { 0.0 }
    }

    /// Returns (reference RMS, mic energy, residual energy).
    fn block(&mut self, d: &[f32], out: &mut Vec<f32>) -> (f32, f32, f32) {
        let n = d.len() as u64;
        let mut r0 = self.read.unwrap_or(self.written - n);
        if r0 + n > self.written + MAX_BEHIND {
            let gap = r0 + n - self.written;
            self.push_reference(&vec![0.0; gap.min(RING as u64) as usize]);
            self.written += gap.saturating_sub(RING as u64);
        } else if self.written > r0 + n + MAX_AHEAD {
            r0 = self.written - n;
        }
        let end = r0 + n;
        self.read = Some(end);
        for (i, &s) in (r0..).zip(d) {
            self.mic[slot(i)] = s;
        }

        let env_e = (end - ENV..end)
            .step_by(BLOCK)
            .map(|from| (from..from + BLOCK as u64).map(|i| self.at(i).powi(2)).sum::<f32>())
            .fold(0.0, f32::max)
            / BLOCK as f32;
        let ref_rms = env_e.sqrt();
        let mic_e = energy(d);
        if ref_rms < BYPASS_RMS {
            out.extend_from_slice(d);
            self.gain = 1.0;
            // Reverb and late bleed of the last sound still reach the mic: the VAD's guard fades out.
            self.playback *= PLAYBACK_RELEASE;
            if self.playback < PLAYBACK_OFF {
                self.playback = 0.0;
            }
            return (ref_rms, mic_e, mic_e);
        }

        // xs[m] = reference at r0 - base - (TAPS - 1) + m, so sample k sees the window xs[k..k + TAPS].
        let start = r0 - self.base as u64 - (TAPS as u64 - 1);
        let mut xs = std::mem::take(&mut self.xs);
        xs.clear();
        xs.extend((start..start + n + TAPS as u64 - 1).map(|i| self.at(i)));
        let mu = if self.near_end { MU_DOUBLE_TALK } else { MU };
        let mut window = energy(&xs[..TAPS]);
        let (mut live_e, mut shadow_e, mut x_e) = (0.0f32, 0.0f32, 0.0f32);
        let first = out.len();
        for (k, &dk) in d.iter().enumerate() {
            let x = &xs[k..k + TAPS];
            if k > 0 {
                window = (window + x[TAPS - 1] * x[TAPS - 1] - xs[k - 1] * xs[k - 1]).max(0.0);
            }
            let e = dk - dot(&self.live, x);
            out.push(e);
            live_e += e * e;
            x_e += x[TAPS - 1 - PRE] * x[TAPS - 1 - PRE];
            let es = dk - dot(&self.shadow, x);
            shadow_e += es * es;
            let step = mu * es / (window + DELTA);
            for (w, &v) in self.shadow.iter_mut().zip(x) {
                *w += step * v;
            }
        }
        self.xs = xs;

        // A filter that adds more than it takes away (it cannot follow the APO's gain jumps and
        // nonlinear residual, or just moved to a new delay) is skipped. The user's voice is
        // uncorrelated with the filter output, so over ~40 ms this holds through double talk too.
        self.live_avg += (live_e - self.live_avg) * FILTER_SMOOTH;
        self.mic_avg += (mic_e - self.mic_avg) * FILTER_SMOOTH;
        let helps = self.live_avg <= self.mic_avg;
        let (filter, out_e) = if helps { (1.0, live_e) } else { (0.0, mic_e) };

        // Double-talk detector: the best residual far above the learned leak means the user talks.
        let block_len = d.len() as f32;
        let residual = live_e.min(shadow_e).min(mic_e) / block_len;
        let ratio = residual / env_e;
        self.near_end = residual > NEAR_END_MIN_RMS * NEAR_END_MIN_RMS && ratio > NEAR_END * self.leak;
        // Learn only while the loopback at the echo delay plays, not in its pauses between words.
        if x_e > block_len * BYPASS_RMS * BYPASS_RMS {
            self.leak = if ratio < self.leak {
                (self.leak * LEAK_RELEASE).max(ratio)
            } else {
                self.leak * (ratio / self.leak).powf(if self.near_end { LEAK_RISE_DOUBLE_TALK } else { LEAK_RISE })
            }
            .max(MIN_LEAK);
        }
        self.playback = (self.leak * env_e).sqrt().max(self.playback * PLAYBACK_RELEASE);

        self.better = if !self.near_end && shadow_e < TRANSFER * live_e { self.better + 1 } else { 0 };
        if self.better >= TRANSFER_BLOCKS {
            self.live = self.shadow;
        } else if shadow_e > RESET * live_e {
            self.shadow = self.live;
        }

        // No waveform-correlation test: the APO's residual no longer correlates with the loopback.
        let target = if self.near_end { 1.0 } else { SUPPRESS };
        let (from, from_filter) = (self.gain, self.filter);
        for (k, (s, &dk)) in out[first..].iter_mut().zip(d).enumerate() {
            let a = (k + 1) as f32 / block_len;
            *s = (dk - (from_filter + (filter - from_filter) * a) * (dk - *s)) * (from + (target - from) * a);
        }
        (self.gain, self.filter) = (target, filter);

        self.since_near_end = if self.near_end { 0 } else { self.since_near_end + d.len() };
        self.since_lag += d.len();
        let every = if self.locked { LAG_EVERY_LOCKED } else { LAG_EVERY };
        if self.since_lag >= every && self.since_near_end >= LAG_WINDOW && ref_rms >= LAG_MIN_REF_RMS {
            self.since_lag = 0;
            self.track_lag(end);
        }
        (ref_rms, mic_e, out_e)
    }

    /// Cross-correlates the last 128 ms of mic with the reference at 0..200 ms lag, on a 4x
    /// decimated grid, and moves the filter so the strongest echo sits `PRE` taps in.
    fn track_lag(&mut self, end: u64) {
        const D: usize = LAG_DECIMATE;
        let (mw, lw) = (LAG_WINDOW / D, MAX_LAG / D);
        let mic_from = end - LAG_WINDOW as u64;
        let ref_from = mic_from - MAX_LAG as u64;
        let md: Vec<f32> = (0..mw).map(|i| (0..D).map(|q| self.mic[slot(mic_from + (i * D + q) as u64)]).sum()).collect();
        let rd: Vec<f32> = (0..mw + lw).map(|i| (0..D).map(|q| self.at(ref_from + (i * D + q) as u64)).sum()).collect();
        let mut prefix = Vec::with_capacity(rd.len() + 1);
        prefix.push(0.0f64);
        for &v in &rd {
            prefix.push(prefix[prefix.len() - 1] + f64::from(v * v));
        }
        let mic_e = f64::from(energy(&md));
        let covered = self.base + PRE / 4..self.base + TAPS / 2;
        let (mut best, mut best_rho, mut here) = (0, 0.0f32, 0.0f32);
        for l in 0..lw {
            let from = lw - l;
            let ref_e = prefix[from + mw] - prefix[from];
            let rho = (f64::from(dot(&md, &rd[from..from + mw]).abs()) / ((mic_e * ref_e).sqrt() + 1e-12)) as f32;
            if covered.contains(&(l * D)) {
                here = here.max(rho);
            }
            if rho > best_rho {
                (best, best_rho) = (l, rho);
            }
        }
        let lag = best * D;
        // A pitch period or a room reflection can briefly outscore the true delay: move only for a clearly better peak.
        if best_rho < LAG_MIN_RHO || (self.locked && (covered.contains(&lag) || best_rho < here * LAG_SWITCH)) {
            return;
        }
        let base = lag.saturating_sub(PRE);
        let by = base as isize - self.base as isize;
        shift(&mut self.live, by);
        shift(&mut self.shadow, by);
        (self.base, self.locked) = (base, true);
    }
}

fn slot(i: u64) -> usize {
    (i % RING as u64) as usize
}

fn energy(x: &[f32]) -> f32 {
    dot(x, x)
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    // Eight running sums: f32 addition can't be reordered, so this is what lets the loop vectorize.
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let tail: f32 = ca.remainder().iter().zip(cb.remainder()).map(|(x, y)| x * y).sum();
    let mut acc = [0.0f32; 8];
    for (x, y) in ca.zip(cb) {
        for ((s, &p), &q) in acc.iter_mut().zip(x).zip(y) {
            *s += p * q;
        }
    }
    acc.iter().sum::<f32>() + tail
}

/// Weight `m` models lag `base + TAPS - 1 - m`, so raising `base` by `by` moves weight `m` to `m + by`.
fn shift(w: &mut [f32; TAPS], by: isize) {
    let n = by.unsigned_abs().min(TAPS);
    if by >= 0 {
        w.copy_within(..TAPS - n, n);
        w[..n].fill(0.0);
    } else {
        w.copy_within(n.., 0);
        w[TAPS - n..].fill(0.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vad::Vad;
    use std::f32::consts::PI;

    const SR: f32 = 16_000.0;
    const CHUNK: usize = 160;

    fn noise(seed: &mut u32) -> f32 {
        *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (*seed >> 8) as f32 / (1 << 24) as f32 * 2.0 - 1.0
    }

    /// Spotify-like: pulsing bass and chord, a sung melody with vibrato and harmonics, hi-hat noise.
    fn music(ms: usize) -> Vec<f32> {
        let mut seed = 99;
        (0..ms * 16)
            .map(|i| {
                let t = i as f32 / SR;
                let pulse = 0.6 + 0.4 * (2.0 * PI * 2.0 * t).sin().max(0.0);
                let bass = 0.18 * (2.0 * PI * 55.0 * t).sin();
                let chord = 0.06 * [261.6, 329.6, 392.0].iter().map(|f| (2.0 * PI * f * t).sin()).sum::<f32>();
                let note = [220.0, 246.9, 261.6, 293.7][(t * 4.0) as usize % 4];
                let w = 2.0 * PI * note * t + 0.6 * (2.0 * PI * 5.0 * t).sin();
                let sung = 0.12 * w.sin() + 0.05 * (2.0 * w).sin() + 0.025 * (3.0 * w).sin();
                pulse * (bass + chord) + sung + 0.03 * noise(&mut seed)
            })
            .collect()
    }

    /// The user: voiced 150 Hz with two harmonics, as in the VAD tests (about -18 dBFS).
    fn voice(ms: usize) -> Vec<f32> {
        (0..ms * 16)
            .map(|i| {
                let w = 2.0 * PI * 150.0 * i as f32 / SR;
                0.15 * w.sin() + 0.08 * (2.0 * w).sin() + 0.04 * (3.0 * w).sin()
            })
            .collect()
    }

    /// Laptop speaker to mic: `lag` samples of delay, then a short attenuating, colouring filter.
    fn echo_of(reference: &[f32], lag: usize) -> Vec<f32> {
        const PATH: [(usize, f32); 5] = [(0, 0.35), (3, 0.2), (7, -0.1), (15, 0.06), (40, 0.03)];
        let mut seed = 5;
        (0..reference.len())
            .map(|n| {
                let echo: f32 = PATH.iter().filter(|(k, _)| n >= lag + k).map(|(k, h)| h * reference[n - lag - k]).sum();
                echo + 0.002 * noise(&mut seed)
            })
            .collect()
    }

    struct Run {
        out: Vec<f32>,
        stats: Vec<EchoFrameStats>,
        utterances: usize,
        /// The VAD ever reported speech, which is what shows the listening badge.
        spoke: bool,
    }

    /// Feeds loopback and mic in 10 ms packets, as the capture thread does, and the output through the VAD.
    fn run(reference: &[f32], mic: &[f32]) -> Run {
        let (mut aec, mut vad, mut clean) = (EchoCanceller::default(), Vad::default(), Vec::new());
        let mut run = Run { out: Vec::new(), stats: Vec::new(), utterances: 0, spoke: false };
        for (r, m) in reference.chunks(CHUNK).zip(mic.chunks(CHUNK)) {
            aec.push_reference(r);
            let stats = aec.process(m, &mut clean);
            run.utterances += vad.push_with_playback(&clean, stats.playback_rms).len();
            run.spoke |= vad.is_speaking();
            run.out.extend_from_slice(&clean);
            run.stats.push(stats);
        }
        run
    }

    fn db(signal: f32, residue: f32) -> f32 {
        10.0 * (signal / residue.max(1e-12)).log10()
    }

    fn span(x: &[f32], from_ms: usize, to_ms: usize) -> &[f32] {
        &x[from_ms * 16..to_ms * 16]
    }

    /// Linear-filter ERLE (from the stats) and total output ERLE over [from_ms, to_ms).
    fn erle(run: &Run, mic: &[f32], from_ms: usize, to_ms: usize) -> (f32, f32) {
        let blocks = &run.stats[from_ms / 10..to_ms / 10];
        let mic_e: f32 = blocks.iter().map(|s| s.mic_rms * s.mic_rms).sum();
        let res_e: f32 = blocks.iter().map(|s| s.residual_rms * s.residual_rms).sum();
        (db(mic_e, res_e), db(energy(span(mic, from_ms, to_ms)), energy(span(&run.out, from_ms, to_ms))))
    }

    fn silence_then(ms_silent: usize, x: Vec<f32>) -> Vec<f32> {
        [vec![0.0; ms_silent * 16], x].concat()
    }

    #[test]
    fn silent_loopback_passes_speech_bit_for_bit() {
        let mut seed = 3;
        // A sentence, then a short "Stopp".
        let mic: Vec<f32> = [vec![0.0; 4_800], voice(1_200), vec![0.0; 6_400], voice(180), vec![0.0; 9_600]].concat();
        let mic: Vec<f32> = mic.iter().map(|s| s + 0.002 * noise(&mut seed)).collect();
        // Digital silence, and a faint render hiss under the -55 dBFS bypass level.
        for reference in [vec![0.0; mic.len()], (0..mic.len()).map(|_| 0.0015 * noise(&mut seed)).collect()] {
            let run = run(&reference, &mic);
            assert_eq!(run.out, mic);
            assert!(run.stats.iter().all(|s| s.playback_rms == 0.0 && !s.echo_suppressed));
            assert_eq!(run.utterances, 2);
        }
    }

    #[test]
    fn spotify_echo_is_cancelled_and_never_opens_an_utterance() {
        for lag in [600, 1_300] {
            let reference = silence_then(1_000, music(9_000));
            let mic = echo_of(&reference, lag);
            // Without the canceller the plain VAD takes the music for speech.
            let mut plain = Vad::default();
            assert!(mic.chunks(CHUNK).any(|c| !plain.push(c).is_empty() || plain.is_speaking()), "test music must fool a plain VAD");

            let run = run(&reference, &mic);
            let (linear, total) = erle(&run, &mic, 5_000, 10_000);
            eprintln!("lag {lag}: linear ERLE {linear:.1} dB, with suppression {total:.1} dB");
            assert!(linear > 18.0, "lag {lag}: linear ERLE {linear:.1} dB");
            assert!(total > 25.0, "lag {lag}: total ERLE {total:.1} dB");
            assert_eq!(run.utterances, 0, "lag {lag}: speaker echo opened an utterance");
            assert!(!run.spoke, "lag {lag}: speaker echo registered as speech");
        }
    }

    #[test]
    fn user_talking_over_spotify_is_kept_and_cut_once() {
        let reference = silence_then(1_000, music(9_000));
        let echo = echo_of(&reference, 600);
        let talk = (5_000, 6_200);
        let user = [vec![0.0; talk.0 * 16], voice(talk.1 - talk.0), vec![0.0; (10_000 - talk.1) * 16]].concat();
        let mic: Vec<f32> = echo.iter().zip(&user).map(|(e, u)| e + u).collect();
        let run = run(&reference, &mic);

        assert_eq!(run.utterances, 1);
        // The voice comes out with the echo far below it: the frozen output filter kept cancelling.
        let (from, to) = (talk.0 + 50, talk.1 - 50);
        let error: Vec<f32> = span(&run.out, from, to).iter().zip(span(&user, from, to)).map(|(o, u)| o - u).collect();
        let voice_snr = db(energy(span(&user, from, to)), energy(&error));
        let raw_snr = db(energy(span(&user, from, to)), energy(span(&echo, from, to)));
        let (after, _) = erle(&run, &mic, 6_500, 10_000);
        eprintln!("double talk: voice-to-echo {raw_snr:.1} dB in, {voice_snr:.1} dB out; ERLE after {after:.1} dB");
        assert!(voice_snr > 18.0, "voice SNR {voice_snr:.1} dB");
        assert!(after > 18.0, "filter diverged: ERLE after double talk {after:.1} dB");
    }

    /// A YouTube talker at about -17 dBFS: 200 to 450 ms words of gliding voiced speech with sharp
    /// onsets, 150 ms pauses between them.
    fn video_speech(ms: usize) -> Vec<f32> {
        let (mut seed, mut out) = (11, Vec::with_capacity(ms * 16));
        for word in 0.. {
            if out.len() >= ms * 16 {
                break;
            }
            let (len, f0) = ((200 + word * 97 % 250) * 16, 110.0 + (word * 53 % 90) as f32);
            let mut phase = 0.0f32;
            for i in 0..len {
                let t = i as f32 / len as f32;
                phase += 2.0 * PI * f0 * (1.0 + 0.15 * (PI * t).sin()) / SR;
                let harmonics = 0.2 * phase.sin() + 0.12 * (2.0 * phase).sin() + 0.08 * (3.0 * phase).sin() + 0.05 * (5.0 * phase).sin();
                out.push((PI * t).sin().sqrt() * (harmonics + 0.02 * noise(&mut seed)));
            }
            out.extend(std::iter::repeat_n(0.0, 150 * 16));
        }
        out.truncate(ms * 16);
        out
    }

    /// What the Surface's Communications APO hands over: the speaker echo (`lag` late, plus room
    /// reverb), through Qualcomm's own echo canceller. Its residual is phase-smeared by a drifting
    /// all-pass and softly clipped, so no longer linear in the loopback, and mostly removed (-26 dB),
    /// except that each word after a pause leaks at -6 dB for 100 ms before the APO re-adapts.
    fn apo_residual(reference: &[f32], lag: usize) -> Vec<f32> {
        let acoustic = echo_of(reference, lag);
        let mut room = acoustic.clone();
        for (d, g) in [(593, 0.45), (797, 0.4)] {
            for n in d..room.len() {
                room[n] += g * room[n - d];
            }
        }
        let (mut z, mut quiet, mut leaking, mut gain) = ([0.0f32; 6], 0, 0u32, 0.05f32);
        let mut out = Vec::with_capacity(room.len());
        for (b, block) in room.chunks(CHUNK).enumerate() {
            let direct = &acoustic[b * CHUNK..b * CHUNK + block.len()];
            if (energy(direct) / block.len() as f32).sqrt() < 0.005 {
                quiet += 1;
            } else {
                if quiet >= 10 {
                    leaking = 10;
                }
                quiet = 0;
            }
            let target = if leaking > 0 { 0.5 } else { 0.05 };
            leaking = leaking.saturating_sub(1);
            for (k, &x) in block.iter().enumerate() {
                let t = (b * CHUNK + k) as f32 / SR;
                let mut y = x;
                for (s, zs) in z.chunks_exact_mut(2).enumerate() {
                    let a = 0.6 * (2.0 * PI * (0.7 + 0.3 * s as f32) * t + s as f32).sin();
                    let o = a * y + zs[0] - a * zs[1];
                    (zs[0], zs[1], y) = (y, o, o);
                }
                gain += (target - gain) * 0.02;
                out.push((4.0 * y).tanh() / 4.0 * gain);
            }
        }
        out
    }

    #[test]
    fn video_speech_through_the_surface_apo_never_opens_an_utterance() {
        let reference = silence_then(1_000, video_speech(14_000));
        let mic = apo_residual(&reference, 2_240);
        // The residual alone fools a plain VAD.
        let mut plain = Vad::default();
        assert!(mic.chunks(CHUNK).any(|c| !plain.push(c).is_empty() || plain.is_speaking()), "the APO residual must fool a plain VAD");

        let run = run(&reference, &mic);
        let peak = |x: &[f32]| x.chunks(320).map(|f| (energy(f) / 320.0).sqrt()).fold(0.0, f32::max);
        eprintln!(
            "video through APO: mic peak {:.4}, out peak {:.4}, playback {:.4}..{:.4}",
            peak(&mic),
            peak(&run.out),
            run.stats[150..].iter().map(|s| s.playback_rms).fold(f32::MAX, f32::min),
            run.stats.iter().map(|s| s.playback_rms).fold(0.0, f32::max),
        );
        assert_eq!(run.utterances, 0, "video speech opened an utterance");
        assert!(!run.spoke, "video speech registered as speech");
    }

    #[test]
    fn user_talking_over_video_speech_through_the_apo_is_one_clean_utterance() {
        let reference = silence_then(1_000, video_speech(14_000));
        let echo = apo_residual(&reference, 2_240);
        let talk = (8_000, 9_400);
        let user = [vec![0.0; talk.0 * 16], voice(talk.1 - talk.0), vec![0.0; (15_000 - talk.1) * 16]].concat();
        let mic: Vec<f32> = echo.iter().zip(&user).map(|(e, u)| e + u).collect();
        let run = run(&reference, &mic);

        assert_eq!(run.utterances, 1);
        let (from, to) = (talk.0 + 50, talk.1 - 50);
        let error: Vec<f32> = span(&run.out, from, to).iter().zip(span(&user, from, to)).map(|(o, u)| o - u).collect();
        let voice_snr = db(energy(span(&user, from, to)), energy(&error));
        let raw_snr = db(energy(span(&user, from, to)), energy(span(&echo, from, to)));
        eprintln!("talking over video: voice-to-echo {raw_snr:.1} dB in, {voice_snr:.1} dB out");
        // The APO's residual is not linear, so it stays under the voice; the voice itself comes through untouched.
        assert!(voice_snr > 15.0 && voice_snr > raw_snr - 1.5, "voice SNR {raw_snr:.1} dB in, {voice_snr:.1} dB out");
    }

    #[test]
    fn render_gap_never_cancels_against_stale_music() {
        // Music plays, then stops: the loopback sends nothing more while the user keeps talking.
        let reference = silence_then(500, music(2_000));
        let mic: Vec<f32> = [echo_of(&reference, 600), voice(3_000)].concat();
        let (mut aec, mut clean, mut out) = (EchoCanceller::default(), Vec::new(), Vec::new());
        for (i, m) in mic.chunks(CHUNK).enumerate() {
            if let Some(r) = reference.chunks(CHUNK).nth(i) {
                aec.push_reference(r);
            }
            aec.process(m, &mut clean);
            out.extend_from_slice(&clean);
        }
        let tail = mic.len() - 32_000;
        assert_eq!(out[tail..], mic[tail..]);
    }

    #[test]
    fn shift_moves_weights_with_the_lag() {
        let mut w = [0.0; TAPS];
        w[10] = 1.0;
        shift(&mut w, 5);
        assert_eq!(w[15], 1.0);
        shift(&mut w, -15);
        assert_eq!(w[0], 1.0);
        shift(&mut w, -1);
        assert!(w.iter().all(|&v| v == 0.0));
    }
}
