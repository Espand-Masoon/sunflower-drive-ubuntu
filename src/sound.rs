use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use std::f32::consts::TAU;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::Arc;

#[derive(Clone)]
struct Biquad {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
}

impl Biquad {
    fn new() -> Self {
        Self {
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    fn set_lowpass(&mut self, sample_rate: f32, freq: f32, q: f32) {
        let w0 = TAU * freq.clamp(20.0, sample_rate * 0.45) / sample_rate;
        let (sin_w, cos_w) = w0.sin_cos();
        let alpha = sin_w / (2.0 * q.max(0.1));
        let a0 = 1.0 + alpha;
        self.b0 = ((1.0 - cos_w) * 0.5) / a0;
        self.b1 = (1.0 - cos_w) / a0;
        self.b2 = self.b0;
        self.a1 = (-2.0 * cos_w) / a0;
        self.a2 = (1.0 - alpha) / a0;
    }

    #[inline(always)]
    fn process(&mut self, x: f32) -> f32 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }
}

struct TptSvf {
    ic1eq: f32,
    ic2eq: f32,
}

impl TptSvf {
    fn new() -> Self {
        Self {
            ic1eq: 0.0,
            ic2eq: 0.0,
        }
    }

    #[inline(always)]
    fn bandpass(&mut self, v0: f32, cutoff: f32, q: f32, sample_rate: f32) -> f32 {
        let fc = cutoff.clamp(40.0, sample_rate * 0.42);
        let g = (std::f32::consts::PI * fc / sample_rate).tan();
        let k = 1.0 / q.max(0.5);
        let a1 = 1.0 / (1.0 + g * (g + k));
        let a2 = g * a1;
        let a3 = g * a2;
        let v3 = v0 - self.ic2eq;
        let v1 = a1 * self.ic1eq + a2 * v3;
        let v2 = self.ic2eq + a2 * self.ic1eq + a3 * v3;
        self.ic1eq = 2.0 * v1 - self.ic1eq;
        self.ic2eq = 2.0 * v2 - self.ic2eq;
        v1 * k
    }
}

struct DriftSynth {
    sample_rate: f32,
    rng: u32,
    p0: f32,
    p1: f32,
    p2: f32,
    brown: f32,
    env: f32,
    loose: f32,
    cutoff_mod: f32,
    grain_env: f32,
    grain_decay: f32,
    grain_fc: f32,
    squeal_drift: f32,
    svf_dirt: TptSvf,
    svf_grain: TptSvf,
    svf_scrub: TptSvf,
    svf_squeal_a: TptSvf,
    svf_squeal_b: TptSvf,
}

impl DriftSynth {
    fn new(sample_rate: f32) -> Self {
        Self {
            sample_rate,
            rng: 0x6d2b_79f5,
            p0: 0.0,
            p1: 0.0,
            p2: 0.0,
            brown: 0.0,
            env: 0.0,
            loose: 0.0,
            cutoff_mod: 0.0,
            grain_env: 0.0,
            grain_decay: 0.992,
            grain_fc: 1050.0,
            squeal_drift: 0.0,
            svf_dirt: TptSvf::new(),
            svf_grain: TptSvf::new(),
            svf_scrub: TptSvf::new(),
            svf_squeal_a: TptSvf::new(),
            svf_squeal_b: TptSvf::new(),
        }
    }

    #[inline(always)]
    fn next_u32(&mut self) -> u32 {
        let mut x = self.rng;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.rng = x;
        x
    }

    #[inline(always)]
    fn next_f32(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 / (1u32 << 24) as f32
    }

    #[inline(always)]
    fn process_sample(&mut self, slip_target: f32, loose_target: f32) -> f32 {
        let alpha = 1.0 - (-18.0 / self.sample_rate).exp();
        self.env += (slip_target - self.env) * alpha;
        self.loose += (loose_target - self.loose) * alpha;
        self.cutoff_mod += (slip_target - self.cutoff_mod) * alpha;

        if self.env <= 1e-4 && slip_target <= 1e-4 {
            return 0.0;
        }

        let white = self.next_f32() * 2.0 - 1.0;
        self.p0 = 0.99765 * self.p0 + white * 0.0990460;
        self.p1 = 0.96300 * self.p1 + white * 0.2965164;
        self.p2 = 0.57000 * self.p2 + white * 1.0526913;
        let pink = (self.p0 + self.p1 + self.p2 + white * 0.1848) * 0.16;
        self.brown = 0.975 * self.brown + white * 0.09;

        // Layer 1: Broadband dirt & earth slide bed (balanced underneath engine)
        let dirt_in = pink * 0.72 + self.brown * 0.55;
        let dirt_fc = 400.0 + self.cutoff_mod * 340.0 - self.loose * 130.0;
        let dirt = self.svf_dirt.bandpass(dirt_in, dirt_fc, 0.72, self.sample_rate) * 0.068;

        // Layer 2: Aperiodic Poisson gravel/pebble spray
        let spawn_prob = (140.0 + 420.0 * self.cutoff_mod) * (0.45 + 0.55 * self.loose) / self.sample_rate;
        if self.next_f32() < spawn_prob {
            let amp = 0.08 + 0.14 * self.next_f32();
            self.grain_env = (self.grain_env + amp).min(0.32);
            let ms = 1.5 + 2.5 * self.next_f32();
            self.grain_decay = (-1000.0 / (ms * self.sample_rate)).exp();
            self.grain_fc = 650.0 + self.next_f32() * 1150.0;
        }
        self.grain_env *= self.grain_decay;
        let grain = self
            .svf_grain
            .bandpass(self.grain_env * white, self.grain_fc, 1.35, self.sample_rate)
            * 0.048;

        // Layer 3: Soft stick-slip rubber scrub + subtle wandering "squeezy" tyre formants
        let scrub_in = (pink * (1.8 + 1.4 * self.cutoff_mod)).tanh();
        let scrub_fc = 780.0 + self.cutoff_mod * 380.0;
        let scrub = self
            .svf_scrub
            .bandpass(scrub_in, scrub_fc, 1.35, self.sample_rate)
            * (1.0 - self.loose * 0.72)
            * 0.042;

        self.squeal_drift = (self.squeal_drift * 0.9992 + white * 0.035).clamp(-1.0, 1.0);
        let squeal_fc = 1380.0 + self.cutoff_mod * 340.0 + self.squeal_drift * 90.0;
        let squeal_a = self
            .svf_squeal_a
            .bandpass(scrub_in, squeal_fc, 9.5, self.sample_rate);
        let squeal_b = self
            .svf_squeal_b
            .bandpass(scrub_in, squeal_fc * 1.44, 11.5, self.sample_rate);
        let squeal = (squeal_a + squeal_b * 0.55)
            * (1.0 - self.loose * 0.85)
            * self.cutoff_mod.powf(1.3)
            * 0.024;

        (dirt + grain + scrub + squeal) * self.env
    }
}

pub struct SharedAudioState {
    speed: AtomicU32,
    accel: AtomicU32,
    rain: AtomicU32,
    time: AtomicU32,
    slip: AtomicU32,
    grass: AtomicU32,
    drifting: AtomicBool,
    active: AtomicBool,
}

impl SharedAudioState {
    fn new() -> Self {
        Self {
            speed: AtomicU32::new(0.0_f32.to_bits()),
            accel: AtomicU32::new(0.0_f32.to_bits()),
            rain: AtomicU32::new(0.0_f32.to_bits()),
            time: AtomicU32::new(0.0_f32.to_bits()),
            slip: AtomicU32::new(0.0_f32.to_bits()),
            grass: AtomicU32::new(0.0_f32.to_bits()),
            drifting: AtomicBool::new(false),
            active: AtomicBool::new(false),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn update(
        &self,
        speed: f32,
        accel: f32,
        rain: f32,
        elapsed: f32,
        slip: f32,
        grass: f32,
        drifting: bool,
        active: bool,
    ) {
        self.speed.store(speed.to_bits(), Ordering::Relaxed);
        self.accel.store(accel.to_bits(), Ordering::Relaxed);
        self.rain.store(rain.to_bits(), Ordering::Relaxed);
        self.time.store(elapsed.to_bits(), Ordering::Relaxed);
        self.slip.store(slip.to_bits(), Ordering::Relaxed);
        self.grass.store(grass.to_bits(), Ordering::Relaxed);
        self.drifting.store(drifting, Ordering::Relaxed);
        self.active.store(active, Ordering::Relaxed);
    }
}

pub struct SoundEngine {
    pub shared: Arc<SharedAudioState>,
    _stream: cpal::Stream,
}

impl SoundEngine {
    pub fn try_new() -> Option<Self> {
        let host = cpal::default_host();
        let device = host.default_output_device()?;
        let config = device.default_output_config().ok()?;
        let sample_rate = config.sample_rate().0 as f32;
        let channels = config.channels() as usize;

        // Precompute Fourier periodic wave matching sound.js
        let real = [0.0_f32, 0.28, 0.92, 0.20, 0.45, 0.10, 0.16, 0.04, 0.07];
        let imag = [0.0_f32, 0.14, 0.38, -0.12, 0.26, 0.06, -0.08, 0.02, 0.03];
        const TABLE_LEN: usize = 2048;
        let mut wave_table = vec![0.0_f32; TABLE_LEN];
        let mut max_amp = 0.001_f32;
        for (i, sample) in wave_table.iter_mut().enumerate() {
            let phase = TAU * i as f32 / TABLE_LEN as f32;
            let mut sum = 0.0_f32;
            for k in 1..real.len() {
                let a = phase * k as f32;
                sum += real[k] * a.cos() + imag[k] * a.sin();
            }
            *sample = sum;
            max_amp = max_amp.max(sum.abs());
        }
        for s in &mut wave_table {
            *s /= max_amp;
        }

        // 4s white noise buffer
        let noise_len = (sample_rate as usize * 4).max(4096);
        let mut noise_buf = vec![0.0_f32; noise_len];
        let mut seed: u32 = 123456789;
        for s in &mut noise_buf {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            *s = (seed as f32 / u32::MAX as f32) * 2.0 - 1.0;
        }

        let shared = Arc::new(SharedAudioState::new());
        let state = Arc::clone(&shared);

        let gears: [(f32, f32, f32); 5] = [
            (32.0, 0.0, 125.0),
            (62.0, 22.0, 72.0),
            (94.0, 46.0, 48.0),
            (126.0, 76.0, 35.0),
            (999.0, 104.0, 28.0),
        ];

        let mut gear = 0usize;
        let mut rpm = 820.0_f32;
        let mut load = 0.0_f32;
        let mut phase_a = 0.0_f32;
        let mut phase_b = 0.0_f32;
        let mut phase_sub = 0.0_f32;
        let mut phase_rev = 0.0_f32;
        let mut noise_idx = 0usize;

        let mut muffler = Biquad::new();
        muffler.set_lowpass(sample_rate, 155.0, 1.9);
        let mut road_filter = Biquad::new();
        road_filter.set_lowpass(sample_rate, 140.0, 0.8);
        let mut wind_filter = Biquad::new();
        wind_filter.set_lowpass(sample_rate, 200.0, 0.707);
        let mut shower_filter = Biquad::new();
        shower_filter.set_lowpass(sample_rate, 5400.0, 0.707);
        let mut drift_synth = DriftSynth::new(sample_rate);

        let mut smooth_master = 0.0_f32;
        let mut smooth_road = 0.0_f32;
        let mut smooth_rev = 0.0_f32;
        let mut smooth_wind = 0.005_f32;
        let mut smooth_shower = 0.0_f32;
        let mut slip_target = 0.0_f32;
        let mut loose_target = 0.0_f32;
        let mut ctrl_tick = 0usize;

        let sample_dt = 1.0 / sample_rate;
        let stream_cfg = cpal::StreamConfig::from(config);

        let stream = device
            .build_output_stream(
                &stream_cfg,
                move |data: &mut [f32], _| {
                    let active = state.active.load(Ordering::Relaxed);
                    if !active {
                        data.fill(0.0);
                        return;
                    }
                    let speed = f32::from_bits(state.speed.load(Ordering::Relaxed));
                    let accel = f32::from_bits(state.accel.load(Ordering::Relaxed));
                    let rain = f32::from_bits(state.rain.load(Ordering::Relaxed));
                    let elapsed = f32::from_bits(state.time.load(Ordering::Relaxed));
                    let slip = f32::from_bits(state.slip.load(Ordering::Relaxed));
                    let grass = f32::from_bits(state.grass.load(Ordering::Relaxed));
                    let drifting = state.drifting.load(Ordering::Relaxed);

                    let kmh = speed.abs() * 3.6;
                    let reversing = speed < -0.15;
                    if reversing {
                        gear = 0;
                    } else {
                        while gear < gears.len() - 1 && kmh > gears[gear].0 {
                            gear += 1;
                        }
                        while gear > 0 && kmh < gears[gear].1 {
                            gear -= 1;
                        }
                    }

                    let ratio = if reversing { 130.0 } else { gears[gear].2 };
                    let target_rpm = (820.0 + kmh * ratio * 0.85).clamp(820.0, 5600.0);
                    let target_load = ((accel + 1.0) / 6.0).clamp(0.0, 1.0);

                    for frame in data.chunks_exact_mut(channels) {
                        if ctrl_tick == 0 {
                            let c_dt = 64.0 * sample_dt;
                            let rate = if target_rpm > rpm { 9.5 } else { 5.0 };
                            rpm += (target_rpm - rpm) * (1.0 - (-rate * c_dt).exp());
                            load += (target_load - load) * (1.0 - (-7.0 * c_dt).exp());
                            let rpm_norm = (rpm - 820.0) / 4780.0;
                            muffler.set_lowpass(
                                sample_rate,
                                145.0 + rpm_norm * 230.0 + load * 110.0,
                                1.9,
                            );
                            road_filter.set_lowpass(
                                sample_rate,
                                135.0 + (kmh / 110.0).min(1.0) * 85.0,
                                0.8,
                            );
                            wind_filter.set_lowpass(
                                sample_rate,
                                200.0 + speed.abs() * 23.0 + 45.0 * elapsed.sin(),
                                0.707,
                            );
                            smooth_master +=
                                (0.20 + 0.07 * load + 0.05 * rpm_norm - smooth_master) * 0.05;
                            smooth_road +=
                                (0.045 * (kmh / 45.0).min(1.0) - smooth_road) * 0.03;
                            let rev_tgt = if reversing {
                                0.032 * (kmh / 8.0).min(1.0)
                            } else {
                                0.0
                            };
                            smooth_rev += (rev_tgt - smooth_rev) * 0.05;
                            let wind_tgt = 0.005 + 0.04 * (speed.abs() / 30.0).min(1.0);
                            smooth_wind += (wind_tgt - smooth_wind) * 0.02;
                            smooth_shower += (rain * 0.085 - smooth_shower) * 0.03;

                            slip_target = if drifting {
                                (((slip - 0.8) / 7.5).clamp(0.0, 1.0) + 0.06).clamp(0.0, 1.0)
                                    * (kmh / 18.0).min(1.0)
                            } else {
                                0.0
                            };
                            loose_target = grass.max(rain * 0.85).clamp(0.0, 1.0);
                        }
                        ctrl_tick = (ctrl_tick + 1) & 63;

                        let f_crank = rpm / 60.0;
                        phase_a = (phase_a + f_crank * sample_dt).fract();
                        phase_b = (phase_b + f_crank * 1.006 * sample_dt).fract();
                        phase_sub = (phase_sub + f_crank * 2.0 * sample_dt).fract();

                        let sample_wave = |p: f32| -> f32 {
                            let idx = p * TABLE_LEN as f32;
                            let i0 = (idx as usize) & (TABLE_LEN - 1);
                            let i1 = (i0 + 1) & (TABLE_LEN - 1);
                            let f = idx - idx.floor();
                            wave_table[i0] + (wave_table[i1] - wave_table[i0]) * f
                        };
                        let tri = 1.0 - 4.0 * (phase_sub - 0.5).abs();
                        let raw_eng = 0.52 * sample_wave(phase_a)
                            + 0.34 * sample_wave(phase_b)
                            + 0.36 * tri;
                        let shaped = (1.6 * raw_eng).tanh();
                        let mut out = muffler.process(shaped);

                        let n_val = noise_buf[noise_idx];
                        noise_idx = (noise_idx + 1) % noise_len;

                        out += road_filter.process(n_val) * smooth_road;
                        if smooth_rev > 1e-4 {
                            phase_rev = (phase_rev + (220.0 + kmh * 28.0) * sample_dt).fract();
                            out += (phase_rev * TAU).sin() * smooth_rev;
                        }
                        let engine_mix = out * smooth_master;
                        let wind_mix = wind_filter.process(n_val) * smooth_wind;
                        let rain_mix = shower_filter.process(n_val) * smooth_shower;
                        let skid_mix = drift_synth.process_sample(slip_target, loose_target);
                        let total = (engine_mix + wind_mix + rain_mix + skid_mix).clamp(-0.95, 0.95);
                        for ch in frame {
                            *ch = total;
                        }
                    }
                },
                |err| eprintln!("Audio stream error: {err}"),
                None,
            )
            .ok()?;

        stream.play().ok()?;
        Some(Self {
            shared,
            _stream: stream,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drift_synth_is_aperiodic_and_bounded() {
        let mut synth = DriftSynth::new(48000.0);
        let mut sum_sq = 0.0_f64;
        let mut peak = 0.0_f32;
        let n = 48000;
        for _ in 0..n {
            let s = synth.process_sample(0.75, 0.15);
            assert!(s.is_finite());
            peak = peak.max(s.abs());
            sum_sq += (s as f64) * (s as f64);
        }
        let rms = (sum_sq / n as f64).sqrt() as f32;
        assert!(rms > 0.002 && rms < 0.08);
        assert!(peak < 0.25);
        // Crest factor (peak / rms) of smooth broadband friction is modest (no gunshot spikes)
        assert!(peak / rms < 7.5);

        // Decays smoothly toward silence when drift ends
        for _ in 0..24000 {
            let s = synth.process_sample(0.0, 0.0);
            assert!(s.is_finite());
        }
        assert!(synth.process_sample(0.0, 0.0).abs() < 1e-4);
    }
}
