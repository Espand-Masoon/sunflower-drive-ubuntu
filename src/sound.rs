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

pub struct SharedAudioState {
    speed: AtomicU32,
    accel: AtomicU32,
    rain: AtomicU32,
    time: AtomicU32,
    active: AtomicBool,
}

impl SharedAudioState {
    fn new() -> Self {
        Self {
            speed: AtomicU32::new(0.0_f32.to_bits()),
            accel: AtomicU32::new(0.0_f32.to_bits()),
            rain: AtomicU32::new(0.0_f32.to_bits()),
            time: AtomicU32::new(0.0_f32.to_bits()),
            active: AtomicBool::new(false),
        }
    }

    pub fn update(&self, speed: f32, accel: f32, rain: f32, elapsed: f32, active: bool) {
        self.speed.store(speed.to_bits(), Ordering::Relaxed);
        self.accel.store(accel.to_bits(), Ordering::Relaxed);
        self.rain.store(rain.to_bits(), Ordering::Relaxed);
        self.time.store(elapsed.to_bits(), Ordering::Relaxed);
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

        let mut smooth_master = 0.0_f32;
        let mut smooth_road = 0.0_f32;
        let mut smooth_rev = 0.0_f32;
        let mut smooth_wind = 0.005_f32;
        let mut smooth_shower = 0.0_f32;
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
                        let total = (engine_mix + wind_mix + rain_mix).clamp(-0.95, 0.95);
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
