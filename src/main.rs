mod car;
mod drive;
mod farm;
mod flower;
mod geo;
mod hud;
mod paint;
mod rain;
mod renderer;
mod smoke;
mod sound;
mod world;

use crate::car::{build_car_geometry, CarModel};
use crate::drive::{drive_with_handbrake, start, CarState};
use crate::farm::FarmCpu;
use crate::hud::{HudAction, HudRenderer, HudState};
use crate::rain::RainSystem;
use crate::renderer::Renderer;
use crate::smoke::SmokeSystem;
use crate::sound::SoundEngine;
use crate::world::height;
use glam::{DMat4, DVec3, EulerRot};
use std::collections::HashSet;
use std::marker::PhantomData;
use std::sync::Arc;
use std::time::Instant;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Fullscreen, Window, WindowId};

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn damp(a: f32, b: f32, lambda: f32, dt: f32) -> f32 {
    a + (b - a) * (1.0 - (-lambda * dt).exp())
}

struct App {
    hud: Option<HudRenderer>,
    renderer: Option<Renderer>,
    window: Option<Arc<Window>>,
    sound: Option<SoundEngine>,

    car_state: CarState,
    car_model: CarModel,
    farm: FarmCpu,
    rain_sys: RainSystem,
    smoke_sys: SmokeSystem,

    keys: HashSet<KeyCode>,
    cursor_pos: (f32, f32),
    rain_on: bool,
    rain_val: f32,
    sound_on: bool,
    paused: bool,

    elapsed: f32,
    last_frame: Instant,
    fps_smooth: f32,
    ms_smooth: f32,
    bench_frames: Option<u32>,
    bench_start: Option<Instant>,

    yaw: f32,
    slope: f32,
    roll: f32,
    lift: f32,
    flight_ground: f32,
}

impl App {
    fn new() -> Self {
        let car_geo = build_car_geometry();
        let car_model = CarModel::new(car_geo.wheel_positions);
        let sound = SoundEngine::try_new();
        let bench_val = std::env::var("SUNFLOWER_BENCH").ok();
        let bench_mode = bench_val.is_some();
        let bench_rain = bench_val.as_deref() != Some("sunny");
        let mut app = Self {
            window: None,
            renderer: None,
            hud: None,
            sound,
            car_state: start(),
            car_model,
            farm: FarmCpu::new(),
            rain_sys: RainSystem::new(),
            smoke_sys: SmokeSystem::new(),
            keys: HashSet::new(),
            cursor_pos: (0.0, 0.0),
            rain_on: bench_mode && bench_rain,
            rain_val: if bench_mode && bench_rain { 1.0 } else { 0.0 },
            sound_on: false,
            paused: false,
            elapsed: 0.0,
            last_frame: Instant::now(),
            fps_smooth: 60.0,
            ms_smooth: 16.6,
            bench_frames: if bench_mode { Some(0) } else { None },
            bench_start: None,
            yaw: 0.0,
            slope: 0.0,
            roll: 0.0,
            lift: 0.0,
            flight_ground: 0.0,
        };
        if bench_mode {
            app.car_state.cruise = true;
        }
        app
    }

    fn toggle_pause(&mut self) {
        self.keys.clear();
        self.paused = !self.paused;
        self.last_frame = Instant::now();
    }

    fn restart(&mut self) {
        self.car_state = start();
        self.yaw = 0.0;
        self.slope = 0.0;
        self.roll = 0.0;
        self.lift = 0.0;
        self.flight_ground = 0.0;
        self.farm.reset();
        self.smoke_sys.clear();
        let near_dirty = self.farm.update(0.0, 0.0, self.elapsed);
        if let Some(r) = &mut self.renderer {
            r.sync_farm(&self.farm, near_dirty);
            r.reset_probe();
        }
        self.paused = false;
        self.last_frame = Instant::now();
    }

    fn handle_hud_action(&mut self, action: HudAction) {
        match action {
            HudAction::Rain => self.rain_on = !self.rain_on,
            HudAction::Sound => self.sound_on = !self.sound_on,
            HudAction::Pause => self.toggle_pause(),
            HudAction::Fly => self.car_state.flying = !self.car_state.flying,
            HudAction::Cruise => self.car_state.cruise = !self.car_state.cruise,
            HudAction::Resume => {
                if self.paused {
                    self.toggle_pause();
                }
            }
            HudAction::Restart => self.restart(),
        }
    }

    fn update_and_render(&mut self) {
        let now = Instant::now();
        let raw_dt = (now - self.last_frame).as_secs_f32();
        self.last_frame = now;
        let dt = raw_dt.clamp(0.0, 0.08);

        if raw_dt > 1e-5 {
            let inst_fps = 1.0 / raw_dt;
            self.fps_smooth = damp(self.fps_smooth, inst_fps, 6.0, raw_dt.min(0.1));
            self.ms_smooth = damp(self.ms_smooth, raw_dt * 1000.0, 6.0, raw_dt.min(0.1));
        }

        if !self.paused {
            self.elapsed += dt;
            let rain_dir = if self.rain_on { 0.85 } else { -0.85 };
            self.rain_val = (self.rain_val + dt * rain_dir).clamp(0.0, 1.0);

            let gas = self.keys.contains(&KeyCode::KeyW) || self.keys.contains(&KeyCode::ArrowUp);
            let brake =
                self.keys.contains(&KeyCode::KeyS) || self.keys.contains(&KeyCode::ArrowDown);
            let right =
                self.keys.contains(&KeyCode::KeyD) || self.keys.contains(&KeyCode::ArrowRight);
            let left =
                self.keys.contains(&KeyCode::KeyA) || self.keys.contains(&KeyCode::ArrowLeft);
            let turn = (right as i32 - left as i32) as f64;
            let handbrake = self.keys.contains(&KeyCode::Space);

            drive_with_handbrake(
                &mut self.car_state,
                dt as f64,
                gas,
                brake,
                turn,
                handbrake,
                &self.farm.obstacles,
            );
        }

        // Follow camera & scenery update
        let x = self.car_state.x as f32;
        let s = self.car_state.s as f32;
        let angle = self.car_state.angle as f32;
        let (sin_a, cos_a) = angle.sin_cos();
        let air = smoothstep(0.0, 12.0, self.car_state.altitude as f32);
        let ground = height(x as f64, s as f64) as f32;

        if !self.paused {
            self.flight_ground = if air > 0.0 {
                damp(self.flight_ground, ground, 3.0, dt)
            } else {
                ground
            };
        }
        let contact = 1.0 - smoothstep(0.0, 2.0, self.car_state.altitude as f32);

        let grade = ((height((x + sin_a) as f64, (s + cos_a) as f64)
            - height((x - sin_a) as f64, (s - cos_a) as f64))
            * 0.5) as f32;
        let bank = ((height((x + cos_a) as f64, (s - sin_a) as f64)
            - height((x - cos_a) as f64, (s + sin_a) as f64))
            * 0.5) as f32;
        let pitch = if self.car_state.flying {
            0.21 * (1.0 - self.car_state.altitude as f32 / 21.0)
        } else {
            -0.14 * air
        };
        if !self.paused {
            self.slope = damp(self.slope, grade * contact + pitch, 12.0, dt);
            self.roll = damp(
                self.roll,
                bank * (1.0 - air) - air * self.car_state.yaw as f32 * 0.45,
                12.0,
                dt,
            );
            self.car_model.update(dt, &self.car_state, self.rain_val);
            let slip = (self.car_state.side as f32).atan2((self.car_state.speed as f32).max(7.5));
            self.yaw = damp(self.yaw, angle + slip, 7.0, dt);
        }

        let x_d = self.car_state.x;
        let s_d = self.car_state.s;
        let ground_d = height(x_d, s_d);
        let y_d = ground_d
            + self.car_state.altitude
            + (air as f64) * (self.flight_ground as f64 - ground_d).clamp(-1.0, 1.0);
        let car_world_d = DMat4::from_translation(DVec3::new(x_d, y_d, -s_d))
            * DMat4::from_euler(
                EulerRot::YXZ,
                -self.car_state.angle,
                self.slope.atan() as f64,
                self.roll.atan() as f64,
            );

        let near_dirty = self.farm.update(x, s, self.elapsed);

        let (dx, ds) = self.yaw.sin_cos();
        let (width, height_px) = match &self.renderer {
            Some(r) => (r.config.width as f32, r.config.height as f32),
            None => (1280.0, 800.0),
        };
        let aspect = (width / height_px.max(1.0)).max(0.1);
        let fov_deg: f32 = if aspect < 1.0 { 66.0 } else { 55.0 };
        let back = (if aspect < 1.0 { 8.5 } else { 7.3 }) + air * 2.0;

        let mut blocked = 0.0_f32;
        for b in &self.farm.obstacles {
            if self.car_state.altitude > b.h {
                continue;
            }
            let mut i = 1.0_f32;
            while i <= back + 1.0 {
                let gap = ((x - dx * i - b.x as f32).abs() - b.w as f32 * 0.5)
                    .max((s - ds * i - b.s as f32).abs() - b.d as f32 * 0.5);
                blocked = blocked.max(1.0 - smoothstep(0.35, 2.4, gap));
                i += 0.5;
            }
        }
        if !self.paused {
            let rate = if blocked > self.lift { 18.0 } else { 4.0 };
            self.lift = damp(self.lift, blocked, rate, dt);
        }
        let range = back * (1.0 - 0.89 * self.lift);
        let rise = 2.48 + self.car_state.grass as f32 * 0.8 + self.lift * 5.2 + air * 1.95;
        let climb = (1.0 - air)
            * 0.4
            * ((height((x + dx * 4.0) as f64, (s + ds * 4.0) as f64)
                - height((x - dx * 4.0) as f64, (s - ds * 4.0) as f64))
                / 8.0) as f32;

        let cam_pos_d = DVec3::new(
            x_d - (dx * range) as f64,
            y_d + (rise - climb * range) as f64,
            -s_d + (ds * range) as f64,
        );
        let cam_pos = cam_pos_d.as_vec3();
        let cam_rot_d = DMat4::from_euler(
            EulerRot::YXZ,
            -(self.yaw as f64),
            (-(rise - climb * range - 0.85).atan2(range) + 0.115 * (1.0 - self.lift)) as f64,
            0.0,
        );
        let cam_world_d = DMat4::from_translation(cam_pos_d) * cam_rot_d;
        let cam_view_d = cam_world_d.inverse();
        let cam_proj_d = DMat4::perspective_rh(fov_deg.to_radians() as f64, aspect as f64, 0.1, 500.0);

        let sun_target_d = DVec3::new(x_d + (dx * 7.0) as f64, y_d, -s_d - (ds * 7.0) as f64);
        let sun_pos_d = DVec3::new(sun_target_d.x + 18.4, y_d + 10.6, sun_target_d.z - 40.0);

        let rain_active = self.rain_sys.update(cam_pos, &self.car_state, self.rain_val);
        if !self.paused {
            self.smoke_sys
                .update(dt, &self.car_state, car_world_d.as_mat4(), self.rain_val);
        }

        if let Some(sound) = &self.sound {
            sound.shared.update(
                self.car_state.speed as f32,
                self.car_state.acceleration as f32,
                self.rain_val,
                self.elapsed,
                self.car_state.side.abs() as f32,
                self.car_state.grass as f32,
                self.car_state.drifting,
                self.sound_on && !self.paused,
            );
        }

        if let (Some(renderer), Some(hud)) = (&mut self.renderer, &mut self.hud) {
            renderer.sync_farm(&self.farm, near_dirty);
            if rain_active {
                renderer.sync_rain(&mut self.rain_sys);
            }
            renderer.sync_smoke(&self.smoke_sys);
            let hud_state = HudState {
                speed_kmh: (self.car_state.speed.abs() * 3.6).round() as i32,
                distance_km: (self.car_state.distance / 1000.0) as f32,
                fps: self.fps_smooth,
                frame_ms: self.ms_smooth,
                rain_on: self.rain_on,
                sound_on: self.sound_on,
                cruise_on: self.car_state.cruise,
                flying_on: self.car_state.flying,
                paused: self.paused,
                _marker: PhantomData,
            };
            match renderer.render(
                &self.car_state,
                &self.car_model,
                car_world_d,
                cam_pos_d,
                cam_view_d,
                cam_proj_d,
                sun_target_d,
                sun_pos_d,
                self.yaw,
                self.rain_val,
                self.elapsed,
                contact,
                |dev, q, enc, swap_view| {
                    hud.prepare_and_draw(dev, q, enc, swap_view, &hud_state);
                },
            ) {
                Ok(_) => {}
                Err(wgpu::SurfaceError::Lost) => {
                    let w = renderer.config.width;
                    let h = renderer.config.height;
                    renderer.resize(w, h);
                }
                Err(wgpu::SurfaceError::OutOfMemory) => eprintln!("Out of GPU memory"),
                Err(e) => eprintln!("Surface error: {e:?}"),
            }
        }
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let t0 = Instant::now();
        let attrs = Window::default_attributes()
            .with_title("Sunflower Drive")
            .with_inner_size(LogicalSize::new(1280, 800));
        let window = Arc::new(event_loop.create_window(attrs).expect("create window"));
        let mut renderer = Renderer::new(Arc::clone(&window));
        let hud = HudRenderer::new(
            &renderer.device,
            &renderer.queue,
            renderer.config.format,
            renderer.config.width,
            renderer.config.height,
        );
        let near_dirty = self.farm.update(0.0, 0.0, 0.0);
        renderer.sync_farm(&self.farm, near_dirty);
        println!(
            "Sunflower Drive initialized in {:.1} ms",
            t0.elapsed().as_secs_f64() * 1000.0
        );
        self.window = Some(window);
        self.renderer = Some(renderer);
        self.hud = Some(hud);
        self.last_frame = Instant::now();
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => {
                if let (Some(r), Some(h)) = (&mut self.renderer, &mut self.hud) {
                    r.resize(size.width, size.height);
                    h.resize(&r.queue, size.width, size.height);
                }
            }
            WindowEvent::Focused(false) => {
                self.keys.clear();
                if self.bench_frames.is_none()
                    && !self.paused
                    && (self.car_state.speed != 0.0
                        || self.car_state.cruise
                        || self.car_state.altitude != 0.0)
                {
                    self.toggle_pause();
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                self.cursor_pos = (position.x as f32, position.y as f32);
            }
            WindowEvent::MouseInput {
                state: ElementState::Pressed,
                button: MouseButton::Left,
                ..
            } => {
                if let Some(hud) = &self.hud {
                    if let Some(act) = hud.hit_test(self.cursor_pos.0, self.cursor_pos.1) {
                        self.handle_hud_action(act);
                    }
                }
            }
            WindowEvent::KeyboardInput { event, .. } => {
                if let PhysicalKey::Code(code) = event.physical_key {
                    match event.state {
                        ElementState::Pressed if !event.repeat => {
                            if code == KeyCode::KeyP || (code == KeyCode::Escape && !self.paused) {
                                self.toggle_pause();
                            } else if code == KeyCode::Escape && self.paused {
                                self.toggle_pause();
                            } else if code == KeyCode::F11 {
                                if let Some(w) = &self.window {
                                    let fs = if w.fullscreen().is_some() {
                                        None
                                    } else {
                                        Some(Fullscreen::Borderless(None))
                                    };
                                    w.set_fullscreen(fs);
                                }
                            } else if !self.paused {
                                match code {
                                    KeyCode::KeyC => {
                                        self.car_state.cruise = !self.car_state.cruise;
                                    }
                                    KeyCode::KeyF => {
                                        self.car_state.flying = !self.car_state.flying;
                                    }
                                    KeyCode::KeyM => self.sound_on = !self.sound_on,
                                    KeyCode::KeyR => self.rain_on = !self.rain_on,
                                    _ => {}
                                }
                                self.keys.insert(code);
                            }
                        }
                        ElementState::Released => {
                            self.keys.remove(&code);
                        }
                        _ => {}
                    }
                }
            }
            WindowEvent::RedrawRequested => {
                self.update_and_render();
                if let Some(cnt) = &mut self.bench_frames {
                    if *cnt == 0 {
                        self.bench_start = Some(Instant::now());
                    }
                    *cnt += 1;
                    if *cnt >= 120 {
                        let secs = self.bench_start.unwrap().elapsed().as_secs_f64();
                        let mode = if self.rain_on { "rain+mirror+cruise" } else { "sunny+cruise" };
                        println!(
                            "Bench ({mode}, 120 frames): {:.1} FPS ({:.2} ms/frame), dist={:.1}m, speed={:.1}km/h",
                            *cnt as f64 / secs,
                            (secs * 1000.0) / *cnt as f64,
                            self.car_state.distance,
                            self.car_state.speed * 3.6
                        );
                        event_loop.exit();
                    }
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(w) = &self.window {
            w.request_redraw();
        }
    }

    fn exiting(&mut self, _event_loop: &ActiveEventLoop) {
        self.hud = None;
        self.renderer = None;
        self.window = None;
    }
}

fn main() {
    let event_loop = EventLoop::new().expect("create event loop");
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = App::new();
    event_loop.run_app(&mut app).expect("run event loop");
}
