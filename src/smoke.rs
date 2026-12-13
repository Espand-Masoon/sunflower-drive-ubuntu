use crate::drive::CarState;
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};

pub const MAX_SMOKE: usize = 192;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct SmokeInstance {
    pub pos_size: [f32; 4],    // xyz = world pos, w = radius
    pub color_alpha: [f32; 4], // rgb = linear color, a = opacity
}

#[derive(Clone, Copy)]
struct Puff {
    pos: Vec3,
    vel: Vec3,
    age: f32,
    max_age: f32,
    start_size: f32,
    end_size: f32,
    color: [f32; 3],
    max_alpha: f32,
}

pub struct SmokeSystem {
    puffs: Vec<Puff>,
    pub gpu_instances: Vec<SmokeInstance>,
    emit_accum: f32,
    rng: u32,
}

impl SmokeSystem {
    pub fn new() -> Self {
        Self {
            puffs: Vec::with_capacity(MAX_SMOKE),
            gpu_instances: Vec::with_capacity(MAX_SMOKE),
            emit_accum: 0.0,
            rng: 492871,
        }
    }

    pub fn clear(&mut self) {
        self.puffs.clear();
        self.gpu_instances.clear();
        self.emit_accum = 0.0;
    }

    #[inline]
    fn rand_f(&mut self) -> f32 {
        self.rng = self.rng.wrapping_mul(1664525).wrapping_add(1013904223);
        (self.rng >> 8) as f32 / (1u32 << 24) as f32
    }

    pub fn update(&mut self, dt: f32, car: &CarState, car_world: Mat4, rain_val: f32) {
        // Advance and age out existing puffs in-place
        let drag = (-1.8 * dt).exp();
        let mut i = 0;
        while i < self.puffs.len() {
            let p = &mut self.puffs[i];
            p.age += dt;
            if p.age >= p.max_age {
                self.puffs.swap_remove(i);
                continue;
            }
            p.pos += p.vel * dt;
            p.vel.x *= drag;
            p.vel.z *= drag;
            p.vel.y += 0.35 * dt;
            i += 1;
        }

        // Emit new puffs from rear wheels when sliding or handbraking on ground
        let slip = car.side.abs() as f32;
        let speed = car.speed.abs() as f32;
        let hb_emit = if car.handbrake && speed > 3.5 { 0.45 } else { 0.0 };
        let intensity = if car.altitude <= 0.01 {
            ((slip - 1.8) / 7.0).max(hb_emit).clamp(0.0, 1.0)
        } else {
            0.0
        };

        if intensity > 0.02 && dt > 0.0 {
            self.emit_accum += dt * (18.0 + 36.0 * intensity);
            let grass = car.grass as f32;
            let dry_road = [0.46_f32, 0.28, 0.12];
            let dry_grass = [0.22_f32, 0.20, 0.07];
            let wet_mist = [0.42_f32, 0.50, 0.60];
            let dry = [
                dry_road[0] + (dry_grass[0] - dry_road[0]) * grass,
                dry_road[1] + (dry_grass[1] - dry_road[1]) * grass,
                dry_road[2] + (dry_grass[2] - dry_road[2]) * grass,
            ];
            let color = [
                dry[0] + (wet_mist[0] - dry[0]) * rain_val,
                dry[1] + (wet_mist[1] - dry[1]) * rain_val,
                dry[2] + (wet_mist[2] - dry[2]) * rain_val,
            ];

            let (sin_a, cos_a) = (car.angle as f32).sin_cos();
            let car_fwd = Vec3::new(sin_a, 0.0, -cos_a);
            let car_right = Vec3::new(cos_a, 0.0, sin_a);
            let tire_drift_vel = -car_fwd * (car.speed as f32 * 0.12)
                - car_right * (car.side as f32 * 0.28);

            while self.emit_accum >= 1.0 {
                self.emit_accum -= 1.0;
                for side_x in [-0.755_f32, 0.755] {
                    if self.puffs.len() >= MAX_SMOKE {
                        break;
                    }
                    let jitter_x = (self.rand_f() - 0.5) * 0.22;
                    let jitter_z = (self.rand_f() - 0.5) * 0.22;
                    let spawn = car_world.transform_point3(Vec3::new(
                        side_x + jitter_x,
                        0.10,
                        1.315 + jitter_z,
                    ));
                    let vy = 0.55 + self.rand_f() * 0.65;
                    let vx = (self.rand_f() - 0.5) * 1.1;
                    let vz = (self.rand_f() - 0.5) * 1.1;
                    let max_age = 0.65 + self.rand_f() * 0.45;
                    let start_size = 0.22 + self.rand_f() * 0.14;
                    let end_size = 1.25 + self.rand_f() * 0.75 * (0.6 + 0.4 * intensity);
                    self.puffs.push(Puff {
                        pos: spawn,
                        vel: tire_drift_vel + Vec3::new(vx, vy, vz),
                        age: 0.0,
                        max_age,
                        start_size,
                        end_size,
                        color,
                        max_alpha: (0.24 + 0.28 * intensity) * (1.0 - 0.25 * rain_val),
                    });
                }
            }
        } else {
            self.emit_accum = 0.0;
        }

        self.gpu_instances.clear();
        for p in &self.puffs {
            let t = (p.age / p.max_age).clamp(0.0, 1.0);
            let size = p.start_size + (p.end_size - p.start_size) * (1.0 - (1.0 - t) * (1.0 - t));
            let fade_in = (t / 0.15).min(1.0);
            let fade_out = (1.0 - t).powf(1.4);
            self.gpu_instances.push(SmokeInstance {
                pos_size: [p.pos.x, p.pos.y, p.pos.z, size],
                color_alpha: [p.color[0], p.color[1], p.color[2], p.max_alpha * fade_in * fade_out],
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::drive::{drive_with_handbrake, start};

    #[test]
    fn emits_particles_when_drifting_and_stops_in_air() {
        let mut smoke = SmokeSystem::new();
        let mut car = start();
        car.speed = 22.0;

        for _ in 0..20 {
            drive_with_handbrake(&mut car, 1.0 / 60.0, true, false, 1.0, true, &[]);
            smoke.update(1.0 / 60.0, &car, Mat4::IDENTITY, 0.0);
        }
        assert!(!smoke.gpu_instances.is_empty());

        // Mid-air: existing puffs eventually age out and no new puffs spawn
        car.altitude = 10.0;
        for _ in 0..90 {
            smoke.update(1.0 / 60.0, &car, Mat4::IDENTITY, 0.0);
        }
        assert!(smoke.gpu_instances.is_empty());
    }
}
