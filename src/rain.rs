use crate::drive::CarState;
use crate::world::height;
use glam::Vec3;

pub const RAIN_DROPS: usize = 15600;
pub const RAIN_SPRAY: usize = 480;
pub const RAIN_TOTAL: usize = RAIN_DROPS + RAIN_SPRAY;

pub struct RainSystem {
    pub anchors: Vec<[f32; 4]>,
    pub last_x: Option<i32>,
    pub last_z: Option<i32>,
    pub axle: [f32; 3],
    pub forward: [f32; 2],
    pub speed: f32,
    pub dirty: bool,
}

impl RainSystem {
    pub fn new() -> Self {
        let mut seed: u32 = 88172645;
        let mut next_f = || -> f32 {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / (1u32 << 24) as f32
        };
        let mut anchors = Vec::with_capacity(RAIN_TOTAL);
        for _ in 0..RAIN_TOTAL {
            anchors.push([next_f() * 28.0, 0.0, next_f() * 28.0, next_f()]);
        }
        Self {
            anchors,
            last_x: None,
            last_z: None,
            axle: [0.0; 3],
            forward: [0.0, -1.0],
            speed: 0.0,
            dirty: true,
        }
    }

    pub fn update(&mut self, cam_pos: Vec3, car: &CarState, rain_val: f32) -> bool {
        if rain_val <= 0.001 {
            return false;
        }
        let x = cam_pos.x.round() as i32;
        let z = cam_pos.z.round() as i32;
        if self.last_x != Some(x) || self.last_z != Some(z) {
            for i in 0..RAIN_DROPS {
                let px = self.anchors[i][0];
                let pz = self.anchors[i][2];
                let dx = ((px - x as f32) / 28.0).round();
                let dz = ((pz - z as f32) / 28.0).round();
                if self.last_x.is_some() && dx == 0.0 && dz == 0.0 {
                    continue;
                }
                let wx = px - dx * 28.0;
                let wz = pz - dz * 28.0;
                self.anchors[i][0] = wx;
                self.anchors[i][1] = height(wx as f64, -wz as f64) as f32;
                self.anchors[i][2] = wz;
            }
            self.last_x = Some(x);
            self.last_z = Some(z);
            self.dirty = true;
        }
        let (sin_a, cos_a) = (car.angle as f32).sin_cos();
        self.forward = [sin_a, -cos_a];
        let rear = if car.speed < 0.0 { -1.21 } else { 1.21 };
        let ax = car.x as f32 - self.forward[0] * rear;
        let az = -car.s as f32 - self.forward[1] * rear;
        let ay = height(ax as f64, -az as f64) as f32;
        self.axle = [ax, ay, az];
        self.speed = if car.altitude != 0.0 {
            0.0
        } else {
            car.speed as f32
        };
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::drive::start;

    #[test]
    fn rain_tracks_terrain_and_spray_direction() {
        let mut rain = RainSystem::new();
        let mut car = start();
        let mut cam = Vec3::ZERO;
        assert!(rain.update(cam, &car, 1.0));
        assert!(rain.axle[2] > 0.0);
        assert!(!rain.update(cam, &car, 0.0));

        cam = Vec3::new(-323.0, 6.0, 412.0);
        car.speed = -4.0;
        assert!(rain.update(cam, &car, 1.0));
        assert!(rain.axle[2] < 0.0);
        for i in (0..1000).step_by(17) {
            let ax = rain.anchors[i][0];
            let ay = rain.anchors[i][1];
            let az = rain.anchors[i][2];
            assert!((ax - cam.x).abs() <= 14.0 && (az - cam.z).abs() <= 14.0);
            assert!((ay - height(ax as f64, -az as f64) as f32).abs() < 1e-4);
        }

        car.speed = 22.0;
        car.altitude = 21.0;
        rain.update(cam, &car, 1.0);
        assert_eq!(rain.speed, 0.0);
    }
}
