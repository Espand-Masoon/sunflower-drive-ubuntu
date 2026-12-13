use crate::world::{height, road_distance, road_s, road_x};

const WHEELBASE: f64 = 2.42;

#[inline(always)]
fn limit(v: f64, max: f64) -> f64 {
    v.clamp(-max, max)
}

#[derive(Clone, Copy, Debug)]
pub struct ObstacleBox {
    pub x: f64,
    pub s: f64,
    pub w: f64,
    pub d: f64,
    pub h: f64,
}

#[derive(Clone, Debug)]
pub struct CarState {
    pub x: f64,
    pub s: f64,
    pub angle: f64,
    pub speed: f64,
    pub side: f64,
    pub yaw: f64,
    pub steer: f64,
    pub distance: f64,
    pub acceleration: f64,
    pub grass: f64,
    pub cruise: bool,
    pub braking: bool,
    pub handbrake: bool,
    pub hb_amount: f64,
    pub drifting: bool,
    pub flying: bool,
    pub altitude: f64,
}

impl Default for CarState {
    fn default() -> Self {
        Self {
            x: 0.0,
            s: 0.0,
            angle: 0.0,
            speed: 0.0,
            side: 0.0,
            yaw: 0.0,
            steer: 0.0,
            distance: 0.0,
            acceleration: 0.0,
            grass: 0.0,
            cruise: false,
            braking: false,
            handbrake: false,
            hb_amount: 0.0,
            drifting: false,
            flying: false,
            altitude: 0.0,
        }
    }
}

pub fn start() -> CarState {
    CarState::default()
}

fn cruise_steer(x: f64, s: f64, sin: f64, cos: f64) -> f64 {
    let across = sin.abs() > cos.abs();
    let spacing = if across { 160.0 } else { 192.0 };
    let along = if across { x } else { s };
    let lateral = if across { s } else { x };
    let road_at = |u: f64| if across { road_s(u) } else { road_x(u) };
    let lane = spacing * ((lateral - road_at(along)) / spacing).round();
    let ahead = if (if across { sin } else { cos }) > 0.0 {
        7.0
    } else {
        -7.0
    };
    let correction = lane + road_at(along + ahead) - lateral;
    let dx = if across { ahead } else { correction };
    let ds = if across { correction } else { ahead };
    if (lateral - road_at(along) - lane).abs() > 4.0 || dx * sin + ds * cos < 4.0 {
        return 0.0;
    }
    (2.0 * WHEELBASE * (dx * cos - ds * sin) / (dx * dx + ds * ds)).atan()
}

fn step(
    car: &mut CarState,
    dt: f64,
    gas: bool,
    brake: bool,
    turn: f64,
    handbrake: bool,
    obstacles: &[ObstacleBox],
) {
    let x = car.x;
    let s = car.s;
    let speed = car.speed;

    if car.flying {
        car.altitude = (car.altitude + 10.0 * dt).min(21.0);
    } else if car.altitude > 0.0 {
        let next = (car.altitude - 8.0 * dt).max(0.0);
        let blocked = obstacles.iter().any(|b| {
            next <= b.h
                && car.altitude > b.h
                && (x - b.x).abs() < b.w * 0.5 + 2.5
                && (s - b.s).abs() < b.d * 0.5 + 2.5
        });
        if !blocked {
            car.altitude = next;
        }
    }

    let air = car.altitude > 0.0;
    let grass = if air {
        0.0
    } else {
        (road_distance(x, s) - 2.85).clamp(0.0, 1.0)
    };
    car.grass = grass;

    let (sin, cos) = car.angle.sin_cos();
    let grade = if air {
        0.0
    } else {
        (height(x + sin, s + cos) - height(x - sin, s - cos)) * 0.5
    };
    let grip = 10.4 - 3.8 * grass;
    let drag = 0.0065 + grass * 0.016;
    car.handbrake = handbrake && !air;
    let hb_target = if car.handbrake {
        (speed.abs() / 5.0).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let hb_rate = if hb_target > car.hb_amount { 4.5 } else { 8.0 };
    car.hb_amount += (hb_target - car.hb_amount) * (1.0 - (-hb_rate * dt).exp());
    let hb = car.hb_amount;
    let stopping = (brake && speed > 0.0) || (gas && speed < 0.0);
    car.braking = (brake || car.handbrake) && speed > 0.0;

    if stopping || (gas && brake) {
        car.speed -= limit(speed, grip * dt);
    } else if car.cruise {
        car.speed += limit(12.0 - speed, 5.0 * dt);
    } else if gas || brake {
        let power = if gas { 11.0 - 3.0 * grass } else { -3.8 };
        let drag_k = if brake { 0.11 } else { drag };
        let hb_scrub = if hb > 0.01 {
            hb * (2.6 * speed.signum() + 0.22 * car.side.abs() * speed.signum())
        } else {
            0.0
        };
        car.speed += (power - 9.81 * grade - speed * speed.abs() * drag_k - hb_scrub) * dt;
    } else {
        let sign = if speed > 0.0 {
            1.0
        } else if speed < 0.0 {
            -1.0
        } else {
            0.0
        };
        let hb_coast = 6.5 * hb;
        let coast = 1.85 + 1.6 * grass + hb_coast + drag * speed * speed + 9.81 * grade * sign;
        car.speed -= limit(speed, coast.max(0.7) * dt);
    }

    let drift = if car.cruise || air {
        0.0
    } else {
        ((speed - 9.0) / 10.0).clamp(0.0, 1.0)
    };
    let lateral = grip + 5.0 * drift;
    let lock_base = 0.51_f64.min((WHEELBASE * (lateral + 12.0 * drift) / (speed * speed + 5.0)).atan());
    let lock = lock_base + (0.34 - lock_base) * hb * 0.25;
    let target = if air {
        0.0
    } else if car.cruise {
        limit(cruise_steer(x, s, sin, cos), lock)
    } else {
        turn * lock
    };
    car.steer += (target - car.steer) * (1.0 - (-10.0 * dt).exp());

    let yaw = if air {
        turn * 1.05
    } else {
        let raw_yaw = (car.speed * car.steer.tan() / WHEELBASE) * (1.0 + 0.22 * hb);
        if hb > 0.05 {
            limit(raw_yaw, 1.58)
        } else {
            raw_yaw
        }
    };
    let yaw_rate = if air { 4.0 } else { 14.0 - 5.5 * hb };
    car.yaw += (yaw - car.yaw) * (1.0 - (-yaw_rate * dt).exp());

    let rotation = car.yaw * dt;
    car.angle += rotation;
    if !air {
        car.side -= car.speed * rotation;
    }
    let tire_rate = (21.0 - 10.0 * grass) * (1.0 - 0.72 * hb);
    let tire = (car.yaw * WHEELBASE * 0.5 - car.side) * (1.0 - (-tire_rate * dt).exp());
    if air {
        car.side *= (-4.0 * dt).exp();
    } else {
        let lat_limit = lateral * (1.0 - 0.50 * hb) + 1.6 * drift * car.side.abs();
        car.side += limit(tire, lat_limit * dt);
    }
    car.drifting = !air && ((car.handbrake && speed.abs() > 2.5) || car.side.abs() > 2.2);

    let (fx, fs) = car.angle.sin_cos();
    let mut vx = fx * car.speed + fs * car.side;
    let mut vs = fs * car.speed - fx * car.side;
    car.x += vx * dt;
    car.s += vs * dt;

    for box_obs in obstacles {
        if car.altitude > box_obs.h {
            continue;
        }
        if (car.x - box_obs.x).abs() > box_obs.w * 0.5 + 2.0
            || (car.s - box_obs.s).abs() > box_obs.d * 0.5 + 2.0
        {
            continue;
        }
        for i in -1..=1 {
            let i_f = i as f64;
            let dx = car.x + i_f * fx - box_obs.x;
            let ds = car.s + i_f * fs - box_obs.s;
            let px = dx - limit(dx, box_obs.w * 0.5);
            let ps = ds - limit(ds, box_obs.d * 0.5);
            let length = px.hypot(ps);
            if length >= 0.94 || length == 0.0 {
                continue;
            }
            let nx = px / length;
            let ns = ps / length;
            car.x += (0.94 - length) * nx;
            car.s += (0.94 - length) * ns;
            let inward = (vx * nx + vs * ns).min(0.0);
            vx -= inward * nx;
            vs -= inward * ns;
            car.speed = vx * fx + vs * fs;
            car.side = vx * fs - vs * fx;
            car.cruise = false;
        }
    }
    car.distance += (car.x - x).hypot(car.s - s);
}

pub fn drive_with_handbrake(
    car: &mut CarState,
    dt: f64,
    gas: bool,
    brake: bool,
    turn: f64,
    handbrake: bool,
    obstacles: &[ObstacleBox],
) {
    if gas || brake || turn != 0.0 || handbrake {
        car.cruise = false;
    }
    let speed = car.speed;
    let steps = (dt * 120.0).ceil().max(1.0) as usize;
    let sub_dt = dt / steps as f64;
    for _ in 0..steps {
        step(car, sub_dt, gas, brake, turn, handbrake, obstacles);
    }
    car.acceleration = if dt > 0.0 {
        limit((car.speed - speed) / dt, 15.0)
    } else {
        0.0
    };
}

#[cfg(test)]
pub fn drive(
    car: &mut CarState,
    dt: f64,
    gas: bool,
    brake: bool,
    turn: f64,
    obstacles: &[ObstacleBox],
) {
    drive_with_handbrake(car, dt, gas, brake, turn, false, obstacles);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    #[test]
    fn cruise_tracks_bends_both_directions() {
        for dir in [-1.0_f64, 1.0] {
            let lane = if dir > 0.0 { 0.0 } else { -192.0 };
            let mut car = start();
            car.x = lane;
            car.angle = if dir > 0.0 { 0.0 } else { PI };
            car.cruise = true;
            for _ in 0..12000 {
                drive(&mut car, 1.0 / 60.0, false, false, 0.0, &[]);
                assert!((car.x - road_x(car.s) - lane).abs() < 1.0);
            }
            assert!(dir * car.s > 2000.0 && car.distance >= car.s.abs());
            drive(&mut car, 1.0 / 60.0, false, true, 0.0, &[]);
            assert!(car.braking && !car.cruise && car.speed > 0.0);
        }
    }

    #[test]
    fn cruise_follows_crossroad() {
        let mut car = start();
        car.angle = PI / 2.0;
        car.s = road_s(0.0);
        car.cruise = true;
        for _ in 0..6000 {
            drive(&mut car, 1.0 / 60.0, false, false, 0.0, &[]);
            assert!((car.s - road_s(car.x)).abs() < 2.0);
        }
        assert!(car.x > 1000.0);
    }

    #[test]
    fn reverse_and_steering_without_lane_limit() {
        let mut car = start();
        for _ in 0..120 {
            drive(&mut car, 1.0 / 60.0, false, true, 0.0, &[]);
        }
        assert!(car.s < -5.0 && car.speed < 0.0 && car.distance > 5.0);
        for _ in 0..360 {
            let turn = if car.angle < 1.4 { 1.0 } else { 0.0 };
            drive(&mut car, 1.0 / 60.0, true, false, turn, &[]);
        }
        assert!(car.x > 25.0 && car.angle > 1.3);
    }

    #[test]
    fn grass_slows_and_coasting_stops() {
        let mut dirt = start();
        dirt.speed = 18.0;
        let mut grass = dirt.clone();
        grass.x = 45.0;
        grass.cruise = true;
        drive(&mut grass, 1.0 / 60.0, false, false, 1.0, &[]);
        assert!(!grass.cruise);
        for _ in 0..60 {
            drive(&mut dirt, 1.0 / 60.0, true, false, 0.0, &[]);
            drive(&mut grass, 1.0 / 60.0, true, false, 0.0, &[]);
        }
        assert!(dirt.speed > grass.speed + 3.0);
        for _ in 0..600 {
            drive(&mut grass, 1.0 / 60.0, false, false, 0.0, &[]);
        }
        assert_eq!(grass.speed, 0.0);
    }

    #[test]
    fn uphill_slower_and_no_rotate_at_rest() {
        let mut uphill = start();
        let mut downhill = start();
        downhill.angle = PI;
        drive(&mut uphill, 0.08, false, false, 1.0, &[]);
        assert_eq!(uphill.angle, 0.0);
        drive(&mut uphill, 0.08, true, false, 0.0, &[]);
        drive(&mut downhill, 0.08, true, false, 0.0, &[]);
        assert!(uphill.speed < downhill.speed);
    }

    #[test]
    fn flight_banks_and_clears_windmill() {
        let mut car = start();
        car.flying = true;
        drive(&mut car, 3.0, false, false, 0.0, &[]);
        drive(
            &mut car,
            2.0,
            true,
            false,
            0.0,
            &[ObstacleBox {
                x: 0.0,
                s: 10.0,
                w: 6.0,
                d: 6.0,
                h: 17.0,
            }],
        );
        assert!(car.s > 18.0 && car.speed > 19.0);
        drive(&mut car, 1.0, true, false, 1.0, &[]);
        assert!(car.angle > 0.7 && car.x > 4.0 && car.grass == 0.0);
    }

    #[test]
    fn flight_waits_for_safe_landing() {
        let mut car = start();
        car.flying = true;
        let roof = [ObstacleBox {
            x: 0.0,
            s: 0.0,
            w: 8.0,
            d: 8.0,
            h: 10.0,
        }];
        drive(&mut car, 3.0, false, false, 0.0, &[]);
        assert!(car.altitude > 16.0);
        car.flying = false;
        drive(&mut car, 3.0, false, false, 0.0, &roof);
        assert!(car.altitude > 10.0);
        drive(&mut car, 4.0, true, false, 0.0, &roof);
        assert!(car.s > 10.0 && car.altitude == 0.0);
        let wall = [ObstacleBox {
            x: car.x,
            s: car.s + 6.0,
            w: 12.0,
            d: 0.1,
            h: 4.0,
        }];
        drive(&mut car, 0.5, true, false, 0.0, &wall);
        assert!(car.s < wall[0].s - 1.8);
    }

    #[test]
    fn full_throttle_90kmh_under_3s() {
        let mut car = start();
        drive(&mut car, 3.0, true, false, 0.0, &[]);
        assert!(car.speed * 3.6 >= 90.0);
    }

    #[test]
    fn fast_turns_drift_and_recover() {
        for turn in [-1.0, 1.0] {
            let mut car = start();
            car.speed = 25.0;
            drive(&mut car, 0.8, true, false, turn, &[]);
            assert!(car.x * turn > 0.0 && car.side * turn < -4.0);
            drive(&mut car, 2.0, true, false, turn, &[]);
            assert!(car.side.abs() < car.speed * 0.5);
            drive(&mut car, 1.0, true, false, 0.0, &[]);
            assert!(car.side.abs() < 0.1);
        }
    }

    #[test]
    fn thin_obstacles_and_glancing_contact() {
        let mut car = start();
        car.speed = 42.0;
        car.cruise = true;
        let wall = [ObstacleBox {
            x: 0.0,
            s: 6.0,
            w: 12.0,
            d: 0.1,
            h: 100.0,
        }];
        for _ in 0..15 {
            drive(&mut car, 0.08, false, false, 0.0, &wall);
        }
        assert!(car.s > 3.0 && car.s < 4.2 && !car.cruise);
        for _ in 0..20 {
            drive(&mut car, 0.08, false, true, 0.0, &wall);
        }
        assert!(car.s < 2.0);

        let mut glance = start();
        glance.angle = 0.38;
        glance.speed = 22.0;
        let long_wall = [ObstacleBox {
            x: 0.0,
            s: 6.0,
            w: 50.0,
            d: 0.1,
            h: 100.0,
        }];
        for _ in 0..60 {
            drive(&mut glance, 1.0 / 60.0, true, false, 0.0, &long_wall);
        }
        assert!(glance.s < 4.2 && glance.x > 5.0);
    }

    #[test]
    fn space_handbrake_initiates_drift_and_recovers() {
        let mut normal = start();
        normal.speed = 22.0;
        let mut handbrake = normal.clone();
        handbrake.cruise = true;

        for _ in 0..6 {
            drive_with_handbrake(&mut normal, 1.0 / 60.0, true, false, 1.0, false, &[]);
            drive_with_handbrake(&mut handbrake, 1.0 / 60.0, true, false, 1.0, true, &[]);
        }
        // First 0.1s should initiate smoothly without an abrupt snap
        assert!((handbrake.angle - normal.angle).abs() < 0.06);

        for _ in 0..42 {
            drive_with_handbrake(&mut normal, 1.0 / 60.0, true, false, 1.0, false, &[]);
            drive_with_handbrake(&mut handbrake, 1.0 / 60.0, true, false, 1.0, true, &[]);
        }

        assert!(!handbrake.cruise);
        assert!(handbrake.drifting && handbrake.handbrake && handbrake.braking);
        assert!(handbrake.side.abs() > normal.side.abs() + 1.5);
        assert!(handbrake.angle > normal.angle + 0.15);
        assert!(handbrake.speed > 10.0);

        let peak_side = handbrake.side.abs();
        for _ in 0..60 {
            drive_with_handbrake(&mut handbrake, 1.0 / 60.0, true, false, 0.0, false, &[]);
        }
        assert!(handbrake.side.abs() < peak_side * 0.35);
        assert!(!handbrake.handbrake);
        for _ in 0..60 {
            drive_with_handbrake(&mut handbrake, 1.0 / 60.0, true, false, 0.0, false, &[]);
        }
        assert!(handbrake.side.abs() < 0.25);
    }
}
