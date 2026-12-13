use crate::drive::CarState;
use crate::geo::{
    box_mesh, color_rgb, cylinder_mesh, lathe_mesh, loft_grid, quad_panel, rounded_box_mesh,
    sphere_mesh, torus_mesh, MeshData,
};
use bytemuck::{Pod, Zeroable};
use glam::{DMat4, EulerRot, Vec2, Vec3};
use std::f32::consts::PI;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct CarVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub color: [f32; 3],
    pub mat_id: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct PlateVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
}

pub const MAT_TRIM: u32 = 0;
pub const MAT_PAINT: u32 = 1;
pub const MAT_CHROME: u32 = 2;
pub const MAT_GLASS: u32 = 3;
pub const MAT_LAMP: u32 = 4;
pub const MAT_REVERSE: u32 = 5;
pub const MAT_HEADLIGHT: u32 = 6;

pub struct CarMeshPart {
    pub vertices: Vec<CarVertex>,
    pub indices: Vec<u32>,
}

pub struct CarGeometry {
    pub body_opaque: CarMeshPart,
    pub body_lens: CarMeshPart,
    pub wheels: [CarMeshPart; 4],
    pub wheel_positions: [Vec3; 4],
    pub plate_vertices: Vec<PlateVertex>,
    pub plate_indices: Vec<u32>,
}

pub struct CarModel {
    pub body_y: f32,
    pub body_rot_x: f32,
    pub body_rot_z: f32,
    pub wheel_spin: [f32; 4],
    pub wheel_steer: [f32; 4],
    pub wheel_positions: [Vec3; 4],
    pub lamp_emissive: f32,
    pub reverse_emissive: f32,
    pub headlight_emissive: f32,
}

#[inline]
fn damp(a: f32, b: f32, lambda: f32, dt: f32) -> f32 {
    a + (b - a) * (1.0 - (-lambda * dt).exp())
}

const WHEEL_Y: f32 = 0.311;

impl CarModel {
    pub fn new(wheel_positions: [Vec3; 4]) -> Self {
        Self {
            body_y: 0.0,
            body_rot_x: 0.0,
            body_rot_z: 0.0,
            wheel_spin: [0.0; 4],
            wheel_steer: [0.0; 4],
            wheel_positions,
            lamp_emissive: 0.16,
            reverse_emissive: 0.0,
            headlight_emissive: 0.0,
        }
    }

    pub fn update(&mut self, dt: f32, car: &CarState, rain: f32) {
        let speed = car.speed as f32;
        let steer = car.steer as f32;
        let yaw = car.yaw as f32;
        let distance = car.distance as f32;
        let acceleration = car.acceleration as f32;
        let grass = car.grass as f32;

        let motion = (speed.abs() / 10.0).min(1.0);
        let tan_steer = steer.tan();
        let locked_rear = car.handbrake && car.altitude == 0.0;
        for i in 0..4 {
            let p = self.wheel_positions[i];
            let angle = if p.z < 0.0 {
                (2.63 * tan_steer).atan2(2.63 - p.x * tan_steer)
            } else {
                0.0
            };
            if !(locked_rear && p.z > 0.0) {
                let travel = (speed - yaw * p.x) * dt / angle.cos().max(0.01);
                self.wheel_spin[i] -= travel / WHEEL_Y;
            }
            self.wheel_steer[i] = -angle;
        }
        let bounce =
            motion * (0.006 + 0.021 * grass) * ((distance * 1.72).sin() + 0.4 * (distance * 3.13).sin());
        self.body_y = damp(self.body_y, bounce, 24.0, dt);
        self.body_rot_z = damp(
            self.body_rot_z,
            speed * yaw * 0.006 - car.side as f32 * 0.0035,
            7.0,
            dt,
        );
        self.body_rot_x = damp(self.body_rot_x, acceleration * 0.004, 9.0, dt);

        self.lamp_emissive = if car.braking { 6.5 } else { 0.16 + 1.85 * rain };
        self.reverse_emissive = if speed < -0.05 { 5.5 } else { 0.0 };
        self.headlight_emissive = 4.0 * rain;
    }

    pub fn body_matrix_d(&self, car_world: DMat4) -> DMat4 {
        car_world
            * DMat4::from_translation(glam::DVec3::new(0.0, self.body_y as f64, 0.0))
            * DMat4::from_euler(
                EulerRot::YXZ,
                0.0,
                self.body_rot_x as f64,
                self.body_rot_z as f64,
            )
    }

    pub fn wheel_matrix_d(&self, car_world: DMat4, idx: usize) -> DMat4 {
        let p = self.wheel_positions[idx];
        car_world
            * DMat4::from_translation(glam::DVec3::new(p.x as f64, p.y as f64, p.z as f64))
            * DMat4::from_euler(
                EulerRot::YXZ,
                self.wheel_steer[idx] as f64,
                self.wheel_spin[idx] as f64,
                0.0,
            )
    }
}

struct PartBuilder {
    vertices: Vec<CarVertex>,
    indices: Vec<u32>,
}

impl PartBuilder {
    fn new() -> Self {
        Self {
            vertices: Vec::new(),
            indices: Vec::new(),
        }
    }

    fn push(&mut self, mut mesh: MeshData, hex: u32, x: f32, y: f32, z: f32, mat_id: u32) {
        if x != 0.0 || y != 0.0 || z != 0.0 {
            mesh.translate(x, y, z);
        }
        let col = color_rgb(hex);
        let base = self.vertices.len() as u32;
        for i in 0..mesh.positions.len() {
            self.vertices.push(CarVertex {
                pos: mesh.positions[i],
                normal: mesh.normals[i],
                color: col,
                mat_id,
            });
        }
        for idx in mesh.indices {
            self.indices.push(base + idx);
        }
    }

    fn finish(self) -> CarMeshPart {
        CarMeshPart {
            vertices: self.vertices,
            indices: self.indices,
        }
    }
}

fn mirror_grid(grid: &[Vec<[f32; 3]>]) -> Vec<Vec<[f32; 3]>> {
    grid.iter()
        .map(|row| row.iter().map(|&[x, y, z]| [-x, y, z]).collect())
        .collect()
}

pub fn build_car_geometry() -> CarGeometry {
    let white = 0xf2f4f6;
    let black = 0x18181c;
    let dark_gray = 0x262930;
    let interior_dark = 0x1e2025;
    let silver = 0xd6dbe0;
    let metal = 0xffffff;
    let cream = 0xffedc4;
    let amber = 0xee7909;
    let plate_white = 0xf4f2ea;

    let mut opaque = PartBuilder::new();
    let mut lens = PartBuilder::new();

    macro_rules! add {
        ($mesh:expr, $col:expr, $x:expr, $y:expr, $z:expr, $mat:expr $(,)?) => {
            opaque.push($mesh, $col, $x, $y, $z, $mat);
        };
    }
    macro_rules! add_box {
        ($w:expr, $h:expr, $d:expr, $r:expr, $col:expr, $x:expr, $y:expr, $z:expr, $mat:expr $(,)?) => {{
            let m = if $r > 0.0 {
                rounded_box_mesh($w, $h, $d, $r)
            } else {
                box_mesh($w, $h, $d)
            };
            opaque.push(m, $col, $x, $y, $z, $mat);
        }};
    }
    macro_rules! add_oval {
        ($rx:expr, $ry:expr, $rz:expr, $col:expr, $x:expr, $y:expr, $z:expr $(,)?) => {{
            let mut m = sphere_mesh(1.0, 16, 10);
            m.scale($rx, $ry, $rz);
            opaque.push(m, $col, $x, $y, $z, MAT_TRIM);
        }};
    }
    macro_rules! renault_badge {
        ($x:expr, $y:expr, $z:expr, $s:expr, $rot_x:expr $(,)?) => {{
            let w: f32 = 0.044 * $s;
            let h: f32 = 0.066 * $s;
            let bar: f32 = 0.012 * $s;
            let segs = [
                ([0.0, h], [w, 0.0]),
                ([w, 0.0], [0.0, -h]),
                ([0.0, -h], [-w, 0.0]),
                ([-w, 0.0], [0.0, h]),
            ];
            for ([x0, y0], [x1, y1]) in segs {
                let len = (x1 - x0).hypot(y1 - y0);
                let ang = (y1 - y0).atan2(x1 - x0);
                let mut rim = box_mesh(len + bar * 0.55, bar + 0.004 * $s, 0.010 * $s);
                rim.rotate_z(ang);
                rim.translate((x0 + x1) * 0.5, (y0 + y1) * 0.5, 0.0);
                rim.rotate_x($rot_x);
                opaque.push(rim, 0x5c626b, $x, $y, $z, MAT_TRIM);

                let mut face = box_mesh(len + bar * 0.40, bar, 0.015 * $s);
                face.rotate_z(ang);
                face.translate((x0 + x1) * 0.5, (y0 + y1) * 0.5, 0.0);
                face.rotate_x($rot_x);
                opaque.push(face, metal, $x, $y, $z, MAT_CHROME);
            }
        }};
    }

    let front_axle = -1.315_f32;
    let rear_axle = 1.315_f32;
    let arch_r = 0.362_f32;
    let wheel_y = WHEEL_Y;

    let belt_y = |z: f32| -> f32 {
        if z < -1.00 {
            0.725 + 0.180 * ((z + 1.96) / 0.96)
        } else if z < 0.05 {
            0.905 + 0.01 * ((z + 1.00) / 1.05)
        } else if z < 1.38 {
            0.915 + 0.105 * ((z - 0.05) / 1.33).powf(1.35)
        } else {
            1.02 - 0.018 * ((z - 1.38) / 0.56)
        }
    };

    let side_x = |z: f32, y: f32| -> f32 {
        let mut base = 0.865_f32;
        if z < -1.68 {
            let u = (-1.68 - z) / 0.27;
            base = 0.865 - 0.065 * u * u;
        } else if z > 1.68 {
            let u = (z - 1.68) / 0.26;
            base = 0.865 - 0.060 * u * u;
        }
        let h = ((y - 0.175) / (belt_y(z) - 0.175)).clamp(0.0, 1.0);
        let d_f = (z - front_axle).abs();
        let d_r = (z - rear_axle).abs();
        let flare = (if d_f < 0.44 { 0.016 * (1.0 - d_f / 0.44) } else { 0.0 })
            + (if d_r < 0.44 { 0.016 * (1.0 - d_r / 0.44) } else { 0.0 });
        let profile = if h < 0.40 {
            0.92 + 0.08 * (h / 0.40)
        } else {
            1.0 - 0.045 * ((h - 0.40) / 0.60).powf(1.4)
        };
        base * profile + flare * (1.0 - 0.35 * h)
    };

    let bottom_y = |z: f32| -> f32 {
        if z < -1.675 {
            0.23 + 0.04 * ((-1.675 - z) / 0.275)
        } else if z <= -0.955 {
            let dz = z - front_axle;
            wheel_y + (arch_r * arch_r - dz * dz).max(0.0).sqrt()
        } else if z < 0.955 {
            0.175
        } else if z <= 1.675 {
            let dz = z - rear_axle;
            wheel_y + (arch_r * arch_r - dz * dz).max(0.0).sqrt()
        } else {
            0.21 + 0.04 * ((z - 1.675) / 0.265)
        }
    };

    // 1. Lofted Side Body Skins
    let z_stations = [
        -1.95, -1.82, -1.675, -1.66, -1.61, -1.55, -1.48, -1.40, -1.315, -1.23, -1.15, -1.08,
        -1.02, -0.97, -0.955, -0.75, -0.40, 0.00, 0.45, 0.80, 0.955, 0.97, 1.02, 1.08, 1.15, 1.23,
        1.315, 1.40, 1.48, 1.55, 1.61, 1.66, 1.675, 1.80, 1.94,
    ];
    let v_steps = 8;
    let side_grid_r: Vec<Vec<[f32; 3]>> = z_stations
        .iter()
        .map(|&z| {
            let y0 = bottom_y(z);
            let y1 = belt_y(z);
            (0..=v_steps)
                .map(|i| {
                    let y = y0 + (y1 - y0) * (i as f32 / v_steps as f32);
                    [side_x(z, y), y, z]
                })
                .collect()
        })
        .collect();
    add!(loft_grid(&side_grid_r, false), white, 0.0, 0.0, 0.0, MAT_PAINT);
    add!(
        loft_grid(&mirror_grid(&side_grid_r), true),
        white,
        0.0,
        0.0,
        0.0,
        MAT_PAINT,
    );

    // Wheel-arch flanges & liners
    for side in [-1.0_f32, 1.0] {
        for z_axle in [front_axle, rear_axle] {
            let mut flange = Vec::new();
            let steps = 20;
            for i in 0..=steps {
                let ang = -0.15 + (PI + 0.30) * (i as f32 / steps as f32);
                let z = z_axle - ang.cos() * arch_r;
                let y = (wheel_y + ang.sin() * arch_r).max(0.18);
                let x_out = side_x(z, y);
                flange.push(vec![
                    [side * x_out, y, z],
                    [side * (x_out - 0.045), y, z],
                ]);
            }
            add!(loft_grid(&flange, side < 0.0), white, 0.0, 0.0, 0.0, MAT_PAINT);

            let mut liner = cylinder_mesh(0.356, 0.356, 0.26, 22, 0.0, PI * 1.15);
            liner.rotate_z(PI * 0.5);
            liner.rotate_x(-PI * 0.075);
            add!(liner, black, side * 0.72, wheel_y, z_axle, MAT_TRIM);
        }
    }

    add_box!(1.16, 0.48, 3.66, 0.03, black, 0.0, 0.42, 0.0, MAT_TRIM);

    let front_z = |x: f32, x_edge: f32| -2.12 + 0.17 * (x.abs() / x_edge).powf(2.15);
    let rear_z = |x: f32, x_edge: f32| 2.11 - 0.17 * (x.abs() / x_edge).powf(2.2);

    // 2. Hood & Front Fenders
    let x_steps = 12;
    let hood_z = [-1.95, -1.78, -1.52, -1.25, -1.00];
    let hood_row0: Vec<[f32; 3]> = {
        let y0 = belt_y(-1.95);
        let x_edge = side_x(-1.95, y0);
        (0..=x_steps)
            .map(|i| {
                let f = i as f32 / x_steps as f32;
                let x = f * x_edge;
                [x, y0 + 0.008 * (1.0 - f * f), front_z(x, x_edge) + 0.024 * (1.0 - f * f)]
            })
            .collect()
    };
    let mut hood_grid_r = vec![hood_row0.clone()];
    for z in hood_z {
        let u = (z + 1.95) / 0.95;
        let x_edge = side_x(z, belt_y(z));
        let row = (0..=x_steps)
            .map(|i| {
                let f = i as f32 / x_steps as f32;
                let x = f * x_edge;
                let dome = 0.022 * (1.0 - f * f) * (PI * (u * 0.85 + 0.1).min(1.0)).sin();
                let crease = if f < 0.56 {
                    0.009 * (1.0 - (f / 0.56).powi(2))
                } else {
                    0.0
                };
                [x, belt_y(z) + dome + crease, z]
            })
            .collect();
        hood_grid_r.push(row);
    }
    add!(loft_grid(&hood_grid_r, true), white, 0.0, 0.0, 0.0, MAT_PAINT);
    add!(
        loft_grid(&mirror_grid(&hood_grid_r), false),
        white,
        0.0,
        0.0,
        0.0,
        MAT_PAINT,
    );

    // 3. Curved Front End & Wraparound Bumper
    let front_y = [
        (0.27_f32, 0.035_f32),
        (0.37, 0.00),
        (0.49, -0.01),
        (0.57, 0.008),
        (0.655, 0.020),
    ];
    let mut front_grid_r: Vec<Vec<[f32; 3]>> = front_y
        .iter()
        .map(|&(y, z_off)| {
            let x_edge = side_x(-1.95, y);
            (0..=x_steps)
                .map(|i| {
                    let f = i as f32 / x_steps as f32;
                    let x = f * x_edge;
                    [x, y, front_z(x, x_edge) + z_off * (1.0 - f * f)]
                })
                .collect()
        })
        .collect();
    front_grid_r.push(hood_row0);
    add!(loft_grid(&front_grid_r, true), white, 0.0, 0.0, 0.0, MAT_PAINT);
    add!(
        loft_grid(&mirror_grid(&front_grid_r), false),
        white,
        0.0,
        0.0,
        0.0,
        MAT_PAINT,
    );

    // 4. Trunk Deck & Rear Bumper
    let rear_edge_row: Vec<[f32; 3]> = {
        let y0 = belt_y(1.94);
        let x_edge = side_x(1.94, y0);
        (0..=x_steps)
            .map(|i| {
                let f = i as f32 / x_steps as f32;
                let x = f * x_edge;
                [x, y0 + 0.010 * (1.0 - f * f), rear_z(x, x_edge) + 0.025 * (1.0 - f * f)]
            })
            .collect()
    };
    let trunk_z = [1.38_f32, 1.56, 1.75, 1.94];
    let mut trunk_grid_r: Vec<Vec<[f32; 3]>> = trunk_z
        .iter()
        .map(|&z| {
            let x_edge = side_x(z, belt_y(z));
            (0..=x_steps)
                .map(|i| {
                    let f = i as f32 / x_steps as f32;
                    let x = f * x_edge;
                    [x, belt_y(z) + 0.014 * (1.0 - f * f), z]
                })
                .collect()
        })
        .collect();
    trunk_grid_r.push(rear_edge_row.clone());
    add!(loft_grid(&trunk_grid_r, true), white, 0.0, 0.0, 0.0, MAT_PAINT);
    add!(
        loft_grid(&mirror_grid(&trunk_grid_r), false),
        white,
        0.0,
        0.0,
        0.0,
        MAT_PAINT,
    );

    let rear_y = [
        (0.88_f32, -0.008_f32),
        (0.71, -0.004),
        (0.57, -0.012),
        (0.50, -0.020),
        (0.34, -0.005),
        (0.25, 0.035),
    ];
    let mut rear_grid_r = vec![rear_edge_row];
    for (y, z_off) in rear_y {
        let x_edge = side_x(1.94, y);
        rear_grid_r.push(
            (0..=x_steps)
                .map(|i| {
                    let f = i as f32 / x_steps as f32;
                    let x = f * x_edge;
                    [x, y, rear_z(x, x_edge) - z_off * (1.0 - f * f)]
                })
                .collect(),
        );
    }
    add!(loft_grid(&rear_grid_r, true), white, 0.0, 0.0, 0.0, MAT_PAINT);
    add!(
        loft_grid(&mirror_grid(&rear_grid_r), false),
        white,
        0.0,
        0.0,
        0.0,
        MAT_PAINT,
    );

    // Bumper rub strips
    let build_rub_strip =
        |opaque: &mut PartBuilder,
         y_mid: f32,
         h: f32,
         z_fn: &dyn Fn(f32, f32) -> f32,
         z_out_base: f32,
         z_side_end: f32,
         flip: bool| {
            let segs = 12;
            let rows: Vec<Vec<[f32; 3]>> = [y_mid - h * 0.5, y_mid + h * 0.5]
                .into_iter()
                .map(|y| {
                    let x_edge = side_x(z_side_end, y_mid);
                    let mut pts: Vec<[f32; 3]> = (0..=segs)
                        .map(|i| {
                            let f = i as f32 / segs as f32;
                            let x = f * (x_edge + 0.008);
                            let z = z_fn(x, x_edge) + z_out_base * (1.0 - f * f);
                            [x, y, z]
                        })
                        .collect();
                    let z_sign = if z_side_end > 0.0 { -1.0 } else { 1.0 };
                    let z_flank = z_side_end + z_sign * 0.14;
                    pts.push([side_x(z_flank, y_mid) + 0.008, y, z_flank]);
                    pts
                })
                .collect();
            opaque.push(loft_grid(&rows, flip), black, 0.0, 0.0, 0.0, MAT_TRIM);
            opaque.push(
                loft_grid(&mirror_grid(&rows), !flip),
                black,
                0.0,
                0.0,
                0.0,
                MAT_TRIM,
            );
        };
    build_rub_strip(&mut opaque, 0.495, 0.050, &front_z, -0.020, -1.95, true);
    build_rub_strip(&mut opaque, 0.500, 0.050, &rear_z, 0.026, 1.94, false);

    // 5. Roof & Cabin Interior
    let roof_z = [-0.45_f32, -0.15, 0.20, 0.55, 0.84];
    let roof_x = [0.0_f32, 0.22, 0.45, 0.65];
    let roof_grid_r: Vec<Vec<[f32; 3]>> = roof_z
        .iter()
        .enumerate()
        .map(|(zi, &z)| {
            let long_crown = 0.015 * (PI * (zi as f32 / 4.0)).sin();
            roof_x
                .iter()
                .map(|&x| {
                    let lat_crown = 0.025 * (1.0 - (x / 0.66).powi(2));
                    [x, 1.488 + long_crown + lat_crown, z]
                })
                .collect()
        })
        .collect();
    add!(loft_grid(&roof_grid_r, true), white, 0.0, 0.0, 0.0, MAT_PAINT);
    add!(
        loft_grid(&mirror_grid(&roof_grid_r), false),
        white,
        0.0,
        0.0,
        0.0,
        MAT_PAINT,
    );

    add_box!(1.32, 0.12, 0.30, 0.03, interior_dark, 0.0, 0.87, -0.62, MAT_TRIM);
    let mut wheel_rim = torus_mesh(0.15, 0.016, 8, 20);
    wheel_rim.rotate_x(0.45);
    add!(wheel_rim, black, -0.34, 0.99, -0.50, MAT_TRIM);
    for sx in [-0.34_f32, 0.34] {
        add_box!(0.44, 0.46, 0.14, 0.04, interior_dark, sx, 1.04, 0.02, MAT_TRIM);
        add_box!(0.20, 0.15, 0.10, 0.03, interior_dark, sx, 1.33, 0.04, MAT_TRIM);
        add_box!(0.20, 0.13, 0.09, 0.03, interior_dark, sx, 1.24, 0.72, MAT_TRIM);
    }
    add_box!(1.36, 0.32, 0.18, 0.04, interior_dark, 0.0, 1.04, 0.74, MAT_TRIM);
    add_box!(1.38, 0.05, 0.56, 0.02, interior_dark, 0.0, 1.00, 1.10, MAT_TRIM);
    add_box!(0.24, 0.045, 0.05, 0.01, black, 0.0, 1.045, 1.32, MAT_TRIM);
    add_box!(0.21, 0.026, 0.055, 0.008, 0xb50c06, 0.0, 1.045, 1.33, MAT_LAMP);

    // Windshield & Rear Window
    let ws_grid_r = vec![
        vec![[0.0, 0.92, -1.02], [0.42, 0.92, -1.00], [0.76, 0.91, -0.95]],
        vec![[0.0, 1.22, -0.74], [0.39, 1.215, -0.72], [0.70, 1.205, -0.68]],
        vec![[0.0, 1.495, -0.455], [0.35, 1.49, -0.445], [0.64, 1.482, -0.425]],
    ];
    add!(loft_grid(&ws_grid_r, true), 0x0e2233, 0.0, 0.0, 0.0, MAT_GLASS);
    add!(
        loft_grid(&mirror_grid(&ws_grid_r), false),
        0x0e2233,
        0.0,
        0.0,
        0.0,
        MAT_GLASS,
    );

    let rw_grid_r = vec![
        vec![[0.0, 1.50, 0.84], [0.35, 1.495, 0.83], [0.64, 1.485, 0.81]],
        vec![[0.0, 1.27, 1.15], [0.38, 1.265, 1.14], [0.69, 1.255, 1.10]],
        vec![[0.0, 1.03, 1.41], [0.41, 1.03, 1.39], [0.74, 1.02, 1.34]],
    ];
    add!(loft_grid(&rw_grid_r, true), 0x0e2233, 0.0, 0.0, 0.0, MAT_GLASS);
    add!(
        loft_grid(&mirror_grid(&rw_grid_r), false),
        0x0e2233,
        0.0,
        0.0,
        0.0,
        MAT_GLASS,
    );

    // Side pillars, rails & side windows
    for side in [-1.0_f32, 1.0] {
        add!(
            quad_panel(
                [side * 0.795, 0.905, -1.01],
                [side * 0.755, 0.91, -0.92],
                [side * 0.64, 1.49, -0.40],
                [side * 0.655, 1.49, -0.475],
                0.052,
            ),
            white,
            0.0,
            0.0,
            0.0,
            MAT_PAINT,
        );
        add!(
            quad_panel(
                [side * 0.655, 1.490, -0.46],
                [side * 0.65, 1.490, 0.84],
                [side * 0.675, 1.442, 0.84],
                [side * 0.68, 1.442, -0.45],
                0.052,
            ),
            white,
            0.0,
            0.0,
            0.0,
            MAT_PAINT,
        );
        add!(
            quad_panel(
                [side * 0.79, 0.98, 1.17],
                [side * 0.78, 1.02, 1.43],
                [side * 0.645, 1.49, 0.835],
                [side * 0.67, 1.47, 0.70],
                0.068,
            ),
            white,
            0.0,
            0.0,
            0.0,
            MAT_PAINT,
        );
        add!(
            quad_panel(
                [side * 0.73, 1.015, 1.33],
                [side * 0.785, 1.02, 1.43],
                [side * 0.645, 1.49, 0.835],
                [side * 0.635, 1.485, 0.805],
                0.044,
            ),
            black,
            0.0,
            0.0,
            0.0,
            MAT_TRIM,
        );
        add!(
            quad_panel(
                [side * 0.795, 0.905, 0.01],
                [side * 0.795, 0.905, 0.12],
                [side * 0.675, 1.455, 0.13],
                [side * 0.675, 1.455, 0.02],
                0.044,
            ),
            black,
            0.0,
            0.0,
            0.0,
            MAT_TRIM,
        );
        add!(
            quad_panel(
                [side * 0.792, 0.905, -0.94],
                [side * 0.792, 0.96, 1.22],
                [side * 0.785, 0.985, 1.22],
                [side * 0.785, 0.93, -0.94],
                0.028,
            ),
            black,
            0.0,
            0.0,
            0.0,
            MAT_TRIM,
        );
        add!(
            quad_panel(
                [side * 0.778, 0.92, -0.92],
                [side * 0.778, 0.92, 0.015],
                [side * 0.672, 1.445, 0.025],
                [side * 0.672, 1.445, -0.41],
                0.014,
            ),
            0x0e2233,
            0.0,
            0.0,
            0.0,
            MAT_GLASS,
        );
        add!(
            quad_panel(
                [side * 0.778, 0.925, 0.115],
                [side * 0.778, 0.955, 0.90],
                [side * 0.672, 1.445, 0.71],
                [side * 0.672, 1.445, 0.125],
                0.014,
            ),
            0x0e2233,
            0.0,
            0.0,
            0.0,
            MAT_GLASS,
        );
        add!(
            quad_panel(
                [side * 0.778, 0.955, 0.94],
                [side * 0.778, 0.975, 1.19],
                [side * 0.672, 1.435, 0.76],
                [side * 0.672, 1.435, 0.73],
                0.014,
            ),
            0x0e2233,
            0.0,
            0.0,
            0.0,
            MAT_GLASS,
        );
        add!(
            quad_panel(
                [side * 0.782, 0.95, 0.90],
                [side * 0.782, 0.955, 0.94],
                [side * 0.676, 1.445, 0.74],
                [side * 0.676, 1.445, 0.71],
                0.024,
            ),
            black,
            0.0,
            0.0,
            0.0,
            MAT_TRIM,
        );
        add_box!(0.022, 0.012, 1.28, 0.004, black, side * 0.59, 1.506, 0.20, MAT_TRIM);
    }

    // Antenna & Wipers
    add_box!(0.032, 0.020, 0.048, 0.008, black, 0.0, 1.512, -0.34, MAT_TRIM);
    let mut ant = cylinder_mesh(0.004, 0.008, 0.36, 8, 0.0, PI * 2.0);
    ant.rotate_x(-0.62);
    add!(ant, black, 0.0, 1.64, -0.22, MAT_TRIM);

    add_box!(1.44, 0.018, 0.05, 0.006, black, 0.0, 0.908, -1.03, MAT_TRIM);
    for x_wiper in [-0.28_f32, 0.24] {
        let mut w = box_mesh(0.44, 0.012, 0.015);
        w.rotate_y(0.10);
        w.rotate_z(0.08);
        add!(w, black, x_wiper, 0.935, -1.00, MAT_TRIM);
    }

    // 6. Side details, mirrors, handles, fuel door
    let mut fuel_rim = cylinder_mesh(0.072, 0.072, 0.014, 18, 0.0, PI * 2.0);
    fuel_rim.rotate_z(PI * 0.5);
    add!(fuel_rim, dark_gray, 0.844, 0.80, 1.34, MAT_TRIM);
    let mut fuel_cap = cylinder_mesh(0.066, 0.066, 0.016, 18, 0.0, PI * 2.0);
    fuel_cap.rotate_z(PI * 0.5);
    add!(fuel_cap, white, 0.846, 0.80, 1.34, MAT_PAINT);

    for side in [-1.0_f32, 1.0] {
        add_box!(0.026, 0.052, 1.76, 0.008, black, side * 0.858, 0.49, 0.02, MAT_TRIM);
        for z_seam in [-0.84_f32, 0.06, 0.94] {
            add_box!(0.010, 0.66, 0.008, 0.002, dark_gray, side * 0.850, 0.56, z_seam, MAT_TRIM);
        }
        for z_handle in [-0.08_f32, 0.78] {
            add_box!(0.014, 0.036, 0.145, 0.006, dark_gray, side * 0.844, 0.79, z_handle, MAT_TRIM);
            add_box!(0.024, 0.022, 0.125, 0.007, black, side * 0.854, 0.79, z_handle, MAT_TRIM);
        }
        add_oval!(0.012, 0.018, 0.036, amber, side * 0.852, 0.67, -0.94);

        add_box!(0.06, 0.08, 0.09, 0.01, black, side * 0.80, 0.93, -0.84, MAT_TRIM);
        add_box!(0.10, 0.036, 0.045, 0.01, black, side * 0.85, 0.95, -0.80, MAT_TRIM);
        add_box!(0.145, 0.098, 0.082, 0.024, white, side * 0.94, 0.98, -0.78, MAT_PAINT);
        add_box!(0.125, 0.080, 0.016, 0.01, black, side * 0.94, 0.98, -0.742, MAT_TRIM);

        add_box!(0.18, 0.075, 0.016, 0.004, black, side * 0.755, 0.178, -0.94, MAT_TRIM);
        add_box!(0.18, 0.075, 0.016, 0.004, black, side * 0.755, 0.178, 1.70, MAT_TRIM);
    }

    // 7. Front Fascia
    add_box!(0.74, 0.12, 0.04, 0.012, black, 0.0, 0.662, -2.105, MAT_TRIM);
    for y_slat in [0.635_f32, 0.662, 0.690] {
        add_box!(0.72, 0.012, 0.045, 0.004, dark_gray, 0.0, y_slat, -2.108, MAT_TRIM);
    }
    add_box!(0.76, 0.022, 0.046, 0.008, metal, 0.0, 0.720, -2.106, MAT_CHROME);
    renault_badge!(0.0, 0.665, -2.126, 1.0, -0.08);

    add_box!(0.92, 0.13, 0.045, 0.014, black, 0.0, 0.315, -2.108, MAT_TRIM);
    add_box!(0.88, 0.016, 0.05, 0.004, dark_gray, 0.0, 0.335, -2.112, MAT_TRIM);
    add_box!(0.88, 0.016, 0.05, 0.004, dark_gray, 0.0, 0.295, -2.112, MAT_TRIM);

    add_box!(0.52, 0.115, 0.024, 0.006, black, 0.0, 0.415, -2.132, MAT_TRIM);
    add_box!(0.495, 0.094, 0.026, 0.004, plate_white, 0.0, 0.415, -2.134, MAT_TRIM);

    for side in [-1.0_f32, 1.0] {
        let ang = side * -0.25;
        let hl_z = front_z(0.57, 0.81) - 0.016;
        let mut h1 = box_mesh(0.355, 0.132, 0.020);
        h1.rotate_y(ang);
        add!(h1, dark_gray, side * 0.57, 0.654, hl_z + 0.008, MAT_TRIM);

        let mut r1 = cylinder_mesh(0.055, 0.042, 0.026, 18, 0.0, PI * 2.0);
        r1.rotate_x(PI * 0.5);
        r1.rotate_y(ang);
        add!(r1, metal, side * 0.49, 0.654, hl_z - 0.012, MAT_CHROME);

        let mut b1 = cylinder_mesh(0.030, 0.030, 0.030, 16, 0.0, PI * 2.0);
        b1.rotate_x(PI * 0.5);
        b1.rotate_y(ang);
        add!(b1, cream, side * 0.49, 0.654, hl_z - 0.015, MAT_HEADLIGHT);

        let mut r2 = cylinder_mesh(0.036, 0.024, 0.024, 16, 0.0, PI * 2.0);
        r2.rotate_x(PI * 0.5);
        r2.rotate_y(ang);
        add!(r2, metal, side * 0.59, 0.650, hl_z + 0.008, MAT_CHROME);

        let mut ind = box_mesh(0.072, 0.112, 0.026);
        ind.rotate_y(ang);
        add!(ind, amber, side * 0.69, 0.654, hl_z + 0.032, MAT_TRIM);

        let mut cov = box_mesh(0.36, 0.136, 0.010);
        cov.rotate_y(ang);
        lens.push(cov, 0xdde8f0, side * 0.57, 0.654, hl_z - 0.024, MAT_GLASS);

        let fog_z = front_z(0.64, 0.81) - 0.005;
        let mut f1 = cylinder_mesh(0.062, 0.062, 0.045, 18, 0.0, PI * 2.0);
        f1.rotate_x(PI * 0.5);
        f1.rotate_y(ang * 0.7);
        add!(f1, black, side * 0.64, 0.325, fog_z, MAT_TRIM);

        let mut f2 = cylinder_mesh(0.048, 0.048, 0.048, 18, 0.0, PI * 2.0);
        f2.rotate_x(PI * 0.5);
        f2.rotate_y(ang * 0.7);
        add!(f2, metal, side * 0.64, 0.325, fog_z - 0.004, MAT_CHROME);

        let mut f3 = cylinder_mesh(0.038, 0.038, 0.052, 16, 0.0, PI * 2.0);
        f3.rotate_x(PI * 0.5);
        f3.rotate_y(ang * 0.7);
        add!(f3, cream, side * 0.64, 0.325, fog_z - 0.006, MAT_HEADLIGHT);
    }

    // 8. Rear Fascia
    add_box!(0.010, 0.40, 0.016, 0.002, dark_gray, -0.58, 0.78, rear_z(0.58, 0.82) + 0.012, MAT_TRIM);
    add_box!(0.010, 0.40, 0.016, 0.002, dark_gray, 0.58, 0.78, rear_z(0.58, 0.82) + 0.012, MAT_TRIM);
    {
        let x_edge = side_x(1.94, 0.575);
        let seam_rows: Vec<Vec<[f32; 3]>> = [0.570_f32, 0.580]
            .into_iter()
            .map(|y| {
                (-8..=8)
                    .map(|i| {
                        let x = (i as f32 / 8.0) * 0.58;
                        let f = x.abs() / x_edge;
                        [x, y, rear_z(x, x_edge) + 0.016 * (1.0 - f * f)]
                    })
                    .collect()
            })
            .collect();
        add!(loft_grid(&seam_rows, true), dark_gray, 0.0, 0.0, 0.0, MAT_TRIM);
    }

    add_box!(0.58, 0.145, 0.026, 0.008, dark_gray, 0.0, 0.70, 2.118, MAT_TRIM);
    add_box!(0.53, 0.122, 0.028, 0.006, black, 0.0, 0.70, 2.122, MAT_TRIM);
    add_box!(0.505, 0.100, 0.030, 0.004, plate_white, 0.0, 0.70, 2.123, MAT_TRIM);
    add_box!(0.56, 0.032, 0.032, 0.008, black, 0.0, 0.782, 2.122, MAT_TRIM);
    let mut lock = cylinder_mesh(0.018, 0.018, 0.025, 14, 0.0, PI * 2.0);
    lock.rotate_x(PI * 0.5);
    add!(lock, metal, 0.0, 0.828, 2.122, MAT_CHROME);
    renault_badge!(0.0, 0.918, 2.124, 1.05, 0.05);
    add_box!(0.18, 0.020, 0.012, 0.003, dark_gray, -0.42, 0.64, 2.094, MAT_TRIM);

    let mut ex1 = cylinder_mesh(0.032, 0.032, 0.14, 16, 0.0, PI * 2.0);
    ex1.rotate_x(PI * 0.5);
    add!(ex1, metal, -0.50, 0.23, 1.98, MAT_CHROME);
    let mut ex2 = cylinder_mesh(0.023, 0.023, 0.145, 14, 0.0, PI * 2.0);
    ex2.rotate_x(PI * 0.5);
    add!(ex2, black, -0.50, 0.23, 1.985, MAT_TRIM);

    for side in [-1.0_f32, 1.0] {
        let ref_z = rear_z(0.62, 0.81) + 0.006;
        let mut rfl = box_mesh(0.16, 0.024, 0.024);
        rfl.rotate_y(side * 0.24);
        add!(rfl, 0xc41208, side * 0.62, 0.325, ref_z, MAT_TRIM);

        let tl_ang = side * 0.20;
        let tl_x = side * 0.725;
        let tl_z = rear_z(0.725, 0.81) + 0.002;
        macro_rules! tl_box {
            ($w:expr, $h:expr, $d:expr, $col:expr, $x:expr, $y:expr, $z:expr, $mat:expr) => {{
                let mut m = box_mesh($w, $h, $d);
                m.rotate_y(tl_ang);
                opaque.push(m, $col, $x, $y, $z, $mat);
            }};
        }
        tl_box!(0.175, 0.33, 0.055, black, tl_x, 0.845, tl_z, MAT_TRIM);
        tl_box!(0.154, 0.112, 0.052, 0xb50c06, tl_x, 0.942, tl_z + 0.014, MAT_LAMP);
        let mut tl_cyl = cylinder_mesh(0.038, 0.038, 0.056, 16, 0.0, PI * 2.0);
        tl_cyl.rotate_x(PI * 0.5);
        tl_cyl.rotate_y(tl_ang);
        add!(tl_cyl, 0xd81810, tl_x, 0.942, tl_z + 0.017, MAT_LAMP);
        tl_box!(0.154, 0.070, 0.052, amber, tl_x, 0.85, tl_z + 0.014, MAT_TRIM);
        tl_box!(0.076, 0.066, 0.052, 0xe8edf2, tl_x - side * 0.038, 0.78, tl_z + 0.014, MAT_REVERSE);
        tl_box!(0.076, 0.066, 0.052, 0xb50c06, tl_x + side * 0.038, 0.78, tl_z + 0.014, MAT_LAMP);
        tl_box!(0.154, 0.050, 0.052, 0xb50c06, tl_x, 0.715, tl_z + 0.014, MAT_LAMP);
    }

    // Front & Rear License Plate quads (5mm proud of backing boxes to prevent Z-fighting)
    let plate_vertices = vec![
        // Rear plate (+Z)
        PlateVertex { pos: [-0.2525, 0.647, 2.143], normal: [0.0, 0.0, 1.0], uv: [0.0, 1.0] },
        PlateVertex { pos: [0.2525, 0.647, 2.143], normal: [0.0, 0.0, 1.0], uv: [1.0, 1.0] },
        PlateVertex { pos: [0.2525, 0.753, 2.143], normal: [0.0, 0.0, 1.0], uv: [1.0, 0.0] },
        PlateVertex { pos: [-0.2525, 0.753, 2.143], normal: [0.0, 0.0, 1.0], uv: [0.0, 0.0] },
        // Front plate (-Z)
        PlateVertex { pos: [0.2475, 0.363, -2.152], normal: [0.0, 0.0, -1.0], uv: [0.0, 1.0] },
        PlateVertex { pos: [-0.2475, 0.363, -2.152], normal: [0.0, 0.0, -1.0], uv: [1.0, 1.0] },
        PlateVertex { pos: [-0.2475, 0.467, -2.152], normal: [0.0, 0.0, -1.0], uv: [1.0, 0.0] },
        PlateVertex { pos: [0.2475, 0.467, -2.152], normal: [0.0, 0.0, -1.0], uv: [0.0, 0.0] },
    ];
    let plate_indices = vec![0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7];

    // 9. Wheels
    let tire_profile = [
        Vec2::new(0.195, -0.095),
        Vec2::new(0.285, -0.098),
        Vec2::new(0.311, -0.078),
        Vec2::new(0.311, 0.078),
        Vec2::new(0.285, 0.098),
        Vec2::new(0.195, 0.095),
    ];
    let mut wheel_parts = Vec::with_capacity(4);
    let mut wheel_positions = [Vec3::ZERO; 4];
    let mut idx_w = 0;
    for side in [-1.0_f32, 1.0] {
        let mut wb = PartBuilder::new();
        let mut tire = lathe_mesh(&tire_profile, 28);
        tire.rotate_z(PI * 0.5);
        wb.push(tire, black, 0.0, 0.0, 0.0, MAT_TRIM);

        let mut disc = cylinder_mesh(0.15, 0.15, 0.02, 20, 0.0, PI * 2.0);
        disc.rotate_z(PI * 0.5);
        wb.push(disc, dark_gray, side * 0.03, 0.0, 0.0, MAT_TRIM);

        let mut rim_ring = torus_mesh(0.202, 0.016, 8, 28);
        rim_ring.rotate_y(PI * 0.5);
        wb.push(rim_ring, silver, side * 0.092, 0.0, 0.0, MAT_CHROME);

        for s in 0..8 {
            let a = s as f32 * PI * 2.0 / 8.0;
            let mut spoke = box_mesh(0.02, 0.38, 0.026);
            spoke.rotate_x(a);
            wb.push(spoke, silver, side * 0.086, 0.0, 0.0, MAT_CHROME);
        }

        let mut hub = cylinder_mesh(0.054, 0.054, 0.026, 16, 0.0, PI * 2.0);
        hub.rotate_z(PI * 0.5);
        wb.push(hub, silver, side * 0.092, 0.0, 0.0, MAT_CHROME);

        for l in 0..4 {
            let a = l as f32 * PI * 0.5;
            let mut lug = cylinder_mesh(0.008, 0.008, 0.028, 8, 0.0, PI * 2.0);
            lug.rotate_z(PI * 0.5);
            wb.push(
                lug,
                dark_gray,
                side * 0.096,
                a.sin() * 0.034,
                a.cos() * 0.034,
                MAT_TRIM,
            );
        }

        let built = wb.finish();
        for end in [-1.0_f32, 1.0] {
            wheel_positions[idx_w] = Vec3::new(side * 0.755, wheel_y, end * 1.315);
            wheel_parts.push(CarMeshPart {
                vertices: built.vertices.clone(),
                indices: built.indices.clone(),
            });
            idx_w += 1;
        }
    }

    CarGeometry {
        body_opaque: opaque.finish(),
        body_lens: lens.finish(),
        wheels: wheel_parts.try_into().ok().unwrap(),
        wheel_positions,
        plate_vertices,
        plate_indices,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::drive::{drive, drive_with_handbrake, start};

    #[test]
    fn steering_and_suspension_animate() {
        let geo = build_car_geometry();
        let mut model = CarModel::new(geo.wheel_positions);
        let mut car = start();
        for _ in 0..45 {
            drive(&mut car, 1.0 / 60.0, true, false, 1.0, &[]);
            model.update(1.0 / 60.0, &car, 0.0);
        }
        assert!(model.body_rot_z > 0.0);
        // Front wheels steer negative around Y for right turn; rear wheels stay 0.
        assert!(model.wheel_steer[0] < 0.0 && model.wheel_steer[2] < 0.0);
        assert_eq!(model.wheel_steer[1], 0.0);
        assert_eq!(model.wheel_steer[3], 0.0);
    }

    #[test]
    fn handbrake_locks_rear_wheels_only() {
        let geo = build_car_geometry();
        let mut model = CarModel::new(geo.wheel_positions);
        let mut car = start();
        car.speed = 20.0;
        drive_with_handbrake(&mut car, 1.0 / 60.0, true, false, 1.0, true, &[]);
        model.update(1.0 / 60.0, &car, 0.0);
        let rear_before = (model.wheel_spin[1], model.wheel_spin[3]);
        let front_before = (model.wheel_spin[0], model.wheel_spin[2]);

        for _ in 0..15 {
            drive_with_handbrake(&mut car, 1.0 / 60.0, true, false, 1.0, true, &[]);
            model.update(1.0 / 60.0, &car, 0.0);
        }
        assert_eq!(model.wheel_spin[1], rear_before.0);
        assert_eq!(model.wheel_spin[3], rear_before.1);
        assert_ne!(model.wheel_spin[0], front_before.0);
        assert_ne!(model.wheel_spin[2], front_before.1);
    }

    #[test]
    fn far_world_mvp_and_plate_clearance() {
        use glam::{DVec3, Vec4};

        let geo = build_car_geometry();
        let rear_z = geo
            .plate_vertices
            .iter()
            .filter(|v| v.pos[2] > 0.0)
            .map(|v| v.pos[2])
            .fold(f32::NEG_INFINITY, f32::max);
        assert!(rear_z >= 2.142, "rear plate Z too close to backing: {rear_z}");

        let model = CarModel::new(geo.wheel_positions);
        let proj = DMat4::perspective_rh(55.0_f64.to_radians(), 16.0 / 9.0, 0.1, 500.0);
        let eval_clip = |origin: DVec3| {
            let car_w = DMat4::from_translation(origin);
            let cam_w = DMat4::from_translation(origin + DVec3::new(0.0, 2.5, 7.5));
            let mvp = (proj * cam_w.inverse() * model.body_matrix_d(car_w)).as_mat4();
            mvp * Vec4::new(0.0, 0.44, rear_z, 1.0)
        };
        let near = eval_clip(DVec3::ZERO);
        let far = eval_clip(DVec3::new(12_000.0, 50.0, -12_000.0));
        let ndc_near = near.truncate() / near.w;
        let ndc_far = far.truncate() / far.w;
        assert!(
            (ndc_near - ndc_far).length() < 1e-4,
            "far NDC drifted: {ndc_near:?} vs {ndc_far:?}"
        );
    }
}
