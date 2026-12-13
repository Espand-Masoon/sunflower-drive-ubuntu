use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use std::f32::consts::TAU;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct FlowerVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub color: [f32; 3],
    pub veins: [f32; 2],
    pub bend: f32,
}

pub struct FlowerMesh {
    pub vertices: Vec<FlowerVertex>,
    pub indices: Vec<u32>,
}

#[inline]
fn srgb_hex(hex: u32) -> [f32; 3] {
    let f = |c: u32| -> f32 {
        let s = (c & 0xff) as f32 / 255.0;
        if s <= 0.04045 {
            s / 12.92
        } else {
            ((s + 0.055) / 1.055).powf(2.4)
        }
    };
    [f(hex >> 16), f(hex >> 8), f(hex)]
}

struct FlowerBuilder {
    positions: Vec<[f32; 3]>,
    colors: Vec<[f32; 3]>,
    veins: Vec<[f32; 2]>,
    indices: Vec<u32>,
}

impl FlowerBuilder {
    fn new() -> Self {
        Self {
            positions: Vec::with_capacity(600),
            colors: Vec::with_capacity(600),
            veins: Vec::with_capacity(600),
            indices: Vec::with_capacity(1800),
        }
    }

    fn point(&mut self, x: f32, y: f32, z: f32, color: u32, u: f32, v: f32) -> u32 {
        let idx = self.positions.len() as u32;
        self.positions.push([x, y, z]);
        self.veins.push([u, v]);
        self.colors.push(srgb_hex(color));
        idx
    }

    fn head(&mut self, angle: f32, r: f32, w: f32, d: f32, color: u32) -> u32 {
        let tilt = 0.24_f32;
        let (s, c) = tilt.sin_cos();
        let up = angle.sin() * r + angle.cos() * w;
        self.point(
            angle.cos() * r - angle.sin() * w,
            1.48 + c * up + s * d,
            0.117 - s * up + c * d,
            color,
            -r,
            w,
        )
    }

    fn join(&mut self, a: u32, b: u32, count: u32) {
        for i in 0..count {
            let j = (i + 1) % count;
            self.indices
                .extend_from_slice(&[a + i, b + i, b + j, a + i, b + j, a + j]);
        }
    }
}

pub fn build_flower_geometry() -> FlowerMesh {
    let mut fb = FlowerBuilder::new();

    let mut stalk: Option<u32> = None;
    for i in 0..=8 {
        let t = i as f32 / 8.0;
        let r = 0.022 - 0.009 * t;
        let x = 0.044 * (t * TAU).sin();
        let y = t * 1.47;
        let z = 0.065 * t.powi(9);
        let ring = fb.positions.len() as u32;
        for j in 0..6 {
            let a = j as f32 * TAU / 6.0;
            let col = if j % 2 != 0 { 0x7d992b } else { 0x57791c };
            fb.point(x + r * a.cos(), y, z + r * a.sin(), col, 0.0, 0.0);
        }
        if let Some(prev) = stalk {
            fb.join(prev, ring, 6);
        }
        stalk = Some(ring);
        if i == 0 || i == 8 {
            continue;
        }

        let a = i as f32 * 2.4;
        let size = 1.15 - 0.55 * t;
        macro_rules! leaf {
            ($d:expr, $w:expr, $h:expr, $color:expr) => {
                fb.point(
                    x + size * (a.cos() * $d - a.sin() * $w),
                    y + size * $h,
                    z + size * (a.sin() * $d + a.cos() * $w),
                    $color,
                    $d,
                    $w,
                )
            };
        }
        let root = leaf!(0.0, 0.0, 0.0, 0x44611a);
        let base = leaf!(0.12, 0.0, 0.067, 0x839d2c);
        let vein = leaf!(0.26, 0.0, 0.065, 0x9cae33);
        let tip = leaf!(0.456, 0.0, -0.116, 0x557820);
        for sign in [-1.0_f32, 1.0] {
            let neck = leaf!(0.09, 0.014 * sign, 0.044, 0x456b18);
            let lobe = leaf!(0.106, 0.092 * sign, 0.018, 0x244e1e);
            let edge = leaf!(0.253, 0.119 * sign, -0.023, 0x407924);
            let taper = leaf!(0.37, 0.067 * sign, -0.069, 0x35651a);
            let mut faces = [
                root, base, neck, neck, base, lobe, lobe, base, vein, lobe, vein, edge, edge,
                vein, taper, taper, vein, tip,
            ];
            if sign > 0.0 {
                faces.reverse();
            }
            fb.indices.extend_from_slice(&faces);
        }
    }

    let center = fb.head(0.0, 0.0, 0.0, 0.057, 0x492010);
    let mut last: Option<u32> = None;
    for (radius, depth, dark, light) in [
        (0.077, 0.049, 0x361517, 0x6f3114),
        (0.119, 0.036, 0x662810, 0x924208),
        (0.15, 0.016, 0xb14b09, 0xff950b),
        (0.138, -0.023, 0x426317, 0x89a626),
    ] {
        let ring = fb.positions.len() as u32;
        for i in 0..24u32 {
            fb.head(
                TAU * i as f32 / 24.0,
                radius,
                0.0,
                depth,
                if i % 2 != 0 { dark } else { light },
            );
            if last.is_none() {
                fb.indices
                    .extend_from_slice(&[center, ring + i, ring + (i + 1) % 24]);
            }
        }
        if let Some(prev) = last {
            fb.join(prev, ring, 24);
        }
        last = Some(ring);
    }

    let last_ring = last.unwrap();
    let back = fb.head(0.0, 0.0, 0.0, -0.064, 0x345421);
    for i in 0..24u32 {
        fb.indices
            .extend_from_slice(&[back, last_ring + (i + 1) % 24, last_ring + i]);
        let a = TAU * i as f32 / 24.0;
        let tip = fb.head(a + 0.045, 0.19, 0.0, -0.05, 0x548321);
        fb.indices
            .extend_from_slice(&[last_ring + i, tip, last_ring + (i + 1) % 24]);
    }

    for i in 0..80 {
        let i_f = i as f32;
        let a = i_f * 2.4;
        let r = 0.127 * ((i_f + 0.5) / 80.0).sqrt();
        let z = 0.059 - 1.74 * r * r;
        let v0 = fb.head(a, r - 0.008, -0.006, z, 0x462113);
        let v1 = fb.head(a, r + 0.008, 0.0, z, 0x592516);
        let v2 = fb.head(
            a,
            r - 0.006,
            0.007,
            z + 0.005,
            if r > 0.09 { 0xffb52c } else { 0xb25b13 },
        );
        fb.indices.extend_from_slice(&[v0, v1, v2]);
    }

    for i in 0..40 {
        let i_f = i as f32;
        let a = i_f * TAU / 40.0 + 0.019 * (i_f * 7.0).sin();
        let d = (if i % 2 != 0 { 0.009 } else { -0.035 }) + 0.016 * (i_f * 2.4).sin();
        let r = 0.309 + 0.018 * (i_f * 3.7).sin();
        let root = fb.head(a, 0.118, 0.0, -0.004, 0xff7705);
        let fold = fb.head(a, 0.211, 0.0, d - 0.012, 0xffb307);
        let end = fb.head(a, 0.273, 0.008, d + 0.006, 0xffd219);
        let tip = fb.head(a, r, 0.012 * i_f.cos(), d + 0.023 * i_f.sin(), 0xffed57);
        for sign in [-1.0_f32, 1.0] {
            let wide = fb.head(
                a,
                0.198,
                0.036 * sign,
                d + 0.008,
                if i % 2 != 0 { 0xffd516 } else { 0xfa9b01 },
            );
            let narrow = fb.head(
                a,
                0.267,
                0.027 * sign + 0.006,
                d + 0.013,
                if i % 2 != 0 { 0xffed51 } else { 0xffc509 },
            );
            let mut faces = [
                root, fold, wide, wide, fold, narrow, fold, end, narrow, narrow, end, tip,
            ];
            if sign < 0.0 {
                faces.reverse();
            }
            fb.indices.extend_from_slice(&faces);
        }
    }

    let mut top = 0.001_f32;
    for p in &fb.positions {
        top = top.max(p[1]);
    }

    let mut norm_acc = vec![Vec3::ZERO; fb.positions.len()];
    for tri in fb.indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let p0 = Vec3::from(fb.positions[i0]);
        let p1 = Vec3::from(fb.positions[i1]);
        let p2 = Vec3::from(fb.positions[i2]);
        let n = (p1 - p0).cross(p2 - p0);
        norm_acc[i0] += n;
        norm_acc[i1] += n;
        norm_acc[i2] += n;
    }

    let vertices = (0..fb.positions.len())
        .map(|i| FlowerVertex {
            pos: fb.positions[i],
            normal: norm_acc[i].normalize_or(Vec3::Y).into(),
            color: fb.colors[i],
            veins: fb.veins[i],
            bend: fb.positions[i][1] / top,
        })
        .collect();

    FlowerMesh {
        vertices,
        indices: fb.indices,
    }
}
