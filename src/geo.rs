use glam::{Mat4, Vec2, Vec3};
use std::f32::consts::PI;

#[derive(Clone, Debug)]
pub struct MeshData {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub indices: Vec<u32>,
}

impl MeshData {
    pub fn transform(&mut self, mat: Mat4) {
        let normal_mat = mat.inverse().transpose();
        for p in &mut self.positions {
            *p = mat.transform_point3(Vec3::from(*p)).into();
        }
        for n in &mut self.normals {
            *n = normal_mat.transform_vector3(Vec3::from(*n)).normalize_or_zero().into();
        }
    }

    pub fn rotate_x(&mut self, a: f32) {
        self.transform(Mat4::from_rotation_x(a));
    }

    pub fn rotate_y(&mut self, a: f32) {
        self.transform(Mat4::from_rotation_y(a));
    }

    pub fn rotate_z(&mut self, a: f32) {
        self.transform(Mat4::from_rotation_z(a));
    }

    pub fn translate(&mut self, x: f32, y: f32, z: f32) {
        self.transform(Mat4::from_translation(Vec3::new(x, y, z)));
    }

    pub fn scale(&mut self, sx: f32, sy: f32, sz: f32) {
        self.transform(Mat4::from_scale(Vec3::new(sx, sy, sz)));
    }

    pub fn compute_vertex_normals(&mut self) {
        let mut accum = vec![Vec3::ZERO; self.positions.len()];
        for tri in self.indices.chunks_exact(3) {
            let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            let p0 = Vec3::from(self.positions[i0]);
            let p1 = Vec3::from(self.positions[i1]);
            let p2 = Vec3::from(self.positions[i2]);
            let n = (p1 - p0).cross(p2 - p0);
            accum[i0] += n;
            accum[i1] += n;
            accum[i2] += n;
        }
        self.normals = accum
            .into_iter()
            .map(|n| n.normalize_or(Vec3::Y).into())
            .collect();
    }
}

pub fn color_rgb(hex: u32) -> [f32; 3] {
    // Convert sRGB hex literal to linear space matching Three.js Color(hex).
    let srgb_to_lin = |c: u32| -> f32 {
        let s = (c & 0xff) as f32 / 255.0;
        if s <= 0.04045 {
            s / 12.92
        } else {
            ((s + 0.055) / 1.055).powf(2.4)
        }
    };
    [srgb_to_lin(hex >> 16), srgb_to_lin(hex >> 8), srgb_to_lin(hex)]
}

pub fn box_mesh(w: f32, h: f32, d: f32) -> MeshData {
    let hx = w * 0.5;
    let hy = h * 0.5;
    let hz = d * 0.5;
    let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
        ([1.0, 0.0, 0.0], [[hx, -hy, hz], [hx, -hy, -hz], [hx, hy, -hz], [hx, hy, hz]]),
        ([-1.0, 0.0, 0.0], [[-hx, -hy, -hz], [-hx, -hy, hz], [-hx, hy, hz], [-hx, hy, -hz]]),
        ([0.0, 1.0, 0.0], [[-hx, hy, hz], [hx, hy, hz], [hx, hy, -hz], [-hx, hy, -hz]]),
        ([0.0, -1.0, 0.0], [[-hx, -hy, -hz], [hx, -hy, -hz], [hx, -hy, hz], [-hx, -hy, hz]]),
        ([0.0, 0.0, 1.0], [[-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz]]),
        ([0.0, 0.0, -1.0], [[hx, -hy, -hz], [-hx, -hy, -hz], [-hx, hy, -hz], [hx, hy, -hz]]),
    ];
    let mut positions = Vec::with_capacity(24);
    let mut normals = Vec::with_capacity(24);
    let mut indices = Vec::with_capacity(36);
    for (n, verts) in faces {
        let base = positions.len() as u32;
        for v in verts {
            positions.push(v);
            normals.push(n);
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    MeshData {
        positions,
        normals,
        indices,
    }
}

pub fn rounded_box_mesh(w: f32, h: f32, d: f32, radius: f32) -> MeshData {
    let r = radius.min(w * 0.49).min(h * 0.49).min(d * 0.49);
    if r <= 1e-5 {
        return box_mesh(w, h, d);
    }
    // Normalized cube subdivided slightly and inflated on corners, matching Three.js RoundedBoxGeometry(segments=1).
    let ix = w * 0.5 - r;
    let iy = h * 0.5 - r;
    let iz = d * 0.5 - r;
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut indices = Vec::new();

    // Build a 3-segment-per-axis face grid (0, r-zone, flat-zone, r-zone) for each of 6 faces.
    let vals_x = [-w * 0.5, -ix, ix, w * 0.5];
    let vals_y = [-h * 0.5, -iy, iy, h * 0.5];
    let vals_z = [-d * 0.5, -iz, iz, d * 0.5];

    let project = |p: Vec3| -> (Vec3, Vec3) {
        let clamped = Vec3::new(
            p.x.clamp(-ix, ix),
            p.y.clamp(-iy, iy),
            p.z.clamp(-iz, iz),
        );
        let dir = (p - clamped).normalize_or(Vec3::Y);
        (clamped + dir * r, dir)
    };

    let mut emit_face = |grid: [[Vec3; 4]; 4]| {
        let base = positions.len() as u32;
        for row in grid {
            for p in row {
                let (pos, norm) = project(p);
                positions.push(pos.into());
                normals.push(norm.into());
            }
        }
        for r_i in 0..3u32 {
            for c_i in 0..3u32 {
                let a = base + r_i * 4 + c_i;
                let b = a + 1;
                let c = a + 4;
                let d_i = c + 1;
                indices.extend_from_slice(&[a, b, d_i, a, d_i, c]);
            }
        }
    };

    let mut gx = [[Vec3::ZERO; 4]; 4];
    let mut gy = [[Vec3::ZERO; 4]; 4];
    let mut gz = [[Vec3::ZERO; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            // +Z and -Z
            gz[i][j] = Vec3::new(vals_x[j], vals_y[i], vals_z[3]);
            // +X and -X
            gx[i][j] = Vec3::new(vals_x[3], vals_y[i], vals_z[3 - j]);
            // +Y and -Y
            gy[i][j] = Vec3::new(vals_x[j], vals_y[3], vals_z[3 - i]);
        }
    }
    emit_face(gz);
    for i in 0..4 {
        for j in 0..4 {
            gz[i][j] = Vec3::new(vals_x[3 - j], vals_y[i], vals_z[0]);
        }
    }
    emit_face(gz);
    emit_face(gx);
    for i in 0..4 {
        for j in 0..4 {
            gx[i][j] = Vec3::new(vals_x[0], vals_y[i], vals_z[j]);
        }
    }
    emit_face(gx);
    emit_face(gy);
    for i in 0..4 {
        for j in 0..4 {
            gy[i][j] = Vec3::new(vals_x[j], vals_y[0], vals_z[i]);
        }
    }
    emit_face(gy);

    MeshData {
        positions,
        normals,
        indices,
    }
}

pub fn sphere_mesh(radius: f32, w_seg: usize, h_seg: usize) -> MeshData {
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut indices = Vec::new();
    for iy in 0..=h_seg {
        let v = iy as f32 / h_seg as f32;
        let phi = v * PI;
        for ix in 0..=w_seg {
            let u = ix as f32 / w_seg as f32;
            let theta = u * 2.0 * PI;
            let n = Vec3::new(
                -theta.cos() * phi.sin(),
                phi.cos(),
                theta.sin() * phi.sin(),
            );
            positions.push((n * radius).into());
            normals.push(n.into());
        }
    }
    let stride = (w_seg + 1) as u32;
    for iy in 0..h_seg as u32 {
        for ix in 0..w_seg as u32 {
            let a = iy * stride + ix + 1;
            let b = iy * stride + ix;
            let c = (iy + 1) * stride + ix;
            let d = (iy + 1) * stride + ix + 1;
            if iy != 0 {
                indices.extend_from_slice(&[a, b, d]);
            }
            if iy != (h_seg as u32 - 1) {
                indices.extend_from_slice(&[b, c, d]);
            }
        }
    }
    MeshData {
        positions,
        normals,
        indices,
    }
}

pub fn cylinder_mesh(
    rt: f32,
    rb: f32,
    height: f32,
    seg: usize,
    theta_start: f32,
    theta_len: f32,
) -> MeshData {
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut indices = Vec::new();
    let half_h = height * 0.5;
    let slope = (rb - rt) / height;

    for y_idx in 0..=1 {
        let v = y_idx as f32;
        let y = if y_idx == 0 { half_h } else { -half_h };
        let r = if y_idx == 0 { rt } else { rb };
        for x_idx in 0..=seg {
            let u = x_idx as f32 / seg as f32;
            let theta = theta_start + u * theta_len;
            let (s, c) = theta.sin_cos();
            positions.push([r * s, y, r * c]);
            normals.push(Vec3::new(s, slope, c).normalize().into());
            let _ = v;
        }
    }
    let stride = (seg + 1) as u32;
    for x_idx in 0..seg as u32 {
        let a = x_idx;
        let b = stride + x_idx;
        let c = stride + x_idx + 1;
        let d = x_idx + 1;
        indices.extend_from_slice(&[a, b, d, b, c, d]);
    }

    // Caps
    for (top, r, y, ny) in [(true, rt, half_h, 1.0_f32), (false, rb, -half_h, -1.0_f32)] {
        if r <= 1e-6 {
            continue;
        }
        let center = positions.len() as u32;
        positions.push([0.0, y, 0.0]);
        normals.push([0.0, ny, 0.0]);
        let start = positions.len() as u32;
        for x_idx in 0..=seg {
            let theta = theta_start + (x_idx as f32 / seg as f32) * theta_len;
            let (s, c) = theta.sin_cos();
            positions.push([r * s, y, r * c]);
            normals.push([0.0, ny, 0.0]);
        }
        for x_idx in 0..seg as u32 {
            let i0 = start + x_idx;
            let i1 = start + x_idx + 1;
            if top {
                indices.extend_from_slice(&[i0, i1, center]);
            } else {
                indices.extend_from_slice(&[i1, i0, center]);
            }
        }
    }

    MeshData {
        positions,
        normals,
        indices,
    }
}

pub fn torus_mesh(radius: f32, tube: f32, rad_seg: usize, tub_seg: usize) -> MeshData {
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut indices = Vec::new();
    for j in 0..=rad_seg {
        let v = (j as f32 / rad_seg as f32) * 2.0 * PI;
        for i in 0..=tub_seg {
            let u = (i as f32 / tub_seg as f32) * 2.0 * PI;
            let c = radius + tube * v.cos();
            let pos = Vec3::new(c * u.cos(), c * u.sin(), tube * v.sin());
            let center = Vec3::new(radius * u.cos(), radius * u.sin(), 0.0);
            let n = (pos - center).normalize();
            positions.push(pos.into());
            normals.push(n.into());
        }
    }
    let stride = (tub_seg + 1) as u32;
    for j in 1..=rad_seg as u32 {
        for i in 1..=tub_seg as u32 {
            let a = stride * j + i - 1;
            let b = stride * (j - 1) + i - 1;
            let c = stride * (j - 1) + i;
            let d = stride * j + i;
            indices.extend_from_slice(&[a, b, d, b, c, d]);
        }
    }
    MeshData {
        positions,
        normals,
        indices,
    }
}

pub fn lathe_mesh(points: &[Vec2], segments: usize) -> MeshData {
    let mut positions = Vec::new();
    let mut indices = Vec::new();
    for i in 0..=segments {
        let phi = (i as f32 / segments as f32) * 2.0 * PI;
        let (s, c) = phi.sin_cos();
        for p in points {
            positions.push([p.x * s, p.y, p.x * c]);
        }
    }
    let stride = points.len() as u32;
    for i in 0..segments as u32 {
        for j in 0..(points.len() as u32 - 1) {
            let base = j + stride * i;
            let a = base;
            let b = base + stride;
            let c = base + stride + 1;
            let d = base + 1;
            indices.extend_from_slice(&[a, b, d, b, c, d]);
        }
    }
    let mut m = MeshData {
        positions,
        normals: Vec::new(),
        indices,
    };
    m.compute_vertex_normals();
    m
}

pub fn loft_grid(grid: &[Vec<[f32; 3]>], flip: bool) -> MeshData {
    let rows = grid.len();
    let cols = grid[0].len();
    let mut positions = Vec::with_capacity(rows * cols);
    for row in grid {
        positions.extend_from_slice(row);
    }
    let mut indices = Vec::with_capacity((rows - 1) * (cols - 1) * 6);
    for r in 0..rows - 1 {
        for c in 0..cols - 1 {
            let a = (r * cols + c) as u32;
            let b = a + 1;
            let d = ((r + 1) * cols + c) as u32;
            let e = d + 1;
            if flip {
                indices.extend_from_slice(&[a, d, b, b, d, e]);
            } else {
                indices.extend_from_slice(&[a, b, d, b, e, d]);
            }
        }
    }
    let mut m = MeshData {
        positions,
        normals: Vec::new(),
        indices,
    };
    m.compute_vertex_normals();
    m
}

pub fn quad_panel(p0: [f32; 3], p1: [f32; 3], p2: [f32; 3], p3: [f32; 3], thickness: f32) -> MeshData {
    let a = Vec3::from(p0);
    let b = Vec3::from(p1);
    let c = Vec3::from(p2);
    let d = Vec3::from(p3);
    let n = (b - a).cross(d - a).normalize_or(Vec3::Y);
    let off = n * (thickness * 0.5);
    let f = [a + off, b + off, c + off, d + off];
    let r = [a - off, b - off, c - off, d - off];

    let mut positions = Vec::with_capacity(36);
    let mut push_tri = |v0: Vec3, v1: Vec3, v2: Vec3| {
        positions.push(v0.into());
        positions.push(v1.into());
        positions.push(v2.into());
    };
    push_tri(f[0], f[1], f[2]);
    push_tri(f[0], f[2], f[3]);
    push_tri(r[0], r[2], r[1]);
    push_tri(r[0], r[3], r[2]);
    for i in 0..4 {
        let j = (i + 1) % 4;
        push_tri(f[i], r[i], r[j]);
        push_tri(f[i], r[j], f[j]);
    }
    let indices: Vec<u32> = (0..positions.len() as u32).collect();
    let mut m = MeshData {
        positions,
        normals: Vec::new(),
        indices,
    };
    m.compute_vertex_normals();
    m
}
