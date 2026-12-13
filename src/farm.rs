use crate::drive::ObstacleBox;
use crate::geo::{
    box_mesh, color_rgb, cylinder_mesh, sphere_mesh, torus_mesh, MeshData,
};
use crate::world::{height, road_distance, road_s, road_x};
use bytemuck::{Pod, Zeroable};
use glam::{EulerRot, Mat4, Vec3};
use std::collections::{HashMap, VecDeque};
use std::f32::consts::PI;

pub const TILE_SIZE: f32 = 32.0;
pub const TILE_RADIUS: i32 = 4;
pub const DETAIL_RADIUS: f32 = 14.0;
pub const MAX_NEAR_FLOWERS: usize = 2100;
pub const MAX_PETALS: usize = 96;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct TerrainVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct StructureVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub color: [f32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct FoliageCardVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct CypressVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    pub color: [f32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct InstanceData {
    pub model: [[f32; 4]; 4],
    pub color: [f32; 4],
}

#[derive(Clone, Copy)]
pub struct BloomPoint {
    pub x: f32,
    pub y: f32,
    pub s: f32,
    pub scale: f32,
    pub yaw: f32,
    pub light: f32,
}

pub struct TileCpu {
    pub i: i32,
    pub j: i32,
    pub terrain_verts: Vec<TerrainVertex>,
    pub terrain_indices: Vec<u32>,
    pub struct_verts: Vec<StructureVertex>,
    pub struct_indices: Vec<u32>,
    pub rotor_verts: Vec<StructureVertex>,
    pub rotor_indices: Vec<u32>,
    pub rotor_pos: Option<Vec3>,
    pub cypress_instances: Vec<InstanceData>,
    pub card_instances: Vec<InstanceData>,
    pub grass_instances: Vec<InstanceData>,
    pub blocks: Vec<ObstacleBox>,
    pub blooms: Vec<BloomPoint>,
}

struct TileRng(u32);

impl TileRng {
    fn new(i: i32, j: i32) -> Self {
        let s = (i.wrapping_mul(73856093) ^ j.wrapping_mul(19349663) ^ 1135) as u32;
        Self(s)
    }
    fn f(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
        self.0 as f32 / 4294967296.0
    }
}

pub fn build_cypress_mesh() -> (Vec<CypressVertex>, Vec<u32>) {
    let mut rng = TileRng(918273);
    let mut verts = Vec::new();
    let mut indices = Vec::new();
    for j in 0..84 {
        let jf = j as f32;
        let a = jf * 2.4;
        let t = jf / 84.0;
        let size = 1.0 - 0.6 * t;
        let h = 2.0 + rng.f() * 1.7 - t * 0.85;
        let col_scalar = 0.65 + t * 0.38 + rng.f() * 0.39;
        let color = [col_scalar, col_scalar, col_scalar];

        // Plane(size*2.35, h, 1, 2) translated (0, h*0.5, 0)
        let w = size * 2.35;
        let rx = 0.07 + rng.f() * 0.28;
        let mut mat = Mat4::from_translation(Vec3::new(
            a.sin() * size * 0.6,
            -0.3 + t * 8.6,
            a.cos() * size * 0.6,
        )) * Mat4::from_rotation_y(a)
            * Mat4::from_rotation_x(rx);
        let normal_mat = mat.inverse().transpose();
        let base = verts.len() as u32;

        for row in 0..=2 {
            let v = row as f32 / 2.0;
            let py = v * h;
            for col in 0..=1 {
                let u = col as f32;
                let px = (u - 0.5) * w;
                let p = mat.transform_point3(Vec3::new(px, py, 0.0));
                let n = normal_mat.transform_vector3(Vec3::Z).normalize_or(Vec3::Z);
                verts.push(CypressVertex {
                    pos: p.into(),
                    normal: n.into(),
                    uv: [u, v],
                    color,
                });
            }
        }
        for row in 0..2u32 {
            let a_i = base + row * 2;
            let b_i = a_i + 1;
            let c_i = a_i + 2;
            let d_i = a_i + 3;
            indices.extend_from_slice(&[a_i, c_i, b_i, b_i, c_i, d_i]);
        }
        let _ = &mut mat;
    }
    (verts, indices)
}

pub fn build_card_mesh() -> (Vec<FoliageCardVertex>, Vec<u32>) {
    // PlaneGeometry(1, 2, 1, 2).translate(0, 1, 0)
    let mut verts = Vec::with_capacity(6);
    for row in 0..=2 {
        let v = row as f32 / 2.0;
        let y = v * 2.0;
        for col in 0..=1 {
            let u = col as f32;
            verts.push(FoliageCardVertex {
                pos: [u - 0.5, y, 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: [u, v],
            });
        }
    }
    let indices = vec![0, 2, 1, 1, 2, 3, 2, 4, 3, 3, 4, 5];
    (verts, indices)
}

pub fn build_tuft_mesh() -> (Vec<FoliageCardVertex>, Vec<u32>) {
    // PlaneGeometry(1.45, 0.53).translate(0, 0.265, 0)
    let verts = vec![
        FoliageCardVertex { pos: [-0.725, 0.0, 0.0], normal: [0.0, 0.0, 1.0], uv: [0.0, 0.0] },
        FoliageCardVertex { pos: [0.725, 0.0, 0.0], normal: [0.0, 0.0, 1.0], uv: [1.0, 0.0] },
        FoliageCardVertex { pos: [-0.725, 0.53, 0.0], normal: [0.0, 0.0, 1.0], uv: [0.0, 1.0] },
        FoliageCardVertex { pos: [0.725, 0.53, 0.0], normal: [0.0, 0.0, 1.0], uv: [1.0, 1.0] },
    ];
    let indices = vec![0, 2, 1, 1, 2, 3];
    (verts, indices)
}

pub fn build_petal_mesh() -> (Vec<StructureVertex>, Vec<u32>) {
    let mut m = sphere_mesh(1.0, 6, 4);
    m.scale(0.077, 0.024, 0.008);
    let col = color_rgb(0xffd534);
    let verts = (0..m.positions.len())
        .map(|i| StructureVertex {
            pos: m.positions[i],
            normal: m.normals[i],
            color: col,
        })
        .collect();
    (verts, m.indices)
}

fn push_struct(
    verts: &mut Vec<StructureVertex>,
    indices: &mut Vec<u32>,
    mut mesh: MeshData,
    hex: u32,
    x: f32,
    y: f32,
    z: f32,
    rx: f32,
    ry: f32,
    rz: f32,
) {
    if rx != 0.0 {
        mesh.rotate_x(rx);
    }
    if ry != 0.0 {
        mesh.rotate_y(ry);
    }
    if rz != 0.0 {
        mesh.rotate_z(rz);
    }
    if x != 0.0 || y != 0.0 || z != 0.0 {
        mesh.translate(x, y, z);
    }
    let col = color_rgb(hex);
    let base = verts.len() as u32;
    for i in 0..mesh.positions.len() {
        verts.push(StructureVertex {
            pos: mesh.positions[i],
            normal: mesh.normals[i],
            color: col,
        });
    }
    for idx in mesh.indices {
        indices.push(base + idx);
    }
}

pub fn build_tile_cpu(i: i32, j: i32) -> TileCpu {
    let x0 = i as f32 * TILE_SIZE;
    let s0 = j as f32 * TILE_SIZE;
    let mut rng = TileRng::new(i, j);

    // 1. Terrain 33x33 grid
    let segs = 32usize;
    let stride = segs + 1;
    let mut positions = Vec::with_capacity(stride * stride);
    let mut uvs = Vec::with_capacity(stride * stride);
    for iy in 0..stride {
        let local_s = iy as f32 - TILE_SIZE * 0.5;
        let s = (s0 + local_s) as f64;
        for ix in 0..stride {
            let local_x = ix as f32 - TILE_SIZE * 0.5;
            let x = (x0 + local_x) as f64;
            positions.push([x as f32, height(x, s) as f32, -s as f32]);
            uvs.push([(x - road_x(s)) as f32, (s - road_s(x)) as f32]);
        }
    }
    let mut terrain_indices = Vec::with_capacity(segs * segs * 6);
    for iy in 0..segs as u32 {
        for ix in 0..segs as u32 {
            let a = iy * stride as u32 + ix;
            let b = a + 1;
            let c = a + stride as u32;
            let d = c + 1;
            // Winding matches Three.js PlaneGeometry placed in XZ after position override:
            // note in PlaneGeometry (row 0 = top +Y, row N = bottom -Y). Here iy=0 is -s/2 -> +Z, iy=32 is +s/2 -> -Z.
            // Face normal should point +Y: (b - a) = +X, (c - a) = -Z, (+X) x (-Z) = +Y!
            terrain_indices.extend_from_slice(&[a, b, c, b, d, c]);
        }
    }
    let mut norm_acc = vec![Vec3::ZERO; positions.len()];
    for tri in terrain_indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let p0 = Vec3::from(positions[i0]);
        let p1 = Vec3::from(positions[i1]);
        let p2 = Vec3::from(positions[i2]);
        let n = (p1 - p0).cross(p2 - p0);
        norm_acc[i0] += n;
        norm_acc[i1] += n;
        norm_acc[i2] += n;
    }
    let terrain_verts = (0..positions.len())
        .map(|k| TerrainVertex {
            pos: positions[k],
            normal: norm_acc[k].normalize_or(Vec3::Y).into(),
            uv: uvs[k],
        })
        .collect();

    // 2. Scenery / Structures
    let mut struct_verts = Vec::new();
    let mut struct_indices = Vec::new();
    let mut rotor_verts = Vec::new();
    let mut rotor_indices = Vec::new();
    let mut rotor_pos = None;
    let mut blocks = Vec::new();

    let mut bx = x0 + rng.f() * 14.0 - 7.0;
    let mut bs = s0 + rng.f() * 14.0 - 7.0;
    let mut kind = (rng.f() * 4.0).floor() as i32;
    if i == 0 && j == 1 {
        bx = 13.0;
        bs = 44.0;
        kind = 1;
    }
    if i == 0 && j == 3 {
        bx = -12.0;
        bs = 90.0;
        kind = 2;
    }

    if (i == 0 && (j == 1 || j == 3))
        || (rng.f() < 0.32 && road_distance(bx as f64, bs as f64) > 12.0)
    {
        let wood = 0x874624;
        let trim = 0xffdc92;
        let roof = 0xae321d;
        let dark = 0x382738;
        let y = height(bx as f64, bs as f64) as f32 - 0.55;

        if kind == 1 {
            push_struct(
                &mut struct_verts,
                &mut struct_indices,
                cylinder_mesh(1.84, 3.05, 9.0, 16, 0.0, PI * 2.0),
                0xffe6ac,
                bx,
                y + 4.5,
                -bs,
                0.0,
                0.0,
                0.0,
            );
            push_struct(
                &mut struct_verts,
                &mut struct_indices,
                cylinder_mesh(0.001, 2.4, 3.1, 16, 0.0, PI * 2.0),
                roof,
                bx,
                y + 10.5,
                -bs,
                0.0,
                0.0,
                0.0,
            );
            push_struct(
                &mut struct_verts,
                &mut struct_indices,
                box_mesh(1.35, 2.7, 0.45),
                wood,
                bx,
                y + 1.55,
                -bs + 2.85,
                0.0,
                0.0,
                0.0,
            );
            push_struct(
                &mut struct_verts,
                &mut struct_indices,
                box_mesh(0.82, 1.25, 0.25),
                0x235065,
                bx,
                y + 5.0,
                -bs + 2.45,
                0.0,
                0.0,
                0.0,
            );
            push_struct(
                &mut struct_verts,
                &mut struct_indices,
                box_mesh(0.07, 1.28, 0.08),
                wood,
                bx,
                y + 5.0,
                -bs + 2.59,
                0.0,
                0.0,
                0.0,
            );
            push_struct(
                &mut struct_verts,
                &mut struct_indices,
                box_mesh(0.85, 0.07, 0.08),
                wood,
                bx,
                y + 5.0,
                -bs + 2.59,
                0.0,
                0.0,
                0.0,
            );
            for k in 0..18 {
                let a = k as f32 * PI / 9.0;
                push_struct(
                    &mut struct_verts,
                    &mut struct_indices,
                    box_mesh(0.09, 1.0, 0.09),
                    wood,
                    bx + a.sin() * 2.98,
                    y + 4.14,
                    -bs + a.cos() * 2.98,
                    0.0,
                    0.0,
                    0.0,
                );
            }
            push_struct(
                &mut struct_verts,
                &mut struct_indices,
                torus_mesh(2.98, 0.063, 5, 36),
                wood,
                bx,
                y + 4.61,
                -bs,
                PI * 0.5,
                0.0,
                0.0,
            );
            push_struct(
                &mut struct_verts,
                &mut struct_indices,
                cylinder_mesh(3.12, 3.12, 0.17, 24, 0.0, PI * 2.0),
                wood,
                bx,
                y + 3.65,
                -bs,
                0.0,
                0.0,
                0.0,
            );
            for h in [3.65_f32, 8.85] {
                push_struct(
                    &mut struct_verts,
                    &mut struct_indices,
                    cylinder_mesh(3.0 - h * 0.12, 3.1 - h * 0.12, 0.21, 16, 0.0, PI * 2.0),
                    wood,
                    bx,
                    y + h,
                    -bs,
                    0.0,
                    0.0,
                    0.0,
                );
            }
            for s in 0..4 {
                let a = s as f32 * PI * 0.5;
                push_struct(
                    &mut rotor_verts,
                    &mut rotor_indices,
                    box_mesh(0.2, 6.8, 0.22),
                    wood,
                    -a.sin() * 3.4,
                    a.cos() * 3.4,
                    0.0,
                    0.0,
                    0.0,
                    a,
                );
                push_struct(
                    &mut rotor_verts,
                    &mut rotor_indices,
                    box_mesh(1.12, 4.42, 0.09),
                    trim,
                    -a.sin() * 4.65 + 0.65 * a.cos(),
                    a.cos() * 4.65 + 0.65 * a.sin(),
                    0.0,
                    0.0,
                    0.0,
                    a,
                );
                push_struct(
                    &mut rotor_verts,
                    &mut rotor_indices,
                    box_mesh(0.085, 4.47, 0.12),
                    wood,
                    -a.sin() * 4.65 + 1.23 * a.cos(),
                    a.cos() * 4.65 + 1.23 * a.sin(),
                    0.0,
                    0.0,
                    0.0,
                    a,
                );
                let mut k = 2.5_f32;
                while k < 7.0 {
                    push_struct(
                        &mut rotor_verts,
                        &mut rotor_indices,
                        box_mesh(1.3, 0.07, 0.07),
                        wood,
                        -a.sin() * k + 0.65 * a.cos(),
                        a.cos() * k + 0.65 * a.sin(),
                        0.06,
                        0.0,
                        0.0,
                        a,
                    );
                    k += 0.64;
                }
            }
            push_struct(
                &mut rotor_verts,
                &mut rotor_indices,
                sphere_mesh(0.48, 12, 8),
                wood,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
            );
            rotor_pos = Some(Vec3::new(bx, y + 8.6, -bs + 2.95));
        } else if kind == 2 {
            let wall_col = if rng.f() > 0.65 { 0xd3542d } else { 0xffda8d };
            push_struct(
                &mut struct_verts,
                &mut struct_indices,
                box_mesh(10.0, 6.0, 6.0),
                wall_col,
                bx,
                y + 1.5,
                -bs,
                0.0,
                0.0,
                0.0,
            );
            for sign in [-1.0_f32, 1.0] {
                push_struct(
                    &mut struct_verts,
                    &mut struct_indices,
                    box_mesh(11.0, 0.36, 4.22),
                    roof,
                    bx,
                    y + 5.33,
                    -bs + sign * 1.76,
                    sign * 0.51,
                    0.0,
                    0.0,
                );
                for jw in 0..2 {
                    let wx = bx + sign * (2.0 + jw as f32 * 1.96);
                    push_struct(
                        &mut struct_verts,
                        &mut struct_indices,
                        box_mesh(1.25, 1.5, 0.15),
                        0x235065,
                        wx,
                        y + 2.65,
                        -bs + 3.06,
                        0.0,
                        0.0,
                        0.0,
                    );
                    push_struct(
                        &mut struct_verts,
                        &mut struct_indices,
                        box_mesh(0.09, 1.55, 0.09),
                        trim,
                        wx,
                        y + 2.65,
                        -bs + 3.16,
                        0.0,
                        0.0,
                        0.0,
                    );
                }
            }
            push_struct(
                &mut struct_verts,
                &mut struct_indices,
                box_mesh(1.6, 3.0, 0.2),
                wood,
                bx,
                y + 1.53,
                -bs + 3.08,
                0.0,
                0.0,
                0.0,
            );
            push_struct(
                &mut struct_verts,
                &mut struct_indices,
                box_mesh(0.85, 3.0, 0.9),
                0xbb623e,
                bx + 3.0,
                y + 6.0,
                -bs,
                0.0,
                0.0,
                0.0,
            );
        } else if kind == 3 {
            for dx in [-2.35_f32, 2.35] {
                push_struct(
                    &mut struct_verts,
                    &mut struct_indices,
                    cylinder_mesh(2.0, 2.0, 8.0, 18, 0.0, PI * 2.0),
                    0xadb4b0,
                    bx + dx,
                    y + 3.6,
                    -bs,
                    0.0,
                    0.0,
                    0.0,
                );
                push_struct(
                    &mut struct_verts,
                    &mut struct_indices,
                    cylinder_mesh(0.001, 2.2, 2.0, 18, 0.0, PI * 2.0),
                    roof,
                    bx + dx,
                    y + 8.6,
                    -bs,
                    0.0,
                    0.0,
                    0.0,
                );
                for js in [1.0_f32, 3.0, 5.0, 7.0] {
                    push_struct(
                        &mut struct_verts,
                        &mut struct_indices,
                        cylinder_mesh(2.05, 2.05, 0.14, 18, 0.0, PI * 2.0),
                        dark,
                        bx + dx,
                        y + js,
                        -bs,
                        0.0,
                        0.0,
                        0.0,
                    );
                }
            }
        } else {
            for jb in 0..3 {
                let hbx = bx + (jb as f32 - 1.0) * 2.5;
                let hby = y + 1.22;
                push_struct(
                    &mut struct_verts,
                    &mut struct_indices,
                    cylinder_mesh(1.15, 1.15, 2.25, 20, 0.0, PI * 2.0),
                    0xeaa02d,
                    hbx,
                    hby,
                    -bs,
                    PI * 0.5,
                    0.0,
                    0.0,
                );
                let mut r = 0.12_f32;
                while r < 1.1 {
                    push_struct(
                        &mut struct_verts,
                        &mut struct_indices,
                        torus_mesh(r, 0.025, 4, 22),
                        0xb76913,
                        hbx,
                        hby,
                        -bs + 1.13,
                        0.0,
                        0.0,
                        0.0,
                    );
                    r += 0.165;
                }
            }
        }

        let k_idx = kind as usize;
        blocks.push(ObstacleBox {
            x: bx as f64,
            s: bs as f64,
            w: [7.4, 5.7, 10.0, 8.7][k_idx],
            d: [2.3, 5.7, 6.0, 4.0][k_idx],
            h: [3.0, 17.0, 9.0, 11.0][k_idx],
        });
    }

    // 3. Cypress groves
    let mut cypress_instances = Vec::new();
    for _ in 0..6 {
        let x = x0 + (rng.f() - 0.5) * TILE_SIZE;
        let s = s0 + (rng.f() - 0.5) * TILE_SIZE;
        if road_distance(x as f64, s as f64) < 9.0
            || (x - bx).hypot(s - bs) < 9.0
            || rng.f() < 0.32
        {
            continue;
        }
        let h = 4.0 + rng.f() * 7.0;
        let r = h * (0.057 + rng.f() * 0.04);
        let mat = Mat4::from_translation(Vec3::new(x, height(x as f64, s as f64) as f32, -s))
            * Mat4::from_rotation_y(rng.f() - 0.5)
            * Mat4::from_scale(Vec3::new(r, h * 0.1, r));
        cypress_instances.push(InstanceData {
            model: mat.to_cols_array_2d(),
            color: [1.0, 1.0, 1.0, 1.0],
        });
        blocks.push(ObstacleBox {
            x: x as f64,
            s: s as f64,
            w: (r * 2.0) as f64,
            d: (r * 2.0) as f64,
            h: (h + 1.0) as f64,
        });
    }

    // 4. Flowers & grass tufts
    let mut blooms = Vec::new();
    let mut card_instances = Vec::new();
    let mut grass_instances = Vec::new();
    for a in 0..37 {
        for b in 0..37 {
            let x = x0 + ((a as f32 + rng.f() * 0.84) / 37.0 - 0.5) * TILE_SIZE;
            let s = s0 + ((b as f32 + rng.f() * 0.84) / 37.0 - 0.5) * TILE_SIZE;
            let d = road_distance(x as f64, s as f64) as f32;
            if d < 3.36 {
                continue;
            }
            let y = height(x as f64, s as f64) as f32 - 0.045;
            let field = (x / 27.0).cos() + (s / 22.0).sin() + ((x + s) / 12.0).sin() * 0.48;
            if d < 4.64 + rng.f() * 0.45 || field < -0.45 + rng.f() * 0.29 {
                if d < 5.0 || rng.f() < 0.22 {
                    let scale = 0.39 + rng.f() * 0.66;
                    let mat = Mat4::from_translation(Vec3::new(x, y, -s))
                        * Mat4::from_scale(Vec3::splat(scale));
                    grass_instances.push(InstanceData {
                        model: mat.to_cols_array_2d(),
                        color: [1.0, 1.0, 1.0, 1.0],
                    });
                }
                continue;
            }
            let yaw = (rng.f() - 0.5) * 1.95 - 0.33 * (x - road_x(s as f64) as f32).signum();
            let scale = 0.78 + rng.f() * 0.52;
            let light = 0.72 + rng.f() * 0.5;
            let mat = Mat4::from_translation(Vec3::new(x, y, -s))
                * Mat4::from_rotation_y(yaw)
                * Mat4::from_scale(Vec3::splat(scale));
            card_instances.push(InstanceData {
                model: mat.to_cols_array_2d(),
                color: [light, light, light, 1.0],
            });
            blooms.push(BloomPoint {
                x,
                y,
                s,
                scale,
                yaw,
                light,
            });
        }
    }

    TileCpu {
        i,
        j,
        terrain_verts,
        terrain_indices,
        struct_verts,
        struct_indices,
        rotor_verts,
        rotor_indices,
        rotor_pos,
        cypress_instances,
        card_instances,
        grass_instances,
        blocks,
        blooms,
    }
}

pub struct FarmCpu {
    pub tiles: HashMap<(i32, i32), TileCpu>,
    pub pending: VecDeque<(i32, i32)>,
    pub grid_x: i32,
    pub grid_s: i32,
    pub last_x: f32,
    pub last_s: f32,
    pub obstacles: Vec<ObstacleBox>,
    pub near_flowers: Vec<InstanceData>,
    pub petals: Vec<InstanceData>,
    pub newly_added: Vec<(i32, i32)>,
    pub removed: Vec<(i32, i32)>,
}

impl FarmCpu {
    pub fn new() -> Self {
        Self {
            tiles: HashMap::new(),
            pending: VecDeque::new(),
            grid_x: i32::MAX,
            grid_s: i32::MAX,
            last_x: f32::INFINITY,
            last_s: f32::INFINITY,
            obstacles: Vec::new(),
            near_flowers: Vec::with_capacity(MAX_NEAR_FLOWERS),
            petals: Vec::with_capacity(MAX_PETALS),
            newly_added: Vec::new(),
            removed: Vec::new(),
        }
    }

    pub fn reset(&mut self) {
        self.grid_x = i32::MAX;
        self.grid_s = i32::MAX;
        self.last_x = f32::INFINITY;
        self.last_s = f32::INFINITY;
        self.pending.clear();
    }

    pub fn update(&mut self, x: f32, s: f32, t: f32) -> bool {
        self.newly_added.clear();
        self.removed.clear();

        let cx = (x / TILE_SIZE).round() as i32;
        let cs = (s / TILE_SIZE).round() as i32;
        let changed = self.grid_x != cx || self.grid_s != cs;
        if changed {
            self.grid_x = cx;
            self.grid_s = cs;
            self.pending.clear();
            for i in (cx - TILE_RADIUS)..=(cx + TILE_RADIUS) {
                for j in (cs - TILE_RADIUS)..=(cs + TILE_RADIUS) {
                    if self.tiles.contains_key(&(i, j)) {
                        continue;
                    }
                    if (cx - i).abs().max((cs - j).abs()) <= 2 {
                        let tile = build_tile_cpu(i, j);
                        self.tiles.insert((i, j), tile);
                        self.newly_added.push((i, j));
                    } else {
                        self.pending.push_back((i, j));
                    }
                }
            }
        }
        if let Some((pi, pj)) = self.pending.pop_front() {
            if !self.tiles.contains_key(&(pi, pj)) {
                let tile = build_tile_cpu(pi, pj);
                self.tiles.insert((pi, pj), tile);
                self.newly_added.push((pi, pj));
            }
        }

        let dist2 = (x - self.last_x).powi(2) + (s - self.last_s).powi(2);
        let refresh = changed || dist2 > 1.0;
        if refresh {
            self.last_x = x;
            self.last_s = s;
            self.obstacles.clear();
            self.near_flowers.clear();

            let keys_to_remove: Vec<(i32, i32)> = self
                .tiles
                .keys()
                .copied()
                .filter(|&(i, j)| (cx - i).abs() > TILE_RADIUS || (cs - j).abs() > TILE_RADIUS)
                .collect();
            for key in keys_to_remove {
                self.tiles.remove(&key);
                self.removed.push(key);
            }

            let detail_r2 = (DETAIL_RADIUS + 2.0).powi(2);
            for tile in self.tiles.values() {
                if (tile.i as f32 * TILE_SIZE - x).abs() > 34.0
                    || (tile.j as f32 * TILE_SIZE - s).abs() > 34.0
                {
                    continue;
                }
                self.obstacles.extend_from_slice(&tile.blocks);
                for plant in &tile.blooms {
                    if self.near_flowers.len() >= MAX_NEAR_FLOWERS {
                        break;
                    }
                    let r2 = (plant.x - x).powi(2) + (plant.s - s).powi(2);
                    if r2 > detail_r2 {
                        continue;
                    }
                    let mat = Mat4::from_translation(Vec3::new(plant.x, plant.y, -plant.s))
                        * Mat4::from_rotation_y(plant.yaw)
                        * Mat4::from_scale(Vec3::splat(plant.scale));
                    self.near_flowers.push(InstanceData {
                        model: mat.to_cols_array_2d(),
                        color: [plant.light, plant.light, plant.light, 1.0],
                    });
                }
            }
        }

        self.petals.clear();
        for i in 0..MAX_PETALS {
            let fi = i as f32;
            let px = fi * 17.29 + t * 2.15;
            let ps = fi * 13.73 + t * 0.7;
            let dx = px - x - 32.0 * ((px - x) / 32.0).round();
            let ds = ps - s - 32.0 * ((ps - s) / 32.0).round();
            let lift = 1.65 + 1.34 * (fi * 42.0 + t * 1.1).sin() + 0.21 * (fi + t * 4.0).sin();
            let wy = height((x + dx) as f64, (s + ds) as f64) as f32 + lift;
            let scale = ((16.0 - dx.abs().max(ds.abs())) * 0.5).min(1.0).max(0.0);
            let mat = Mat4::from_translation(Vec3::new(x + dx, wy, -s - ds))
                * Mat4::from_euler(EulerRot::XYZ, fi + t * 3.0, fi + t * 2.0, fi + t * 4.0)
                * Mat4::from_scale(Vec3::splat(scale));
            self.petals.push(InstanceData {
                model: mat.to_cols_array_2d(),
                color: [1.0, 1.0, 1.0, 1.0],
            });
        }

        refresh
    }
}
