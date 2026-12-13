use rayon::join;
use std::f64::consts::PI;

#[derive(Clone)]
pub struct ImageRgba {
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
}

pub struct PaintedAssets {
    pub sky: ImageRgba,
    pub lane: ImageRgba,
    pub evergreen: ImageRgba,
    pub grasses: ImageRgba,
    pub storm_noise: Vec<u8>, // 64^3 R8
    pub plate: ImageRgba,
}

#[derive(Clone, Copy)]
struct Rng(u64);

impl Rng {
    fn f(&mut self) -> f64 {
        self.0 = (self.0.wrapping_mul(16807)) % 2147483647;
        self.0 as f64 / 2147483647.0
    }
    fn f32(&mut self) -> f32 {
        self.f() as f32
    }
}

#[inline(always)]
fn clamp01(x: f64) -> f64 {
    x.clamp(0.0, 1.0)
}

#[inline(always)]
fn mix3(a: [f64; 3], b: [f64; 3], t: f64) -> [f64; 3] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

fn hex_rgb(hex: u32) -> [f32; 3] {
    [
        ((hex >> 16) & 0xff) as f32,
        ((hex >> 8) & 0xff) as f32,
        (hex & 0xff) as f32,
    ]
}

#[inline]
fn blend_pixel(buf: &mut [u8], idx: usize, r: f32, g: f32, b: f32, alpha: f32) {
    let a = alpha.clamp(0.0, 1.0);
    let dst_a = buf[idx + 3] as f32 / 255.0;
    let out_a = a + dst_a * (1.0 - a);
    if out_a <= 1e-6 {
        return;
    }
    let inv = 1.0 - a;
    let rr = (r.clamp(0.0, 255.0) * a + buf[idx] as f32 * dst_a * inv) / out_a;
    let gg = (g.clamp(0.0, 255.0) * a + buf[idx + 1] as f32 * dst_a * inv) / out_a;
    let bb = (b.clamp(0.0, 255.0) * a + buf[idx + 2] as f32 * dst_a * inv) / out_a;
    buf[idx] = rr.round().clamp(0.0, 255.0) as u8;
    buf[idx + 1] = gg.round().clamp(0.0, 255.0) as u8;
    buf[idx + 2] = bb.round().clamp(0.0, 255.0) as u8;
    buf[idx + 3] = (out_a * 255.0).round().clamp(0.0, 255.0) as u8;
}

fn draw_ellipse(
    buf: &mut [u8],
    w: i32,
    h: i32,
    cx: f32,
    cy: f32,
    rx: f32,
    ry: f32,
    angle: f32,
    rgb: [f32; 3],
    alpha: f32,
) {
    let (sa, ca) = angle.sin_cos();
    let max_x = ((rx * ca).hypot(ry * sa)).ceil() as i32 + 1;
    let max_y = ((rx * sa).hypot(ry * ca)).ceil() as i32 + 1;
    let x0 = (cx.floor() as i32 - max_x).max(0);
    let x1 = (cx.ceil() as i32 + max_x).min(w - 1);
    let y0 = (cy.floor() as i32 - max_y).max(0);
    let y1 = (cy.ceil() as i32 + max_y).min(h - 1);
    let inv_rx2 = 1.0 / (rx * rx).max(0.01);
    let inv_ry2 = 1.0 / (ry * ry).max(0.01);
    for py in y0..=y1 {
        let dy = py as f32 + 0.5 - cy;
        for px in x0..=x1 {
            let dx = px as f32 + 0.5 - cx;
            let lx = dx * ca + dy * sa;
            let ly = -dx * sa + dy * ca;
            if lx * lx * inv_rx2 + ly * ly * inv_ry2 <= 1.0 {
                let idx = ((py * w + px) * 4) as usize;
                blend_pixel(buf, idx, rgb[0], rgb[1], rgb[2], alpha);
            }
        }
    }
}

fn draw_line(
    buf: &mut [u8],
    w: i32,
    h: i32,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    radius: f32,
    rgb: [f32; 3],
) {
    let min_x = (x0.min(x1) - radius).floor().max(0.0) as i32;
    let max_x = (x0.max(x1) + radius).ceil().min((w - 1) as f32) as i32;
    let min_y = (y0.min(y1) - radius).floor().max(0.0) as i32;
    let max_y = (y0.max(y1) + radius).ceil().min((h - 1) as f32) as i32;
    let vx = x1 - x0;
    let vy = y1 - y0;
    let len2 = (vx * vx + vy * vy).max(1e-6);
    let r2 = radius * radius;
    for py in min_y..=max_y {
        let dy = py as f32 + 0.5 - y0;
        for px in min_x..=max_x {
            let dx = px as f32 + 0.5 - x0;
            let t = ((dx * vx + dy * vy) / len2).clamp(0.0, 1.0);
            let qx = dx - t * vx;
            let qy = dy - t * vy;
            if qx * qx + qy * qy <= r2 {
                let idx = ((py * w + px) * 4) as usize;
                blend_pixel(buf, idx, rgb[0], rgb[1], rgb[2], 1.0);
            }
        }
    }
}

pub fn paint_sky() -> ImageRgba {
    const W: usize = 4096;
    const H: usize = 480;
    let scale = W as f64 / (2.0 * PI);
    let sun_x = 0.46_f64.atan() * scale;
    let sun_y = (0.265 / 1.0_f64.hypot(0.46)).atan() * scale;

    let clouds = |x: f64, y: f64| -> (f64, f64) {
        let cell = ((x + 176.0) / 512.0).round();
        let dx = x + 176.0 - 512.0 * cell;
        let dy = y - 141.0 - 30.0 * (cell * PI / 2.0).sin();
        let sign = if (cell as i64) % 2 != 0 { -8.0 } else { 10.0 };
        let turn = sign * (-(dx * dx + dy * dy) / 7900.0).exp();
        let u = x + dx * (turn.cos() - 1.0) - dy * turn.sin();
        let v = y + dy * (turn.cos() - 1.0) + dx * turn.sin();
        let band = v - 25.0 * (u * 8.0 / scale).sin() - 9.0 * (u * 22.0 / scale).sin();
        let size = 17.0 + 14.0 * (u * 7.0 / scale + 2.4).cos() + 6.0 * (u * 40.0 / scale).cos();
        let main = (size - (band - 132.0).abs()) / 17.0;
        let wisp = (7.0 - (band - 57.0).abs()) / 12.0;
        (band, clamp01(0.5 + main.max(wisp)))
    };

    let mut pixels = vec![0u8; W * H * 4];
    let mut rng = Rng(41);
    let colors: Vec<[f64; 3]> = (0..H)
        .map(|y| {
            let y_f = y as f64;
            if y < 50 {
                mix3([114.0, 159.0, 194.0], [37.0, 113.0, 168.0], y_f / 50.0)
            } else {
                mix3(
                    [37.0, 113.0, 168.0],
                    [11.0, 21.0, 82.0],
                    clamp01((y_f - 50.0) / 285.0).powf(0.7),
                )
            }
        })
        .collect();

    for y in 0..H {
        let [r, g, b] = colors[y];
        let row = &mut pixels[y * W * 4..(y + 1) * W * 4];
        for px in row.chunks_exact_mut(4) {
            px[0] = r as u8;
            px[1] = g as u8;
            px[2] = b as u8;
            px[3] = 255;
        }
    }

    fn paint_stroke(
        pixels: &mut [u8],
        rng: &mut Rng,
        x: f64,
        y: f64,
        angle: f64,
        length: f64,
        radius: f64,
        color: [f64; 3],
        opacity: f64,
    ) {
        let (s, c) = angle.sin_cos();
        let h = ((length * s).powi(2) + (radius * c).powi(2)).sqrt().max(1e-4);
        let skew = (length * length - radius * radius) * c * s / (h * h);
        let value = 35.0 * rng.f() - 18.0;
        let j_start = (y - h).ceil().max(0.0) as isize;
        let j_end = (y + h).min((H - 1) as f64).floor() as isize;
        for j in j_start..=j_end {
            let jf = j as f64;
            let center = x + W as f64 * 0.5 + (jf - y) * skew;
            let inner = (1.0 - ((jf - y) / h).powi(2)).max(0.0);
            let extent = length * radius / h * inner.sqrt();
            let shade = value + 9.0 * rng.f() - 4.0 + if jf > y + h - 1.0 { 17.0 } else { 0.0 };
            let r = color[0] + shade;
            let g = color[1] + shade;
            let b = color[2] + shade;
            let i_start = (center - extent).ceil() as isize;
            let i_end = (center + extent).floor() as isize;
            for i in i_start..i_end {
                let wi = ((i % W as isize) + W as isize) as usize % W;
                let p = 4 * (j as usize * W + wi);
                pixels[p] = (pixels[p] as f64 + opacity * (r - pixels[p] as f64)).clamp(0.0, 255.0) as u8;
                pixels[p + 1] =
                    (pixels[p + 1] as f64 + opacity * (g - pixels[p + 1] as f64)).clamp(0.0, 255.0) as u8;
                pixels[p + 2] =
                    (pixels[p + 2] as f64 + opacity * (b - pixels[p + 2] as f64)).clamp(0.0, 255.0) as u8;
            }
        }
    }

    for (step, gap) in [(4usize, 11usize), (2, 7), (1, 5)] {
        let count = (W * (H - 24)) / (gap * gap);
        for n in 0..count {
            let x = ((n * gap) % W) as f64 - W as f64 * 0.5 + gap as f64 * rng.f();
            let y = 12.0 + gap as f64 * (((n * gap) / W) as f64 + rng.f());
            let (band, light) = clouds(x, y);
            let dx = clouds(x + 1.0, y).0 - band;
            let dy = clouds(x, y + 1.0).0 - band;
            let r = (x - sun_x).hypot(y - sun_y);
            let line = (band * 0.4 + 0.8 * (x * 0.045).cos()).sin();
            let brightness = rng.f() * 0.32 + 0.16 * line - 0.08;
            let base_col = colors[(y.round() as usize).min(H - 1)];
            let color = mix3(base_col, [150.0, 218.0, 222.0], clamp01(light * 0.76 + brightness));
            let angle = (-dx).atan2(dy) + (rng.f() - 0.5) * 0.18;
            let len = step as f64 * (4.0 + 4.0 * rng.f());
            let tinted = mix3(color, [255.0, 217.0, 67.0], clamp01(1.0 - r / 154.0));
            paint_stroke(&mut pixels, &mut rng, x, y, angle, len, step as f64, tinted, 0.85);
        }
    }

    let paint_star = |pixels: &mut [u8], rng: &mut Rng, x: f64, y: f64, size: f64| {
        let count = (80.0 * size) as usize;
        for _ in 0..count {
            let r = 3.6 * size * rng.f();
            let a = 2.0 * PI * rng.f();
            let ring = 0.5 + 0.5 * (r * 0.8 + (a * 3.0).sin()).sin();
            let color = mix3(
                [255.0, 255.0, 202.0],
                [255.0, 182.0 + 60.0 * ring, 32.0],
                clamp01(r / size),
            );
            let op = if r < size {
                0.95
            } else {
                (0.25 + 0.67 * ring) * (1.0 - r / (3.6 * size))
            };
            let len = (r + 2.0).min(3.0 + rng.f() * 8.0);
            let rad = 1.0 + rng.f() * 1.7;
            paint_stroke(
                pixels,
                rng,
                x + r * a.cos(),
                y + r * a.sin(),
                a + PI * 0.5,
                len,
                rad,
                color,
                op,
            );
        }
    };

    for i in -16..16 {
        let x = (i as f64 + rng.f() * 0.65) * 128.0;
        let y = 55.0 + rng.f() * 265.0;
        if (x - sun_x).hypot(y - sun_y) > 134.0 {
            let sz = 5.0 + rng.f() * 10.0;
            paint_star(&mut pixels, &mut rng, x, y, sz);
        }
    }
    paint_star(&mut pixels, &mut rng, sun_x, sun_y, 31.0);

    ImageRgba {
        width: W as u32,
        height: H as u32,
        data: pixels,
    }
}

pub fn storm_noise() -> Vec<u8> {
    let mut bytes = vec![0u8; 64 * 64 * 64];
    let mut seed: u32 = 937;
    for b in &mut bytes {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        *b = (seed >> 24) as u8;
    }
    bytes
}

pub fn lane() -> ImageRgba {
    const W: usize = 1024;
    const H: usize = 2048;
    let stops = [
        (0.0_f32, hex_rgb(0x677531)),
        (0.18, hex_rgb(0x969833)),
        (0.24, hex_rgb(0xc7a041)),
        (0.27, hex_rgb(0xcd8945)),
        (0.34, hex_rgb(0xefb967)),
        (0.405, hex_rgb(0xba713e)),
        (0.45, hex_rgb(0xe9ad5d)),
        (0.50, hex_rgb(0xda9f4f)),
        (0.55, hex_rgb(0xe9ad5d)),
        (0.595, hex_rgb(0xba713e)),
        (0.66, hex_rgb(0xefb967)),
        (0.73, hex_rgb(0xcd8945)),
        (0.76, hex_rgb(0xc7a041)),
        (0.82, hex_rgb(0x969833)),
        (1.00, hex_rgb(0x677531)),
    ];

    let mut row_grad = vec![[0u8; 4]; W];
    for x in 0..W {
        let t = x as f32 / (W - 1) as f32;
        let mut col = stops[0].1;
        for win in stops.windows(2) {
            if t >= win[0].0 && t <= win[1].0 {
                let u = (t - win[0].0) / (win[1].0 - win[0].0).max(1e-6);
                col = [
                    win[0].1[0] + (win[1].1[0] - win[0].1[0]) * u,
                    win[0].1[1] + (win[1].1[1] - win[0].1[1]) * u,
                    win[0].1[2] + (win[1].1[2] - win[0].1[2]) * u,
                ];
                break;
            }
        }
        row_grad[x] = [col[0] as u8, col[1] as u8, col[2] as u8, 255];
    }

    let mut data = vec![0u8; W * H * 4];
    for y in 0..H {
        let row = &mut data[y * W * 4..(y + 1) * W * 4];
        for (x, px) in row.chunks_exact_mut(4).enumerate() {
            px.copy_from_slice(&row_grad[x]);
        }
    }

    let grass_cols = [
        hex_rgb(0x3c5427),
        hex_rgb(0xecbf32),
        hex_rgb(0xa6b432),
        hex_rgb(0x75822a),
    ];
    let dirt_cols = [
        hex_rgb(0x8b4628),
        hex_rgb(0xffedac),
        hex_rgb(0xffcf81),
        hex_rgb(0xcc733b),
        hex_rgb(0xffe6a3),
    ];
    let mut rng = Rng(104729);
    for _ in 0..54000 {
        let x = rng.f32() * W as f32;
        let y = rng.f32() * H as f32;
        let edge = (x - 512.0).abs() + (y * std::f32::consts::PI / 256.0).sin() * 6.0 + rng.f32() * 45.0;
        let grass = edge > 272.0;
        let alpha = if grass { 0.52 } else { rng.f32() * 0.28 };
        let tint = if grass {
            grass_cols[(rng.f32() * grass_cols.len() as f32) as usize % grass_cols.len()]
        } else {
            dirt_cols[(rng.f32() * dirt_cols.len() as f32) as usize % dirt_cols.len()]
        };
        let rx = 1.0 + rng.f32() * 4.0;
        let ry = 2.0 + rng.f32().powi(3) * 28.0;
        let ang = 0.12 * (y / 65.0).sin() + rng.f32() * 0.35;
        draw_ellipse(&mut data, W as i32, H as i32, x, y, rx, ry, ang, tint, alpha);
        if !grass && rng.f32() < 0.05 {
            let r = rng.f32() * 3.0 + 0.8;
            draw_ellipse(&mut data, W as i32, H as i32, x, y, r * 1.4, r, 0.0, hex_rgb(0x7f442b), 0.6);
            draw_ellipse(&mut data, W as i32, H as i32, x + 0.6, y - 1.8, r, r * 0.8, 0.0, hex_rgb(0xf8ce90), 0.6);
        }
    }

    ImageRgba {
        width: W as u32,
        height: H as u32,
        data,
    }
}

pub fn evergreen() -> ImageRgba {
    const W: i32 = 256;
    const H: i32 = 512;
    let mut data = vec![0u8; (W * H * 4) as usize];
    let mut rng = Rng(7791);
    let twigs = [hex_rgb(0x315137), hex_rgb(0x495837), hex_rgb(0x506732)];
    let tufts = [hex_rgb(0x14382b), hex_rgb(0x254731), hex_rgb(0x304e2b), hex_rgb(0x426131)];
    let needles = [hex_rgb(0x203c25), hex_rgb(0x436430), hex_rgb(0x597037), hex_rgb(0x81944c)];

    fn branch(
        data: &mut [u8],
        rng: &mut Rng,
        x: f32,
        y: f32,
        angle: f32,
        length: f32,
        width: f32,
        twigs: &[[f32; 3]],
        tufts: &[[f32; 3]],
        needles: &[[f32; 3]],
    ) {
        let dx = angle.sin() * length;
        let dy = -angle.cos() * length;
        let col = if width > 4.0 {
            hex_rgb(0x424126)
        } else {
            twigs[(rng.f32() * twigs.len() as f32) as usize % twigs.len()]
        };
        draw_line(data, 256, 512, x, y, x + dx, y + dy, width * 0.5, col);
        for i in 0..24 {
            let t = (i + 1) as f32 / 25.0;
            let sign = if i % 2 != 0 { 1.0 } else { -1.0 };
            let a = angle + sign * (0.35 + rng.f32() * 0.61);
            let px = x + t * dx;
            let py = y + t * dy;
            if width > 4.0 {
                branch(
                    data,
                    rng,
                    px,
                    py,
                    a,
                    (1.15 - t) * 68.0 + 62.0,
                    3.0,
                    twigs,
                    tufts,
                    needles,
                );
            } else {
                let r = (1.0 - t) * 19.0 + rng.f32() * 12.0;
                let tc = tufts[(rng.f32() * tufts.len() as f32) as usize % tufts.len()];
                draw_ellipse(data, 256, 512, px, py, 6.0, r, a, tc, 1.0);
                for _ in 0..20 {
                    let off = rng.f32() * r * 1.3;
                    let nc = needles[(rng.f32() * needles.len() as f32) as usize % needles.len()];
                    draw_ellipse(
                        data,
                        256,
                        512,
                        px + off * a.sin() + rng.f32() * 12.0 - 6.0,
                        py - off * a.cos() + rng.f32() * 8.0 - 4.0,
                        1.3,
                        4.0 + rng.f32() * 5.0,
                        a + rng.f32() - 0.5,
                        nc,
                        1.0,
                    );
                }
            }
        }
    }

    branch(&mut data, &mut rng, 128.0, 512.0, 0.0, 410.0, 8.0, &twigs, &tufts, &needles);
    ImageRgba {
        width: W as u32,
        height: H as u32,
        data,
    }
}

pub fn grasses() -> ImageRgba {
    const W: i32 = 512;
    const H: i32 = 220;
    let mut data = vec![0u8; (W * H * 4) as usize];
    let mut rng = Rng(53219);
    let mid_cols = [
        hex_rgb(0x416233),
        hex_rgb(0x8b983b),
        hex_rgb(0x587233),
        hex_rgb(0x3f642b),
        hex_rgb(0xbd9638),
    ];
    let tip_cols = [hex_rgb(0xaac453), hex_rgb(0x87a34b), hex_rgb(0xd9be62)];
    let flower_cols = [hex_rgb(0xf44009), hex_rgb(0xfcf6c3), hex_rgb(0xffbb00)];
    let root_col = hex_rgb(0x1b281b);

    for i in 0..290 {
        let x = 56.0 + rng.f32() * 400.0;
        let h = (25.0 + rng.f32().powi(2) * 165.0) * (std::f32::consts::PI * x / 512.0).sin();
        let tip_x = x + (rng.f32() - 0.5) * 140.0;
        let mid_col = mid_cols[(rng.f32() * mid_cols.len() as f32) as usize % mid_cols.len()];
        let tip_col = tip_cols[(rng.f32() * tip_cols.len() as f32) as usize % tip_cols.len()];
        let base_w = 2.0 + rng.f32() * 4.0;
        let steps = (h as usize).max(12);
        for s in 0..steps {
            let t0 = s as f32 / steps as f32;
            let t1 = (s + 1) as f32 / steps as f32;
            let pt = |t: f32| -> (f32, f32) {
                let mt = 1.0 - t;
                let px = mt * mt * x + 2.0 * mt * t * x + t * t * tip_x;
                let py = 220.0 - t * h * (0.69 * 2.0 * mt + t);
                (px, py)
            };
            let (ax, ay) = pt(t0);
            let (bx, by) = pt(t1);
            let t_mid = (t0 + t1) * 0.5;
            let col = if t_mid < 0.68 {
                let u = t_mid / 0.68;
                [
                    root_col[0] + (mid_col[0] - root_col[0]) * u,
                    root_col[1] + (mid_col[1] - root_col[1]) * u,
                    root_col[2] + (mid_col[2] - root_col[2]) * u,
                ]
            } else {
                let u = (t_mid - 0.68) / 0.32;
                [
                    mid_col[0] + (tip_col[0] - mid_col[0]) * u,
                    mid_col[1] + (tip_col[1] - mid_col[1]) * u,
                    mid_col[2] + (tip_col[2] - mid_col[2]) * u,
                ]
            };
            draw_line(&mut data, W, H, ax, ay, bx, by, base_w * (1.0 - t_mid) * 0.5 + 0.6, col);
        }
        if i % 74 == 0 {
            let fc = flower_cols[(rng.f32() * flower_cols.len() as f32) as usize % flower_cols.len()];
            draw_ellipse(&mut data, W, H, tip_x, 220.0 - h, 7.0, 5.0, 0.0, fc, 1.0);
            draw_ellipse(&mut data, W, H, tip_x, 221.0 - h, 2.0, 2.0, 0.0, hex_rgb(0x742716), 1.0);
        }
    }

    ImageRgba {
        width: W as u32,
        height: H as u32,
        data,
    }
}

pub fn iran_plate() -> ImageRgba {
    const W: i32 = 520;
    const H: i32 = 110;
    let mut data = vec![0u8; (W * H * 4) as usize];
    let fill_rect = |buf: &mut [u8], x0: i32, y0: i32, rw: i32, rh: i32, col: [f32; 3]| {
        for y in y0.max(0)..(y0 + rh).min(H) {
            for x in x0.max(0)..(x0 + rw).min(W) {
                let idx = ((y * W + x) * 4) as usize;
                buf[idx] = col[0] as u8;
                buf[idx + 1] = col[1] as u8;
                buf[idx + 2] = col[2] as u8;
                buf[idx + 3] = 255;
            }
        }
    };
    fill_rect(&mut data, 0, 0, W, H, hex_rgb(0x18181c));
    fill_rect(&mut data, 4, 4, W - 8, H - 8, hex_rgb(0xf4f3ee));
    fill_rect(&mut data, 4, 4, 54, H - 8, hex_rgb(0x0d47a1));
    fill_rect(&mut data, 10, 11, 42, 9, hex_rgb(0x239f40));
    fill_rect(&mut data, 10, 20, 42, 9, hex_rgb(0xffffff));
    fill_rect(&mut data, 10, 29, 42, 9, hex_rgb(0xda0000));
    fill_rect(&mut data, 411, 4, 3, H - 8, hex_rgb(0x18181c));

    // Draw crisp geometric 7-segment-style Persian/plate digits (54 province code & serial).
    let draw_digit = |buf: &mut [u8], x: i32, y: i32, s: i32, segs: u8| {
        let t = (s / 5).max(3);
        let col = hex_rgb(0x141418);
        if segs & 1 != 0 { fill_rect(buf, x, y, s, t, col); }
        if segs & 2 != 0 { fill_rect(buf, x + s - t, y, t, s, col); }
        if segs & 4 != 0 { fill_rect(buf, x + s - t, y + s - t, t, s, col); }
        if segs & 8 != 0 { fill_rect(buf, x, y + 2 * s - 2 * t, s, t, col); }
        if segs & 16 != 0 { fill_rect(buf, x, y + s - t, t, s, col); }
        if segs & 32 != 0 { fill_rect(buf, x, y, t, s, col); }
        if segs & 64 != 0 { fill_rect(buf, x, y + s - t, s, t, col); }
    };
    // 25 - B - 487 | 54
    let map = [0x3f, 0x06, 0x5b, 0x4f, 0x66, 0x6d, 0x7d, 0x07, 0x7f, 0x6f];
    draw_digit(&mut data, 82, 26, 28, map[2]);
    draw_digit(&mut data, 122, 26, 28, map[5]);
    fill_rect(&mut data, 174, 48, 36, 12, hex_rgb(0x141418));
    draw_digit(&mut data, 232, 26, 28, map[4]);
    draw_digit(&mut data, 274, 26, 28, map[8]);
    draw_digit(&mut data, 316, 26, 28, map[7]);
    draw_digit(&mut data, 430, 34, 24, map[5]);
    draw_digit(&mut data, 466, 34, 24, map[4]);

    ImageRgba {
        width: W as u32,
        height: H as u32,
        data,
    }
}

pub fn paint_all_parallel() -> PaintedAssets {
    let ((sky, lane_img), ((ever, grass), (noise, plate))) = join(
        || join(paint_sky, lane),
        || join(|| join(evergreen, grasses), || join(storm_noise, iran_plate)),
    );
    PaintedAssets {
        sky,
        lane: lane_img,
        evergreen: ever,
        grasses: grass,
        storm_noise: noise,
        plate,
    }
}
