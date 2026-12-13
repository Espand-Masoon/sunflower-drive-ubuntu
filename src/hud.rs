use bytemuck::{Pod, Zeroable};
use glyphon::{
    fontdb, Attrs, Buffer, Cache, Color, Family, FontSystem, Metrics, Resolution, Shaping,
    SwashCache, TextArea, TextAtlas, TextBounds, TextRenderer, Viewport, Weight,
};
use wgpu::util::DeviceExt;

static NUNITO_TTF: &[u8] = include_bytes!("../assets/fonts/nunito-800.ttf");
static CAVEAT_TTF: &[u8] = include_bytes!("../assets/fonts/caveat-700.ttf");

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum HudAction {
    Rain,
    Sound,
    Pause,
    Fly,
    Cruise,
    Resume,
    Restart,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct HudRect {
    rect: [f32; 4],
    fill: [f32; 4],
    border: [f32; 4],
    params: [f32; 4],
}

pub struct HudState<'a> {
    pub speed_kmh: i32,
    pub distance_km: f32,
    pub fps: f32,
    pub frame_ms: f32,
    pub rain_on: bool,
    pub sound_on: bool,
    pub cruise_on: bool,
    pub flying_on: bool,
    pub paused: bool,
    pub _marker: std::marker::PhantomData<&'a ()>,
}

struct ButtonHit {
    action: HudAction,
    rect: [f32; 4],
}

struct TextEntry {
    buffer: Buffer,
    left: f32,
    top: f32,
    color: Color,
}

pub struct HudRenderer {
    font_system: FontSystem,
    swash_cache: SwashCache,
    viewport: Viewport,
    atlas: TextAtlas,
    text_renderer: TextRenderer,

    quad_pipe: wgpu::RenderPipeline,
    quad_vb: wgpu::Buffer,
    quad_ib: wgpu::Buffer,
    inst_buf: wgpu::Buffer,
    uniform_buf: wgpu::Buffer,
    uniform_bg: wgpu::BindGroup,

    rects: Vec<HudRect>,
    buttons: Vec<ButtonHit>,
    entries: Vec<TextEntry>,
    cached_key: (u32, u32, bool, bool, bool, bool, bool, i32, i32, i32),
    width: u32,
    height: u32,
}

fn srgb_rgba(hex: u32, a: f32) -> [f32; 4] {
    let f = |c: u32| -> f32 {
        let s = (c & 0xff) as f32 / 255.0;
        if s <= 0.04045 {
            s / 12.92
        } else {
            ((s + 0.055) / 1.055).powf(2.4)
        }
    };
    [f(hex >> 16), f(hex >> 8), f(hex), a]
}

impl HudRenderer {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        surface_format: wgpu::TextureFormat,
        width: u32,
        height: u32,
    ) -> Self {
        let mut db = fontdb::Database::new();
        db.load_font_data(NUNITO_TTF.to_vec());
        db.load_font_data(CAVEAT_TTF.to_vec());
        let font_system = FontSystem::new_with_locale_and_db("en-US".to_string(), db);
        let swash_cache = SwashCache::new();
        let cache = Cache::new(device);
        let mut viewport = Viewport::new(device, &cache);
        viewport.update(
            queue,
            Resolution {
                width: width.max(1),
                height: height.max(1),
            },
        );
        let mut atlas = TextAtlas::new(device, queue, &cache, surface_format);
        let text_renderer = TextRenderer::new(
            &mut atlas,
            device,
            wgpu::MultisampleState::default(),
            None,
        );

        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("hud_u"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("hud_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let uniform_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("hud_bg"),
            layout: &bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buf.as_entire_binding(),
            }],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("hud_pl"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });
        let sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("hud_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/hud.wgsl").into()),
        });
        let corner_vbl = wgpu::VertexBufferLayout {
            array_stride: 8,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![0 => Float32x2],
        };
        let inst_vbl = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<HudRect>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &wgpu::vertex_attr_array![
                1 => Float32x4, 2 => Float32x4, 3 => Float32x4, 4 => Float32x4
            ],
        };
        let quad_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("hud_quad_pipe"),
            layout: Some(&pl),
            vertex: wgpu::VertexState {
                module: &sm,
                entry_point: Some("vs_main"),
                buffers: &[corner_vbl, inst_vbl],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &sm,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: surface_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let corners: [[f32; 2]; 4] = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        let indices: [u32; 6] = [0, 1, 2, 0, 2, 3];
        let quad_vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("hud_vb"),
            contents: bytemuck::cast_slice(&corners),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let quad_ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("hud_ib"),
            contents: bytemuck::cast_slice(&indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        let inst_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("hud_inst"),
            size: (32 * std::mem::size_of::<HudRect>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Self {
            font_system,
            swash_cache,
            viewport,
            atlas,
            text_renderer,
            quad_pipe,
            quad_vb,
            quad_ib,
            inst_buf,
            uniform_buf,
            uniform_bg,
            rects: Vec::with_capacity(16),
            buttons: Vec::with_capacity(8),
            entries: Vec::with_capacity(16),
            cached_key: (0, 0, false, false, false, false, false, -1, -1, -1),
            width: width.max(1),
            height: height.max(1),
        }
    }

    pub fn resize(&mut self, queue: &wgpu::Queue, width: u32, height: u32) {
        self.width = width.max(1);
        self.height = height.max(1);
        self.viewport.update(
            queue,
            Resolution {
                width: self.width,
                height: self.height,
            },
        );
    }

    pub fn hit_test(&self, x: f32, y: f32) -> Option<HudAction> {
        for b in self.buttons.iter().rev() {
            let [rx, ry, rw, rh] = b.rect;
            if x >= rx && x <= rx + rw && y >= ry && y <= ry + rh {
                return Some(b.action);
            }
        }
        None
    }

    fn add_text(
        &mut self,
        text: &str,
        family: &str,
        weight: u16,
        size: f32,
        left: f32,
        top: f32,
        max_w: f32,
        color: Color,
    ) {
        let mut buf = Buffer::new(&mut self.font_system, Metrics::new(size, size * 1.25));
        buf.set_size(&mut self.font_system, Some(max_w), Some(size * 4.0));
        buf.set_text(
            &mut self.font_system,
            text,
            Attrs::new()
                .family(Family::Name(family))
                .weight(Weight(weight)),
            Shaping::Basic,
        );
        buf.shape_until_scroll(&mut self.font_system, false);
        self.entries.push(TextEntry {
            buffer: buf,
            left,
            top,
            color,
        });
    }

    fn add_pill(&mut self, action: HudAction, rect: [f32; 4], active: bool, label: &str) {
        let fill = if active {
            srgb_rgba(0xffda51, 0.96)
        } else {
            srgb_rgba(0x142638, 0.56)
        };
        let border = srgb_rgba(0xffffff, 0.45);
        self.rects.push(HudRect {
            rect,
            fill,
            border,
            params: [rect[3] * 0.5, 1.5, 0.0, 0.0],
        });
        self.buttons.push(ButtonHit { action, rect });
        let tc = if active {
            Color::rgb(0x38, 0x28, 0x15)
        } else {
            Color::rgb(0xff, 0xfa, 0xe7)
        };
        self.add_text(
            label,
            "Nunito",
            800,
            15.0,
            rect[0] + 14.0,
            rect[1] + (rect[3] - 19.0) * 0.5,
            rect[2],
            tc,
        );
    }

    pub fn prepare_and_draw(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        enc: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        state: &HudState<'_>,
    ) {
        let dist_tenths = (state.distance_km * 100.0).round() as i32;
        let fps_int = state.fps.round() as i32;
        let key = (
            self.width,
            self.height,
            state.rain_on,
            state.sound_on,
            state.cruise_on,
            state.flying_on,
            state.paused,
            state.speed_kmh,
            dist_tenths,
            fps_int,
        );
        if key != self.cached_key {
            self.cached_key = key;
            self.rects.clear();
            self.buttons.clear();
            self.entries.clear();

            let w = self.width as f32;
            let h = self.height as f32;
            let pad = (w * 0.03).clamp(18.0, 46.0);
            let paper = Color::rgb(0xff, 0xfa, 0xe7);
            let shadow_col = Color::rgba(0x14, 0x30, 0x55, 0x99);

            // Title ("Sunflower Drive" in Caveat)
            let title_sz = (w * 0.036).clamp(30.0, 52.0);
            self.add_text("Sunflower Drive", "Caveat", 700, title_sz, pad + 2.0, pad * 0.65 + 2.0, 500.0, shadow_col);
            self.add_text("Sunflower Drive", "Caveat", 700, title_sz, pad, pad * 0.65, 500.0, paper);

            // Top-right pills: Rain, Sound, Pause
            let pill_h = 42.0;
            let top_y = pad * 0.72;
            let pause_rect = [w - pad - 92.0, top_y, 92.0, pill_h];
            let sound_rect = [pause_rect[0] - 10.0 - 102.0, top_y, 102.0, pill_h];
            let rain_rect = [sound_rect[0] - 10.0 - 94.0, top_y, 94.0, pill_h];
            self.add_pill(HudAction::Rain, rain_rect, state.rain_on, "[R] Rain");
            self.add_pill(HudAction::Sound, sound_rect, state.sound_on, "[M] Sound");
            self.add_pill(HudAction::Pause, pause_rect, state.paused, "[P] Pause");

            // Bottom bar: Speed + Distance + Perf | Controls | Fly + Cruise
            let bot_y = h - pad - 48.0;
            self.add_text(
                &format!("{}", state.speed_kmh),
                "Nunito",
                800,
                42.0,
                pad,
                bot_y - 4.0,
                120.0,
                paper,
            );
            let kmh_x = pad + if state.speed_kmh >= 100 { 86.0 } else if state.speed_kmh >= 10 { 62.0 } else { 38.0 };
            self.add_text(
                &format!("km/h   |   {:.2} km   |   {:.0} FPS ({:.2} ms)", state.distance_km, state.fps, state.frame_ms),
                "Nunito",
                800,
                16.0,
                kmh_x,
                bot_y + 16.0,
                460.0,
                paper,
            );

            if w > 980.0 {
                self.add_text(
                    "W Drive   S Brake   A / D Steer   Space Drift",
                    "Nunito",
                    800,
                    14.0,
                    w * 0.5 - 165.0,
                    bot_y + 18.0,
                    380.0,
                    Color::rgba(0xff, 0xfa, 0xe7, 0xd8),
                );
            }

            let cruise_rect = [w - pad - 112.0, bot_y + 2.0, 112.0, pill_h];
            let fly_rect = [cruise_rect[0] - 10.0 - 94.0, bot_y + 2.0, 94.0, pill_h];
            self.add_pill(
                HudAction::Fly,
                fly_rect,
                state.flying_on,
                if state.flying_on { "[F] Land" } else { "[F] Fly" },
            );
            self.add_pill(HudAction::Cruise, cruise_rect, state.cruise_on, "[C] Cruise");

            // Pause Modal
            if state.paused {
                self.rects.push(HudRect {
                    rect: [0.0, 0.0, w, h],
                    fill: srgb_rgba(0x081637, 0.42),
                    border: [0.0; 4],
                    params: [0.0; 4],
                });
                let mw = 390.0_f32.min(w - 40.0);
                let mh = 340.0;
                let mx = (w - mw) * 0.5;
                let my = (h - mh) * 0.5;
                self.rects.push(HudRect {
                    rect: [mx, my, mw, mh],
                    fill: srgb_rgba(0x16344d, 0.92),
                    border: srgb_rgba(0xffffff, 0.35),
                    params: [22.0, 1.5, 0.0, 0.0],
                });
                self.add_text("Drive paused", "Caveat", 700, 44.0, mx + 92.0, my + 24.0, mw - 40.0, paper);
                self.add_text(
                    "WASD or arrows to drive\nHold brake to reverse\nSpace to drift (handbrake)\nF to fly or land over clear ground\nC for cruise  |  M for sound  |  R for rain",
                    "Nunito",
                    800,
                    14.5,
                    mx + 42.0,
                    my + 88.0,
                    mw - 84.0,
                    Color::rgba(0xff, 0xfa, 0xe7, 0xeb),
                );
                let btn_w = mw - 84.0;
                self.add_pill(HudAction::Resume, [mx + 42.0, my + 216.0, btn_w, 44.0], true, "Resume (Esc / P)");
                self.add_pill(HudAction::Restart, [mx + 42.0, my + 270.0, btn_w, 44.0], false, "Start over");
            }

            let screen_u = [w, h, 0.0_f32, 0.0];
            queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&screen_u));
            if !self.rects.is_empty() {
                queue.write_buffer(&self.inst_buf, 0, bytemuck::cast_slice(&self.rects));
            }

            let text_areas: Vec<TextArea<'_>> = self
                .entries
                .iter()
                .map(|e| TextArea {
                    buffer: &e.buffer,
                    left: e.left,
                    top: e.top,
                    scale: 1.0,
                    bounds: TextBounds {
                        left: 0,
                        top: 0,
                        right: self.width as i32,
                        bottom: self.height as i32,
                    },
                    default_color: e.color,
                    custom_glyphs: &[],
                })
                .collect();

            let _ = self.text_renderer.prepare(
                device,
                queue,
                &mut self.font_system,
                &mut self.atlas,
                &self.viewport,
                text_areas,
                &mut self.swash_cache,
            );
        }

        {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("hud_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                ..Default::default()
            });
            if !self.rects.is_empty() {
                rp.set_pipeline(&self.quad_pipe);
                rp.set_bind_group(0, &self.uniform_bg, &[]);
                rp.set_vertex_buffer(0, self.quad_vb.slice(..));
                rp.set_vertex_buffer(1, self.inst_buf.slice(..));
                rp.set_index_buffer(self.quad_ib.slice(..), wgpu::IndexFormat::Uint32);
                rp.draw_indexed(0..6, 0, 0..self.rects.len() as u32);
            }
            let _ = self.text_renderer.render(&self.atlas, &self.viewport, &mut rp);
        }
        self.atlas.trim();
    }
}
