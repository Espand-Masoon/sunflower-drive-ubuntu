use crate::car::{CarMeshPart, CarModel, CarVertex, PlateVertex};
use crate::drive::CarState;
use crate::farm::{
    build_card_mesh, build_cypress_mesh, build_petal_mesh, build_tuft_mesh, CypressVertex,
    FarmCpu, FoliageCardVertex, InstanceData, StructureVertex, TerrainVertex, MAX_NEAR_FLOWERS,
    MAX_PETALS,
};
use crate::flower::{build_flower_geometry, FlowerVertex};
use crate::paint::{paint_all_parallel, ImageRgba};
use crate::rain::{RainSystem, RAIN_TOTAL};
use crate::smoke::{SmokeInstance, SmokeSystem, MAX_SMOKE};
use crate::world::height;
use bytemuck::{Pod, Zeroable};
use glam::{DMat4, DVec3, Mat4, Vec2, Vec3, Vec4};
use std::collections::HashMap;
use std::f32::consts::PI;
use std::sync::Arc;
use wgpu::util::DeviceExt;
use winit::window::Window;

pub const HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
pub const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct FrameUniforms {
    pub view_proj: [[f32; 4]; 4],
    pub view: [[f32; 4]; 4],
    pub proj: [[f32; 4]; 4],
    pub inv_view: [[f32; 4]; 4],
    pub sun_vp: [[f32; 4]; 4],
    pub mirror_vp: [[f32; 4]; 4],
    pub camera_pos: [f32; 4],
    pub car_vec: [f32; 4],
    pub boom_rain: [f32; 4],
    pub weather2: [f32; 4],
    pub fog_color: [f32; 4],
    pub ambient_sky: [f32; 4],
    pub ambient_ground: [f32; 4],
    pub sun_dir_int: [f32; 4],
    pub sun_color: [f32; 4],
    pub car_emissives: [f32; 4],
    pub lamp0_pos: [f32; 4],
    pub lamp0_dir: [f32; 4],
    pub lamp1_pos: [f32; 4],
    pub lamp1_dir: [f32; 4],
    pub screen_info: [f32; 4],
    pub pixel_size: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ObjectUniform {
    model: [[f32; 4]; 4],
    mvp: [[f32; 4]; 4],
    sun_mvp: [[f32; 4]; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RainUniform {
    axle_speed: [f32; 4],
    forward_pad: [f32; 4],
}

struct GpuMesh {
    vb: wgpu::Buffer,
    ib: wgpu::Buffer,
    index_count: u32,
}

struct TileGpu {
    i: i32,
    j: i32,
    terrain_first: u32,
    terrain_count: u32,
    terrain_base_vert: i32,
    card_first: u32,
    card_count: u32,
    grass_first: u32,
    grass_count: u32,
    structures: Option<GpuMesh>,
    rotor: Option<(GpuMesh, Vec3)>,
}

fn srgb_hex_vec4(hex: u32) -> Vec4 {
    let f = |c: u32| -> f32 {
        let s = (c & 0xff) as f32 / 255.0;
        if s <= 0.04045 {
            s / 12.92
        } else {
            ((s + 0.055) / 1.055).powf(2.4)
        }
    };
    Vec4::new(f(hex >> 16), f(hex >> 8), f(hex), 1.0)
}

fn upload_mesh<V: Pod>(device: &wgpu::Device, label: &str, verts: &[V], indices: &[u32]) -> GpuMesh {
    let vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::cast_slice(verts),
        usage: wgpu::BufferUsages::VERTEX,
    });
    let ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::cast_slice(indices),
        usage: wgpu::BufferUsages::INDEX,
    });
    GpuMesh {
        vb,
        ib,
        index_count: indices.len() as u32,
    }
}

fn upload_car_part(device: &wgpu::Device, label: &str, part: &CarMeshPart) -> GpuMesh {
    upload_mesh(device, label, &part.vertices, &part.indices)
}

fn upload_texture_2d(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    img: &ImageRgba,
    format: wgpu::TextureFormat,
) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: img.width,
            height: img.height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &img.data,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(4 * img.width),
            rows_per_image: Some(img.height),
        },
        wgpu::Extent3d {
            width: img.width,
            height: img.height,
            depth_or_array_layers: 1,
        },
    );
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

fn upload_texture_3d(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    size: u32,
    data: &[u8],
) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: size,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        format: wgpu::TextureFormat::R8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        data,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(size),
            rows_per_image: Some(size),
        },
        wgpu::Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: size,
        },
    );
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

struct RenderTargets {
    width: u32,
    height: u32,
    hdr_view: wgpu::TextureView,
    depth_view: wgpu::TextureView,
    glow_view: wgpu::TextureView,
    mirror_view: wgpu::TextureView,
    mirror_depth_view: wgpu::TextureView,
}

impl RenderTargets {
    fn new(device: &wgpu::Device, width: u32, height: u32) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        let make_tex = |label, tw, th, samples, format, usage| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d {
                        width: tw,
                        height: th,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: samples,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage,
                    view_formats: &[],
                })
                .create_view(&wgpu::TextureViewDescriptor::default())
        };
        let hdr_view = make_tex(
            "hdr_color",
            w,
            h,
            1,
            HDR_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        );
        let depth_view = make_tex(
            "main_depth",
            w,
            h,
            1,
            DEPTH_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        );
        let glow_view = make_tex(
            "glow_tex",
            (w / 4).max(1),
            (h / 4).max(1),
            1,
            HDR_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        );
        let mirror_view = make_tex(
            "mirror_tex",
            (w / 2).max(1),
            (h / 2).max(1),
            1,
            HDR_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        );
        let mirror_depth_view = make_tex(
            "mirror_depth",
            (w / 2).max(1),
            (h / 2).max(1),
            1,
            DEPTH_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT,
        );
        Self {
            width: w,
            height: h,
            hdr_view,
            depth_view,
            glow_view,
            mirror_view,
            mirror_depth_view,
        }
    }
}

pub struct Renderer {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub surface: wgpu::Surface<'static>,
    pub config: wgpu::SurfaceConfiguration,
    targets: RenderTargets,

    // Persistent uniforms & bind groups
    global_layout: wgpu::BindGroupLayout,
    glow_layout: wgpu::BindGroupLayout,
    finish_layout: wgpu::BindGroupLayout,

    frame_ub: wgpu::Buffer,
    obj_ub: wgpu::Buffer,
    obj_stride: u64,
    max_obj_slots: usize,
    obj_bg: wgpu::BindGroup,

    linear_samp: wgpu::Sampler,
    repeat_samp: wgpu::Sampler,
    shadow_samp: wgpu::Sampler,
    shadow_view: wgpu::TextureView,
    env_cube_view: wgpu::TextureView,
    env_face_views: [wgpu::TextureView; 6],
    env_depth_view: wgpu::TextureView,

    global_bg_main: wgpu::BindGroup,
    global_bg_shadow: wgpu::BindGroup,
    global_bg_probe: wgpu::BindGroup,
    global_bg_mirror: wgpu::BindGroup,

    // Material bind groups
    lane_bg: wgpu::BindGroup,
    atlas_bg: wgpu::BindGroup,
    evergreen_bg: wgpu::BindGroup,
    grasses_bg: wgpu::BindGroup,
    sky_bg: wgpu::BindGroup,
    plate_bg: wgpu::BindGroup,
    rain_u_buf: wgpu::Buffer,
    rain_u_bg: wgpu::BindGroup,
    glow_bg: wgpu::BindGroup,
    finish_bg: wgpu::BindGroup,

    // Pipelines (MSAA 4x Main, 1x Offscreen HDR, Shadow)
    sky_msaa: wgpu::RenderPipeline,
    sky_1x: wgpu::RenderPipeline,
    terrain_msaa: wgpu::RenderPipeline,
    terrain_1x: wgpu::RenderPipeline,
    struct_msaa: wgpu::RenderPipeline,
    struct_1x: wgpu::RenderPipeline,
    struct_shadow: wgpu::RenderPipeline,
    petal_msaa: wgpu::RenderPipeline,
    car_msaa: wgpu::RenderPipeline,
    car_1x: wgpu::RenderPipeline,
    car_shadow: wgpu::RenderPipeline,
    lens_msaa: wgpu::RenderPipeline,
    lens_1x: wgpu::RenderPipeline,
    plate_msaa: wgpu::RenderPipeline,
    plate_1x: wgpu::RenderPipeline,
    bloom_msaa: wgpu::RenderPipeline,
    bloom_shadow: wgpu::RenderPipeline,
    distant_msaa: wgpu::RenderPipeline,
    distant_1x: wgpu::RenderPipeline,
    grass_msaa: wgpu::RenderPipeline,
    cypress_msaa: wgpu::RenderPipeline,
    cypress_1x: wgpu::RenderPipeline,
    cypress_shadow: wgpu::RenderPipeline,
    rain_msaa: wgpu::RenderPipeline,
    smoke_msaa: wgpu::RenderPipeline,
    glow_pipe: wgpu::RenderPipeline,
    finish_pipe: wgpu::RenderPipeline,

    // Static meshes & dynamic buffers
    car_body_mesh: GpuMesh,
    car_lens_mesh: GpuMesh,
    car_wheel_meshes: [GpuMesh; 4],
    car_plate_mesh: GpuMesh,
    flower_mesh: GpuMesh,
    card_mesh: GpuMesh,
    tuft_mesh: GpuMesh,
    cypress_mesh: GpuMesh,
    petal_mesh: GpuMesh,

    near_inst_buf: wgpu::Buffer,
    near_inst_count: u32,
    petal_inst_buf: wgpu::Buffer,
    petal_inst_count: u32,
    all_cypress_buf: wgpu::Buffer,
    all_cypress_cap: usize,
    all_cypress_count: u32,
    all_cards_buf: wgpu::Buffer,
    all_cards_cap: usize,
    all_cards_count: u32,
    all_grass_buf: wgpu::Buffer,
    all_grass_cap: usize,
    all_grass_count: u32,
    all_terrain_vb: wgpu::Buffer,
    all_terrain_ib: wgpu::Buffer,
    all_terrain_indices: u32,
    terrain_v_scratch: Vec<TerrainVertex>,
    terrain_i_scratch: Vec<u32>,
    cypress_scratch: Vec<InstanceData>,
    cards_scratch: Vec<InstanceData>,
    grass_scratch: Vec<InstanceData>,
    obj_scratch: Vec<u8>,
    rain_quad_vb: wgpu::Buffer,
    rain_quad_ib: wgpu::Buffer,
    rain_anchor_buf: wgpu::Buffer,
    smoke_inst_buf: wgpu::Buffer,
    smoke_inst_count: u32,

    tiles: HashMap<(i32, i32), TileGpu>,
    next_probe_time: f32,
}

impl Renderer {
    pub fn new(window: Arc<Window>) -> Self {
        let size = window.inner_size();
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN | wgpu::Backends::GL,
            ..Default::default()
        });
        let surface = instance.create_surface(window).expect("create surface");
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
        }))
        .expect("request Vulkan/GPU adapter");

        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("sunflower_device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .expect("create GPU device");

        let info = adapter.get_info();
        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| f.is_srgb())
            .unwrap_or(caps.formats[0]);
        let present_mode = if caps.present_modes.contains(&wgpu::PresentMode::Immediate) {
            wgpu::PresentMode::Immediate
        } else if caps.present_modes.contains(&wgpu::PresentMode::Mailbox) {
            wgpu::PresentMode::Mailbox
        } else {
            wgpu::PresentMode::AutoVsync
        };
        println!(
            "GPU: {} ({:?}), present: {:?} (supported: {:?})",
            info.name, info.backend, present_mode, caps.present_modes
        );
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);

        let targets = RenderTargets::new(&device, config.width, config.height);

        // Paint textures in parallel across CPU cores
        let painted = paint_all_parallel();
        let (_sky_tex, sky_view) = upload_texture_2d(
            &device,
            &queue,
            "sky",
            &painted.sky,
            wgpu::TextureFormat::Rgba8UnormSrgb,
        );
        let (_lane_tex, lane_view) = upload_texture_2d(
            &device,
            &queue,
            "lane",
            &painted.lane,
            wgpu::TextureFormat::Rgba8UnormSrgb,
        );
        let (_ever_tex, evergreen_view) = upload_texture_2d(
            &device,
            &queue,
            "evergreen",
            &painted.evergreen,
            wgpu::TextureFormat::Rgba8UnormSrgb,
        );
        let (_grass_tex, grasses_view) = upload_texture_2d(
            &device,
            &queue,
            "grasses",
            &painted.grasses,
            wgpu::TextureFormat::Rgba8UnormSrgb,
        );
        let (_plate_tex, plate_view) = upload_texture_2d(
            &device,
            &queue,
            "plate",
            &painted.plate,
            wgpu::TextureFormat::Rgba8UnormSrgb,
        );
        let (_noise_tex, noise_view) =
            upload_texture_3d(&device, &queue, "storm_noise", 64, &painted.storm_noise);

        // Samplers
        let linear_samp = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("linear"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let repeat_samp = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("repeat"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            anisotropy_clamp: 4,
            ..Default::default()
        });
        let shadow_samp = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("shadow_cmp"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });

        // Shadow, cubemap probe, and dummy views
        let shadow_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("shadow_map"),
            size: wgpu::Extent3d {
                width: 1024,
                height: 1024,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let shadow_view = shadow_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let env_cube_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("env_cube"),
            size: wgpu::Extent3d {
                width: 128,
                height: 128,
                depth_or_array_layers: 6,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: HDR_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let env_cube_view = env_cube_tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::Cube),
            ..Default::default()
        });
        let env_face_views = std::array::from_fn(|face| {
            env_cube_tex.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2),
                base_array_layer: face as u32,
                array_layer_count: Some(1),
                ..Default::default()
            })
        });
        let env_depth_view = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("env_depth"),
                size: wgpu::Extent3d {
                    width: 128,
                    height: 128,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: DEPTH_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            })
            .create_view(&wgpu::TextureViewDescriptor::default());

        let dummy_depth_view = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("dummy_depth"),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: DEPTH_FORMAT,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&wgpu::TextureViewDescriptor::default());
        let dummy_color_view = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("dummy_color"),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: HDR_FORMAT,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&wgpu::TextureViewDescriptor::default());
        let dummy_cube_view = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("dummy_cube"),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 6,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: HDR_FORMAT,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::Cube),
                ..Default::default()
            });

        // Bind group layouts
        let global_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("global_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::Cube,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });

        let single_tex_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("single_tex_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            }],
        });

        let sky_tex_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sky_tex_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });

        let obj_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("obj_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: wgpu::BufferSize::new(
                        std::mem::size_of::<ObjectUniform>() as u64,
                    ),
                },
                count: None,
            }],
        });

        let rain_u_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rain_u_bgl"),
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

        let glow_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("glow_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            }],
        });

        let finish_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("finish_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });

        let frame_ub = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("frame_ub"),
            size: std::mem::size_of::<FrameUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let obj_size = std::mem::size_of::<ObjectUniform>() as u64;
        let min_align = device.limits().min_uniform_buffer_offset_alignment.max(1) as u64;
        let align = obj_size.div_ceil(min_align) * min_align;
        let max_obj_slots = 64usize;
        let obj_ub = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("obj_ub"),
            size: align * max_obj_slots as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let obj_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("obj_bg"),
            layout: &obj_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &obj_ub,
                    offset: 0,
                    size: wgpu::BufferSize::new(obj_size),
                }),
            }],
        });

        let make_global_bg = |label, shad, cube, mirr| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &global_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: frame_ub.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&linear_samp),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(&repeat_samp),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(shad),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::Sampler(&shadow_samp),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::TextureView(cube),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: wgpu::BindingResource::TextureView(mirr),
                    },
                ],
            })
        };

        let global_bg_main =
            make_global_bg("global_main", &shadow_view, &env_cube_view, &targets.mirror_view);
        let global_bg_shadow =
            make_global_bg("global_shadow", &dummy_depth_view, &dummy_cube_view, &dummy_color_view);
        let global_bg_probe =
            make_global_bg("global_probe", &dummy_depth_view, &dummy_cube_view, &dummy_color_view);
        let global_bg_mirror =
            make_global_bg("global_mirror", &dummy_depth_view, &env_cube_view, &dummy_color_view);

        let make_single_bg = |label, view| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &single_tex_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(view),
                }],
            })
        };

        let lane_bg = make_single_bg("lane_bg", &lane_view);
        let evergreen_bg = make_single_bg("evergreen_bg", &evergreen_view);
        let grasses_bg = make_single_bg("grasses_bg", &grasses_view);
        let plate_bg = make_single_bg("plate_bg", &plate_view);

        let sky_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sky_bg"),
            layout: &sky_tex_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&sky_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&noise_view),
                },
            ],
        });

        let rain_u_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rain_u_buf"),
            size: std::mem::size_of::<RainUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let rain_u_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rain_u_bg"),
            layout: &rain_u_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: rain_u_buf.as_entire_binding(),
            }],
        });

        let glow_bg = Self::make_glow_bg(&device, &glow_layout, &targets.hdr_view);
        let finish_bg = Self::make_finish_bg(
            &device,
            &finish_layout,
            &targets.hdr_view,
            &targets.glow_view,
            &targets.depth_view,
        );

        // Compile WGSL shader modules
        let terrain_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("terrain_wgsl"),
            source: wgpu::ShaderSource::Wgsl(
                concat!(include_str!("shaders/common.wgsl"), include_str!("shaders/terrain.wgsl")).into(),
            ),
        });
        let struct_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("structures_wgsl"),
            source: wgpu::ShaderSource::Wgsl(
                concat!(include_str!("shaders/common.wgsl"), include_str!("shaders/structures.wgsl")).into(),
            ),
        });
        let car_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("car_wgsl"),
            source: wgpu::ShaderSource::Wgsl(
                concat!(include_str!("shaders/common.wgsl"), include_str!("shaders/car.wgsl")).into(),
            ),
        });
        let foliage_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("foliage_wgsl"),
            source: wgpu::ShaderSource::Wgsl(
                concat!(include_str!("shaders/common.wgsl"), include_str!("shaders/foliage.wgsl")).into(),
            ),
        });
        let sky_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sky_wgsl"),
            source: wgpu::ShaderSource::Wgsl(
                concat!(include_str!("shaders/common.wgsl"), include_str!("shaders/sky.wgsl")).into(),
            ),
        });
        let rain_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rain_wgsl"),
            source: wgpu::ShaderSource::Wgsl(
                concat!(include_str!("shaders/common.wgsl"), include_str!("shaders/rain.wgsl")).into(),
            ),
        });
        let smoke_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("smoke_wgsl"),
            source: wgpu::ShaderSource::Wgsl(
                concat!(include_str!("shaders/common.wgsl"), include_str!("shaders/smoke.wgsl")).into(),
            ),
        });
        let glow_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("glow_wgsl"),
            source: wgpu::ShaderSource::Wgsl(
                concat!(include_str!("shaders/common.wgsl"), include_str!("shaders/glow.wgsl")).into(),
            ),
        });
        let finish_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("finish_wgsl"),
            source: wgpu::ShaderSource::Wgsl(
                concat!(include_str!("shaders/common.wgsl"), include_str!("shaders/finish.wgsl")).into(),
            ),
        });

        // Vertex buffer layouts
        let terrain_vbl = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<TerrainVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x2],
        };
        let struct_vbl = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<StructureVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x3],
        };
        let car_vbl = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<CarVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x3, 3 => Uint32],
        };
        let plate_vbl = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<PlateVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x2],
        };
        let flower_vbl = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<FlowerVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x3, 3 => Float32x2, 4 => Float32],
        };
        let card_vbl = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<FoliageCardVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x2],
        };
        let cypress_vbl = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<CypressVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x2, 3 => Float32x3],
        };
        let inst_vbl_3 = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<InstanceData>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &wgpu::vertex_attr_array![
                3 => Float32x4, 4 => Float32x4, 5 => Float32x4, 6 => Float32x4, 7 => Float32x4
            ],
        };
        let inst_vbl_4 = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<InstanceData>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &wgpu::vertex_attr_array![
                4 => Float32x4, 5 => Float32x4, 6 => Float32x4, 7 => Float32x4, 8 => Float32x4
            ],
        };
        let inst_vbl_5 = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<InstanceData>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &wgpu::vertex_attr_array![
                5 => Float32x4, 6 => Float32x4, 7 => Float32x4, 8 => Float32x4, 9 => Float32x4
            ],
        };

        let make_layout = |label: &str, bgls: &[&wgpu::BindGroupLayout]| {
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: bgls,
                push_constant_ranges: &[],
            })
        };

        let pl_global = make_layout("pl_global", &[&global_layout]);
        let pl_global_tex = make_layout("pl_global_tex", &[&global_layout, &single_tex_layout]);
        let pl_global_obj = make_layout("pl_global_obj", &[&global_layout, &obj_layout]);
        let pl_plate = make_layout(
            "pl_plate",
            &[&global_layout, &obj_layout, &single_tex_layout],
        );
        let pl_sky = make_layout("pl_sky", &[&global_layout, &sky_tex_layout]);
        let pl_rain = make_layout("pl_rain", &[&global_layout, &rain_u_layout]);
        let pl_glow = make_layout("pl_glow", &[&global_layout, &glow_layout]);
        let pl_finish = make_layout("pl_finish", &[&global_layout, &finish_layout]);

        #[allow(clippy::too_many_arguments)]
        let make_color_pipe = |label: &str,
                               layout: &wgpu::PipelineLayout,
                               sm: &wgpu::ShaderModule,
                               vs: &str,
                               fs: &str,
                               vbls: &[wgpu::VertexBufferLayout],
                               cull: Option<wgpu::Face>,
                               depth_write: bool,
                               depth_cmp: wgpu::CompareFunction,
                               blend: Option<wgpu::BlendState>,
                               samples: u32,
                               target_fmt: wgpu::TextureFormat| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(layout),
                vertex: wgpu::VertexState {
                    module: sm,
                    entry_point: Some(vs),
                    buffers: vbls,
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: sm,
                    entry_point: Some(fs),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: target_fmt,
                        blend,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: cull,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: depth_write,
                    depth_compare: depth_cmp,
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count: samples,
                    mask: !0,
                    alpha_to_coverage_enabled: false,
                },
                multiview: None,
                cache: None,
            })
        };

        let make_shadow_pipe = |label: &str,
                                layout: &wgpu::PipelineLayout,
                                sm: &wgpu::ShaderModule,
                                vs: &str,
                                fs: Option<&str>,
                                vbls: &[wgpu::VertexBufferLayout],
                                cull: Option<wgpu::Face>| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(layout),
                vertex: wgpu::VertexState {
                    module: sm,
                    entry_point: Some(vs),
                    buffers: vbls,
                    compilation_options: Default::default(),
                },
                fragment: fs.map(|entry| wgpu::FragmentState {
                    module: sm,
                    entry_point: Some(entry),
                    targets: &[],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: cull,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: true,
                    depth_compare: wgpu::CompareFunction::LessEqual,
                    stencil: Default::default(),
                    bias: wgpu::DepthBiasState {
                        constant: 2,
                        slope_scale: 1.5,
                        clamp: 0.0,
                    },
                }),
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: None,
            })
        };

        let sky_msaa = make_color_pipe(
            "sky_msaa",
            &pl_sky,
            &sky_sm,
            "vs_main",
            "fs_main",
            &[],
            None,
            false,
            wgpu::CompareFunction::LessEqual,
            None,
            1,
            HDR_FORMAT,
        );
        let sky_1x = make_color_pipe(
            "sky_1x",
            &pl_sky,
            &sky_sm,
            "vs_main",
            "fs_main",
            &[],
            None,
            false,
            wgpu::CompareFunction::LessEqual,
            None,
            1,
            HDR_FORMAT,
        );

        let terrain_msaa = make_color_pipe(
            "terrain_msaa",
            &pl_global_tex,
            &terrain_sm,
            "vs_main",
            "fs_main",
            &[terrain_vbl.clone()],
            Some(wgpu::Face::Back),
            true,
            wgpu::CompareFunction::Less,
            None,
            1,
            HDR_FORMAT,
        );
        let terrain_1x = make_color_pipe(
            "terrain_1x",
            &pl_global_tex,
            &terrain_sm,
            "vs_main",
            "fs_main",
            &[terrain_vbl],
            Some(wgpu::Face::Back),
            true,
            wgpu::CompareFunction::Less,
            None,
            1,
            HDR_FORMAT,
        );

        let struct_msaa = make_color_pipe(
            "struct_msaa",
            &pl_global_obj,
            &struct_sm,
            "vs_main",
            "fs_main",
            &[struct_vbl.clone()],
            Some(wgpu::Face::Back),
            true,
            wgpu::CompareFunction::Less,
            None,
            1,
            HDR_FORMAT,
        );
        let struct_1x = make_color_pipe(
            "struct_1x",
            &pl_global_obj,
            &struct_sm,
            "vs_main",
            "fs_main",
            &[struct_vbl.clone()],
            Some(wgpu::Face::Back),
            true,
            wgpu::CompareFunction::Less,
            None,
            1,
            HDR_FORMAT,
        );
        let struct_shadow = make_shadow_pipe(
            "struct_shadow",
            &pl_global_obj,
            &struct_sm,
            "vs_shadow",
            None,
            &[struct_vbl.clone()],
            Some(wgpu::Face::Back),
        );
        let petal_msaa = make_color_pipe(
            "petal_msaa",
            &pl_global,
            &struct_sm,
            "vs_petal",
            "fs_petal",
            &[struct_vbl, inst_vbl_3.clone()],
            Some(wgpu::Face::Back),
            true,
            wgpu::CompareFunction::Less,
            None,
            1,
            HDR_FORMAT,
        );

        let car_msaa = make_color_pipe(
            "car_msaa",
            &pl_global_obj,
            &car_sm,
            "vs_main",
            "fs_main",
            &[car_vbl.clone()],
            Some(wgpu::Face::Back),
            true,
            wgpu::CompareFunction::Less,
            None,
            1,
            HDR_FORMAT,
        );
        let car_1x = make_color_pipe(
            "car_1x",
            &pl_global_obj,
            &car_sm,
            "vs_main",
            "fs_main",
            &[car_vbl.clone()],
            Some(wgpu::Face::Back),
            true,
            wgpu::CompareFunction::Less,
            None,
            1,
            HDR_FORMAT,
        );
        let car_shadow = make_shadow_pipe(
            "car_shadow",
            &pl_global_obj,
            &car_sm,
            "vs_shadow",
            None,
            &[car_vbl.clone()],
            Some(wgpu::Face::Back),
        );
        let lens_msaa = make_color_pipe(
            "lens_msaa",
            &pl_global_obj,
            &car_sm,
            "vs_main",
            "fs_lens",
            &[car_vbl.clone()],
            Some(wgpu::Face::Back),
            false,
            wgpu::CompareFunction::Less,
            Some(wgpu::BlendState::ALPHA_BLENDING),
            1,
            HDR_FORMAT,
        );
        let lens_1x = make_color_pipe(
            "lens_1x",
            &pl_global_obj,
            &car_sm,
            "vs_main",
            "fs_lens",
            &[car_vbl],
            Some(wgpu::Face::Back),
            false,
            wgpu::CompareFunction::Less,
            Some(wgpu::BlendState::ALPHA_BLENDING),
            1,
            HDR_FORMAT,
        );
        let plate_msaa = make_color_pipe(
            "plate_msaa",
            &pl_plate,
            &car_sm,
            "vs_plate",
            "fs_plate",
            &[plate_vbl.clone()],
            Some(wgpu::Face::Back),
            true,
            wgpu::CompareFunction::Less,
            None,
            1,
            HDR_FORMAT,
        );
        let plate_1x = make_color_pipe(
            "plate_1x",
            &pl_plate,
            &car_sm,
            "vs_plate",
            "fs_plate",
            &[plate_vbl],
            Some(wgpu::Face::Back),
            true,
            wgpu::CompareFunction::Less,
            None,
            1,
            HDR_FORMAT,
        );

        let bloom_msaa = make_color_pipe(
            "bloom_msaa",
            &pl_global,
            &foliage_sm,
            "vs_bloom",
            "fs_bloom",
            &[flower_vbl.clone(), inst_vbl_5.clone()],
            None,
            true,
            wgpu::CompareFunction::Less,
            None,
            1,
            HDR_FORMAT,
        );
        let bloom_shadow = make_shadow_pipe(
            "bloom_shadow",
            &pl_global,
            &foliage_sm,
            "vs_bloom_shadow",
            None,
            &[flower_vbl.clone(), inst_vbl_5.clone()],
            None,
        );

        let distant_msaa = make_color_pipe(
            "distant_msaa",
            &pl_global_tex,
            &foliage_sm,
            "vs_distant",
            "fs_distant",
            &[card_vbl.clone(), inst_vbl_3.clone()],
            None,
            true,
            wgpu::CompareFunction::Less,
            None,
            1,
            HDR_FORMAT,
        );
        let distant_1x = make_color_pipe(
            "distant_1x",
            &pl_global_tex,
            &foliage_sm,
            "vs_distant",
            "fs_distant",
            &[card_vbl.clone(), inst_vbl_3.clone()],
            None,
            true,
            wgpu::CompareFunction::Less,
            None,
            1,
            HDR_FORMAT,
        );

        let grass_msaa = make_color_pipe(
            "grass_msaa",
            &pl_global_tex,
            &foliage_sm,
            "vs_grass",
            "fs_grass",
            &[card_vbl, inst_vbl_3],
            None,
            true,
            wgpu::CompareFunction::Less,
            None,
            1,
            HDR_FORMAT,
        );

        let cypress_msaa = make_color_pipe(
            "cypress_msaa",
            &pl_global_tex,
            &foliage_sm,
            "vs_cypress",
            "fs_cypress",
            &[cypress_vbl.clone(), inst_vbl_4.clone()],
            None,
            true,
            wgpu::CompareFunction::Less,
            None,
            1,
            HDR_FORMAT,
        );
        let cypress_1x = make_color_pipe(
            "cypress_1x",
            &pl_global_tex,
            &foliage_sm,
            "vs_cypress",
            "fs_cypress",
            &[cypress_vbl.clone(), inst_vbl_4.clone()],
            None,
            true,
            wgpu::CompareFunction::Less,
            None,
            1,
            HDR_FORMAT,
        );
        let cypress_shadow = make_shadow_pipe(
            "cypress_shadow",
            &pl_global_tex,
            &foliage_sm,
            "vs_cypress_shadow",
            Some("fs_cypress_shadow"),
            &[cypress_vbl, inst_vbl_4],
            None,
        );

        let rain_corner_vbl = wgpu::VertexBufferLayout {
            array_stride: 8,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![0 => Float32x2],
        };
        let rain_anchor_vbl = wgpu::VertexBufferLayout {
            array_stride: 16,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &wgpu::vertex_attr_array![1 => Float32x4],
        };
        let rain_msaa = make_color_pipe(
            "rain_msaa",
            &pl_rain,
            &rain_sm,
            "vs_main",
            "fs_main",
            &[rain_corner_vbl.clone(), rain_anchor_vbl],
            None,
            false,
            wgpu::CompareFunction::Less,
            Some(wgpu::BlendState::ALPHA_BLENDING),
            1,
            HDR_FORMAT,
        );
        let smoke_inst_vbl = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<SmokeInstance>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &wgpu::vertex_attr_array![1 => Float32x4, 2 => Float32x4],
        };
        let smoke_msaa = make_color_pipe(
            "smoke_msaa",
            &pl_global,
            &smoke_sm,
            "vs_main",
            "fs_main",
            &[rain_corner_vbl, smoke_inst_vbl],
            None,
            false,
            wgpu::CompareFunction::Less,
            Some(wgpu::BlendState::ALPHA_BLENDING),
            1,
            HDR_FORMAT,
        );

        let make_fs_pipe = |label: &str,
                            layout: &wgpu::PipelineLayout,
                            sm: &wgpu::ShaderModule,
                            fmt: wgpu::TextureFormat| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(layout),
                vertex: wgpu::VertexState {
                    module: sm,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: sm,
                    entry_point: Some("fs_main"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: fmt,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: None,
            })
        };
        let glow_pipe = make_fs_pipe("glow_pipe", &pl_glow, &glow_sm, HDR_FORMAT);
        let finish_pipe = make_fs_pipe("finish_pipe", &pl_finish, &finish_sm, config.format);

        // Bake 16-angle flower atlas (2048x256 Rgba8UnormSrgb)
        let flower_cpu = build_flower_geometry();
        let flower_mesh = upload_mesh(&device, "flower", &flower_cpu.vertices, &flower_cpu.indices);
        let atlas_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("flower_atlas"),
            size: wgpu::Extent3d {
                width: 2048,
                height: 256,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let atlas_view = atlas_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let atlas_bg = make_single_bg("atlas_bg", &atlas_view);

        {
            let bake_pipe = make_color_pipe(
                "bake_atlas",
                &pl_global,
                &foliage_sm,
                "vs_bake",
                "fs_bake",
                &[flower_vbl, inst_vbl_5],
                None,
                true,
                wgpu::CompareFunction::Less,
                None,
                1,
                wgpu::TextureFormat::Rgba8UnormSrgb,
            );
            let bake_depth = device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some("bake_depth"),
                    size: wgpu::Extent3d {
                        width: 2048,
                        height: 256,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: DEPTH_FORMAT,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                    view_formats: &[],
                })
                .create_view(&wgpu::TextureViewDescriptor::default());
            let bake_instances: Vec<InstanceData> = (0..16)
                .map(|i| {
                    let mat = Mat4::from_translation(Vec3::new(i as f32 - 7.5, 0.0, 0.0))
                        * Mat4::from_rotation_y(i as f32 * PI / 8.0);
                    InstanceData {
                        model: mat.to_cols_array_2d(),
                        color: [1.0; 4],
                    }
                })
                .collect();
            let bake_ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("bake_inst"),
                contents: bytemuck::cast_slice(&bake_instances),
                usage: wgpu::BufferUsages::VERTEX,
            });
            let ortho = Mat4::orthographic_rh(-8.0, 8.0, 0.0, 2.0, 0.1, 5.0);
            let view = Mat4::from_translation(Vec3::new(0.0, 0.0, -2.0));
            let vp = ortho * view;
            let mut fu: FrameUniforms = bytemuck::Zeroable::zeroed();
            fu.view_proj = vp.to_cols_array_2d();
            queue.write_buffer(&frame_ub, 0, bytemuck::bytes_of(&fu));

            let mut enc = device.create_command_encoder(&Default::default());
            {
                let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("bake_pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &atlas_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &bake_depth,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(1.0),
                            store: wgpu::StoreOp::Discard,
                        }),
                        stencil_ops: None,
                    }),
                    ..Default::default()
                });
                rp.set_pipeline(&bake_pipe);
                rp.set_bind_group(0, &global_bg_shadow, &[]);
                rp.set_vertex_buffer(0, flower_mesh.vb.slice(..));
                rp.set_vertex_buffer(1, bake_ib.slice(..));
                rp.set_index_buffer(flower_mesh.ib.slice(..), wgpu::IndexFormat::Uint32);
                rp.draw_indexed(0..flower_mesh.index_count, 0, 0..16);
            }
            queue.submit([enc.finish()]);
        }

        // Static meshes
        let car_geo = crate::car::build_car_geometry();
        let car_body_mesh = upload_car_part(&device, "car_body", &car_geo.body_opaque);
        let car_lens_mesh = upload_car_part(&device, "car_lens", &car_geo.body_lens);
        let car_wheel_meshes = [
            upload_car_part(&device, "wheel0", &car_geo.wheels[0]),
            upload_car_part(&device, "wheel1", &car_geo.wheels[1]),
            upload_car_part(&device, "wheel2", &car_geo.wheels[2]),
            upload_car_part(&device, "wheel3", &car_geo.wheels[3]),
        ];
        let car_plate_mesh = upload_mesh(
            &device,
            "car_plate",
            &car_geo.plate_vertices,
            &car_geo.plate_indices,
        );

        let (card_v, card_i) = build_card_mesh();
        let card_mesh = upload_mesh(&device, "card", &card_v, &card_i);
        let (tuft_v, tuft_i) = build_tuft_mesh();
        let tuft_mesh = upload_mesh(&device, "tuft", &tuft_v, &tuft_i);
        let (cyp_v, cyp_i) = build_cypress_mesh();
        let cypress_mesh = upload_mesh(&device, "cypress", &cyp_v, &cyp_i);
        let (pet_v, pet_i) = build_petal_mesh();
        let petal_mesh = upload_mesh(&device, "petal", &pet_v, &pet_i);

        let near_inst_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("near_inst"),
            size: (MAX_NEAR_FLOWERS * std::mem::size_of::<InstanceData>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let petal_inst_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("petal_inst"),
            size: (MAX_PETALS * std::mem::size_of::<InstanceData>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let make_inst_buf = |label, cap: usize| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: (cap * std::mem::size_of::<InstanceData>()) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let all_cypress_cap = 512usize;
        let all_cards_cap = 65536usize;
        let all_grass_cap = 32768usize;
        let all_cypress_buf = make_inst_buf("all_cypress", all_cypress_cap);
        let all_cards_buf = make_inst_buf("all_cards", all_cards_cap);
        let all_grass_buf = make_inst_buf("all_grass", all_grass_cap);
        let max_tiles = 81usize;
        let all_terrain_vb = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("all_terrain_vb"),
            size: (max_tiles * 33 * 33 * std::mem::size_of::<TerrainVertex>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let all_terrain_ib = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("all_terrain_ib"),
            size: (max_tiles * 32 * 32 * 6 * std::mem::size_of::<u32>()) as u64,
            usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let rain_corners: [[f32; 2]; 4] = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]];
        let rain_indices: [u32; 6] = [0, 1, 2, 0, 2, 3];
        let rain_quad_vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("rain_quad_vb"),
            contents: bytemuck::cast_slice(&rain_corners),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let rain_quad_ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("rain_quad_ib"),
            contents: bytemuck::cast_slice(&rain_indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        let rain_anchor_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rain_anchors"),
            size: (RAIN_TOTAL * std::mem::size_of::<[f32; 4]>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let smoke_inst_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("smoke_inst"),
            size: (MAX_SMOKE * std::mem::size_of::<SmokeInstance>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Self {
            device,
            queue,
            surface,
            config,
            targets,
            global_layout,
            glow_layout,
            finish_layout,
            frame_ub,
            obj_ub,
            obj_stride: align,
            max_obj_slots,
            obj_bg,
            linear_samp,
            repeat_samp,
            shadow_samp,
            shadow_view,
            env_cube_view,
            env_face_views,
            env_depth_view,
            global_bg_main,
            global_bg_shadow,
            global_bg_probe,
            global_bg_mirror,
            lane_bg,
            atlas_bg,
            evergreen_bg,
            grasses_bg,
            sky_bg,
            plate_bg,
            rain_u_buf,
            rain_u_bg,
            glow_bg,
            finish_bg,
            sky_msaa,
            sky_1x,
            terrain_msaa,
            terrain_1x,
            struct_msaa,
            struct_1x,
            struct_shadow,
            petal_msaa,
            car_msaa,
            car_1x,
            car_shadow,
            lens_msaa,
            lens_1x,
            plate_msaa,
            plate_1x,
            bloom_msaa,
            bloom_shadow,
            distant_msaa,
            distant_1x,
            grass_msaa,
            cypress_msaa,
            cypress_1x,
            cypress_shadow,
            rain_msaa,
            smoke_msaa,
            glow_pipe,
            finish_pipe,
            car_body_mesh,
            car_lens_mesh,
            car_wheel_meshes,
            car_plate_mesh,
            flower_mesh,
            card_mesh,
            tuft_mesh,
            cypress_mesh,
            petal_mesh,
            near_inst_buf,
            near_inst_count: 0,
            petal_inst_buf,
            petal_inst_count: 0,
            all_cypress_buf,
            all_cypress_cap,
            all_cypress_count: 0,
            all_cards_buf,
            all_cards_cap,
            all_cards_count: 0,
            all_grass_buf,
            all_grass_cap,
            all_grass_count: 0,
            all_terrain_vb,
            all_terrain_ib,
            all_terrain_indices: 0,
            terrain_v_scratch: Vec::with_capacity(max_tiles * 33 * 33),
            terrain_i_scratch: Vec::with_capacity(max_tiles * 32 * 32 * 6),
            cypress_scratch: Vec::with_capacity(all_cypress_cap),
            cards_scratch: Vec::with_capacity(all_cards_cap),
            grass_scratch: Vec::with_capacity(all_grass_cap),
            obj_scratch: vec![0u8; max_obj_slots * align as usize],
            rain_quad_vb,
            rain_quad_ib,
            rain_anchor_buf,
            smoke_inst_buf,
            smoke_inst_count: 0,
            tiles: HashMap::new(),
            next_probe_time: 0.0,
        }
    }

    fn make_glow_bg(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        hdr_view: &wgpu::TextureView,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("glow_bg"),
            layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(hdr_view),
            }],
        })
    }

    fn make_finish_bg(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        hdr_view: &wgpu::TextureView,
        glow_view: &wgpu::TextureView,
        depth_view: &wgpu::TextureView,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("finish_bg"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(hdr_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(glow_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(depth_view),
                },
            ],
        })
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        self.config.width = width;
        self.config.height = height;
        self.surface.configure(&self.device, &self.config);
        self.targets = RenderTargets::new(&self.device, width, height);
        self.global_bg_main = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("global_main"),
            layout: &self.global_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.frame_ub.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.linear_samp),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.repeat_samp),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&self.shadow_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Sampler(&self.shadow_samp),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(&self.env_cube_view),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(&self.targets.mirror_view),
                },
            ],
        });
        self.glow_bg = Self::make_glow_bg(&self.device, &self.glow_layout, &self.targets.hdr_view);
        self.finish_bg = Self::make_finish_bg(
            &self.device,
            &self.finish_layout,
            &self.targets.hdr_view,
            &self.targets.glow_view,
            &self.targets.depth_view,
        );
    }

    pub fn sync_farm(&mut self, farm: &FarmCpu, near_dirty: bool) {
        let tiles_changed = !farm.removed.is_empty() || !farm.newly_added.is_empty();
        for key in &farm.removed {
            self.tiles.remove(key);
        }
        for key in &farm.newly_added {
            if let Some(t) = farm.tiles.get(key) {
                let structures = if !t.struct_indices.is_empty() {
                    Some(upload_mesh(
                        &self.device,
                        "structs",
                        &t.struct_verts,
                        &t.struct_indices,
                    ))
                } else {
                    None
                };
                let rotor = t.rotor_pos.map(|pos| {
                    (
                        upload_mesh(&self.device, "rotor", &t.rotor_verts, &t.rotor_indices),
                        pos,
                    )
                });
                self.tiles.insert(
                    *key,
                    TileGpu {
                        i: t.i,
                        j: t.j,
                        terrain_first: 0,
                        terrain_count: 0,
                        terrain_base_vert: 0,
                        card_first: 0,
                        card_count: 0,
                        grass_first: 0,
                        grass_count: 0,
                        structures,
                        rotor,
                    },
                );
            }
        }
        if tiles_changed {
            self.terrain_v_scratch.clear();
            self.terrain_i_scratch.clear();
            self.cypress_scratch.clear();
            self.cards_scratch.clear();
            self.grass_scratch.clear();
            let keys_order: Vec<(i32, i32)> = self.tiles.keys().copied().collect();
            for key in keys_order {
                if let (Some(t), Some(gpu_t)) = (farm.tiles.get(&key), self.tiles.get_mut(&key)) {
                    let base = self.terrain_v_scratch.len() as u32;
                    let t_first = self.terrain_i_scratch.len() as u32;
                    self.terrain_v_scratch.extend_from_slice(&t.terrain_verts);
                    self.terrain_i_scratch.extend_from_slice(&t.terrain_indices);
                    gpu_t.terrain_base_vert = base as i32;
                    gpu_t.terrain_first = t_first;
                    gpu_t.terrain_count = t.terrain_indices.len() as u32;

                    gpu_t.card_first = self.cards_scratch.len() as u32;
                    gpu_t.card_count = t.card_instances.len() as u32;
                    self.cards_scratch.extend_from_slice(&t.card_instances);

                    gpu_t.grass_first = self.grass_scratch.len() as u32;
                    gpu_t.grass_count = t.grass_instances.len() as u32;
                    self.grass_scratch.extend_from_slice(&t.grass_instances);

                    self.cypress_scratch.extend_from_slice(&t.cypress_instances);
                }
            }
            self.all_terrain_indices = self.terrain_i_scratch.len() as u32;
            if !self.terrain_v_scratch.is_empty() {
                self.queue.write_buffer(
                    &self.all_terrain_vb,
                    0,
                    bytemuck::cast_slice(&self.terrain_v_scratch),
                );
                self.queue.write_buffer(
                    &self.all_terrain_ib,
                    0,
                    bytemuck::cast_slice(&self.terrain_i_scratch),
                );
            }
            if self.cypress_scratch.len() > self.all_cypress_cap {
                self.all_cypress_cap = self.cypress_scratch.len().next_power_of_two();
                self.all_cypress_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("all_cypress"),
                    size: (self.all_cypress_cap * std::mem::size_of::<InstanceData>()) as u64,
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
            }
            if self.cards_scratch.len() > self.all_cards_cap {
                self.all_cards_cap = self.cards_scratch.len().next_power_of_two();
                self.all_cards_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("all_cards"),
                    size: (self.all_cards_cap * std::mem::size_of::<InstanceData>()) as u64,
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
            }
            if self.grass_scratch.len() > self.all_grass_cap {
                self.all_grass_cap = self.grass_scratch.len().next_power_of_two();
                self.all_grass_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("all_grass"),
                    size: (self.all_grass_cap * std::mem::size_of::<InstanceData>()) as u64,
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
            }
            self.all_cypress_count = self.cypress_scratch.len() as u32;
            if !self.cypress_scratch.is_empty() {
                self.queue.write_buffer(
                    &self.all_cypress_buf,
                    0,
                    bytemuck::cast_slice(&self.cypress_scratch),
                );
            }
            self.all_cards_count = self.cards_scratch.len() as u32;
            if !self.cards_scratch.is_empty() {
                self.queue.write_buffer(
                    &self.all_cards_buf,
                    0,
                    bytemuck::cast_slice(&self.cards_scratch),
                );
            }
            self.all_grass_count = self.grass_scratch.len() as u32;
            if !self.grass_scratch.is_empty() {
                self.queue.write_buffer(
                    &self.all_grass_buf,
                    0,
                    bytemuck::cast_slice(&self.grass_scratch),
                );
            }
        }
        if near_dirty {
            self.near_inst_count = farm.near_flowers.len() as u32;
            if !farm.near_flowers.is_empty() {
                self.queue.write_buffer(
                    &self.near_inst_buf,
                    0,
                    bytemuck::cast_slice(&farm.near_flowers),
                );
            }
        }
        self.petal_inst_count = farm.petals.len() as u32;
        if !farm.petals.is_empty() {
            self.queue
                .write_buffer(&self.petal_inst_buf, 0, bytemuck::cast_slice(&farm.petals));
        }
    }

    pub fn sync_rain(&mut self, rain: &mut RainSystem) {
        if rain.dirty {
            self.queue.write_buffer(
                &self.rain_anchor_buf,
                0,
                bytemuck::cast_slice(&rain.anchors),
            );
            rain.dirty = false;
        }
        let ru = RainUniform {
            axle_speed: [rain.axle[0], rain.axle[1], rain.axle[2], rain.speed],
            forward_pad: [rain.forward[0], rain.forward[1], 0.0, 0.0],
        };
        self.queue.write_buffer(&self.rain_u_buf, 0, bytemuck::bytes_of(&ru));
    }

    pub fn sync_smoke(&mut self, smoke: &SmokeSystem) {
        self.smoke_inst_count = smoke.gpu_instances.len() as u32;
        if !smoke.gpu_instances.is_empty() {
            self.queue.write_buffer(
                &self.smoke_inst_buf,
                0,
                bytemuck::cast_slice(&smoke.gpu_instances),
            );
        }
    }

    pub fn reset_probe(&mut self) {
        self.next_probe_time = 0.0;
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render<F>(
        &mut self,
        car_state: &CarState,
        car_model: &CarModel,
        car_world_d: DMat4,
        cam_pos_d: DVec3,
        cam_view_d: DMat4,
        cam_proj_d: DMat4,
        sun_target_d: DVec3,
        sun_pos_d: DVec3,
        yaw: f32,
        rain_val: f32,
        elapsed: f32,
        contact: f32,
        draw_hud: F,
    ) -> Result<(), wgpu::SurfaceError>
    where
        F: FnOnce(&wgpu::Device, &wgpu::Queue, &mut wgpu::CommandEncoder, &wgpu::TextureView),
    {
        let output = self.surface.get_current_texture()?;
        let swap_view = output
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        let cam_pos = cam_pos_d.as_vec3();
        let cam_view = cam_view_d.as_mat4();
        let cam_proj = cam_proj_d.as_mat4();
        let cam_vp_d = cam_proj_d * cam_view_d;

        // Lighting & weather colors matching main.js
        let fog_col = srgb_hex_vec4(0x729fc2).lerp(srgb_hex_vec4(0x81949e), rain_val);
        let amb_sky = srgb_hex_vec4(0x94baff).lerp(srgb_hex_vec4(0xb4cdee), rain_val);
        let amb_gnd = srgb_hex_vec4(0x66649d).lerp(srgb_hex_vec4(0x695851), rain_val);
        let sun_col = srgb_hex_vec4(0xffe4ae);
        let sun_int = 2.15 + 0.55 * rain_val;
        let sun_dir = (sun_pos_d - sun_target_d).normalize().as_vec3();

        let lamp0_pos_d = car_world_d.transform_point3(DVec3::new(-0.56, 0.678, -2.06));
        let lamp0_pos = lamp0_pos_d.as_vec3();
        let lamp0_dir = (car_world_d.transform_point3(DVec3::new(-1.35, -0.4, -10.0))
            - lamp0_pos_d)
            .normalize()
            .as_vec3();
        let lamp1_pos_d = car_world_d.transform_point3(DVec3::new(0.56, 0.678, -2.06));
        let lamp1_pos = lamp1_pos_d.as_vec3();
        let lamp1_dir = (car_world_d.transform_point3(DVec3::new(1.35, -0.4, -10.0))
            - lamp1_pos_d)
            .normalize()
            .as_vec3();

        let sun_view_d = DMat4::look_at_rh(sun_pos_d, sun_target_d, DVec3::Y);
        let sun_proj_d = DMat4::orthographic_rh(-22.0, 22.0, -22.0, 22.0, 1.0, 100.0);
        let sun_vp_d = sun_proj_d * sun_view_d;
        let sun_vp = sun_vp_d.as_mat4();

        // Upload object transforms in f64-premultiplied form (slot 0 = identity, slot 1 = car body, 2..6 = wheels, 6+ = rotors)
        let mut obj_slots: Vec<DMat4> = Vec::with_capacity(self.max_obj_slots);
        obj_slots.push(DMat4::IDENTITY);
        obj_slots.push(car_model.body_matrix_d(car_world_d));
        for w in 0..4 {
            obj_slots.push(car_model.wheel_matrix_d(car_world_d, w));
        }
        let mut rotor_draws: Vec<((i32, i32), u32)> = Vec::new();
        let tile_keys: Vec<(i32, i32)> = self.tiles.keys().copied().collect();
        for &key in &tile_keys {
            if let Some(tile) = self.tiles.get(&key) {
                if let Some((_, pos)) = tile.rotor {
                    if obj_slots.len() < self.max_obj_slots {
                        let slot = obj_slots.len() as u32;
                        obj_slots.push(
                            DMat4::from_translation(pos.as_dvec3())
                                * DMat4::from_rotation_z((0.56 - elapsed * 0.43) as f64),
                        );
                        rotor_draws.push((key, slot));
                    }
                }
            }
        }
        let used_bytes = obj_slots.len() * self.obj_stride as usize;
        let obj_bytes = std::mem::size_of::<ObjectUniform>();
        for (i, m_d) in obj_slots.iter().enumerate() {
            let off = i * self.obj_stride as usize;
            let obj_u = ObjectUniform {
                model: m_d.as_mat4().to_cols_array_2d(),
                mvp: (cam_vp_d * *m_d).as_mat4().to_cols_array_2d(),
                sun_mvp: (sun_vp_d * *m_d).as_mat4().to_cols_array_2d(),
            };
            self.obj_scratch[off..off + obj_bytes].copy_from_slice(bytemuck::bytes_of(&obj_u));
        }
        self.queue.write_buffer(&self.obj_ub, 0, &self.obj_scratch[..used_bytes]);

        // Compute screen-space sun direction for god-rays
        let dir_view = (cam_view * Vec4::from((sun_dir, 0.0))).truncate();
        let t_vis = ((-dir_view.z - 0.42) / (0.8 - 0.42)).clamp(0.0, 1.0);
        let visible = t_vis * t_vis * (3.0 - 2.0 * t_vis);
        let dir_clip = cam_proj * Vec4::from((dir_view, 1.0));
        let ndc_sun = if dir_clip.w.abs() > 1e-5 {
            dir_clip.truncate() / dir_clip.w
        } else {
            Vec3::ZERO
        };
        let light_uv = Vec3::new(ndc_sun.x * 0.5 + 0.5, 0.5 - ndc_sun.y * 0.5, visible);

        // Compute planar mirror reflection matrix when raining
        let mut mirror_vp = Mat4::IDENTITY;
        let mut mirror_view = Mat4::IDENTITY;
        if rain_val > 0.001 {
            let origin = car_world_d.transform_point3(DVec3::ZERO);
            let ground = DVec3::new(origin.x, height(origin.x, -origin.z), origin.z);
            let mut normal = DVec3::Y;
            if (contact - 1.0).abs() < 1e-4 {
                normal = car_world_d.transform_vector3(DVec3::Y).normalize();
            }
            let reflect_pt = |p: DVec3| p - 2.0 * (p - ground).dot(normal) * normal;
            let reflect_dir = |d: DVec3| d - 2.0 * d.dot(normal) * normal;
            let refl_pos = reflect_pt(cam_pos_d);
            let cam_inv_d = cam_view_d.inverse();
            let cam_up = cam_inv_d.transform_vector3(DVec3::Y);
            let cam_fwd = cam_inv_d.transform_vector3(DVec3::NEG_Z);
            let refl_up = reflect_dir(cam_up).normalize();
            let refl_fwd = reflect_dir(cam_fwd).normalize();
            let mirror_view_d = DMat4::look_at_rh(refl_pos, refl_pos + refl_fwd, refl_up);
            mirror_view = mirror_view_d.as_mat4();
            mirror_vp = (cam_proj_d * mirror_view_d).as_mat4();
        }

        let (sin_a, cos_a) = (car_state.angle as f32).sin_cos();
        let base_uniform = FrameUniforms {
            view_proj: cam_vp_d.as_mat4().to_cols_array_2d(),
            view: cam_view.to_cols_array_2d(),
            proj: cam_proj.to_cols_array_2d(),
            inv_view: cam_view.inverse().to_cols_array_2d(),
            sun_vp: sun_vp.to_cols_array_2d(),
            mirror_vp: mirror_vp.to_cols_array_2d(),
            camera_pos: [cam_pos.x, cam_pos.y, cam_pos.z, 0.013 + 0.001 * rain_val],
            car_vec: [car_state.x as f32, -(car_state.s as f32), cos_a, sin_a],
            boom_rain: [-yaw.sin(), yaw.cos(), rain_val, elapsed],
            weather2: [
                contact,
                0.0,
                crate::farm::DETAIL_RADIUS,
                if car_state.braking { 3.2 } else { 0.95 },
            ],
            fog_color: fog_col.into(),
            ambient_sky: amb_sky.into(),
            ambient_ground: amb_gnd.into(),
            sun_dir_int: [sun_dir.x, sun_dir.y, sun_dir.z, sun_int],
            sun_color: sun_col.into(),
            car_emissives: [
                car_model.lamp_emissive,
                car_model.reverse_emissive,
                car_model.headlight_emissive,
                0.0,
            ],
            lamp0_pos: [lamp0_pos.x, lamp0_pos.y, lamp0_pos.z, 0.0],
            lamp0_dir: [lamp0_dir.x, lamp0_dir.y, lamp0_dir.z, 0.0],
            lamp1_pos: [lamp1_pos.x, lamp1_pos.y, lamp1_pos.z, 0.0],
            lamp1_dir: [lamp1_dir.x, lamp1_dir.y, lamp1_dir.z, 0.0],
            screen_info: [light_uv.x, light_uv.y, light_uv.z, 0.9 - 0.57 * rain_val],
            pixel_size: [
                1.0 / self.targets.width as f32,
                1.0 / self.targets.height as f32,
                self.targets.width as f32,
                self.targets.height as f32,
            ],
        };

        // 1. Dynamic Cubemap Probe Pass (amortized every 0.24s)
        if elapsed >= self.next_probe_time {
            self.next_probe_time = elapsed + 0.24;
            let probe_origin = (car_world_d.transform_point3(DVec3::ZERO)
                + DVec3::new(0.0, 1.4, 0.0))
            .as_vec3();
            let cube_proj = Mat4::perspective_rh(PI * 0.5, 1.0, 0.2, 500.0);
            let dirs = [
                (Vec3::X, Vec3::NEG_Y),
                (Vec3::NEG_X, Vec3::NEG_Y),
                (Vec3::Y, Vec3::Z),
                (Vec3::NEG_Y, Vec3::NEG_Z),
                (Vec3::Z, Vec3::NEG_Y),
                (Vec3::NEG_Z, Vec3::NEG_Y),
            ];
            for (face, (dir, up)) in dirs.into_iter().enumerate() {
                let mut fu = base_uniform;
                let fv = Mat4::look_at_rh(probe_origin, probe_origin + dir, up);
                fu.view = fv.to_cols_array_2d();
                fu.proj = cube_proj.to_cols_array_2d();
                fu.view_proj = (cube_proj * fv).to_cols_array_2d();
                fu.inv_view = fv.inverse().to_cols_array_2d();
                fu.camera_pos = [probe_origin.x, probe_origin.y, probe_origin.z, fu.camera_pos[3]];
                fu.weather2[1] = 1.0; // capture = 1
                self.queue.write_buffer(&self.frame_ub, 0, bytemuck::bytes_of(&fu));

                let mut enc = self.device.create_command_encoder(&Default::default());
                {
                    let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("probe_face"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &self.env_face_views[face],
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                            view: &self.env_depth_view,
                            depth_ops: Some(wgpu::Operations {
                                load: wgpu::LoadOp::Clear(1.0),
                                store: wgpu::StoreOp::Discard,
                            }),
                            stencil_ops: None,
                        }),
                        ..Default::default()
                    });
                    self.draw_world_1x(&mut rp, &self.global_bg_probe, &tile_keys, &rotor_draws, false);
                }
                self.queue.submit([enc.finish()]);
            }
        }

        // Compute camera-frustum visible tile list (~20 tiles instead of 81)
        let cam_inv = cam_view.inverse();
        let cam_fwd_xz = Vec2::new(
            cam_inv.transform_vector3(Vec3::NEG_Z).x,
            cam_inv.transform_vector3(Vec3::NEG_Z).z,
        )
        .normalize_or(Vec2::NEG_Y);
        let cam_xz = Vec2::new(cam_pos.x, cam_pos.z);
        let visible_keys: Vec<(i32, i32)> = tile_keys
            .iter()
            .copied()
            .filter(|k| {
                if let Some(t) = self.tiles.get(k) {
                    let center = Vec2::new(t.i as f32 * 32.0, -(t.j as f32 * 32.0));
                    let to_tile = center - cam_xz;
                    let fwd = to_tile.dot(cam_fwd_xz);
                    let side = (to_tile.x * (-cam_fwd_xz.y) + to_tile.y * cam_fwd_xz.x).abs();
                    fwd > -26.0 && (to_tile.length_squared() < 34.0 * 34.0 || side < fwd * 0.95 + 28.0)
                } else {
                    false
                }
            })
            .collect();

        // 2. Planar Mirror Reflection Pass (when rain > 0.001)
        if rain_val > 0.001 {
            let mut fu = base_uniform;
            fu.view = mirror_view.to_cols_array_2d();
            fu.view_proj = mirror_vp.to_cols_array_2d();
            fu.inv_view = mirror_view.inverse().to_cols_array_2d();
            fu.weather2[1] = 1.0; // capture = 1
            self.queue.write_buffer(&self.frame_ub, 0, bytemuck::bytes_of(&fu));

            let mut enc = self.device.create_command_encoder(&Default::default());
            {
                let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("mirror_pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &self.targets.mirror_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &self.targets.mirror_depth_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(1.0),
                            store: wgpu::StoreOp::Discard,
                        }),
                        stencil_ops: None,
                    }),
                    ..Default::default()
                });
                self.draw_world_1x(&mut rp, &self.global_bg_mirror, &visible_keys, &rotor_draws, true);
            }
            self.queue.submit([enc.finish()]);
        }

        // Upload final main camera uniforms
        self.queue
            .write_buffer(&self.frame_ub, 0, bytemuck::bytes_of(&base_uniform));

        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("main_encoder"),
        });

        // 3. Sun Shadow Map Pass
        {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("shadow_pass"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.shadow_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });

            // Car body + wheels
            rp.set_pipeline(&self.car_shadow);
            rp.set_bind_group(0, &self.global_bg_shadow, &[]);
            rp.set_bind_group(1, &self.obj_bg, &[self.obj_stride as u32]);
            rp.set_vertex_buffer(0, self.car_body_mesh.vb.slice(..));
            rp.set_index_buffer(self.car_body_mesh.ib.slice(..), wgpu::IndexFormat::Uint32);
            rp.draw_indexed(0..self.car_body_mesh.index_count, 0, 0..1);
            for (wi, wm) in self.car_wheel_meshes.iter().enumerate() {
                rp.set_bind_group(1, &self.obj_bg, &[((2 + wi) as u64 * self.obj_stride) as u32]);
                rp.set_vertex_buffer(0, wm.vb.slice(..));
                rp.set_index_buffer(wm.ib.slice(..), wgpu::IndexFormat::Uint32);
                rp.draw_indexed(0..wm.index_count, 0, 0..1);
            }

            // Structures & Rotors (cull tiles outside 22m shadow box)
            let car_x = car_state.x as f32;
            let car_s = car_state.s as f32;
            rp.set_pipeline(&self.struct_shadow);
            rp.set_bind_group(1, &self.obj_bg, &[0]);
            for key in &tile_keys {
                if let Some(tile) = self.tiles.get(key) {
                    if (tile.i as f32 * 32.0 - car_x).abs() > 54.0
                        || (tile.j as f32 * 32.0 - car_s).abs() > 54.0
                    {
                        continue;
                    }
                    if let Some(st) = &tile.structures {
                        rp.set_vertex_buffer(0, st.vb.slice(..));
                        rp.set_index_buffer(st.ib.slice(..), wgpu::IndexFormat::Uint32);
                        rp.draw_indexed(0..st.index_count, 0, 0..1);
                    }
                }
            }
            for &(key, slot) in &rotor_draws {
                if let Some(tile) = self.tiles.get(&key) {
                    if (tile.i as f32 * 32.0 - car_x).abs() > 54.0
                        || (tile.j as f32 * 32.0 - car_s).abs() > 54.0
                    {
                        continue;
                    }
                    if let Some((rm, _)) = &tile.rotor {
                        rp.set_bind_group(1, &self.obj_bg, &[(slot as u64 * self.obj_stride) as u32]);
                        rp.set_vertex_buffer(0, rm.vb.slice(..));
                        rp.set_index_buffer(rm.ib.slice(..), wgpu::IndexFormat::Uint32);
                        rp.draw_indexed(0..rm.index_count, 0, 0..1);
                    }
                }
            }

            // Cypress shadow (1 batched instanced draw call)
            if self.all_cypress_count > 0 {
                rp.set_pipeline(&self.cypress_shadow);
                rp.set_bind_group(1, &self.evergreen_bg, &[]);
                rp.set_vertex_buffer(0, self.cypress_mesh.vb.slice(..));
                rp.set_vertex_buffer(1, self.all_cypress_buf.slice(..));
                rp.set_index_buffer(self.cypress_mesh.ib.slice(..), wgpu::IndexFormat::Uint32);
                rp.draw_indexed(0..self.cypress_mesh.index_count, 0, 0..self.all_cypress_count);
            }

            // Near 3D sunflowers shadow
            if self.near_inst_count > 0 {
                rp.set_pipeline(&self.bloom_shadow);
                rp.set_vertex_buffer(0, self.flower_mesh.vb.slice(..));
                rp.set_vertex_buffer(1, self.near_inst_buf.slice(..));
                rp.set_index_buffer(self.flower_mesh.ib.slice(..), wgpu::IndexFormat::Uint32);
                rp.draw_indexed(0..self.flower_mesh.index_count, 0, 0..self.near_inst_count);
            }
        }

        // 4. Main HDR Pass (1x single-sampled for peak ROP bandwidth)
        {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("main_hdr_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.targets.hdr_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.targets.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });

            // Terrain (frustum-culled tiles from single contiguous buffer)
            if self.all_terrain_indices > 0 {
                rp.set_pipeline(&self.terrain_msaa);
                rp.set_bind_group(0, &self.global_bg_main, &[]);
                rp.set_bind_group(1, &self.lane_bg, &[]);
                rp.set_vertex_buffer(0, self.all_terrain_vb.slice(..));
                rp.set_index_buffer(self.all_terrain_ib.slice(..), wgpu::IndexFormat::Uint32);
                for key in &visible_keys {
                    if let Some(tile) = self.tiles.get(key) {
                        rp.draw_indexed(
                            tile.terrain_first..(tile.terrain_first + tile.terrain_count),
                            tile.terrain_base_vert,
                            0..1,
                        );
                    }
                }
            }

            // Structures & Rotors (frustum-culled)
            rp.set_pipeline(&self.struct_msaa);
            rp.set_bind_group(1, &self.obj_bg, &[0]);
            for key in &visible_keys {
                if let Some(tile) = self.tiles.get(key) {
                    if let Some(st) = &tile.structures {
                        rp.set_vertex_buffer(0, st.vb.slice(..));
                        rp.set_index_buffer(st.ib.slice(..), wgpu::IndexFormat::Uint32);
                        rp.draw_indexed(0..st.index_count, 0, 0..1);
                    }
                }
            }
            for &(key, slot) in &rotor_draws {
                if let Some(tile) = self.tiles.get(&key) {
                    if let Some((rm, _)) = &tile.rotor {
                        rp.set_bind_group(1, &self.obj_bg, &[(slot as u64 * self.obj_stride) as u32]);
                        rp.set_vertex_buffer(0, rm.vb.slice(..));
                        rp.set_index_buffer(rm.ib.slice(..), wgpu::IndexFormat::Uint32);
                        rp.draw_indexed(0..rm.index_count, 0, 0..1);
                    }
                }
            }

            // Car opaque, plates, wheels
            rp.set_pipeline(&self.car_msaa);
            rp.set_bind_group(1, &self.obj_bg, &[self.obj_stride as u32]);
            rp.set_vertex_buffer(0, self.car_body_mesh.vb.slice(..));
            rp.set_index_buffer(self.car_body_mesh.ib.slice(..), wgpu::IndexFormat::Uint32);
            rp.draw_indexed(0..self.car_body_mesh.index_count, 0, 0..1);

            for (wi, wm) in self.car_wheel_meshes.iter().enumerate() {
                rp.set_bind_group(1, &self.obj_bg, &[((2 + wi) as u64 * self.obj_stride) as u32]);
                rp.set_vertex_buffer(0, wm.vb.slice(..));
                rp.set_index_buffer(wm.ib.slice(..), wgpu::IndexFormat::Uint32);
                rp.draw_indexed(0..wm.index_count, 0, 0..1);
            }

            rp.set_pipeline(&self.plate_msaa);
            rp.set_bind_group(1, &self.obj_bg, &[self.obj_stride as u32]);
            rp.set_bind_group(2, &self.plate_bg, &[]);
            rp.set_vertex_buffer(0, self.car_plate_mesh.vb.slice(..));
            rp.set_index_buffer(self.car_plate_mesh.ib.slice(..), wgpu::IndexFormat::Uint32);
            rp.draw_indexed(0..self.car_plate_mesh.index_count, 0, 0..1);

            // Cypress trees (1 batched instanced draw)
            if self.all_cypress_count > 0 {
                rp.set_pipeline(&self.cypress_msaa);
                rp.set_bind_group(1, &self.evergreen_bg, &[]);
                rp.set_vertex_buffer(0, self.cypress_mesh.vb.slice(..));
                rp.set_vertex_buffer(1, self.all_cypress_buf.slice(..));
                rp.set_index_buffer(self.cypress_mesh.ib.slice(..), wgpu::IndexFormat::Uint32);
                rp.draw_indexed(0..self.cypress_mesh.index_count, 0, 0..self.all_cypress_count);
            }

            // Grass tufts (frustum-culled tiles from 1 buffer)
            if self.all_grass_count > 0 {
                rp.set_pipeline(&self.grass_msaa);
                rp.set_bind_group(1, &self.grasses_bg, &[]);
                rp.set_vertex_buffer(0, self.tuft_mesh.vb.slice(..));
                rp.set_vertex_buffer(1, self.all_grass_buf.slice(..));
                rp.set_index_buffer(self.tuft_mesh.ib.slice(..), wgpu::IndexFormat::Uint32);
                for key in &visible_keys {
                    if let Some(tile) = self.tiles.get(key) {
                        if tile.grass_count > 0 {
                            rp.draw_indexed(
                                0..self.tuft_mesh.index_count,
                                0,
                                tile.grass_first..(tile.grass_first + tile.grass_count),
                            );
                        }
                    }
                }
            }

            // Distant 16-angle flower cards (frustum-culled tiles from 1 buffer)
            if self.all_cards_count > 0 {
                rp.set_pipeline(&self.distant_msaa);
                rp.set_bind_group(1, &self.atlas_bg, &[]);
                rp.set_vertex_buffer(0, self.card_mesh.vb.slice(..));
                rp.set_vertex_buffer(1, self.all_cards_buf.slice(..));
                rp.set_index_buffer(self.card_mesh.ib.slice(..), wgpu::IndexFormat::Uint32);
                for key in &visible_keys {
                    if let Some(tile) = self.tiles.get(key) {
                        if tile.card_count > 0 {
                            rp.draw_indexed(
                                0..self.card_mesh.index_count,
                                0,
                                tile.card_first..(tile.card_first + tile.card_count),
                            );
                        }
                    }
                }
            }

            // Near 3D sunflowers
            if self.near_inst_count > 0 {
                rp.set_pipeline(&self.bloom_msaa);
                rp.set_vertex_buffer(0, self.flower_mesh.vb.slice(..));
                rp.set_vertex_buffer(1, self.near_inst_buf.slice(..));
                rp.set_index_buffer(self.flower_mesh.ib.slice(..), wgpu::IndexFormat::Uint32);
                rp.draw_indexed(0..self.flower_mesh.index_count, 0, 0..self.near_inst_count);
            }

            // Drifting petals
            if rain_val < 0.55 && self.petal_inst_count > 0 {
                rp.set_pipeline(&self.petal_msaa);
                rp.set_vertex_buffer(0, self.petal_mesh.vb.slice(..));
                rp.set_vertex_buffer(1, self.petal_inst_buf.slice(..));
                rp.set_index_buffer(self.petal_mesh.ib.slice(..), wgpu::IndexFormat::Uint32);
                rp.draw_indexed(0..self.petal_mesh.index_count, 0, 0..self.petal_inst_count);
            }

            // Sky backdrop (drawn at far depth 0.999999 after opaque world for zero overdraw!)
            rp.set_pipeline(&self.sky_msaa);
            rp.set_bind_group(1, &self.sky_bg, &[]);
            rp.draw(0..3, 0..1);

            // Drift dust / smoke puffs
            if self.smoke_inst_count > 0 {
                rp.set_pipeline(&self.smoke_msaa);
                rp.set_vertex_buffer(0, self.rain_quad_vb.slice(..));
                rp.set_vertex_buffer(1, self.smoke_inst_buf.slice(..));
                rp.set_index_buffer(self.rain_quad_ib.slice(..), wgpu::IndexFormat::Uint32);
                rp.draw_indexed(0..6, 0, 0..self.smoke_inst_count);
            }

            // Translucent headlight lenses
            rp.set_pipeline(&self.lens_msaa);
            rp.set_bind_group(1, &self.obj_bg, &[self.obj_stride as u32]);
            rp.set_vertex_buffer(0, self.car_lens_mesh.vb.slice(..));
            rp.set_index_buffer(self.car_lens_mesh.ib.slice(..), wgpu::IndexFormat::Uint32);
            rp.draw_indexed(0..self.car_lens_mesh.index_count, 0, 0..1);

            // Instanced rain & wheel spray
            if rain_val > 0.001 {
                rp.set_pipeline(&self.rain_msaa);
                rp.set_bind_group(1, &self.rain_u_bg, &[]);
                rp.set_vertex_buffer(0, self.rain_quad_vb.slice(..));
                rp.set_vertex_buffer(1, self.rain_anchor_buf.slice(..));
                rp.set_index_buffer(self.rain_quad_ib.slice(..), wgpu::IndexFormat::Uint32);
                rp.draw_indexed(0..6, 0, 0..RAIN_TOTAL as u32);
            }
        }

        // 5. Quarter-res Glow & Sun-shaft Pass
        {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("glow_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.targets.glow_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                ..Default::default()
            });
            rp.set_pipeline(&self.glow_pipe);
            rp.set_bind_group(0, &self.global_bg_shadow, &[]);
            rp.set_bind_group(1, &self.glow_bg, &[]);
            rp.draw(0..3, 0..1);
        }

        // 6. Fullscreen SSAO + Filmic Finish Pass -> Swapchain
        {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("finish_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &swap_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                ..Default::default()
            });
            rp.set_pipeline(&self.finish_pipe);
            rp.set_bind_group(0, &self.global_bg_shadow, &[]);
            rp.set_bind_group(1, &self.finish_bg, &[]);
            rp.draw(0..3, 0..1);
        }

        // 7. Native GPU HUD Pass
        draw_hud(&self.device, &self.queue, &mut enc, &swap_view);

        self.queue.submit([enc.finish()]);
        output.present();
        Ok(())
    }

    fn draw_world_1x(
        &self,
        rp: &mut wgpu::RenderPass<'_>,
        global_bg: &wgpu::BindGroup,
        tile_keys: &[(i32, i32)],
        rotor_draws: &[((i32, i32), u32)],
        mirror_only: bool,
    ) {
        rp.set_bind_group(0, global_bg, &[]);

        if !mirror_only && self.all_terrain_indices > 0 {
            rp.set_pipeline(&self.terrain_1x);
            rp.set_bind_group(1, &self.lane_bg, &[]);
            rp.set_vertex_buffer(0, self.all_terrain_vb.slice(..));
            rp.set_index_buffer(self.all_terrain_ib.slice(..), wgpu::IndexFormat::Uint32);
            for key in tile_keys {
                if let Some(tile) = self.tiles.get(key) {
                    rp.draw_indexed(
                        tile.terrain_first..(tile.terrain_first + tile.terrain_count),
                        tile.terrain_base_vert,
                        0..1,
                    );
                }
            }
        }

        rp.set_pipeline(&self.struct_1x);
        rp.set_bind_group(1, &self.obj_bg, &[0]);
        for key in tile_keys {
            if let Some(tile) = self.tiles.get(key) {
                if let Some(st) = &tile.structures {
                    rp.set_vertex_buffer(0, st.vb.slice(..));
                    rp.set_index_buffer(st.ib.slice(..), wgpu::IndexFormat::Uint32);
                    rp.draw_indexed(0..st.index_count, 0, 0..1);
                }
            }
        }
        for &(key, slot) in rotor_draws {
            if let Some(tile) = self.tiles.get(&key) {
                if let Some((rm, _)) = &tile.rotor {
                    rp.set_bind_group(1, &self.obj_bg, &[(slot as u64 * self.obj_stride) as u32]);
                    rp.set_vertex_buffer(0, rm.vb.slice(..));
                    rp.set_index_buffer(rm.ib.slice(..), wgpu::IndexFormat::Uint32);
                    rp.draw_indexed(0..rm.index_count, 0, 0..1);
                }
            }
        }

        if mirror_only {
            rp.set_pipeline(&self.car_1x);
            rp.set_bind_group(1, &self.obj_bg, &[self.obj_stride as u32]);
            rp.set_vertex_buffer(0, self.car_body_mesh.vb.slice(..));
            rp.set_index_buffer(self.car_body_mesh.ib.slice(..), wgpu::IndexFormat::Uint32);
            rp.draw_indexed(0..self.car_body_mesh.index_count, 0, 0..1);

            for (wi, wm) in self.car_wheel_meshes.iter().enumerate() {
                rp.set_bind_group(1, &self.obj_bg, &[((2 + wi) as u64 * self.obj_stride) as u32]);
                rp.set_vertex_buffer(0, wm.vb.slice(..));
                rp.set_index_buffer(wm.ib.slice(..), wgpu::IndexFormat::Uint32);
                rp.draw_indexed(0..wm.index_count, 0, 0..1);
            }

            rp.set_pipeline(&self.plate_1x);
            rp.set_bind_group(1, &self.obj_bg, &[self.obj_stride as u32]);
            rp.set_bind_group(2, &self.plate_bg, &[]);
            rp.set_vertex_buffer(0, self.car_plate_mesh.vb.slice(..));
            rp.set_index_buffer(self.car_plate_mesh.ib.slice(..), wgpu::IndexFormat::Uint32);
            rp.draw_indexed(0..self.car_plate_mesh.index_count, 0, 0..1);
        }

        if self.all_cypress_count > 0 {
            rp.set_pipeline(&self.cypress_1x);
            rp.set_bind_group(1, &self.evergreen_bg, &[]);
            rp.set_vertex_buffer(0, self.cypress_mesh.vb.slice(..));
            rp.set_vertex_buffer(1, self.all_cypress_buf.slice(..));
            rp.set_index_buffer(self.cypress_mesh.ib.slice(..), wgpu::IndexFormat::Uint32);
            rp.draw_indexed(0..self.cypress_mesh.index_count, 0, 0..self.all_cypress_count);
        }

        if self.all_cards_count > 0 {
            rp.set_pipeline(&self.distant_1x);
            rp.set_bind_group(1, &self.atlas_bg, &[]);
            rp.set_vertex_buffer(0, self.card_mesh.vb.slice(..));
            rp.set_vertex_buffer(1, self.all_cards_buf.slice(..));
            rp.set_index_buffer(self.card_mesh.ib.slice(..), wgpu::IndexFormat::Uint32);
            for key in tile_keys {
                if let Some(tile) = self.tiles.get(key) {
                    if tile.card_count > 0 {
                        rp.draw_indexed(
                            0..self.card_mesh.index_count,
                            0,
                            tile.card_first..(tile.card_first + tile.card_count),
                        );
                    }
                }
            }
        }

        rp.set_pipeline(&self.sky_1x);
        rp.set_bind_group(1, &self.sky_bg, &[]);
        rp.draw(0..3, 0..1);

        if mirror_only {
            rp.set_pipeline(&self.lens_1x);
            rp.set_bind_group(1, &self.obj_bg, &[self.obj_stride as u32]);
            rp.set_vertex_buffer(0, self.car_lens_mesh.vb.slice(..));
            rp.set_index_buffer(self.car_lens_mesh.ib.slice(..), wgpu::IndexFormat::Uint32);
            rp.draw_indexed(0..self.car_lens_mesh.index_count, 0, 0..1);
        }
    }
}
