@group(1) @binding(0) var<uniform> obj: ObjectUniform;
@group(2) @binding(0) var plate_tex: texture_2d<f32>;

struct VsIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec3<f32>,
    @location(3) mat_id: u32,
};

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) color: vec3<f32>,
    @location(3) panel_pos: vec3<f32>,
    @location(4) @interpolate(flat) mat_id: u32,
    @location(5) sun_clip: vec4<f32>,
};

@vertex
fn vs_main(in: VsIn) -> VsOut {
    var out: VsOut;
    let wp = obj.model * vec4<f32>(in.pos, 1.0);
    out.world_pos = wp.xyz;
    out.world_normal = normalize((obj.model * vec4<f32>(in.normal, 0.0)).xyz);
    out.color = in.color;
    out.panel_pos = in.pos;
    out.mat_id = in.mat_id;
    out.clip_pos = select(obj.mvp * vec4<f32>(in.pos, 1.0), u.view_proj * wp, u.weather2.y > 0.5);
    out.sun_clip = obj.sun_mvp * vec4<f32>(in.pos + in.normal * 0.04, 1.0);
    return out;
}

@vertex
fn vs_shadow(in: VsIn) -> @builtin(position) vec4<f32> {
    return obj.sun_mvp * vec4<f32>(in.pos, 1.0);
}

fn bead(uv: vec2<f32>, seconds: f32) -> f32 {
    let cell = floor(uv);
    var seed = fract(vec3<f32>(cell.x, cell.y, cell.x) * vec3<f32>(0.1031, 0.11369, 0.13787));
    seed += dot(seed, seed.yzx + 19.19);
    let randoms = fract((seed.xxy + seed.yzz) * seed.zyx);
    let age = fract(seconds * (0.11 + 0.17 * randoms.y) + randoms.z);
    var d = fract(uv) - 0.5 - (randoms.xy - 0.5) * 0.49;
    d.y += age * age * 0.19 - 0.07;
    let r = 0.075 + 0.128 * randoms.x;
    return max(0.0, 1.0 - dot(d, d) / (r * r)) * smoothstep(0.0, 0.1, age) * (1.0 - smoothstep(0.72, 1.0, age));
}

fn eval_phong(world_pos: vec3<f32>, n: vec3<f32>, diffuse: vec3<f32>, specular_col: vec3<f32>, shininess: f32, shadow: f32) -> vec3<f32> {
    let sun_dir = normalize(u.sun_dir_int.xyz);
    let to_cam = u.camera_pos.xyz - world_pos;
    let view_dir = select(vec3<f32>(0.0, 0.0, 1.0), normalize(to_cam), dot(to_cam, to_cam) > 1e-6);
    let ndl = max(dot(n, sun_dir), 0.0);
    let hv = sun_dir + view_dir;
    let half_vec = select(n, normalize(hv), dot(hv, hv) > 1e-6);
    let spec_pow = pow(max(dot(n, half_vec), 0.0), shininess) * ((shininess + 8.0) / 25.1327);
    let hemi = 0.5 + 0.5 * n.y;
    let ambient = mix(u.ambient_ground.rgb, u.ambient_sky.rgb, hemi);
    let sun_rad = u.sun_color.rgb * (u.sun_dir_int.w * shadow);
    return diffuse * (ambient * 0.318309886 + sun_rad * ndl * 0.318309886)
        + specular_col * (sun_rad * ndl * spec_pow * 0.12);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    var n = normalize(in.world_normal);
    let rain = u.boom_rain.z;
    let seconds = u.boom_rain.w;

    var sheen = -1.0;
    var shininess = 30.0;
    var spec = vec3<f32>(0.039, 0.033, 0.031);
    var emissive = vec3<f32>(0.0);

    if (in.mat_id == 1u) {
        sheen = 0.08;
        shininess = 140.0;
        spec = vec3<f32>(0.40, 0.43, 0.47);
    } else if (in.mat_id == 2u) {
        sheen = 0.91;
        shininess = 140.0;
        spec = vec3<f32>(0.40, 0.43, 0.47);
    } else if (in.mat_id == 3u) {
        sheen = 0.33;
        shininess = 140.0;
        spec = vec3<f32>(0.40, 0.43, 0.47);
    } else if (in.mat_id == 4u) {
        shininess = 90.0;
        emissive = vec3<f32>(1.0, 0.008, 0.001) * u.car_emissives.x;
    } else if (in.mat_id == 5u) {
        shininess = 90.0;
        emissive = vec3<f32>(1.0, 1.0, 1.0) * u.car_emissives.y;
    } else if (in.mat_id == 6u) {
        emissive = vec3<f32>(1.0, 0.72, 0.35) * u.car_emissives.z;
    }

    let surface = vec2<f32>(in.panel_pos.x + 0.35 * in.panel_pos.z, in.panel_pos.y - 0.72 * in.panel_pos.z);
    let water = rain * (bead(surface * 18.0, seconds) + 0.31 * bead(surface * 39.0, seconds));
    let bead_slope = vec2<f32>(dpdx(water), dpdy(water));
    if (sheen >= 0.0) {
        let view_n = normalize((u.view * vec4<f32>(n, 0.0)).xyz - vec3<f32>(bead_slope, 0.0) * 0.22);
        n = normalize((u.inv_view * vec4<f32>(view_n, 0.0)).xyz);
    }

    let shadow = compute_shadow_clip(in.sun_clip);
    var outgoing = eval_phong(in.world_pos, n, in.color, spec, shininess, shadow) + emissive;

    if (sheen >= 0.0) {
        let to_cam = u.camera_pos.xyz - in.world_pos;
        let eye = select(vec3<f32>(0.0, 0.0, 1.0), normalize(to_cam), dot(to_cam, to_cam) > 1e-6);
        let ray = reflect(-eye, n);
        let refl = clamp(textureSampleLevel(env_cube, linear_samp, ray, 0.0).rgb, vec3<f32>(0.0), vec3<f32>(4.0));
        let fresnel = pow(1.0 - clamp(dot(eye, n), 0.0, 1.0), 4.0);
        let coat = min(0.965, sheen + 0.041 * rain + 0.09 * water);
        outgoing = mix(outgoing, refl, mix(coat, 0.98, fresnel));
        outgoing += vec3<f32>(0.105, 0.128, 0.145) * max(0.0, bead_slope.y - bead_slope.x * 0.3) * water;
    }

    outgoing = apply_fog(outgoing, in.world_pos);
    return vec4<f32>(outgoing, 1.0);
}

@fragment
fn fs_lens(in: VsOut) -> @location(0) vec4<f32> {
    let n = normalize(in.world_normal);
    let shadow = compute_shadow_clip(in.sun_clip);
    let outgoing = eval_phong(in.world_pos, n, in.color, vec3<f32>(1.0), 160.0, shadow);
    return vec4<f32>(apply_fog(outgoing, in.world_pos), 0.30);
}

struct PlateIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
};

struct PlateOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) sun_clip: vec4<f32>,
};

@vertex
fn vs_plate(in: PlateIn) -> PlateOut {
    var out: PlateOut;
    let wp = obj.model * vec4<f32>(in.pos, 1.0);
    out.world_pos = wp.xyz;
    out.world_normal = normalize((obj.model * vec4<f32>(in.normal, 0.0)).xyz);
    out.uv = in.uv;
    out.clip_pos = select(obj.mvp * vec4<f32>(in.pos, 1.0), u.view_proj * wp, u.weather2.y > 0.5);
    out.sun_clip = obj.sun_mvp * vec4<f32>(in.pos + in.normal * 0.04, 1.0);
    return out;
}

@fragment
fn fs_plate(in: PlateOut) -> @location(0) vec4<f32> {
    let n = normalize(in.world_normal);
    let tex = textureSample(plate_tex, linear_samp, in.uv).rgb;
    let shadow = compute_shadow_clip(in.sun_clip);
    let outgoing = eval_phong(in.world_pos, n, tex, vec3<f32>(0.02), 45.0, shadow);
    return vec4<f32>(apply_fog(outgoing, in.world_pos), 1.0);
}
