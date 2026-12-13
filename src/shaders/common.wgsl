struct FrameUniforms {
    view_proj: mat4x4<f32>,
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    inv_view: mat4x4<f32>,
    sun_vp: mat4x4<f32>,
    mirror_vp: mat4x4<f32>,
    camera_pos: vec4<f32>,    // xyz = pos, w = fog_density
    car_vec: vec4<f32>,       // x, -s, cos(angle), sin(angle)
    boom_rain: vec4<f32>,     // boom.x, boom.y, rain, time
    weather2: vec4<f32>,      // contact, capture, detail_radius, brake_light
    fog_color: vec4<f32>,
    ambient_sky: vec4<f32>,
    ambient_ground: vec4<f32>,
    sun_dir_int: vec4<f32>,   // xyz = normalized vector toward sun, w = sun_intensity
    sun_color: vec4<f32>,
    car_emissives: vec4<f32>, // lamp, reverse, headlight, 0
    lamp0_pos: vec4<f32>,
    lamp0_dir: vec4<f32>,
    lamp1_pos: vec4<f32>,
    lamp1_dir: vec4<f32>,
    screen_info: vec4<f32>,   // lightUV.x, lightUV.y, lightUV.z, far_flower_tint
    pixel_size: vec4<f32>,    // 1/w, 1/h, w, h
};

struct ObjectUniform {
    model: mat4x4<f32>,
    mvp: mat4x4<f32>,
    sun_mvp: mat4x4<f32>,
};

@group(0) @binding(0) var<uniform> u: FrameUniforms;
@group(0) @binding(1) var linear_samp: sampler;
@group(0) @binding(2) var repeat_samp: sampler;
@group(0) @binding(3) var shadow_tex: texture_depth_2d;
@group(0) @binding(4) var shadow_samp: sampler_comparison;
@group(0) @binding(5) var env_cube: texture_cube<f32>;
@group(0) @binding(6) var mirror_tex: texture_2d<f32>;

fn compute_shadow_clip(clip: vec4<f32>) -> f32 {
    if (u.weather2.y > 0.5) {
        return 1.0;
    }
    let ndc = clip.xyz / clip.w;
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || ndc.z < 0.0 || ndc.z > 1.0) {
        return 1.0;
    }
    let texel = 1.0 / 1024.0;
    let d = ndc.z - 0.00045;
    var sum = 0.0;
    sum += textureSampleCompareLevel(shadow_tex, shadow_samp, uv + vec2<f32>(-texel, -texel), d);
    sum += textureSampleCompareLevel(shadow_tex, shadow_samp, uv + vec2<f32>(texel, -texel), d);
    sum += textureSampleCompareLevel(shadow_tex, shadow_samp, uv + vec2<f32>(-texel, texel), d);
    sum += textureSampleCompareLevel(shadow_tex, shadow_samp, uv + vec2<f32>(texel, texel), d);
    sum += textureSampleCompareLevel(shadow_tex, shadow_samp, uv, d);
    return sum * 0.2;
}

fn compute_shadow(world_pos: vec3<f32>, world_normal: vec3<f32>) -> f32 {
    if (u.weather2.y > 0.5) {
        return 1.0;
    }
    let biased = world_pos + world_normal * 0.035;
    return compute_shadow_clip(u.sun_vp * vec4<f32>(biased, 1.0));
}

fn spot_contrib(world_pos: vec3<f32>, n: vec3<f32>, lpos: vec3<f32>, ldir: vec3<f32>, intensity: f32) -> vec3<f32> {
    if (intensity <= 0.001) {
        return vec3<f32>(0.0);
    }
    let to_light = lpos - world_pos;
    let dist = length(to_light);
    if (dist > 24.0 || dist < 0.01) {
        return vec3<f32>(0.0);
    }
    let L = to_light / dist;
    let cos_ang = dot(-L, normalize(ldir));
    let outer_cos = cos(0.46);
    let inner_cos = cos(0.46 * (1.0 - 0.74));
    let cone = smoothstep(outer_cos, inner_cos, cos_ang);
    let atten = pow(clamp(1.0 - pow(dist / 24.0, 4.0), 0.0, 1.0), 2.0) / max(0.25, pow(dist, 1.7));
    let ndl = max(dot(n, L), 0.0);
    return vec3<f32>(1.0, 0.929, 0.769) * (intensity * cone * atten * ndl * 0.045);
}

fn eval_lambert(world_pos: vec3<f32>, n: vec3<f32>, albedo: vec3<f32>, shadow: f32) -> vec3<f32> {
    let sun_dir = normalize(u.sun_dir_int.xyz);
    let ndl = max(dot(n, sun_dir), 0.0);
    let hemi = 0.5 + 0.5 * n.y;
    let ambient = mix(u.ambient_ground.rgb, u.ambient_sky.rgb, hemi);
    let direct = u.sun_color.rgb * (u.sun_dir_int.w * ndl * shadow * 0.318309886);
    var lit = albedo * (ambient * 0.318309886 + direct);
    let lamp_int = u.boom_rain.z * 62.0;
    if (lamp_int > 0.05) {
        lit += albedo * spot_contrib(world_pos, n, u.lamp0_pos.xyz, u.lamp0_dir.xyz, lamp_int);
        lit += albedo * spot_contrib(world_pos, n, u.lamp1_pos.xyz, u.lamp1_dir.xyz, lamp_int);
    }
    return lit;
}

fn apply_fog(color: vec3<f32>, world_pos: vec3<f32>) -> vec3<f32> {
    let dist = length(u.camera_pos.xyz - world_pos);
    let d = u.camera_pos.w * dist;
    let fog_factor = 1.0 - exp(-d * d);
    return mix(color, u.fog_color.rgb, clamp(fog_factor, 0.0, 1.0));
}
