@group(1) @binding(0) var lane_tex: texture_2d<f32>;

struct VsIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
};

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) map_uv: vec2<f32>,
};

@vertex
fn vs_main(in: VsIn) -> VsOut {
    var out: VsOut;
    out.world_pos = in.pos;
    out.world_normal = in.normal;
    out.map_uv = in.uv;
    out.clip_pos = u.view_proj * vec4<f32>(in.pos, 1.0);
    return out;
}

fn hash_cell(p: vec2<f32>) -> f32 {
    var h = fract(p.xyx * vec3<f32>(0.1031, 0.103, 0.0973));
    h += dot(h, h.yzx + 33.33);
    return fract((h.x + h.y) * h.z);
}

fn soil(p: vec2<f32>) -> f32 {
    let i = floor(p);
    var u_v = fract(p);
    u_v = u_v * u_v * (3.0 - 2.0 * u_v);
    return mix(
        mix(hash_cell(i), hash_cell(i + vec2<f32>(1.0, 0.0)), u_v.x),
        mix(hash_cell(i + vec2<f32>(0.0, 1.0)), hash_cell(i + vec2<f32>(1.0, 1.0)), u_v.x),
        u_v.y
    );
}

fn ripple(p: vec2<f32>, time: f32) -> vec2<f32> {
    let id = floor(p);
    let seed = hash_cell(id);
    let age = fract(time * 1.63 + seed);
    let v = fract(p) - 0.5 + 0.31 * vec2<f32>(sin(seed * 54.0), cos(seed * 94.0));
    let r = length(v);
    let ring = r - age * 0.35;
    return v / (r + 0.01) * sin(107.0 * ring) * exp(-125.0 * ring * ring) * (1.0 - age)
        * (1.0 - smoothstep(0.28, 0.44, r));
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let world_xz = in.world_pos.xz;
    let d_pos = vec2<f32>(
        in.map_uv.x - 192.0 * floor((in.map_uv.x + 96.0) / 192.0),
        in.map_uv.y - 160.0 * floor((in.map_uv.y + 80.0) / 160.0)
    );
    let a = vec2<f32>(0.5 + d_pos.x / 14.0, -world_xz.y / 32.0);
    let b = vec2<f32>(0.5 + d_pos.y / 14.0, world_xz.x / 32.0);
    let track = mix(
        textureSample(lane_tex, repeat_samp, a).rgb,
        textureSample(lane_tex, repeat_samp, b).rgb,
        smoothstep(-1.0, 1.0, abs(d_pos.x) - abs(d_pos.y))
    );
    let field = smoothstep(4.5, 6.8, min(abs(d_pos.x), abs(d_pos.y)));
    let grass_uv = vec2<f32>(0.02 + 0.14 * abs(fract(world_xz.x / 5.0) - 0.5), world_xz.y / 12.0);
    let grass = textureSample(lane_tex, repeat_samp, grass_uv).rgb;
    let shade = 0.83 + 0.22 * sin(world_xz.x * 0.5) * sin(world_xz.y * 0.27);
    var albedo = mix(track, grass * shade, field);

    let rain = u.boom_rain.z;
    let time = u.boom_rain.w;
    let wheel = abs(min(abs(d_pos.x), abs(d_pos.y)) - 1.0);
    let rut = 1.0 - smoothstep(0.05, 0.46, wheel);
    let grit = soil(world_xz * 43.0) - 0.5;
    let mud = soil(world_xz * 0.8) * 0.58 + soil(world_xz * 2.7) * 0.29 + soil(world_xz * 11.0) * 0.13;
    let water = smoothstep(0.49, 0.65, mud + rut * 0.15 + grit * 0.083) * (1.0 - field);
    albedo *= mix(1.0, (0.29 + mud * 0.16 + grit * 0.18) * (1.0 - 0.52 * water), rain);
    albedo *= mix(vec3<f32>(1.0), vec3<f32>(0.78, 0.89, 1.04), rain);

    let n = normalize(in.world_normal);
    let shadow = compute_shadow(in.world_pos, n);
    var outgoing = eval_lambert(in.world_pos, n, albedo, shadow);

    let rot = mat2x2<f32>(vec2<f32>(u.car_vec.z, -u.car_vec.w), vec2<f32>(u.car_vec.w, u.car_vec.z));
    let p = rot * (world_xz - u.car_vec.xy);
    let contact = u.weather2.x;

    if (rain > 0.001) {
        let eye = normalize(u.camera_pos.xyz - in.world_pos);
        let near_road = 1.0 - smoothstep(8.0, 32.0, length(u.camera_pos.xyz - in.world_pos));
        let drops = ripple(world_xz * 2.1, time) + ripple(world_xz.yx * 3.3 + 4.4, time).yx;
        let grain = vec2<f32>(grit, soil(world_xz * 29.0) - 0.5);
        let wave = grain * mix(0.047, 0.004, water) + drops * 0.013 * near_road;
        let clip = u.mirror_vp * vec4<f32>(in.world_pos, 1.0);
        let uv_refl = clamp(vec2<f32>(clip.x / clip.w * 0.5 + 0.5, 0.5 - clip.y / clip.w * 0.5) + wave, vec2<f32>(0.002), vec2<f32>(0.998));
        let reflected = textureSampleLevel(mirror_tex, linear_samp, uv_refl, 0.0).rgb;
        let fresnel = pow(1.0 - clamp(eye.y, 0.0, 1.0), 3.0);
        let gloss = mix(0.055, 0.48, water) + fresnel * 0.36;
        let strength = rain * gloss * (1.0 - field * 0.95) * near_road;
        outgoing = mix(outgoing, min(reflected, vec3<f32>(4.0)), strength);

        let rear = abs(abs(p.x + wave.x * 5.0) - 0.72);
        let strip = exp(-rear * 9.0 - abs(p.y - 2.25) * 1.24) * smoothstep(1.25, 2.0, p.y);
        outgoing += vec3<f32>(1.0, 0.026, 0.006) * strip * (0.18 + water) * rain * u.weather2.w * contact;
        outgoing += 0.08 * length(drops) * rain * water * near_road;
    }

    let edge = max(abs(p) - vec2<f32>(0.68, 1.15), vec2<f32>(0.0));
    outgoing *= 1.0 - 0.86 * contact * exp(-4.0 * dot(edge, edge));
    outgoing = apply_fog(outgoing, in.world_pos);
    return vec4<f32>(outgoing, 1.0);
}
