@group(1) @binding(0) var frame_tex: texture_2d<f32>;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    let pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0)
    )[vid];
    var out: VsOut;
    out.clip_pos = vec4<f32>(pos, 0.0, 1.0);
    out.uv = vec2<f32>(pos.x * 0.5 + 0.5, 0.5 - pos.y * 0.5);
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    var bloom = vec3<f32>(0.0);
    let pixel = u.pixel_size.xy;
    for (var i = 0; i < 16; i++) {
        let a = f32(i) * 2.39996;
        let uv = clamp(in.uv + vec2<f32>(cos(a), sin(a)) * pixel * (f32(i) * 1.6), vec2<f32>(0.001), vec2<f32>(0.999));
        let c = textureSampleLevel(frame_tex, linear_samp, uv, 0.0).rgb;
        bloom += min(max(c - 0.77, vec3<f32>(0.0)), vec3<f32>(4.0)) * (1.0 - f32(i) / 18.0);
    }

    let light_uv = u.screen_info.xyz;
    let delta = light_uv.xy - in.uv;
    var rays = 0.0;
    if (light_uv.z > 0.0) {
        let jitter = fract(52.982 * fract(dot(in.clip_pos.xy, vec2<f32>(0.06711, 0.005837))));
        for (var i = 0; i < 24; i++) {
            let f = (f32(i) + jitter) / 24.0;
            let p = clamp(in.uv + delta * f * 0.93, vec2<f32>(0.001), vec2<f32>(0.999));
            let c = textureSampleLevel(frame_tex, linear_samp, p, 0.0).rgb;
            rays += smoothstep(0.5, 1.8, dot(c, vec3<f32>(0.3, 0.6, 0.1))) * (1.0 - 0.55 * f);
        }
    }
    return vec4<f32>(bloom / 9.0, rays / 24.0 * exp(-3.1 * length(delta)) * light_uv.z);
}
