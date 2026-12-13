@group(1) @binding(0) var frame_tex: texture_2d<f32>;
@group(1) @binding(1) var glow_tex: texture_2d<f32>;
@group(1) @binding(2) var depth_tex: texture_depth_2d;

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

fn distance_at(uv: vec2<f32>) -> f32 {
    let dims = vec2<f32>(u.pixel_size.z, u.pixel_size.w);
    let px = clamp(vec2<i32>(uv * dims), vec2<i32>(0), vec2<i32>(dims) - vec2<i32>(1));
    let d = textureLoad(depth_tex, px, 0);
    return 50.0 / (500.0 - d * 499.9);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    var color = textureSampleLevel(frame_tex, linear_samp, in.uv, 0.0).rgb;
    let z = distance_at(in.uv);
    let pixel = u.pixel_size.xy;
    var occlusion = 0.0;
    if (z < 45.0) {
        for (var i = 0; i < 6; i++) {
            let a = f32(i) * 2.4;
            let offset = vec2<f32>(cos(a), sin(a)) * pixel * (1.8 + f32(i) * 1.95);
            let dz = z - vec2<f32>(distance_at(in.uv + offset), distance_at(in.uv - offset));
            let proximity = smoothstep(vec2<f32>(0.005), vec2<f32>(0.16), abs(dz))
                * (1.0 - smoothstep(vec2<f32>(0.23), vec2<f32>(1.25), abs(dz)));
            occlusion += dot(sign(dz), proximity);
        }
    }
    let light = textureSampleLevel(glow_tex, linear_samp, in.uv, 0.0);
    color *= 1.0 - clamp(occlusion * 0.058, 0.0, 0.39);
    color += light.rgb * 0.16 + light.a * vec3<f32>(0.68, 0.32, 0.09);

    let x = max(color * 1.1 - 0.008, vec3<f32>(0.0));
    var film = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14);
    let luma = dot(film, vec3<f32>(0.2126, 0.7152, 0.0722));
    film = mix(vec3<f32>(luma), film, 0.97);
    film *= mix(vec3<f32>(0.86, 0.95, 1.08), vec3<f32>(1.04, 1.0, 0.945), smoothstep(0.07, 0.82, luma));
    color = mix(color, film, u.boom_rain.z);
    color *= 1.0 - 0.32 * dot(in.uv - 0.5, in.uv - 0.5);
    return vec4<f32>(max(color, vec3<f32>(0.0)), 1.0);
}
