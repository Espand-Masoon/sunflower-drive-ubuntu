@group(1) @binding(0) var sky_tex: texture_2d<f32>;
@group(1) @binding(1) var cloud_noise: texture_3d<f32>;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) ray: vec3<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    let pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0)
    )[vid];
    // Reconstruct world-space view ray from clip coordinates
    let view_pos = vec4<f32>(
        pos.x / u.proj[0][0],
        pos.y / u.proj[1][1],
        -1.0,
        0.0
    );
    var out: VsOut;
    out.clip_pos = vec4<f32>(pos, 0.999999, 1.0);
    out.ray = (u.inv_view * view_pos).xyz;
    return out;
}

fn noise_at(p: vec3<f32>) -> f32 {
    return textureSampleLevel(cloud_noise, repeat_samp, p / 64.0, 0.0).r;
}

fn cloud_shape(p: vec3<f32>) -> f32 {
    return 0.53 * noise_at(p)
        + 0.27 * noise_at(2.07 * p)
        + 0.13 * noise_at(4.23 * p)
        + 0.07 * noise_at(8.67 * p);
}

fn shower(ray: vec3<f32>, sky_time: f32) -> vec3<f32> {
    let sun = normalize(vec3<f32>(0.46, 0.265, -1.0));
    let r = length(ray - sun);
    let forward_glow = exp(-r * 3.4);
    let gap = exp(-r * r * 50.0);
    let amber = vec3<f32>(1.0, 0.49, 0.14);
    let blue = mix(vec3<f32>(0.25, 0.36, 0.48), vec3<f32>(0.025, 0.073, 0.15), smoothstep(0.0, 0.42, ray.y));
    var sky = blue + amber * (forward_glow * 0.83 + gap * 1.2);
    sky += vec3<f32>(1.0, 0.89, 0.61) * (16.0 * (1.0 - smoothstep(0.013, 0.016, r)) + 2.4 * exp(-r * 35.0));

    var transmission = 1.0;
    var cloud = vec3<f32>(0.0);
    let path = 1.0 / max(0.16, ray.y + 0.126);
    let drift = vec3<f32>(-0.032, 0.0, 0.011) * sky_time;
    for (var i = 0; i < 8; i++) {
        let h = f32(i) / 7.0;
        var p = ray * (2.5 + 0.88 * h) * path + drift;
        p.y *= 1.5;
        let density = cloud_shape(p) + 0.054 * noise_at(17.0 * p) + 0.025 * noise_at(34.0 * p);
        let cutoff = 0.444 + 0.26 * gap + 0.24 * (h - 0.52) * (h - 0.52);
        let opacity = smoothstep(cutoff, cutoff + 0.155, density);
        let toward_sun = p + sun * 0.34;
        let shade = 0.66 * noise_at(toward_sun) + 0.34 * noise_at(2.07 * toward_sun);
        let lit = smoothstep(-0.04, 0.21, density - shade);
        let thin = 1.0 - smoothstep(0.02, 0.23, density - cutoff);
        var light = mix(vec3<f32>(0.013, 0.025, 0.042), vec3<f32>(0.143, 0.195, 0.267), 0.72 * thin + 0.28 * h);
        light += (vec3<f32>(0.14, 0.15, 0.17) + amber * forward_glow * 1.95) * lit * thin;
        cloud += transmission * opacity * light;
        transmission *= 1.0 - opacity;
    }
    let mist = vec3<f32>(0.22, 0.29, 0.35) + amber * forward_glow * 0.87;
    let haze = smoothstep(-0.01, 0.205, ray.y);
    return mix(mist, cloud + sky * transmission, haze);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let ray = normalize(in.ray);
    let a = atan2(ray.x, -ray.z);
    let scale = 4096.0 / 6.2831853;
    let u_coord = fract(0.5 + a / 6.2831853);
    let v_coord = clamp(asin(clamp(ray.y, -1.0, 1.0)) * scale / 480.0, 0.001, 0.999);
    var outgoing = textureSampleLevel(sky_tex, repeat_samp, vec2<f32>(u_coord, v_coord), 0.0).rgb;

    if (ray.y < 0.09) {
        let ridge = 0.024 * sin(9.0 * a) + 0.014 * sin(21.0 * a) + 0.005 * sin(66.0 * a);
        let v = ray.y - ridge;
        let stroke = sin(511.0 * v + sin(93.0 * a) * 2.0) * 0.012;
        let hills = mix(vec3<f32>(0.045, 0.14, 0.33) + stroke, vec3<f32>(0.168, 0.347, 0.54), smoothstep(0.0, 0.18, -v));
        outgoing = mix(hills, outgoing, smoothstep(0.021, 0.027, v));
    }
    if (u.boom_rain.z > 0.001) {
        outgoing = mix(outgoing, shower(ray, u.boom_rain.w), u.boom_rain.z * 0.78);
    }
    return vec4<f32>(outgoing, 1.0);
}
