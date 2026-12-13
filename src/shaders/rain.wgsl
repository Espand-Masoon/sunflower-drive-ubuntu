struct RainUniform {
    axle_speed: vec4<f32>, // xyz = axle, w = speed
    forward_pad: vec4<f32>, // xy = forward, zw = pad
};
@group(1) @binding(0) var<uniform> rain_u: RainUniform;

struct VsIn {
    @location(0) corner: vec2<f32>,
    @location(1) anchor: vec4<f32>,
    @builtin(instance_index) inst_id: u32,
};

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) coord: vec2<f32>,
    @location(1) tint: vec4<f32>,
};

@vertex
fn vs_main(in: VsIn) -> VsOut {
    let seed = in.anchor.w;
    let rand = fract(seed * 177.43);
    let other = fract(seed * 53.79);
    var p = in.anchor.xyz;
    var streak = vec3<f32>(0.0);
    var width = 0.003;
    let seconds = u.boom_rain.w;
    let wet = u.boom_rain.z;
    var opacity = wet;

    if (in.inst_id < 15600u) {
        let cycle = fract(seed + seconds * (0.62 + 0.22 * rand));
        let fall = 0.88 - cycle;
        if (fall > 0.0) {
            let lift = max(0.0, u.camera_pos.y - p.y - 6.0);
            let path = vec3<f32>(-2.2 - 0.55 * sin(seconds * 1.7), 13.0 + lift * 1.2, -0.57);
            p += path * fall;
            streak = path * min(fall, 0.009 + 0.019 * other);
            width = 0.002 + 0.003 * rand;
            opacity *= 0.11 + 0.23 * other;
        } else {
            let t = -fall / 0.12;
            let a = seed * 283.0;
            p.x += cos(a) * t * 0.115;
            p.z += sin(a) * t * 0.115;
            p.y += 0.02 + (0.12 + 0.29 * rand) * t * (1.0 - t);
            width = 0.008;
            opacity *= 0.56 * (1.0 - t);
        }
    } else {
        let t = fract(seed + seconds * 2.35);
        let fwd = rain_u.forward_pad.xy;
        let right = vec2<f32>(-fwd.y, fwd.x);
        let side = select(1.0, -1.0, (in.inst_id % 2u) == 0u);
        p = rain_u.axle_speed.xyz;
        let spd = rain_u.axle_speed.w;
        p.x += right.x * side * (0.8 + t * (other - 0.24) * 1.25) - fwd.x * spd * t * 0.36;
        p.z += right.y * side * (0.8 + t * (other - 0.24) * 1.25) - fwd.y * spd * t * 0.36;
        p.y += 0.055 + (0.7 + 2.6 * other) * t * (1.0 - t);
        let step_r = step(0.6, rand);
        width = mix(0.008, 0.11, step_r) * (1.0 + t);
        opacity *= smoothstep(1.0, 14.0, abs(spd)) * mix(0.34, 0.029, step_r) * (1.0 - t);
    }

    var view = (u.view * vec4<f32>(p, 1.0)).xyz;
    if (view.z > 0.5 || view.z < -14.5) {
        var out: VsOut;
        out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        out.coord = vec2<f32>(0.0);
        out.tint = vec4<f32>(0.0);
        return out;
    }
    let trail = (u.view * vec4<f32>(streak, 0.0)).xyz;
    let axis = normalize(trail.xy + vec2<f32>(0.0, 0.00001));
    let radius = max(width, -view.z * 0.00105);
    let perp = vec2<f32>(axis.y, -axis.x);
    let offset_xy = radius * (perp * in.corner.x + axis * in.corner.y);
    view.x += offset_xy.x;
    view.y += offset_xy.y;
    view += 0.5 * in.corner.y * trail;

    let dist = length(view);
    opacity *= smoothstep(0.7, 2.1, dist) * (1.0 - smoothstep(8.0, 14.0, dist)) * width / radius;
    let ray = normalize(p - u.camera_pos.xyz);
    let shine = pow(max(dot(ray, normalize(vec3<f32>(0.46, 0.265, -1.0))), 0.0), 12.0);

    var out: VsOut;
    out.tint = vec4<f32>(vec3<f32>(0.64, 0.81, 1.0) + shine * vec3<f32>(1.8, 1.3, 0.7), opacity);
    out.coord = in.corner;
    out.clip_pos = u.proj * vec4<f32>(view, 1.0);
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let fade = 1.0 - smoothstep(0.04, 1.0, dot(in.coord, in.coord));
    return vec4<f32>(in.tint.rgb, in.tint.a * fade);
}
