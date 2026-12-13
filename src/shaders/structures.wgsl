@group(1) @binding(0) var<uniform> obj: ObjectUniform;

struct VsIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec3<f32>,
};

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) color: vec3<f32>,
    @location(3) surface: vec3<f32>,
};

@vertex
fn vs_main(in: VsIn) -> VsOut {
    var out: VsOut;
    let wp = obj.model * vec4<f32>(in.pos, 1.0);
    out.world_pos = wp.xyz;
    out.world_normal = normalize((obj.model * vec4<f32>(in.normal, 0.0)).xyz);
    out.color = in.color;
    out.surface = in.pos;
    out.clip_pos = select(obj.mvp * vec4<f32>(in.pos, 1.0), u.view_proj * wp, u.weather2.y > 0.5);
    return out;
}

@vertex
fn vs_shadow(in: VsIn) -> @builtin(position) vec4<f32> {
    return obj.sun_mvp * vec4<f32>(in.pos, 1.0);
}

fn fleck(p: vec2<f32>) -> f32 {
    var h = fract(vec3<f32>(p.x, p.y, p.x) * 0.1031);
    h += dot(h, h.yzx + 33.33);
    return fract((h.x + h.y) * h.z);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let n = normalize(in.world_normal);
    let shadow = compute_shadow(in.world_pos, n);
    var outgoing = eval_lambert(in.world_pos, n, in.color, shadow);

    let wall = vec2<f32>(in.surface.x + in.surface.z * 0.71, in.surface.y);
    let patina = fleck(floor(wall * 23.0)) * 0.19 + fleck(floor(wall * 4.0)) * 0.11;
    let brick = fleck(floor(wall * vec2<f32>(1.8, 4.0) + vec2<f32>(0.5 * (floor(wall.y * 4.0) % 2.0), 0.0)));
    outgoing *= 0.64 + patina + brick * 0.25;
    if (in.color.b > in.color.r * 3.0 && in.color.g > in.color.r * 2.0) {
        outgoing += vec3<f32>(2.4, 1.08, 0.27) * u.boom_rain.z;
    }
    outgoing = apply_fog(outgoing, in.world_pos);
    return vec4<f32>(outgoing, 1.0);
}

struct PetalIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec3<f32>,
    @location(3) m0: vec4<f32>,
    @location(4) m1: vec4<f32>,
    @location(5) m2: vec4<f32>,
    @location(6) m3: vec4<f32>,
    @location(7) inst_color: vec4<f32>,
};

struct PetalOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) color: vec3<f32>,
};

@vertex
fn vs_petal(in: PetalIn) -> PetalOut {
    let model = mat4x4<f32>(in.m0, in.m1, in.m2, in.m3);
    let wp = model * vec4<f32>(in.pos, 1.0);
    var out: PetalOut;
    out.world_pos = wp.xyz;
    out.color = in.color;
    out.clip_pos = u.view_proj * wp;
    return out;
}

@fragment
fn fs_petal(in: PetalOut) -> @location(0) vec4<f32> {
    return vec4<f32>(apply_fog(in.color, in.world_pos), 1.0);
}
