@group(1) @binding(0) var atlas_tex: texture_2d<f32>;

struct BloomIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec3<f32>,
    @location(3) veins: vec2<f32>,
    @location(4) bend: f32,
    @location(5) m0: vec4<f32>,
    @location(6) m1: vec4<f32>,
    @location(7) m2: vec4<f32>,
    @location(8) m3: vec4<f32>,
    @location(9) inst_color: vec4<f32>,
};

struct BloomOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) color: vec3<f32>,
    @location(3) botanical: vec3<f32>,
};

fn displace_foliage(
    local_pos: vec3<f32>,
    t: f32,
    model: mat4x4<f32>,
    is_billboard: bool,
    uv: vec2<f32>,
    out_uv_x: ptr<function, f32>,
    is_distant: bool,
    is_bloom: bool,
) -> vec3<f32> {
    var transformed = local_pos;
    let p = model[3].xz;
    let delta = p - u.car_vec.xy;
    let r = length(delta);
    let cutoff = u.weather2.z + 2.0 * sin(p.x * 21.0 + p.y * 7.0);
    let yaw = atan2(model[2].x, model[2].z);
    let inv_yaw = mat2x2<f32>(vec2<f32>(cos(yaw), sin(yaw)), vec2<f32>(-sin(yaw), cos(yaw)));

    if (is_billboard) {
        let face = normalize(u.camera_pos.xz - p);
        let xz = inv_yaw * vec2<f32>(face.y, -face.x) * local_pos.x;
        transformed.x = xz.x;
        transformed.z = xz.y;
        if (is_distant) {
            let view_angle = yaw - atan2(face.x, face.y);
            let frame = floor(view_angle * 2.546479 + 0.5) % 16.0;
            let frame_pos = select(frame, frame + 16.0, frame < 0.0);
            *out_uv_x = (uv.x + frame_pos) / 16.0;
        }
    }

    let seconds = u.boom_rain.w;
    let rain = u.boom_rain.z;
    let contact = u.weather2.x;
    var gust = sin(dot(p, vec2<f32>(0.52, 0.17)) - seconds * 2.7)
        + 0.48 * sin(dot(p, vec2<f32>(1.3, -0.38)) - seconds * 4.3);
    gust = gust * (1.0 + rain * 0.6) + rain * 0.65;
    let flutter = sin(p.x * 7.0 + p.y * 9.0 + seconds * 6.0);
    var shift = vec2<f32>(0.05 + 0.105 * gust + 0.022 * flutter, 0.05 * gust);

    let rot_car = mat2x2<f32>(vec2<f32>(u.car_vec.z, -u.car_vec.w), vec2<f32>(u.car_vec.w, u.car_vec.z));
    let local = rot_car * delta;
    let tire = 1.0 - smoothstep(0.0, 0.8, length(max(abs(local) - vec2<f32>(0.89, 1.85), vec2<f32>(0.0))));
    let boom = u.boom_rain.xy;
    let behind = dot(delta, boom);
    let clear = (1.0 - smoothstep(0.85, 2.1, abs(dot(delta, vec2<f32>(boom.y, -boom.x)))))
        * smoothstep(0.4, 2.0, behind) * (1.0 - smoothstep(8.0, 10.0, behind));
    shift += contact * tire * sign(local.x) * u.car_vec.zw * 0.75;
    let disp_xz = (t * t) * (inv_yaw * shift);
    transformed.x += disp_xz.x;
    transformed.z += disp_xz.y;
    transformed.y *= 1.0 - contact * max(0.94 * tire, 0.86 * clear) - 0.014 * gust * gust;

    if (is_bloom && r >= cutoff) {
        transformed = vec3<f32>(0.0);
    } else if (is_distant && r < cutoff && u.weather2.y < 0.5) {
        transformed = vec3<f32>(0.0);
    }
    return transformed;
}

@vertex
fn vs_bloom(in: BloomIn) -> BloomOut {
    let model = mat4x4<f32>(in.m0, in.m1, in.m2, in.m3);
    var dummy_u = 0.0;
    let t_pos = displace_foliage(in.pos, in.bend, model, false, vec2<f32>(0.0), &dummy_u, false, true);
    let wp = model * vec4<f32>(t_pos, 1.0);
    var out: BloomOut;
    out.world_pos = wp.xyz;
    out.world_normal = normalize((model * vec4<f32>(in.normal, 0.0)).xyz);
    out.color = in.color * in.inst_color.rgb;
    out.botanical = vec3<f32>(in.veins, in.bend);
    out.clip_pos = u.view_proj * wp;
    return out;
}

@vertex
fn vs_bloom_shadow(in: BloomIn) -> @builtin(position) vec4<f32> {
    let model = mat4x4<f32>(in.m0, in.m1, in.m2, in.m3);
    var dummy_u = 0.0;
    let t_pos = displace_foliage(in.pos, in.bend, model, false, vec2<f32>(0.0), &dummy_u, false, true);
    return u.sun_vp * (model * vec4<f32>(t_pos, 1.0));
}

@fragment
fn fs_bloom(in: BloomOut, @builtin(front_facing) ff: bool) -> @location(0) vec4<f32> {
    var n = normalize(in.world_normal);
    if (!ff) {
        n = -n;
    }
    let shadow = compute_shadow(in.world_pos, n);
    var outgoing = eval_lambert(in.world_pos, n, in.color, shadow);

    let uv_x = in.botanical.x;
    let uv_y = abs(in.botanical.y);
    let h = in.botanical.z;
    let leaf = step(0.001, uv_x);
    let vein = (1.0 - smoothstep(0.0, 0.009, uv_y)) + 0.38 * pow(max(0.0, cos((uv_x - uv_y * 0.86) * 94.0)), 8.0);
    let petal = smoothstep(0.145, 0.195, -uv_x);
    let fiber = sin(uv_y * 620.0 + uv_x * 17.0) * 0.085;
    let facing = abs(dot(n, normalize(u.camera_pos.xyz - in.world_pos)));
    let rain = u.boom_rain.z;
    let wet = pow(1.0 - facing, 3.0) * rain;
    let backlight = mix(vec3<f32>(0.4, 0.36, 0.15), vec3<f32>(0.39, 0.21, 0.045), rain);
    outgoing += in.color * backlight * (0.28 + petal * 0.85);
    outgoing *= mix(vec3<f32>(1.0), vec3<f32>(0.40, 0.69, 0.65) + vein * 0.32, leaf);
    outgoing *= 0.54 + 0.46 * h + fiber * petal;
    outgoing += vec3<f32>(0.12, 0.17, 0.19) * wet;

    return vec4<f32>(apply_fog(outgoing, in.world_pos), 1.0);
}

// 16-angle impostor bake shader
@vertex
fn vs_bake(in: BloomIn) -> BloomOut {
    let model = mat4x4<f32>(in.m0, in.m1, in.m2, in.m3);
    let wp = model * vec4<f32>(in.pos, 1.0);
    var out: BloomOut;
    out.world_pos = wp.xyz;
    out.world_normal = normalize((model * vec4<f32>(in.normal, 0.0)).xyz);
    out.color = in.color;
    out.botanical = vec3<f32>(0.0);
    out.clip_pos = u.view_proj * wp;
    return out;
}

@fragment
fn fs_bake(in: BloomOut, @builtin(front_facing) ff: bool) -> @location(0) vec4<f32> {
    var n = normalize(in.world_normal);
    if (!ff) {
        n = -n;
    }
    let ld = normalize(vec3<f32>(0.5, 0.8, 0.25));
    let ndl = max(dot(n, ld), 0.0);
    let hemi = 0.5 + 0.5 * n.y;
    let amb = mix(vec3<f32>(0.79, 0.67, 0.56), vec3<f32>(1.0, 0.96, 1.0), hemi) * 3.0;
    let dir_l = vec3<f32>(1.0, 0.85, 0.55) * (1.35 * ndl);
    let lit = in.color * ((amb + dir_l) * 0.318309886);
    return vec4<f32>(lit, 1.0);
}

// Billboard distant cards & grass tufts
struct CardIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) m0: vec4<f32>,
    @location(4) m1: vec4<f32>,
    @location(5) m2: vec4<f32>,
    @location(6) m3: vec4<f32>,
    @location(7) inst_color: vec4<f32>,
};

struct CardOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec3<f32>,
};

@vertex
fn vs_distant(in: CardIn) -> CardOut {
    let model = mat4x4<f32>(in.m0, in.m1, in.m2, in.m3);
    var out_u = in.uv.x;
    let t_pos = displace_foliage(in.pos, in.uv.y, model, true, in.uv, &out_u, true, false);
    let wp = model * vec4<f32>(t_pos, 1.0);
    var out: CardOut;
    out.world_pos = wp.xyz;
    out.world_normal = normalize((model * vec4<f32>(in.normal, 0.0)).xyz);
    out.uv = vec2<f32>(out_u, 1.0 - in.uv.y);
    out.color = in.inst_color.rgb * u.screen_info.w;
    out.clip_pos = u.view_proj * wp;
    return out;
}

@fragment
fn fs_distant(in: CardOut) -> @location(0) vec4<f32> {
    let tex = textureSample(atlas_tex, linear_samp, in.uv);
    if (tex.a < 0.31) {
        discard;
    }
    let col = apply_fog(tex.rgb * in.color, in.world_pos);
    return vec4<f32>(col, 1.0);
}

@vertex
fn vs_grass(in: CardIn) -> CardOut {
    let model = mat4x4<f32>(in.m0, in.m1, in.m2, in.m3);
    var out_u = in.uv.x;
    let t_pos = displace_foliage(in.pos, in.uv.y, model, true, in.uv, &out_u, false, false);
    let wp = model * vec4<f32>(t_pos, 1.0);
    var out: CardOut;
    out.world_pos = wp.xyz;
    out.world_normal = vec3<f32>(0.0, 1.0, 0.0);
    out.uv = vec2<f32>(out_u, 1.0 - in.uv.y);
    out.color = vec3<f32>(1.0);
    out.clip_pos = u.view_proj * wp;
    return out;
}

@vertex
fn vs_grass_shadow(in: CardIn) -> @builtin(position) vec4<f32> {
    let model = mat4x4<f32>(in.m0, in.m1, in.m2, in.m3);
    var out_u = in.uv.x;
    let t_pos = displace_foliage(in.pos, in.uv.y, model, true, in.uv, &out_u, false, false);
    return u.sun_vp * (model * vec4<f32>(t_pos, 1.0));
}

@fragment
fn fs_grass(in: CardOut) -> @location(0) vec4<f32> {
    let tex = textureSample(atlas_tex, linear_samp, in.uv);
    if (tex.a < 0.37) {
        discard;
    }
    let n = vec3<f32>(0.0, 1.0, 0.0);
    let shadow = compute_shadow(in.world_pos, n);
    let lit = eval_lambert(in.world_pos, n, tex.rgb, shadow) + tex.rgb * vec3<f32>(0.31, 0.22, 0.11);
    return vec4<f32>(apply_fog(lit, in.world_pos), 1.0);
}

// Cypress trees
struct CypressIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec3<f32>,
    @location(4) m0: vec4<f32>,
    @location(5) m1: vec4<f32>,
    @location(6) m2: vec4<f32>,
    @location(7) m3: vec4<f32>,
    @location(8) inst_color: vec4<f32>,
};

@vertex
fn vs_cypress(in: CypressIn) -> CardOut {
    let model = mat4x4<f32>(in.m0, in.m1, in.m2, in.m3);
    let wp = model * vec4<f32>(in.pos, 1.0);
    var out: CardOut;
    out.world_pos = wp.xyz;
    out.world_normal = normalize((model * vec4<f32>(in.normal, 0.0)).xyz);
    out.uv = vec2<f32>(in.uv.x, 1.0 - in.uv.y);
    out.color = in.color;
    out.clip_pos = u.view_proj * wp;
    return out;
}

@vertex
fn vs_cypress_shadow(in: CypressIn) -> CardOut {
    let model = mat4x4<f32>(in.m0, in.m1, in.m2, in.m3);
    let wp = model * vec4<f32>(in.pos, 1.0);
    var out: CardOut;
    out.world_pos = wp.xyz;
    out.world_normal = vec3<f32>(0.0, 1.0, 0.0);
    out.uv = vec2<f32>(in.uv.x, 1.0 - in.uv.y);
    out.color = in.color;
    out.clip_pos = u.sun_vp * wp;
    return out;
}

@fragment
fn fs_cypress(in: CardOut, @builtin(front_facing) ff: bool) -> @location(0) vec4<f32> {
    let tex = textureSample(atlas_tex, linear_samp, in.uv);
    if (tex.a < 0.32) {
        discard;
    }
    var n = normalize(in.world_normal);
    if (!ff) {
        n = -n;
    }
    let shadow = compute_shadow(in.world_pos, n);
    let lit = eval_lambert(in.world_pos, n, tex.rgb * in.color, shadow);
    return vec4<f32>(apply_fog(lit, in.world_pos), 1.0);
}

@fragment
fn fs_cypress_shadow(in: CardOut) {
    let tex = textureSample(atlas_tex, linear_samp, in.uv);
    if (tex.a < 0.32) {
        discard;
    }
}
