struct VsIn {
    @location(0) corner: vec2<f32>,
    @location(1) pos_size: vec4<f32>,
    @location(2) color_alpha: vec4<f32>,
};

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) coord: vec2<f32>,
    @location(1) world_pos: vec3<f32>,
    @location(2) color_alpha: vec4<f32>,
};

@vertex
fn vs_main(in: VsIn) -> VsOut {
    let cam_right = vec3<f32>(u.view[0][0], u.view[1][0], u.view[2][0]);
    let cam_up = vec3<f32>(u.view[0][1], u.view[1][1], u.view[2][1]);
    let wp = in.pos_size.xyz + (cam_right * in.corner.x + cam_up * in.corner.y) * in.pos_size.w;

    var out: VsOut;
    out.world_pos = wp;
    out.coord = in.corner;
    out.color_alpha = in.color_alpha;
    out.clip_pos = u.view_proj * vec4<f32>(wp, 1.0);
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let r2 = dot(in.coord, in.coord);
    if (r2 >= 1.0) {
        discard;
    }
    let soft = pow(1.0 - r2, 1.8);
    let ambient = mix(u.ambient_ground.rgb, u.ambient_sky.rgb, 0.72) * 0.318309886
        + u.sun_color.rgb * (u.sun_dir_int.w * 0.14);
    let lit = in.color_alpha.rgb * ambient;
    return vec4<f32>(apply_fog(lit, in.world_pos), in.color_alpha.a * soft);
}
