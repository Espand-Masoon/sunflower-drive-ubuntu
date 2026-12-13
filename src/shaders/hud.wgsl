struct HudUniforms {
    screen: vec4<f32>, // width, height, 0, 0
};

@group(0) @binding(0) var<uniform> hud_u: HudUniforms;

struct RectIn {
    @location(0) corner: vec2<f32>,
    @location(1) rect: vec4<f32>,   // x, y, w, h in px
    @location(2) fill: vec4<f32>,   // linear RGBA
    @location(3) border: vec4<f32>, // linear RGBA
    @location(4) params: vec4<f32>, // radius, border_px, 0, 0
};

struct RectOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local_px: vec2<f32>,
    @location(1) half_size: vec2<f32>,
    @location(2) fill: vec4<f32>,
    @location(3) border: vec4<f32>,
    @location(4) params: vec4<f32>,
};

@vertex
fn vs_main(in: RectIn) -> RectOut {
    let px = in.rect.xy + in.corner * in.rect.zw;
    let ndc = vec2<f32>(
        (px.x / hud_u.screen.x) * 2.0 - 1.0,
        1.0 - (px.y / hud_u.screen.y) * 2.0
    );
    var out: RectOut;
    out.clip_pos = vec4<f32>(ndc, 0.0, 1.0);
    out.local_px = (in.corner - 0.5) * in.rect.zw;
    out.half_size = in.rect.zw * 0.5;
    out.fill = in.fill;
    out.border = in.border;
    out.params = in.params;
    return out;
}

@fragment
fn fs_main(in: RectOut) -> @location(0) vec4<f32> {
    let r = min(in.params.x, min(in.half_size.x, in.half_size.y));
    let q = abs(in.local_px) - (in.half_size - vec2<f32>(r));
    let dist = length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - r;
    let aa = 1.0;
    let alpha = 1.0 - smoothstep(-aa, aa, dist);
    if (alpha <= 0.001) {
        discard;
    }
    let bw = in.params.y;
    let inner = smoothstep(-bw - aa, -bw + aa, dist);
    let col = mix(in.fill, in.border, inner * in.border.a);
    return vec4<f32>(col.rgb, col.a * alpha);
}
