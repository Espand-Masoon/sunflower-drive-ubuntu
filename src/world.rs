#[inline(always)]
pub fn road_x(s: f64) -> f64 {
    10.0 * (1.0 - (s / 32.0).cos()) + 6.0 * ((s / 18.0).cos() - 1.0)
}

#[inline(always)]
pub fn road_s(x: f64) -> f64 {
    64.0 + 9.0 * (x / 28.0).sin() + 4.0 * (x / 15.0).sin()
}

#[inline(always)]
pub fn road_distance(x: f64, s: f64) -> f64 {
    let dx = x - road_x(s);
    let ds = s - road_s(x);
    let a = (dx - 192.0 * (dx / 192.0).round()).abs();
    let b = (ds - 160.0 * (ds / 160.0).round()).abs();
    a.min(b)
}

#[inline(always)]
pub fn height(x: f64, s: f64) -> f64 {
    let hills = 4.5 * (x / 42.0).sin() * (s / 49.0).sin() + 2.4 * (1.0 - (x / 27.0).cos());
    let rough = ((road_distance(x, s) - 3.4) / 3.0).clamp(0.0, 1.0);
    hills
        + 1.8 * (1.0 - (s / 43.0).cos())
        + 0.6 * (s / 17.0).sin()
        + rough
            * (0.13 * (x * 0.72 + s * 0.36).sin() + 0.09 * (s * 0.9 - x * 0.25).sin())
}
