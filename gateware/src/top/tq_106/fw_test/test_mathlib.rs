//! The firmware's float math comes from micromath (no std on the riscv target).
//! Host builds use std's inherent float methods instead, so the curve modules
//! (env.rs, lfo.rs, factory.rs) never exercise micromath here: this test calls it
//! explicitly at the values those modules use. micromath 2.1.0's `ln` was off by up
//! to 0.12 below 1.0 (envelope / LFO times up to 11 % off the KR-106 tables).

use micromath::F32Ext;

const TABLES: [[f32; 9]; 4] = [
    [0.0016, 0.1347, 0.2632, 0.3979, 0.5347, 0.8168, 1.3263, 2.1537, 3.2063],   // attack
    [0.0087, 0.3406, 0.7812, 3.5125, 5.7882, 8.1155, 11.7507, 22.6675, 75.0],   // decay
    [0.0120, 0.3553, 0.7442, 3.0000, 4.7017, 6.6780, 11.1710, 24.0906, 75.0],   // release
    [0.05, 1.28, 2.36, 3.47, 4.54, 6.56, 8.44, 14.77, 29.52],                   // LFO rate
];

#[test]
fn micromath_ln_exp_match_std_on_the_curve_tables() {
    for t in TABLES.iter() {
        for &x in t.iter() {
            assert!((F32Ext::ln(x) - x.ln()).abs() < 1e-3, "ln({x})");
            // log interpolation round trip: exp(ln(x)) within 0.2 %
            let y = F32Ext::exp(F32Ext::ln(x));
            assert!((y / x - 1.0).abs() < 2e-3, "exp(ln({x})) = {y}");
        }
    }
}

#[test]
fn micromath_powf_for_factory_levels() {
    // factory.rs: 10^(dB / 40)
    let mut db = -20.0f32;
    while db <= 20.0 {
        let (m, s) = (F32Ext::powf(10f32, db / 40.0), 10f32.powf(db / 40.0));
        assert!((m / s - 1.0).abs() < 1e-3, "10^({db}/40)");
        db += 0.5;
    }
}
