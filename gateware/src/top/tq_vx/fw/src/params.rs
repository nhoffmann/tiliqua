//! Menu options (user units) -> raw gateware parameters on the parameter bus.
//!
//! Indices `P_*` and `N_PARAMS` are generated from the gateware parameter table
//! (`core.VxCore.param_table`). Conversions use soft floats (no FPU), so each
//! parameter is only recomputed and written when its source option(s) change:
//! `ParamWriter` keeps the last source key per parameter.

use micromath::F32Ext;

use crate::effects::Effects;
use crate::options::*;
use crate::pac::constants::*;
use crate::Vx;

const FS: f32 = 48000.0;
/// Dynamics: Q8 log2 units per octave; one-pole coefficient 65536 = instant.
const OCT: f32 = 256.0;
const INSTANT: i32 = 65536;

fn db_lin(db: f32) -> f32 {
    10.0f32.powf(db / 20.0)
}

/// dB -> dynamics log2 units (Q8 octaves), as `dynamics.db_to_lg`.
fn db_to_lg(db: f32) -> i32 {
    (db / 6.020_6 * OCT).round() as i32
}

/// One-pole time constant -> Q16 coefficient, as `dynamics.coef_for_ms` (0 ms = instant).
fn coef_for_ms(ms: u32) -> i32 {
    if ms == 0 {
        return INSTANT;
    }
    let c = ((1.0 - (-1.0 / (ms as f32 * 1e-3 * FS)).exp()) * 65536.0).round() as i32;
    c.clamp(1, INSTANT)
}

fn ms_samples(ms: u32) -> i32 {
    (ms * 48) as i32
}

fn pct(p: u16, one: i32) -> i32 {
    (p as i32 * one) / 100
}

fn on(v: OnOff) -> i32 {
    (v == OnOff::On) as i32
}

fn on_d(v: OnOffDefaultOn) -> i32 {
    (v == OnOffDefaultOn::On) as i32
}

pub struct ParamWriter {
    src: [i32; N_PARAMS],
}

impl ParamWriter {
    pub const fn new() -> Self {
        Self { src: [i32::MIN; N_PARAMS] }
    }

    /// Write parameter `idx` if its source `key` changed since the last write.
    fn put(&mut self, vx: &mut Vx, idx: u8, key: i32, raw: impl FnOnce() -> i32) {
        let i = idx as usize;
        if self.src[i] != key {
            self.src[i] = key;
            vx.set_param(idx, raw());
        }
    }

    /// Bring every gateware parameter in line with the options.
    pub fn update(&mut self, vx: &mut Vx, o: &Opts) {
        let fx = Effects::of(o);
        let v = fx.key_mask();
        self.put(vx, P_PERF_MASK, v, || v);

        // MIDI front end
        let v = o.midi.fx_octave.value.raw();
        self.put(vx, P_MIDI_FX_OCTAVE, v, || v);
        let br = o.midi.bend_range.value as i32;
        self.put(vx, P_MIDI_BEND_RANGE, br, || br);

        // Gate
        let g = &o.gate;
        // lowest setting = always open
        let v = if fx.gate { g.threshold.value as i32 } else { GATE_OPEN_DB as i32 };
        self.put(vx, P_GATE_THRESHOLD, v, || if v <= GATE_OPEN_DB as i32 { 0 } else {
            ((32768.0 * db_lin(v as f32)).round() as i32).clamp(1, 32767) });
        let v = g.hold.value as u32;
        self.put(vx, P_GATE_HOLD, v as i32, || ms_samples(v).min(65535));
        let v = g.attack.value as i32;
        self.put(vx, P_GATE_ATTACK, v, || v);
        let v = g.release.value as i32;
        self.put(vx, P_GATE_RELEASE, v, || v);
        let v = g.range.value as i32;
        self.put(vx, P_GATE_FLOOR, v, || if v <= -80 { 0 } else {
            ((65536.0 * db_lin(v as f32)).round() as i32).min(65536) });
        let v = on(g.chop.value) & fx.gate as i32;
        self.put(vx, P_GATE_CHOP, v, || v);
        self.put(vx, P_GATE_CHOP_SYNC, 0, || 0);
        let v = g.chop_ms.value as u32;
        self.put(vx, P_GATE_CHOP_PERIOD, v as i32, || ms_samples(v).min(131071));
        let v = g.chop_duty.value;
        self.put(vx, P_GATE_CHOP_DUTY, v as i32, || pct(v, 256).min(255));
        let v = g.chop_edge.value as i32;
        self.put(vx, P_GATE_CHOP_EDGE, v, || v);
        // gate CV ramp: 5 V (20000) over `cv-ramp` ms, 0 = jump
        let v = g.cv_ramp.value as i32;
        self.put(vx, P_GATE_CV_STEP, v, || if v == 0 { 20000 } else { (20000 + 48 * v - 1) / (48 * v) });

        // Compressor
        let c = &o.comp;
        let v = c.threshold.value as i32;
        self.put(vx, P_COMP_THRESHOLD, v, || db_to_lg(v as f32));
        let v = if fx.comp { c.ratio.value.slope() } else { 0 };
        self.put(vx, P_COMP_SLOPE, v, || v);
        let v = c.attack.value as u32;
        self.put(vx, P_COMP_ATTACK, v as i32, || coef_for_ms(v));
        let v = c.release.value as u32;
        self.put(vx, P_COMP_RELEASE, v as i32, || coef_for_ms(v));
        let v = if fx.comp { c.makeup.value as i32 } else { 0 };
        self.put(vx, P_COMP_MAKEUP, v, || db_to_lg(v as f32));

        // Drive
        let d = &o.drive;
        let v = d.mode.value as i32;
        self.put(vx, P_DRIVE_MODE, v, || v);
        let gain = d.gain.value as i32;
        self.put(vx, P_DRIVE_DRIVE, gain, || ((256.0 * db_lin(gain as f32)).round() as i32).min(65535));
        let v = d.bias.value as i32;
        self.put(vx, P_DRIVE_BIAS, v, || v * 32767 / 100);
        let v = if fx.drive { d.mix.value } else { 0 };
        self.put(vx, P_DRIVE_MIX, v as i32, || pct(v, 32768));
        // trim (Q14), with auto trim ~ 1 / min(drive, 8) (+18 dB cap): keeps
        // soft / hard / fold near the dry loudness
        let trim = d.trim.value as i32;
        let auto = on_d(d.auto_trim.value);
        let key = if fx.drive { (gain << 16) | ((trim & 0xFF) << 8) | auto } else { -1 };
        self.put(vx, P_DRIVE_TRIM, key, || {
            if !fx.drive {
                return 16384;
            }
            let comp = if auto == 1 { -(gain.min(18) as f32) } else { 0.0 };
            ((16384.0 * db_lin(trim as f32 + comp)).round() as i32).min(65535)
        });
        let v = d.bits.value as i32;
        self.put(vx, P_DRIVE_BITS, v, || v);
        let v = d.decimate.value as i32;
        self.put(vx, P_DRIVE_DECIMATE, v, || v);

        // Carrier
        let k = &o.carrier;
        let v = k.transpose.value as i32;
        self.put(vx, P_CAR_TRANSPOSE, v, || v);
        let v = k.fine.value as i32;
        self.put(vx, P_CAR_FINE, v, || v * 1024 / 100);
        let v = k.spread.value as i32;
        self.put(vx, P_CAR_SPREAD, v, || (v * 1024 / 100).min(16383));
        // level (with auto level, see `CarrierOpts::level_raw`); the raw value is
        // its own key: it depends on level, auto, saw, pulse, sub and noise
        let v = k.level_raw();
        self.put(vx, P_CAR_LEVEL, v, || v);
        let v = on_d(k.even_level.value);
        self.put(vx, P_CAR_EVEN, v, || v);
        let v = on_d(k.saw.value);
        self.put(vx, P_CAR_SAW_EN, v, || v);
        let v = on(k.pulse.value);
        self.put(vx, P_CAR_PULSE_EN, v, || v);
        let v = k.pw.value as i32;
        self.put(vx, P_CAR_PW_POINT, v, || (v * 2).min(65535));
        let v = k.sub.value as i32;
        self.put(vx, P_CAR_SUB_GAIN, v, || v.min(65535));
        let v = k.noise.value as i32;
        self.put(vx, P_CAR_NOISE_GAIN, v, || v.min(65535));
        let v = (k.source.value == CarrierSource::In2) as i32;
        self.put(vx, P_CAR_SRC, v, || v);

        // Vocoder
        let w = &o.vocoder;
        // vocoder level x MIX vocoder (the vocoder output is also the mixer)
        let v = fx.voc_level(o);
        self.put(vx, P_VOC_LEVEL, v, || v);
        let v = w.attack.value as u32;
        self.put(vx, P_VOC_ENV_ATK, v as i32, || coef_for_ms(v).min(65535));
        let v = w.release.value as u32;
        self.put(vx, P_VOC_ENV_REL, v as i32, || coef_for_ms(v).min(65535));
        let v = w.shift.value as i32;
        self.put(vx, P_VOC_SHIFT, v, || v);
        let v = on(w.rotate.value);
        self.put(vx, P_VOC_ROTATE, v, || v);
        let v = on(w.freeze.value);
        self.put(vx, P_VOC_FREEZE, v, || v);
        let v = w.freeze_bands.value.bits();
        self.put(vx, P_VOC_FREEZE_MASK, v, || v);
        let v = w.mute_bands.value.bits();
        self.put(vx, P_VOC_MUTE_MASK, v, || v);

        // Mix: dry voice into the vocoder output (Q14)
        let v = fx.dry(o);
        self.put(vx, P_VOC_DRY_LEVEL, v as i32, || pct(v, 16384).min(65535));
        // Mix: bass channel and output saturation (body.py, Q15)
        let v = fx.bass(o);
        self.put(vx, P_BODY_LEVEL, v, || v);
        let v = o.mix.bass_follow.value;
        self.put(vx, P_BODY_FOLLOW, v as i32, || pct(v, 32768));
        let v = if fx.body { o.mix.saturate.value } else { 0 };
        self.put(vx, P_BODY_DRIVE, v as i32, || pct(v, 32768));

        // Delay
        let e = &o.delay;
        let v = e.time.value as u32;
        self.put(vx, P_DLY_TIME, v as i32, || ms_samples(v).clamp(1, (1 << 20) - 1));
        self.put(vx, P_DLY_SEND, fx.delay as i32, || fx.delay as i32);
        let v = fx.feedback(o);
        self.put(vx, P_DLY_FEEDBACK, v as i32, || pct(v, 32768).min(65535));
        let v = e.level.value;
        self.put(vx, P_DLY_LEVEL, v as i32, || pct(v, 32768));
        let v = on(e.freeze.value) & fx.delay as i32;
        self.put(vx, P_DLY_FREEZE, v, || v);
        let v = e.in1.value as i32;
        self.put(vx, P_DTIME_MODE, v, || v);
        let v = e.cv_min.value as u32;
        self.put(vx, P_DTIME_T_MIN, v as i32, || ms_samples(v).clamp(1, (1 << 20) - 1));
        let v = e.cv_max.value as u32;
        self.put(vx, P_DTIME_T_MAX, v as i32, || ms_samples(v).clamp(1, (1 << 20) - 1));
        let v = e.ratio.value as i32;
        self.put(vx, P_DTIME_RATIO, v, || v);

        // Output: level, limiter (inf:1, instant attack)
        let u = &o.out;
        // master level + MIX push = the limiter's makeup (log domain, slewed in
        // gateware; it counts in the limiter's detection, so the ceiling holds):
        // log2(level) in Q8 octaves + push, 0 -> -16 octaves (silent)
        let v = u.level.value as i32;
        let push = o.mix.push.value as i32;
        self.put(vx, P_LIM_MAKEUP, v | (push << 17), || if v <= 0 { -4096 } else {
            ((v as f32 / 32768.0).log2() * OCT).round() as i32 + db_to_lg(push as f32) });
        let v = u.ceiling.value as i32;
        self.put(vx, P_LIM_THRESHOLD, v, || db_to_lg(v as f32 / 10.0));
        self.put(vx, P_LIM_SLOPE, 256, || 256);
        self.put(vx, P_LIM_ATTACK, INSTANT, || INSTANT);
        let v = u.release.value as u32;
        self.put(vx, P_LIM_RELEASE, v as i32, || coef_for_ms(v));
    }
}
