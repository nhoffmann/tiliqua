//! Juno VCF helpers: knob (0..32768) -> `MultiLadder` register values.

/// Cutoff knob -> cutoff c (normalized octaves, 32768 = 1.0 = 10 octaves above
/// 20 Hz), like the Juno-106 VCF FREQ slider (knob = slider / 127), measured on
/// the KR-106: c = 1.40703 knob - 0.17726. Not clamped: env / kbd / mod are added
/// first. Same formula as `ladder_model.cutoff_knob_to_c` (sim_render).
pub fn cutoff_knob_to_c(knob: u16) -> i32 {
    ((i32::from(knob) * 46106) >> 15) - 5809
}

/// Keyboard tracking pivot note: C4 (MIDI 60), as measured on the KR-106
/// (`ladder_model.KBD_REF_NOTE`).
pub const KBD_REF_NOTE: i32 = 60;
