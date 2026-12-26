//! Host tests for the juno firmware: the modules are compiled from `../fw/src`.

#[path = "../fw/src/options.rs"]
pub mod options;
#[path = "../fw/src/preset.rs"]
pub mod preset;
#[path = "../fw/src/fields.rs"]
pub mod fields;
#[path = "../fw/src/libbank.rs"]
pub mod libbank;
#[path = "../fw/src/perf.rs"]
pub mod perf;
#[path = "../fw/src/units.rs"]
pub mod units;
#[path = "../fw/src/panel.rs"]
pub mod panel;
#[path = "../fw/src/gesture.rs"]
pub mod gesture;
// micromath::F32Ext is only needed on the riscv target (no std float methods)
#[allow(unused_imports)]
#[path = "../fw/src/env.rs"]
pub mod env;
// micromath::F32Ext is only needed on the riscv target (no std float methods)
#[allow(unused_imports)]
#[path = "../fw/src/lfo.rs"]
pub mod lfo;
// micromath::F32Ext is only needed on the riscv target (no std float methods)
#[allow(unused_imports)]
#[path = "../fw/src/glide.rs"]
pub mod glide;
#[path = "../fw/src/vcf.rs"]
pub mod vcf;
// micromath::F32Ext is only needed on the riscv target (no std float methods)
#[allow(unused_imports)]
#[path = "../fw/src/chordnorm.rs"]
pub mod chordnorm;

#[cfg(test)]
mod test_preset;
#[cfg(test)]
mod test_chordnorm;
#[cfg(test)]
mod test_libbank;
#[cfg(test)]
mod test_ui;
#[cfg(test)]
mod test_mathlib;
#[cfg(test)]
mod test_panel;

/// LIB banks for the tests. The bank is global state (`libbank::install`), so
/// every test that depends on it runs inside `testbank::with` (one at a time).
#[cfg(test)]
pub mod testbank {
    use crate::libbank::{self, crc32, NAME_LEN};
    use std::sync::{Mutex, OnceLock};

    static LOCK: Mutex<()> = Mutex::new(());

    /// Bank image from (name, raw field values) records; header per `libbank.rs`.
    pub fn image(count: usize, fields: usize, rec: impl Fn(usize) -> (String, Vec<u16>)) -> Vec<u8> {
        let mut records = Vec::new();
        for i in 0..count {
            let (name, values) = rec(i);
            let mut n = [0u8; NAME_LEN];
            n[..name.len()].copy_from_slice(name.as_bytes());
            records.extend_from_slice(&n);
            assert_eq!(values.len(), fields);
            for v in values {
                records.extend_from_slice(&v.to_le_bytes());
            }
        }
        let mut out = libbank::MAGIC.to_vec();
        out.extend_from_slice(&[libbank::VERSION, count as u8, fields as u8,
                                (NAME_LEN + 2 * fields) as u8]);
        out.extend_from_slice(&crc32(&records).to_le_bytes());
        out.extend_from_slice(&records);
        out
    }

    pub fn leak(v: Vec<u8>) -> &'static [u8] {
        Box::leak(v.into_boxed_slice())
    }

    /// Synthetic bank: 100 patches (LIB A full, LIB B 11..55), every field at its
    /// default except field 0 (key assign) = i % 2 and field 1 (porta) = i * 300.
    pub fn synthetic() -> &'static [u8] {
        static B: OnceLock<&'static [u8]> = OnceLock::new();
        B.get_or_init(|| {
            let defaults = crate::test_libbank::default_fields();
            leak(image(100, defaults.len(), |i| {
                let mut v = defaults.clone();
                v[0] = (i % 2) as u16;
                v[1] = (i * 300) as u16;
                (format!("LIB {i}"), v)
            }))
        })
    }

    /// Run `f` with `bank` installed (`None`: no bank).
    pub fn with<R>(bank: Option<&'static [u8]>, f: impl FnOnce() -> R) -> R {
        let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        match bank {
            Some(b) => { libbank::install(b).expect("test bank must be valid"); }
            None => libbank::uninstall(),
        }
        f()
    }
}

/// Pages drawn as panel columns (mirrors `panel::is_panel_page`; panel.rs needs
/// the graphics crates and is not compiled here).
#[cfg(test)]
pub fn panel_pages() -> [options::Page; 7] {
    use options::Page::*;
    [Perf, Voice, Lfo, Dco, Vcf, Env, Fx]
}
