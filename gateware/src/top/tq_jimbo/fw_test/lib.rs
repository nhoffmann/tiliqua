//! Host tests for the juno firmware: the modules are compiled from `../fw/src`.

#[path = "../fw/src/options.rs"]
pub mod options;
#[path = "../fw/src/preset.rs"]
pub mod preset;
#[path = "../fw/src/factory.rs"]
pub mod factory;
#[path = "../fw/src/bank.rs"]
pub mod bank;
#[path = "../fw/src/perf.rs"]
pub mod perf;
#[path = "../fw/src/units.rs"]
pub mod units;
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

#[cfg(test)]
mod test_preset;
#[cfg(test)]
mod test_factory;
#[cfg(test)]
mod test_bank;
#[cfg(test)]
mod test_ui;
#[cfg(test)]
mod test_mathlib;

/// Factory banks for the tests. The bank is global state (`bank::install`), so
/// every test that depends on it runs inside `testbank::with` (one at a time).
#[cfg(test)]
pub mod testbank {
    use crate::bank::{self, crc32, DATA_LEN, NAME_LEN, RECORD_LEN};
    use std::sync::{Mutex, OnceLock};

    static LOCK: Mutex<()> = Mutex::new(());

    /// Bank image from (name, data) records; header per `bank.rs`.
    pub fn image(n106: u8, n60: u8, rec: impl Fn(usize) -> (String, [u8; DATA_LEN])) -> Vec<u8> {
        let mut records = Vec::new();
        for i in 0..(n106 as usize + n60 as usize) {
            let (name, data) = rec(i);
            records.extend_from_slice(&data);
            let mut n = [0u8; NAME_LEN];
            n[..name.len()].copy_from_slice(name.as_bytes());
            records.extend_from_slice(&n);
        }
        let mut out = bank::MAGIC.to_vec();
        out.extend_from_slice(&[bank::VERSION, n106, n60, RECORD_LEN as u8]);
        out.extend_from_slice(&crc32(&records).to_le_bytes());
        out.extend_from_slice(&records);
        out
    }

    /// Synthetic record `i`: name `J106 i` / `J60 j`, data bytes derived from i.
    pub fn synthetic_record(n106: u8, i: usize) -> (String, [u8; DATA_LEN]) {
        let name = if i < n106 as usize { format!("J106 {i}") } else { format!("J60 {}", i - n106 as usize) };
        let mut d = [0u8; DATA_LEN];
        for (k, b) in d.iter_mut().enumerate().take(16) {
            *b = ((i * 7 + k * 13) % 128) as u8;
        }
        d[16] = 0x02 | 0x10 | 0x20;     // 8', saw, chorus off
        d[17] = 0x01 | (2 << 3);        // PWM manual, HPF flat
        (name, d)
    }

    pub fn leak(v: Vec<u8>) -> &'static [u8] {
        Box::leak(v.into_boxed_slice())
    }

    /// Full synthetic bank: 128 Juno-106 + 112 Juno-60 patches.
    pub fn synthetic() -> &'static [u8] {
        static B: OnceLock<&'static [u8]> = OnceLock::new();
        B.get_or_init(|| leak(image(128, 112, |i| synthetic_record(128, i))))
    }

    /// The real bank (Roland data, generated locally by `factory/make_bank.py`
    /// into `tiliqua/gateware/build/tq-106-bank.bin`); `None` if not there.
    pub fn real() -> Option<&'static [u8]> {
        static B: OnceLock<Option<&'static [u8]>> = OnceLock::new();
        *B.get_or_init(|| {
            let p = concat!(env!("CARGO_MANIFEST_DIR"), "/../../../../build/tq-106-bank.bin");
            std::fs::read(p).ok().map(leak)
        })
    }

    /// Run `f` with `bank` installed (`None`: no bank).
    pub fn with<R>(bank: Option<&'static [u8]>, f: impl FnOnce() -> R) -> R {
        let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        match bank {
            Some(b) => { bank::install(b).expect("test bank must be valid"); }
            None => bank::uninstall(),
        }
        f()
    }
}

/// Pages drawn as panel columns (mirrors `panel::is_panel_page`; panel.rs needs
/// the graphics crates and is not compiled here).
#[cfg(test)]
pub fn panel_pages() -> [options::Page; 8] {
    use options::Page::*;
    [Perf, Voice, Lfo, Dco, Vcf, Fenv, Env, Fx]
}
