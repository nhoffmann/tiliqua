//! LIB bank (libbank.rs) and the patch field layout (fields.rs).
//!
//! `lib_layout.json` (next to this file) is generated from the firmware's
//! options and read by `tools/jimbo_presets.py`. `layout_file_is_current` fails
//! when it is stale; regenerate with `UPDATE_LAYOUT=1 cargo test layout`.

use opts::OptionTrait;

use crate::fields::{section, FIELD_CC};
use crate::libbank::{self, Bank, Error, NAME_LEN};
use crate::options::Opts;
use crate::preset::{self, visit_fields, N_FIELDS};
use crate::testbank;

/// Raw values of the default sound, in field order.
pub fn default_fields() -> Vec<u16> {
    let mut v = Vec::new();
    visit_fields(&Opts::default(), |_, _, _, f| v.push(f.raw()));
    v
}

fn fields(o: &Opts) -> Vec<u16> {
    let mut v = Vec::new();
    visit_fields(o, |_, _, _, f| v.push(f.raw()));
    v
}

// --- layout -------------------------------------------------------------------

#[test]
fn field_count_matches_the_patch_layout() {
    assert_eq!(default_fields().len(), N_FIELDS);
    // every patch option exactly once
    let o = Opts::default();
    let mut keys = Vec::new();
    visit_fields(&o, |_, _, opt, _| keys.push(opt.key().value()));
    let mut want: Vec<u32> = preset::patch_options(&o).map(|x| x.key().value()).collect();
    keys.sort();
    want.sort();
    assert_eq!(keys, want);
}

fn json_str(s: &str) -> String {
    format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\""))
}

/// The layout as JSON (stable formatting, one field per line).
fn layout_json() -> String {
    let o = Opts::default();
    let mut lines = Vec::new();
    visit_fields(&o, |i, page, opt, f| {
        let (min, max, step) = f.range();
        let cc = FIELD_CC[i].map(|c| c.to_string()).unwrap_or("null".into());
        let mut line = format!("    {{\"index\": {i}, \"section\": {}, \"name\": {}, \"default\": {}, \"cc\": {cc}, ",
                               json_str(section(page)), json_str(opt.name()), f.raw());
        if f.enum_name(0).is_some() {
            let names: Vec<String> = (0..=max as usize).map(|k| json_str(f.enum_name(k).unwrap())).collect();
            line += &format!("\"kind\": \"enum\", \"values\": [{}]}}", names.join(", "));
        } else {
            let bip = if f.bipolar() { ", \"bipolar\": true" } else { "" };
            line += &format!("\"kind\": \"int\", \"min\": {min}, \"max\": {max}, \"step\": {step}{bip}}}");
        }
        lines.push(line);
    });
    format!("{{\n  \"magic\": \"JIMBOBNK\", \"version\": {}, \"flash_offset\": {}, \"max_size\": {}, \
             \"name_len\": {}, \"max_patches\": {},\n  \"fields\": [\n{}\n  ]\n}}\n",
            libbank::VERSION, libbank::FLASH_OFFSET, libbank::MAX_SIZE, NAME_LEN,
            libbank::MAX_PATCHES, lines.join(",\n"))
}

#[test]
fn layout_file_is_current() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/lib_layout.json");
    let want = layout_json();
    if std::env::var("UPDATE_LAYOUT").is_ok() {
        std::fs::write(path, &want).unwrap();
    }
    let have = std::fs::read_to_string(path).unwrap_or_default();
    assert!(have == want, "lib_layout.json is stale: run `UPDATE_LAYOUT=1 cargo test layout` \
                           (fields are append-only: never reorder)");
}

#[test]
fn field_ccs_are_unique() {
    let mut ccs: Vec<u8> = FIELD_CC.iter().flatten().copied().collect();
    let n = ccs.len();
    ccs.sort();
    ccs.dedup();
    assert_eq!(ccs.len(), n);
}

// --- raw values -----------------------------------------------------------------

#[test]
fn raw_values_round_trip_through_every_field() {
    let mut src = Opts::default();
    // move every field off its default
    preset::visit_fields_mut(&mut src, |i, f| {
        let (min, max, step) = f.range();
        let v = if f.raw() == max { min } else { (f.raw() + step).min(max) };
        assert!(f.set_raw(v), "field {i}");
    });
    let raw = fields(&src);
    assert_ne!(raw, default_fields());
    let mut dst = Opts::default();
    preset::visit_fields_mut(&mut dst, |i, f| { f.set_raw(raw[i]); });
    assert_eq!(fields(&dst), raw);
}

#[test]
fn out_of_range_values_clamp_or_are_ignored() {
    let mut o = Opts::default();
    preset::visit_fields_mut(&mut o, |_, f| {
        let (_, max, _) = f.range();
        let is_enum = f.enum_name(0).is_some();
        let before = f.raw();
        let ok = f.set_raw(u16::MAX);
        if is_enum {
            assert!(!ok);
            assert_eq!(f.raw(), before, "unknown enum position keeps the value");
        } else {
            assert_eq!(f.raw(), max, "integers clamp");
        }
    });
}

// --- bank -----------------------------------------------------------------------

#[test]
fn synthetic_bank_parses_and_applies() {
    let b = Bank::parse(testbank::synthetic()).unwrap();
    assert_eq!((b.count(), b.fields()), (100, N_FIELDS));
    let p = b.patch(7).unwrap();
    assert_eq!(p.name, "LIB 7");
    let mut o = Opts::default();
    o.dco.noise.value = 12345;                  // not in the patch: back to default
    o.misc.chord_norm.value = 777;              // system option: untouched
    libbank::apply(&mut o, &p);
    assert_eq!(o.voice.assign.value(), "unison");
    assert_eq!(o.voice.porta.value, 2100);
    assert_eq!(o.dco.noise.value, 0);
    assert_eq!(o.misc.chord_norm.value, 777);
    assert!(b.patch(100).is_none());
}

#[test]
fn shorter_and_longer_records_load() {
    let d = default_fields();
    // older bank: only the first 2 fields -> the rest defaults
    let short = testbank::leak(testbank::image(1, 2, |_| ("OLD".into(), vec![1, 4096])));
    let p = Bank::parse(short).unwrap().patch(0).unwrap();
    let mut o = Opts::default();
    o.adsr.attack.value = 999;
    libbank::apply(&mut o, &p);
    assert_eq!((o.voice.assign.value().as_str(), o.voice.porta.value), ("unison", 4096));
    assert_eq!(fields(&o)[2..], d[2..]);
    // newer bank: extra fields are ignored
    let long = testbank::leak(testbank::image(1, N_FIELDS + 3, |_| {
        let mut v = d.clone();
        v.extend([1, 2, 3]);
        ("NEW".into(), v)
    }));
    let p = Bank::parse(long).unwrap().patch(0).unwrap();
    libbank::apply(&mut o, &p);
    assert_eq!(fields(&o), d);
}

#[test]
fn bad_banks_are_rejected() {
    let good = testbank::image(2, 3, |i| (format!("P{i}"), vec![0, 0, 0]));
    let parse = |b: Vec<u8>| Bank::parse(testbank::leak(b)).err();
    assert_eq!(parse(good.clone()), None);
    assert_eq!(parse(vec![0xFF; 64]), Some(Error::Missing));
    let mut b = good.clone(); b[8] = 2;
    assert_eq!(parse(b), Some(Error::Version(2)));
    let mut b = good.clone(); b[9] = 0;
    assert_eq!(parse(b), Some(Error::Layout));
    let mut b = good.clone(); b[11] += 2;
    assert_eq!(parse(b), Some(Error::Layout));
    let mut b = good.clone(); b.truncate(b.len() - 1);
    assert_eq!(parse(b), Some(Error::Size));
    let mut b = good.clone(); let n = b.len(); b[n - 1] ^= 1;
    assert_eq!(parse(b), Some(Error::Crc));
    // name without NUL / non-ASCII
    let full = testbank::image(1, 0, |_| ("X".repeat(NAME_LEN - 1), vec![]));
    assert_eq!(parse(full), None);
    let bad = testbank::image(1, 0, |_| ("\u{7f}".into(), vec![]));
    assert_eq!(parse(bad), Some(Error::Record(0)));
}

// --- pull -----------------------------------------------------------------------

#[test]
fn pull_line_holds_every_field() {
    let mut o = Opts::default();
    o.voice.porta.value = 0x1234;
    let mut line = heapless::String::<{ libbank::PULL_LINE }>::new();
    libbank::pull_line(&o, &mut line);
    let mut parts = line.as_str().split(' ');
    assert_eq!(parts.next(), Some("pull:"));
    assert_eq!(parts.next(), Some(N_FIELDS.to_string().as_str()));
    let vals: Vec<u16> = parts.map(|h| u16::from_str_radix(h, 16).unwrap()).collect();
    assert_eq!(vals.len(), N_FIELDS, "line not cut off");
    assert_eq!(vals, fields(&o));
    assert_eq!(vals[1], 0x1234);
}

// --- host tool ------------------------------------------------------------------

/// `lib_fixture.bin`: the example presets (`tq-jimbo/presets/a11..a14`) packed by
/// `tools/jimbo_presets.py pack -o .../fw_test/lib_fixture.bin`: the host tool's
/// bank loads in the firmware with the values the TOML files give. Packed with
/// 34 fields (before CV IN joined the patch, 2026-12-28): an older bank still
/// loads, the missing fields as defaults.
#[test]
fn bank_from_the_host_tool_loads() {
    let bytes = testbank::leak(std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/lib_fixture.bin")).unwrap());
    let b = Bank::parse(bytes).unwrap();
    assert_eq!((b.count(), b.fields()), (4, 34));
    assert!(N_FIELDS > 34);
    let names: Vec<&str> = (0..4).map(|i| b.patch(i).unwrap().name).collect();
    assert_eq!(names, ["Init", "Brass", "Strings", "Sub Bass"]);
    let load = |i| { let mut o = Opts::default(); libbank::apply(&mut o, &b.patch(i).unwrap()); o };
    assert_eq!(fields(&load(0)), default_fields(), "Init = the default sound");
    let bass = load(3);
    assert_eq!(bass.voice.assign.value().as_str(), "unison");
    assert_eq!(bass.dco.range.value().as_str(), "16'");
    assert_eq!(bass.dco.sub.value, 26214);                   // 0.8 x 32768
    assert_eq!(bass.vcf.cutoff.value, 8192);                 // 0.25
    assert_eq!(bass.vcf.hpf.value().as_str(), "boost");
    assert_eq!(bass.cv_in.in0.value, crate::options::CvTarget::Pitch, "missing CV IN fields: defaults");
    assert_eq!(bass.cv_in.amt1.value, 16384);
    let strings = load(2);
    assert_eq!(strings.effect.chorus.value().as_str(), "I+II");
    assert_eq!(strings.dco.pwm_mode.value().as_str(), "lfo");
}
