//! Tests for `fw/src/bank.rs` (factory bank format) and how the preset
//! locations depend on the loaded bank.

use crate::bank::{self, Bank, Error, HEADER_LEN, RECORD_LEN};
use crate::preset::*;
use crate::testbank::{self, image, leak, synthetic_record};

fn bad(edit: impl FnOnce(&mut Vec<u8>)) -> Result<Bank, Error> {
    let mut v = testbank::synthetic().to_vec();
    edit(&mut v);
    Bank::parse(leak(v))
}

#[test]
fn crc32_matches_zlib() {
    // zlib.crc32(b"123456789") == 0xCBF43926 (the standard check value)
    assert_eq!(bank::crc32(b"123456789"), 0xCBF4_3926);
    assert_eq!(bank::crc32(b""), 0);
}

#[test]
fn synthetic_bank_parses() {
    let b = Bank::parse(testbank::synthetic()).unwrap();
    assert_eq!((b.n106(), b.n60()), (128, 112));
    assert_eq!(b.j106(0).unwrap().name, "J106 0");
    assert_eq!(b.j60(111).unwrap().name, "J60 111");
    assert_eq!(b.j106(0).unwrap().data, synthetic_record(128, 0).1);
    assert_eq!(b.j60(3).unwrap().data, synthetic_record(128, 131).1);
    assert!(b.j106(128).is_none() && b.j60(112).is_none());
}

#[test]
fn partial_banks() {
    let only106 = leak(image(128, 0, |i| synthetic_record(128, i)));
    let b = Bank::parse(only106).unwrap();
    assert_eq!((b.n106(), b.n60()), (128, 0));
    assert!(b.j60(0).is_none());
    let only60 = leak(image(0, 112, |i| synthetic_record(0, i)));
    let b = Bank::parse(only60).unwrap();
    assert_eq!((b.n106(), b.n60()), (0, 112));
    assert_eq!(b.j60(0).unwrap().name, "J60 0");
}

#[test]
fn bad_banks_are_rejected() {
    assert_eq!(Bank::parse(&[0xFF; 64]).err(), Some(Error::Missing), "erased flash");
    assert_eq!(Bank::parse(&[0x00; 64]).err(), Some(Error::Missing), "zeros (simulation)");
    assert_eq!(bad(|v| v[8] = 2).err(), Some(Error::Version(2)));
    assert_eq!(bad(|v| v[9] = 64).err(), Some(Error::Counts(64, 112)));
    assert!(Bank::parse(leak(image(0, 0, |i| synthetic_record(0, i)))).is_err(), "empty");
    assert_eq!(bad(|v| v.truncate(v.len() - 1)).err(), Some(Error::Size));
    assert_eq!(bad(|v| v[HEADER_LEN + 5] ^= 1).err(), Some(Error::Crc), "flipped data bit");
    assert_eq!(bad(|v| v[12] ^= 1).err(), Some(Error::Crc), "wrong CRC");
    // a record with a data byte > 127 / a name without NUL (CRC fixed up)
    let fix_crc = |v: &mut Vec<u8>| {
        let c = bank::crc32(&v[HEADER_LEN..]).to_le_bytes();
        v[12..16].copy_from_slice(&c);
    };
    assert_eq!(bad(|v| { v[HEADER_LEN + RECORD_LEN] = 0x80; fix_crc(v) }).err(), Some(Error::Record(1)));
    assert_eq!(bad(|v| { v[HEADER_LEN + 2 * RECORD_LEN - 1] = b'x'; fix_crc(v) }).err(), Some(Error::Record(1)));
}

#[test]
fn without_a_bank_only_user_locations_exist() {
    testbank::with(None, || {
        assert!(bank::get().is_none());
        assert!(is_valid(0) && is_valid(63));
        assert!(!is_valid(64) && !is_valid(191) && !is_valid(192) && !is_valid(256));
        assert!(factory(64).is_none());
        assert_eq!(program_location(1, 0), None);
        assert_eq!(program_location(2, 0), None);
        assert_eq!(program_location(0, 5), Some(5));
        assert_eq!(patch_name(64), "");
        // a factory group selected without a bank snaps back to USER, same bank / patch
        assert_eq!(valid_location(64 + 13), 13);
        assert_eq!(valid_location(256 + 60), 60);
    });
}

#[test]
fn a_juno_106_only_bank_hides_the_juno_60_groups() {
    let only106 = leak(image(128, 0, |i| synthetic_record(128, i)));
    testbank::with(Some(only106), || {
        assert!(is_valid(64) && is_valid(191));
        assert!(!is_valid(192) && !is_valid(256));
        assert_eq!(program_location(1, 127), Some(191));
        assert_eq!(program_location(2, 0), None);
        assert_eq!(valid_location(192 + 9), 9);
        assert_eq!(patch_name(64 + 1), "J106 1");
    });
}

#[test]
fn install_reports_and_clears() {
    testbank::with(None, || {
        assert!(bank::install(&[0xFF; 32]).is_err());
        assert!(bank::get().is_none(), "a rejected bank leaves no bank");
        assert!(bank::install(testbank::synthetic()).is_ok());
        assert_eq!(bank::get().map(|b| b.n60()), Some(112));
        bank::uninstall();
        assert!(bank::get().is_none());
    });
}
