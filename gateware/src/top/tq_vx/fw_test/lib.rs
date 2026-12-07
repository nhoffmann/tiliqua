//! Host tests for the TQ-VX firmware: the modules are compiled from `../fw/src`.
//! Run: `cargo test` in this directory.

#[path = "../fw/src/options.rs"]
pub mod options;
#[path = "../fw/src/preset.rs"]
pub mod preset;
#[path = "../fw/src/factory.rs"]
pub mod factory;

#[cfg(test)]
mod test_preset;
