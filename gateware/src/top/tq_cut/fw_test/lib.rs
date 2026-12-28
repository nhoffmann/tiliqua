//! Host tests for the TQ-CUT firmware: the modules are compiled from `../fw/src`.
//! Run: `cargo test` in this directory.

#[path = "../fw/src/options.rs"]
pub mod options;
#[path = "../fw/src/keys.rs"]
pub mod keys;
#[path = "../fw/src/panel.rs"]
pub mod panel;
#[path = "../fw/src/theme.rs"]
pub mod theme;

#[cfg(test)]
mod test_keys;
#[cfg(test)]
mod test_panel;
