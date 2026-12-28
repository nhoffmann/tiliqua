#![no_std]
#![no_main]

pub use tiliqua_pac as pac;
pub use tiliqua_hal as hal;

hal::impl_tiliqua_soc_pac!();

// Own handlers (critical-section logger), see handlers.rs
pub mod handlers;
tiliqua_lib::impl_tick!(Clint);

pub mod options;
pub mod preset;
pub mod fields;
pub mod libbank;
pub mod synth;
pub mod dco;
pub mod lfo;
pub mod glide;
pub mod variance;
pub mod out;
pub mod chordnorm;
pub mod cv;
pub mod vcf;
pub mod env;
pub mod panel;
pub mod perf;
pub mod units;
pub mod gesture;
pub mod theme;
pub mod jimbo_ui;

#[cfg(feature = "stack_watch")]
pub mod stack_watch;
#[cfg(feature = "sim_stack")]
pub mod sim_stack;

pub use synth::Synth;
