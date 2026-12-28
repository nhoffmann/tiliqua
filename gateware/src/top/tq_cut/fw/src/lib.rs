#![no_std]
#![no_main]

pub use tiliqua_pac as pac;
pub use tiliqua_hal as hal;

hal::impl_tiliqua_soc_pac!();

// Own handlers (critical-section logger), see handlers.rs
pub mod handlers;
tiliqua_lib::impl_tick!(Clint);

pub mod cut;
pub mod keys;
pub mod options;
pub mod panel;
pub mod params;
pub mod theme;

#[cfg(feature = "stack_watch")]
pub mod stack_watch;

pub use cut::Cut;
