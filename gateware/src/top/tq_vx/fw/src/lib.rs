#![no_std]
#![no_main]

pub use tiliqua_pac as pac;
pub use tiliqua_hal as hal;

hal::impl_tiliqua_soc_pac!();

// Own handlers (critical-section logger), see handlers.rs
pub mod handlers;
tiliqua_lib::impl_tick!(Clint);

pub mod effects;
pub mod factory;
pub mod options;
pub mod panel;
pub mod params;
pub mod preset;
pub mod theme;
pub mod vx;

#[cfg(feature = "stack_watch")]
pub mod stack_watch;

#[cfg(feature = "sim_stack")]
pub mod sim_stack;

pub use vx::Vx;
