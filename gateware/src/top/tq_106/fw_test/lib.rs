//! Host tests for the juno firmware: the modules are compiled from `../fw/src`.

#[path = "../fw/src/options.rs"]
pub mod options;
#[path = "../fw/src/preset.rs"]
pub mod preset;
#[path = "../fw/src/factory.rs"]
pub mod factory;
#[path = "../fw/src/factory_data.rs"]
pub mod factory_data;

#[cfg(test)]
mod test_preset;
#[cfg(test)]
mod test_factory;
