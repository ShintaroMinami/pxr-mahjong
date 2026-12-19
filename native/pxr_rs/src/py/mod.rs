//! Python bindings: the module `pxr_rs` (feature "extension-module"; argument parsing in `convert`, one file per area)
//! and the engine's binding helpers (`engine`, feature "py"), which extensions' modules share.

pub mod engine;

#[cfg(feature = "extension-module")]
mod analytic;
#[cfg(feature = "extension-module")]
mod convert;
#[cfg(feature = "extension-module")]
mod play;
#[cfg(feature = "extension-module")]
mod seats;
#[cfg(feature = "extension-module")]
mod shanten;

/// Mahjong rules, shanten, analytic features and the batched self-play engine.
#[cfg(feature = "extension-module")]
#[pyo3::pymodule]
fn pxr_rs(m: &pyo3::Bound<'_, pyo3::types::PyModule>) -> pyo3::PyResult<()> {
    shanten::register(m)?;
    play::register(m)?;
    seats::register(m)?;
    analytic::register(m)
}
