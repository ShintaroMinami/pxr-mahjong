//! Python bindings of the module `pxr_rs`: argument parsing in `convert`, one file per area.

use pyo3::prelude::*;

mod analytic;
mod convert;
mod shanten;

/// Mahjong rules, shanten and analytic features.
#[pymodule]
fn pxr_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    shanten::register(m)?;
    analytic::register(m)
}
