//! Rust extension of pxr-mahjong: mahjong rules (`rules`), the analytic features of a decision (`analytic`) and
//! their Python bindings (`py`, feature "extension-module").

// Without the bindings nothing calls into the crate.
#![cfg_attr(not(feature = "extension-module"), allow(dead_code, unused_imports))]

pub(crate) mod analytic;
pub(crate) mod common;
pub(crate) mod rules;

#[cfg(feature = "extension-module")]
mod py;
