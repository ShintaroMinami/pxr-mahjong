//! Rust extension of pxr-mahjong: mahjong rules (`rules`), the analytic features of a decision (`analytic`), self-play
//! with the policy's inputs (`play`) and their Python bindings (`py`: the module with feature "extension-module"; the
//! engine's binding helpers, for extensions' own modules, with feature "py").

// Without the bindings nothing calls into the crate.
#![cfg_attr(not(feature = "extension-module"), allow(dead_code, unused_imports))]

pub(crate) mod analytic;
pub mod play;
pub mod rules;

/// The crate's yamawake (and riichienv), for extensions: one version of the rules.
pub use yamawake;

#[cfg(feature = "py")]
pub mod py;
