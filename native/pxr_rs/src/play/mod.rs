//! Self-play with the policy's inputs computed in Rust: games on riichienv's `GameState` in lockstep, every tick's
//! decisions as one batch of arrays and one action index per decision back (src/pxr_mahjong/play/engine.py).
//!
//! `engine` holds the games in flight, `game` one game (its forced moves), `plug` what an extension adds to them (its
//! state per game and its steps), `kyoku` a kyoku's public events and what follows from them, `sched` the reader's
//! event bookkeeping, `actions` the 121 action indices, `outside` the decisions of seats played from outside (one line
//! of JSON out, one mjai action back), `inputs` a decision's arrays (`points` the wait points), `batch` the arrays'
//! layout in one buffer, `setup` a game's walls and first deal as yamawake's arena has them.  `seats` builds the same
//! batch from the seats' own views (their mjai events and legal actions), for games played elsewhere.
//!
//! The items are public for extensions in other crates (a `Plug` and its bindings), with no promise that they stay as
//! they are.

pub mod actions;
pub mod batch;
pub mod engine;
pub mod game;
pub mod inputs;
pub mod kyoku;
pub mod outside;
pub mod plug;
pub mod points;
pub mod sched;
pub mod seats;
pub mod setup;
