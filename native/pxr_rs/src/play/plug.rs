//! What an extension adds to the games in flight: state of its own per game (`Game::ext`) and steps at fixed points of
//! their play.  `()` adds nothing.
//!
//! The steps of a game run on the engine's threads, in the game's order of play; the others on the caller's thread, in
//! the order of the games.  Each sits where the engine's own work at that point is done, so the order of everything
//! stays fixed.

use super::engine::Core;
use super::game::Game;
use super::kyoku::Before;

/// The extension's steps (see the module docs).
pub trait Plug: Sized + Send + Sync {
    /// The extension's state of one game.
    type Game: Default + Send + Sync;

    /// A kyoku has been dealt (also the first, in `Game::new`).
    fn dealt(&self, _g: &mut Game<Self>) {}
    /// A step has been played and the kyoku goes on (`b`: the state before it).
    fn stepped(&self, _g: &mut Game<Self>, _b: &Before) {}
    /// The kyoku is over: stop the game here?
    fn ended(&self, _g: &mut Game<Self>) -> bool {
        false
    }
    /// After a step: stop the game here?
    fn halt(&self, _g: &Game<Self>) -> bool {
        false
    }
    /// Does the game count towards the games in flight?
    fn counts(&self, _g: &Game<Self>) -> bool {
        true
    }
    /// The game has played on (and goes on or not).
    fn advanced(&mut self, _g: &mut Game<Self>) {}
    /// The game has stopped, its log taken: Some (the log) for a finished game, after which the next one starts.
    fn over(&mut self, _g: &mut Game<Self>, log: Vec<String>) -> Option<Vec<String>> {
        Some(log)
    }
    /// Every game has played on, before the next batch is chosen.
    fn played(&mut self, _c: &mut Core<Self>) {}
}

impl Plug for () {
    type Game = ();
}
