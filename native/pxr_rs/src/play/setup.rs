//! What pxr takes from yamawake's arena to set a game up, in one place: a game's walls from its wall blob, and
//! riichienv's state dealt as the arena deals it.  (If yamawake later provides these itself, use its versions here.)

use std::collections::HashMap;

use yamawake::riichienv_core::rule::GameRule;
use yamawake::riichienv_core::state::GameState;

/// The walls and the seed of a game, as yamawake's GamePlan has them, and its seats played from outside.
#[derive(Clone)]
pub struct Walls {
    pub seed: u64,
    /// (kyoku, honba) -> its 136 tiles.
    pub table: HashMap<(u8, u8), Vec<u8>>,
    /// The seats (bit per seat) whose decisions go out (`Game::ask`) instead of into the batch.
    pub outside: u8,
}

impl Walls {
    /// From a wall blob: records of the kyoku, the honba and the 136 tiles.
    ///
    /// # Errors
    /// A blob of another length, or a wall that is not a permutation.
    pub fn parse(seed: u64, blob: &[u8]) -> Result<Self, String> {
        if blob.len() % 138 != 0 {
            return Err(format!(
                "a wall blob of {} bytes (138 per wall)",
                blob.len()
            ));
        }
        let mut table = HashMap::with_capacity(blob.len() / 138);
        for r in blob.chunks_exact(138) {
            let mut seen = [false; 136];
            r[2..]
                .iter()
                .filter(|&&t| t < 136)
                .for_each(|&t| seen[usize::from(t)] = true);
            if seen.contains(&false) || table.insert((r[0], r[1]), r[2..].to_vec()).is_some() {
                return Err(format!(
                    "kyoku {} honba {}: not a wall, or twice",
                    r[0], r[1]
                ));
            }
        }
        Ok(Walls {
            seed,
            table,
            outside: 0,
        })
    }
}

/// riichienv's state of a game, its first kyoku dealt, as yamawake's arena deals it (mode: riichienv's game mode, 2 for a
/// hanchan; split_wall: every seat draws from a wall of its own).
pub fn new_state(walls: &Walls, mode: u8, split_wall: bool) -> GameState {
    let mut state = GameState::new(mode, false, Some(walls.seed), 0, GameRule::default_tenhou());
    state.reset();
    state.wall_table = (!walls.table.is_empty()).then(|| walls.table.clone());
    state.split_wall = split_wall;
    state.defer_next_round = true;
    state._initialize_round(0, 0, 0, 0, None, None);
    state
}
