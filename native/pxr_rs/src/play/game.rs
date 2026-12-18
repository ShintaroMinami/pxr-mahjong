//! One game: riichienv's state stepped by action indices, the moves that need no choice played on the way; an
//! extension's state and steps beside it (`Plug`).

use std::collections::HashMap;

use yamawake::riichienv_core::action::{Action, ActionType, Phase};
use yamawake::riichienv_core::state::GameState;
use yamawake::riichienv_core::state::legal_actions::GameStateLegalActions;

use super::actions::{discard_of, env_action, mask_of};
use super::batch::Sizes;
use super::inputs::View;
use super::kyoku::{Before, Kyoku};
use super::{outside, setup};
use super::plug::Plug;
use super::sched::Step;
pub use super::setup::Walls;

/// A decision waiting for its action.
pub struct Decision {
    pub seat: usize,
    pub legal: Vec<Action>,
    pub mask: u128,
}

/// A game in flight.  (Its fields are open to extensions that copy a game, with no promise that they stay as they are.)
pub struct Game<P: Plug> {
    /// Its index.
    pub id: i32,
    /// The slot of its carried state.
    pub slot: i32,
    pub state: GameState,
    pub kyoku: Kyoku,
    /// The log's lines before the current kyoku (a copy's log may lack the kyoku's lines before it: negative).
    pub log0: isize,
    /// Per seat, the discard slot after its riichi declaration.
    pub riichi: [Option<u8>; 4],
    /// The tick's actions known so far.
    pub held: Vec<(u8, Action)>,
    /// The tick's decisions for the network.
    pub rows: Vec<Decision>,
    /// The public events since its last batch, and the number of the first one in the kyoku (0: a new kyoku).
    pub win: Vec<Step>,
    pub t0: usize,
    /// The rows it takes in a batch.
    pub size: Sizes,
    /// The seats played from outside (bit per seat), those of them that must act in the tick, and the legal actions of
    /// the decisions sent out (`ask`) that wait for their replies (`answer`).
    pub outside: u8,
    pub wants: Vec<u8>,
    pub asks: Vec<(u8, Vec<Action>)>,
    /// The extension's state.
    pub ext: P::Game,
}

impl<P: Plug> Game<P> {
    /// Game `id`, dealt as yamawake's arena deals it.
    pub fn new(id: i32, slot: i32, walls: &Walls, mode: u8, split_wall: bool, plug: &P) -> Self {
        let state = setup::new_state(walls, mode, split_wall);
        let kyoku = Kyoku::new(&state);
        let mut g = Game {
            id,
            slot,
            state,
            kyoku,
            log0: 0,
            riichi: [None; 4],
            held: Vec::new(),
            rows: Vec::new(),
            win: Vec::new(),
            t0: 0,
            size: Sizes::default(),
            outside: walls.outside & 15,
            wants: Vec::new(),
            asks: Vec::new(),
            ext: P::Game::default(),
        };
        g.deal(plug);
        g
    }

    /// The bookkeeping of a kyoku just dealt.
    fn deal(&mut self, plug: &P) {
        self.kyoku = Kyoku::new(&self.state);
        plug.dealt(self);
        // start_kyoku and the dealer's draw are its first two lines
        self.log0 = self.state.mjai_log.len() as isize - 2;
        self.drop_seat_logs();
    }

    /// The log's lines of the current kyoku.
    pub fn lines(&self) -> usize {
        (self.state.mjai_log.len() as isize - self.log0) as usize
    }

    /// riichienv also keeps a masked log per seat.  Only seats played from outside read it (as their observations'
    /// events), so it is cleared for the others, and for outside seats only the lines already read are dropped.
    fn drop_seat_logs(&mut self) {
        let st = &mut self.state;
        for (i, log) in st.mjai_log_per_player.iter_mut().enumerate() {
            if self.outside >> i & 1 == 0 {
                log.clear();
            } else {
                log.drain(..st.player_event_counts[i]);
            }
        }
        st.player_event_counts = [0; 4];
        st.kyoku_start_event_counts = [0; 4];
    }

    /// The seats that must act.
    fn actors(&self) -> Vec<u8> {
        match self.state.phase {
            Phase::WaitAct => vec![self.state.current_player],
            Phase::WaitResponse => self.state.active_players.clone(),
        }
    }

    /// Play on to the next decisions for the network (`rows`) or the end: false when the game is over (or the
    /// extension stops it).  The order of play of PxrPlayer.act_batch.
    ///
    /// # Errors
    /// riichienv rejects a step.
    pub fn advance(&mut self, plug: &P) -> Result<bool, String> {
        self.rows.clear();
        self.wants.clear();
        loop {
            if self.state.needs_initialize_next_round {
                if plug.ended(self) {
                    return Ok(false);
                }
                self.state.step(&HashMap::new());
                if self.state.is_done {
                    return Ok(false);
                }
                self.deal(plug);
            }
            for seat in self.actors() {
                if self.held.iter().any(|&(s, _)| s == seat) {
                    continue;
                }
                if self.outside >> seat & 1 != 0 {
                    self.wants.push(seat);
                    continue;
                }
                let legal = self.state._get_legal_actions_internal(seat);
                match self.forced(usize::from(seat), &legal)? {
                    Ok(a) => self.held.push((seat, a)),
                    Err(mask) => self.rows.push(Decision {
                        seat: usize::from(seat),
                        legal,
                        mask,
                    }),
                }
            }
            if !self.rows.is_empty() {
                self.t0 = self.kyoku.stepped;
                self.win = self.kyoku.advance();
                let t = self.views().map(|v| v.transitions()).sum();
                self.size = Sizes {
                    m: self.rows.len(),
                    u: 1,
                    e: self.win.len(),
                    t,
                };
                return Ok(true);
            }
            if !self.wants.is_empty() {
                // only outside decisions: no rows, and the events wait for the next batch with rows
                self.size = Sizes::default();
                return Ok(true);
            }
            self.step(plug)?;
            if plug.halt(self) {
                return Ok(false);
            }
        }
    }

    /// The views of the decisions in `rows`.
    pub fn views(&self) -> impl Iterator<Item = View<'_>> {
        self.rows
            .iter()
            .map(|d| View::new(&self.state, &self.kyoku, d.seat, &d.legal, d.mask))
    }

    /// The action of a seat without a choice, else the mask of its legal actions.
    fn forced(&mut self, seat: usize, legal: &[Action]) -> Result<Result<Action, u128>, String> {
        if legal.is_empty() {
            return Err(format!("game {} seat {seat}: no legal action", self.id));
        }
        if let Some(slot) = self.riichi[seat].take()
            && let Some(a) = discard_of(legal, usize::from(slot), self.state.drawn_tile)
        {
            return Ok(Ok(a.clone()));
        }
        if let [a] = legal
            && a.action_type != ActionType::Riichi
        {
            return Ok(Ok(a.clone()));
        }
        let mask = mask_of(&self.state.players[seat], legal)?;
        Ok(match mask.count_ones() {
            0 => Ok(legal[0].clone()),
            1 => Ok(env_action(legal, mask.trailing_zeros() as usize, self.state.drawn_tile)?.0),
            _ => Err(mask),
        })
    }

    /// Hold the action of index `i` for the decision `row` of `rows`.
    ///
    /// # Errors
    /// The index is not legal.
    pub fn choose(&mut self, row: usize, i: usize) -> Result<(), String> {
        let d = &self.rows[row];
        let (a, then) = env_action(&d.legal, i, self.state.drawn_tile)
            .map_err(|e| format!("game {} (slot {}) seat {}: {e}", self.id, self.slot, d.seat))?;
        if then.is_some() {
            self.riichi[d.seat] = then;
        }
        self.held.push((d.seat as u8, a));
        Ok(())
    }

    /// Send the tick's outside decisions: their lines (`outside::request`) appended to `out`.
    ///
    /// # Errors
    /// A seat to act without a legal action, or an observation that does not serialize.
    pub fn ask(&mut self, out: &mut Vec<u8>) -> Result<(), String> {
        self.asks.clear();
        for &seat in &self.wants {
            let obs = self.state.get_observation(seat);
            let legal = obs.legal_actions_method();
            if legal.is_empty() {
                return Err(format!("game {} seat {seat}: no legal action", self.id));
            }
            outside::request(out, self.id, self.slot, &obs, &legal)?;
            self.asks.push((seat, legal));
        }
        Ok(())
    }

    /// The decisions sent out that wait for their replies.
    pub fn asked(&self) -> usize {
        self.asks.len()
    }

    /// Hold the replies (mjai actions, one per decision sent out, in their order) as the seats' actions.
    ///
    /// # Errors
    /// Another number of replies, or one that names no legal action.
    pub fn answer(&mut self, replies: &[&[u8]]) -> Result<(), String> {
        if replies.len() != self.asks.len() {
            return Err(format!(
                "game {}: {} replies for {} decisions",
                self.id,
                replies.len(),
                self.asks.len()
            ));
        }
        let drawn = self.state.drawn_tile;
        for ((seat, legal), r) in self.asks.drain(..).zip(replies) {
            let a = outside::select(&legal, r, drawn)
                .map_err(|e| format!("game {} seat {seat}: {e}", self.id))?;
            self.held.push((seat, a));
        }
        Ok(())
    }

    /// Step riichienv by the held actions.
    fn step(&mut self, plug: &P) -> Result<(), String> {
        let before = Before::of(&self.state);
        let seat = self.state.current_player;
        let actions: HashMap<u8, Action> = self.held.drain(..).collect();
        self.state.step(&actions);
        if let Some(e) = &self.state.last_error {
            return Err(format!("game {}: riichienv rejected a step: {e}", self.id));
        }
        self.drop_seat_logs();
        if !self.state.needs_initialize_next_round {
            self.kyoku.absorb(&before, actions.get(&seat), &self.state);
            plug.stepped(self, &before);
        }
        Ok(())
    }
}
