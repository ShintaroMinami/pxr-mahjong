//! The games in flight: the decisions of all of them as one batch, their actions back, their logs; an extension's
//! steps among them (`Plug`).

use std::collections::VecDeque;

use rayon::prelude::*;

use super::actions::N_ACTIONS;
use super::batch::{self as b, Layout, Out, Sizes};
use super::game::{Game, Walls};
use super::inputs::{Board, View};
use super::kyoku::Kyoku;
use super::plug::Plug;
use super::sched::Step;

/// The settings of an engine.
pub struct Config {
    /// Games in flight (those that count, `Plug::counts`), and the slots for the games an extension adds.
    pub flight: usize,
    pub spare: usize,
    pub threads: usize,
    /// riichienv's game mode (2: a hanchan).
    pub mode: u8,
    pub split_wall: bool,
    /// The first slot number.
    pub slot0: i32,
}

/// A finished game: its index, final scores and log.
pub struct Finished {
    pub id: i32,
    pub scores: [i32; 4],
    pub log: Vec<String>,
}

/// What a batch holds: its sizes, its new kyoku rows (the first entries of `c_fresh`) and the most new events of a row.
#[derive(Clone, Copy, Debug, Default)]
pub struct Counts {
    pub sizes: Sizes,
    pub fresh: usize,
    pub window: usize,
}

/// The games in flight and their batch (an `Engine` without its extension).
pub struct Core<P: Plug> {
    cfg: Config,
    pool: rayon::ThreadPool,
    /// The walls of the games to start, and the number of the next one.
    walls: VecDeque<Walls>,
    next: i32,
    /// The games of the batch; once they have their actions, the games to play on (the extension's new ones included).
    games: Vec<Box<Game<P>>>,
    /// Games with decisions that the last batch had no room for: the first ones of the next batch.
    waiting: Vec<Box<Game<P>>>,
    /// Each batch game's first row in every dimension.
    places: Vec<Sizes>,
    /// The batch's items of every game's new events, one game after the other.
    items: Vec<usize>,
    /// The batch waits for its actions.
    open: bool,
    /// An error has left the games half played: nothing goes on.
    broken: bool,
    /// Free slots, the last one first.
    free: Vec<i32>,
    /// How often a game had to wait for a later batch.
    pub deferred: u64,
    pub finished: Vec<Finished>,
    /// The batch's outside decisions (`Game::ask`): their lines, how many, and whether they wait for their replies.
    pub asked: Vec<u8>,
    pub n_asked: usize,
    asking: bool,
}

impl<P: Plug> Core<P> {
    /// The batch's decisions (rows).
    pub fn rows(&self) -> usize {
        self.games.iter().map(|g| g.size.m).sum()
    }

    /// The batch waits for its actions.
    pub fn is_open(&self) -> bool {
        self.open
    }

    /// The batch's game of a row, and the row among the game's.
    pub fn at_row(&self, row: usize) -> (usize, usize) {
        let j = self.places.partition_point(|p| p.m <= row) - 1;
        (j, row - self.places[j].m)
    }

    /// A free slot (the last one freed first).
    ///
    /// # Errors
    /// None is free.
    pub fn take_slot(&mut self) -> Result<i32, String> {
        self.free.pop().ok_or_else(|| "no free slot".into())
    }

    /// The batch's games (in their places' order), to change.
    pub fn games_mut(&mut self) -> &mut [Box<Game<P>>] {
        &mut self.games
    }

    /// The batch's games and each one's first row in every dimension.
    pub fn batch_games(&self) -> (&[Box<Game<P>>], &[Sizes]) {
        (&self.games, &self.places)
    }

    /// Take the games in flight that `pred` picks out of play (the batch's, then those that wait), their slots freed in
    /// that order.
    pub fn remove_games(&mut self, pred: impl Fn(&Game<P>) -> bool) -> Vec<Box<Game<P>>> {
        let mut out = Vec::new();
        for v in [&mut self.games, &mut self.waiting] {
            for g in v.extract_if(.., |g| pred(g)) {
                self.free.push(g.slot);
                out.push(g);
            }
        }
        out
    }
}

/// The games in flight with an extension's state and steps (`plug`; `()`: none).
pub struct Engine<P: Plug = ()> {
    pub core: Core<P>,
    pub plug: P,
}

impl<P: Plug> Engine<P> {
    /// # Errors
    /// No games or threads, or no thread pool.
    pub fn new(walls: Vec<Walls>, cfg: Config, plug: P) -> Result<Self, String> {
        if cfg.flight == 0 || cfg.threads == 0 {
            return Err("flight and threads must be positive".into());
        }
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(cfg.threads)
            .thread_name(|i| format!("pxr-engine-{i}"))
            .build()
            .map_err(|e| e.to_string())?;
        let slots = (cfg.flight + cfg.spare) as i32;
        let core = Core {
            free: (cfg.slot0..cfg.slot0 + slots).rev().collect(),
            cfg,
            pool,
            walls: walls.into(),
            next: 0,
            games: Vec::new(),
            waiting: Vec::new(),
            places: Vec::new(),
            items: Vec::new(),
            open: false,
            broken: false,
            deferred: 0,
            finished: Vec::new(),
            asked: Vec::new(),
            n_asked: 0,
            asking: false,
        };
        Ok(Engine { core, plug })
    }

    /// Games in flight, the extension's included.
    pub fn in_flight(&self) -> usize {
        self.core.games.len() + self.core.waiting.len()
    }

    /// More games, after those that wait to be started.
    pub fn feed(&mut self, walls: Vec<Walls>) {
        self.core.walls.extend(walls);
    }

    /// The games that wait to be started.
    pub fn queued(&self) -> usize {
        self.core.walls.len()
    }

    /// What `f` makes of the engine, for good if it fails.
    fn guarded<T>(&mut self, f: impl FnOnce(&mut Self) -> Result<T, String>) -> Result<T, String> {
        if self.core.broken {
            return Err("the engine has stopped at an earlier error".into());
        }
        let r = f(self);
        self.core.broken = r.is_err();
        r
    }

    fn start(&mut self, walls: &Walls) -> Result<Box<Game<P>>, String> {
        let c = &mut self.core;
        let slot = c.take_slot()?;
        let id = c.next;
        c.next += 1;
        Ok(Box::new(Game::new(id, slot, walls, c.cfg.mode, c.cfg.split_wall, &self.plug)))
    }

    /// Play every game on to its next decisions; a game that ends makes room for the next one, which is played on too.
    fn play(&mut self) -> Result<(), String> {
        let mut todo = std::mem::take(&mut self.core.games);
        let plug = &self.plug;
        let mains = |v: &[Box<Game<P>>]| v.iter().filter(|g| plug.counts(g)).count();
        for _ in mains(&todo) + mains(&self.core.waiting)..self.core.cfg.flight {
            let Some(w) = self.core.walls.pop_front() else {
                break;
            };
            todo.push(self.start(&w)?);
        }
        while !todo.is_empty() {
            let plug = &self.plug;
            let going: Vec<Result<bool, String>> = self.core.pool.install(|| {
                todo.par_iter_mut()
                    .with_max_len(4)
                    .map(|g| g.advance(plug))
                    .collect()
            });
            let mut fresh = Vec::new();
            for (mut g, r) in todo.into_iter().zip(going) {
                let going = r?;
                self.plug.advanced(&mut g);
                if going {
                    self.core.games.push(g);
                    continue;
                }
                self.core.free.push(g.slot);
                let log = std::mem::take(&mut g.state.mjai_log);
                if let Some(log) = self.plug.over(&mut g, log) {
                    let scores = std::array::from_fn(|i| g.state.players[i].score);
                    self.core.finished.push(Finished {
                        id: g.id,
                        scores,
                        log,
                    });
                    if let Some(w) = self.core.walls.pop_front() {
                        fresh.push(self.start(&w)?);
                    }
                }
            }
            todo = fresh;
        }
        self.plug.played(&mut self.core);
        Ok(())
    }

    /// Play on and write the next batch to the buffer at `base`, laid out by `layout`; None when every game is over.
    ///
    /// # Safety
    /// `base` points to `layout.bytes` writable bytes aligned to 4 that nothing else uses during the call.
    ///
    /// # Errors
    /// The last batch has no actions yet, a game does not fit in the buffer, or a game's error.
    pub unsafe fn collect(
        &mut self,
        base: *mut u8,
        layout: &Layout,
    ) -> Result<Option<Counts>, String> {
        if self.core.open {
            return Err("the last batch has no actions yet (apply)".into());
        }
        if self.core.asking {
            return Err("the last batch's outside decisions have no replies yet (answer)".into());
        }
        self.guarded(|e| {
            e.play()?;
            unsafe { e.core.next_batch(base, layout) }
        })
    }

    /// The replies to the batch's outside decisions: one mjai action per line, in the order of `asked`.
    ///
    /// # Errors
    /// No decisions wait for replies, another number of lines, or a reply that names no legal action.
    pub fn answer(&mut self, replies: &[u8]) -> Result<(), String> {
        if !self.core.asking {
            return Err("no outside decisions wait for replies".into());
        }
        let lines: Vec<&[u8]> = replies
            .split(|&b| b == b'\n')
            .filter(|l| !l.iter().all(u8::is_ascii_whitespace))
            .collect();
        if lines.len() != self.core.n_asked {
            return Err(format!(
                "{} replies for {} outside decisions",
                lines.len(),
                self.core.n_asked
            ));
        }
        self.guarded(|e| {
            let mut at = 0;
            for g in &mut e.core.games {
                let n = g.asked();
                if n > 0 {
                    g.answer(&lines[at..at + n])?;
                    at += n;
                }
            }
            e.core.asking = false;
            Ok(())
        })
    }

    /// Give the batch's rows their action indices.
    ///
    /// # Errors
    /// No batch open, another number of actions, or an illegal index.
    pub fn apply(&mut self, actions: &[i32]) -> Result<(), String> {
        self.apply_with(actions, |_, _| Ok(Vec::new()))
    }

    /// `apply`, with `extra` run first (before any choice of the tick): the games it gives join those that play on.
    ///
    /// # Errors
    /// As `apply`, or `extra`'s (which leaves the engine stopped).
    pub fn apply_with(
        &mut self,
        actions: &[i32],
        extra: impl FnOnce(&mut Core<P>, &mut P) -> Result<Vec<Box<Game<P>>>, String>,
    ) -> Result<(), String> {
        if !self.core.open {
            return Err("no batch to act on (collect)".into());
        }
        let m = self.core.rows();
        if actions.len() != m {
            return Err(format!("{} actions for {m} decisions", actions.len()));
        }
        let actions = actions
            .iter()
            .map(|&i| index(i))
            .collect::<Result<Vec<_>, _>>()?;
        self.guarded(|e| {
            let mut copies = extra(&mut e.core, &mut e.plug)?;
            let c = &mut e.core;
            for (g, p) in c.games.iter_mut().zip(&c.places) {
                for r in 0..g.rows.len() {
                    g.choose(r, actions[p.m + r])?;
                }
            }
            c.games.append(&mut copies);
            c.open = false;
            Ok(())
        })
    }
}

/// An action index, checked.
///
/// # Errors
/// Out of range.
pub fn index(i: i32) -> Result<usize, String> {
    usize::try_from(i)
        .ok()
        .filter(|&i| i < N_ACTIONS)
        .ok_or(format!("action index {i}"))
}

impl<P: Plug> Core<P> {
    /// Choose the games of the next batch and their places: as many as `room` holds, those that waited first.
    fn place(&mut self, room: &Sizes) -> Result<Counts, String> {
        let mut all = std::mem::take(&mut self.waiting);
        all.append(&mut self.games);
        let mut c = Counts::default();
        self.places.clear();
        for g in all {
            let with = c.sizes.plus(&g.size);
            if !room.holds(&with) {
                if !room.holds(&g.size) {
                    return Err(format!(
                        "game {} alone needs {:?} of {room:?}",
                        g.id, g.size
                    ));
                }
                self.deferred += 1;
                self.waiting.push(g);
                continue;
            }
            self.places.push(c.sizes);
            c.sizes = with;
            c.fresh += usize::from(g.size.m > 0 && g.t0 == 0);
            self.games.push(g);
        }
        c.window = event_items(self.games.iter().map(|g| g.size.e), &mut self.items);
        Ok(c)
    }

    /// The next batch, the games having played on: `Engine::collect` after its checks.
    ///
    /// # Safety
    /// As `Engine::collect`.
    unsafe fn next_batch(
        &mut self,
        base: *mut u8,
        layout: &Layout,
    ) -> Result<Option<Counts>, String> {
        if self.games.is_empty() && self.waiting.is_empty() {
            return Ok(None);
        }
        let counts = self.place(&layout.sizes)?;
        let out = unsafe { Out::new(base, layout) };
        // the game rows (a game with outside decisions only has none) of the new kyokus
        let fresh = self
            .games
            .iter()
            .zip(&self.places)
            .filter(|(g, _)| g.size.m > 0 && g.t0 == 0);
        fresh
            .enumerate()
            .for_each(|(i, (_, p))| unsafe { out.at(b::C_FRESH, i)[0] = p.u as i32 });
        let (games, places, items) = (&self.games, &self.places, &self.items);
        self.pool.install(|| {
            games
                .par_iter()
                .zip(places)
                .with_max_len(2)
                .try_for_each(|(g, p)| {
                    // the rows from p on are the game's own
                    unsafe { write_game(g, &out, p, &items[p.e..p.e + g.size.e]) }
                })
        })?;
        self.ask()?;
        self.open = true;
        Ok(Some(counts))
    }

    /// The batch's outside decisions out (`asked`), the games' lines one after the other.
    fn ask(&mut self) -> Result<(), String> {
        self.asked.clear();
        self.n_asked = 0;
        if self.games.iter().all(|g| g.wants.is_empty()) {
            return Ok(());
        }
        let lines: Vec<Result<Vec<u8>, String>> = self.pool.install(|| {
            self.games
                .par_iter_mut()
                .with_max_len(4)
                .map(|g| {
                    let mut v = Vec::new();
                    if !g.wants.is_empty() {
                        g.ask(&mut v)?;
                    }
                    Ok(v)
                })
                .collect()
        });
        for (g, v) in self.games.iter().zip(lines) {
            self.asked.extend_from_slice(&v?);
            self.n_asked += g.asked();
        }
        self.asking = self.n_asked > 0;
        Ok(())
    }
}

/// The batch items of the games' new events (`lens`: each game's number of them, in the games' order): by position in
/// a game's window, each position's in the order of the games.  The window's length (the most new events of a game).
pub fn event_items(lens: impl Iterator<Item = usize> + Clone, items: &mut Vec<usize>) -> usize {
    let mut at = Vec::new(); // games per position in the window
    for e in lens.clone() {
        at.resize(at.len().max(e), 0usize);
        at[..e].iter_mut().for_each(|n| *n += 1);
    }
    let window = at.len();
    let mut first = 0;
    for n in &mut at {
        first += std::mem::replace(n, first);
    }
    items.clear();
    for e in lens {
        items.extend(at[..e].iter_mut().map(|n| {
            *n += 1;
            *n - 1
        }));
    }
    window
}

/// One game's part of the batch: its game row, its new events (at `items`) and its decisions.
///
/// # Safety
/// As `Out::at`: the rows from `p` on and the items are this game's.
unsafe fn write_game<P: Plug>(g: &Game<P>, out: &Out, p: &Sizes, items: &[usize]) -> Result<(), String> {
    if g.size.m == 0 {
        // only outside decisions
        return Ok(());
    }
    let row = Row {
        kyoku: &g.kyoku,
        slot: g.slot,
        win: &g.win,
        t0: g.t0,
        id: g.id,
        lines: g.lines(),
    };
    unsafe { row.write(out, p, items, g.views()) }
}

/// A game row of a batch: its kyoku, the slot of its carried state, the public events since its last batch (`win`,
/// from the kyoku's event `t0` on), the game's index and the lines of the kyoku's mjai log so far.
pub struct Row<'a> {
    pub kyoku: &'a Kyoku,
    pub slot: i32,
    pub win: &'a [Step],
    pub t0: usize,
    pub id: i32,
    pub lines: usize,
}

impl Row<'_> {
    /// Write the row at `p.u`, its new events at `items` and its decisions (`views`) from `p.m` on (their discards
    /// after a call from `p.t` on).
    ///
    /// # Safety
    /// As `Out::at`: the rows from `p` on and the items are this row's.
    ///
    /// # Errors
    /// A decision's (`View::write`).
    pub unsafe fn write<'v, B: Board + 'v>(
        &self,
        out: &Out,
        p: &Sizes,
        items: &[usize],
        views: impl Iterator<Item = View<'v, B>>,
    ) -> Result<(), String> {
        unsafe {
            let u = p.u;
            out.at(b::CTX, u).copy_from_slice(&self.kyoku.ctx);
            out.at(b::C_SLOTS, u)[0] = self.slot;
            out.at(b::C_LEN, u)[0] = self.win.len() as i16;
            for (l, (s, &e)) in self.win.iter().zip(items).enumerate() {
                s.write(out, e);
                out.at(b::E_ROW, e)[0] = u as i32;
                out.at(b::E_POS, e)[0] = l as i32;
                out.at(b::E_TSTEP, e)[0] = (self.t0 + l) as i16;
            }
            self.kyoku.sched.write(out, u);
            let mut t = p.t;
            for (i, v) in views.enumerate() {
                let m = p.m + i;
                v.write(out, m, u, t)
                    .map_err(|e| format!("game {} seat {}: {e}", self.id, v.seat()))?;
                out.at(b::GAME, m)[0] = self.id;
                out.at(b::LINES, m)[0] = self.lines as i16;
                t += v.transitions();
            }
        }
        Ok(())
    }
}
