//! The self-play engine (pxr_mahjong.play.engine).

use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;

use super::engine::{self as h, Got, Room, Table};
use crate::play::engine::{Config, Engine as Games};

/// Games played in lockstep by action indices (pxr_mahjong.play.engine.Engine wraps it).
#[pyclass]
struct Engine(Games);

#[pymethods]
impl Engine {
    /// seeds and wall blobs of the games as yamawake's match_plan gives them; outside: per game the seats (bit per seat)
    /// played from outside (`asked`, `answer`), or empty.
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (seeds, walls, flight, threads, mode, split_wall, slot0, outside=Vec::new()))]
    fn new(
        seeds: Vec<u64>,
        walls: Vec<Vec<u8>>,
        flight: usize,
        threads: usize,
        mode: u8,
        split_wall: bool,
        slot0: i32,
        outside: Vec<u8>,
    ) -> PyResult<Self> {
        let cfg = Config {
            flight,
            spare: 0,
            threads,
            mode,
            split_wall,
            slot0,
        };
        Games::new(h::parse(&seeds, &walls, &outside)?, cfg, ())
            .map(Engine)
            .map_err(PyValueError::new_err)
    }

    /// More games, as in `new`; they start when the others are through.
    #[pyo3(signature = (seeds, walls, outside=Vec::new()))]
    fn feed(&mut self, seeds: Vec<u64>, walls: Vec<Vec<u8>>, outside: Vec<u8>) -> PyResult<()> {
        self.0.feed(h::parse(&seeds, &walls, &outside)?);
        Ok(())
    }

    /// The last batch's decisions of seats played from outside: how many, and their lines (play::outside::request).
    fn asked<'py>(&self, py: Python<'py>) -> (usize, Bound<'py, PyBytes>) {
        h::asked(&self.0, py)
    }

    /// The replies to `asked`: one mjai action per line, in its order (before the next `collect`).
    fn answer(&mut self, py: Python<'_>, replies: PyBuffer<u8>) -> PyResult<()> {
        h::answer(&mut self.0, py, &replies)
    }

    /// The games that wait to be started.
    #[getter]
    fn queued(&self) -> usize {
        self.0.queued()
    }

    /// The arrays of a buffer with this room.
    #[staticmethod]
    fn table(room: Room) -> Table {
        h::table(room)
    }

    /// Play on and write the next batch into `buffer` (laid out as `table(room)`): its rows in each of the room's
    /// dimensions, the new kyoku rows and the most new events of a game row; None when every game is over.
    fn collect(&mut self, py: Python<'_>, buffer: PyBuffer<u8>, room: Room) -> PyResult<Option<Got>> {
        h::collect(&mut self.0, py, &buffer, room)
    }

    /// The rows' action indices.
    fn apply(&mut self, py: Python<'_>, actions: PyBuffer<i32>) -> PyResult<()> {
        let actions = actions.to_vec(py)?;
        py.detach(|| self.0.apply(&actions))
            .map_err(PyRuntimeError::new_err)
    }

    /// The games finished since the last call: (index, final scores, the log's lines).
    fn take_finished(&mut self) -> Vec<(i32, [i32; 4], Vec<String>)> {
        h::finished(&mut self.0)
    }

    /// How often a game had to wait for a later batch, its decisions not fitting in the buffer.
    #[getter]
    fn deferred(&self) -> u64 {
        self.0.core.deferred
    }

    /// The games in flight.
    #[getter]
    fn in_flight(&self) -> usize {
        self.0.in_flight()
    }
}

/// Adds the engine to the module.
pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Engine>()
}
