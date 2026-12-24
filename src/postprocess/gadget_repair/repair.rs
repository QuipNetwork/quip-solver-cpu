//! Unit-move tables, ejection-chain sweeps, and tabu repair search.

use std::time::{Duration, Instant};

use quip_solver_core::CancelToken;

use super::structure::{ArcMap, Structure};
use super::{ClockSpec, GadgetError, RepairStats};
use crate::kernel_common::{xorshift64_next, XORSHIFT64_ZERO_SEED};
use crate::postprocess::greedy::{DescentError, Greedy, Ising};

/// Stopping boundary for a repair clock.
enum ClockLimit {
    Deadline(Instant),
    Ticks(u64),
}

/// The clock of a repair: the elapsed time against a deadline, or a count of
/// clock reads. Each cancel check rides on a clock read.
struct Clock<'a> {
    limit: ClockLimit,
    reads: u64,
    cancel: Option<(&'a CancelToken, Option<u64>)>,
    cancelled: bool,
}

impl<'a> From<ClockSpec<'a>> for Clock<'a> {
    fn from(spec: ClockSpec<'a>) -> Self {
        match spec {
            ClockSpec::Seconds(seconds, cancel) => Self::deadline(seconds, cancel),
            ClockSpec::Ticks(limit, cancel) => Self::ticks(limit, cancel),
        }
    }
}

impl<'a> Clock<'a> {
    fn deadline(seconds: f64, cancel: Option<(&'a CancelToken, Option<u64>)>) -> Self {
        let span = Duration::try_from_secs_f64(seconds.max(0.0)).unwrap_or(Duration::ZERO);
        Self {
            limit: ClockLimit::Deadline(Instant::now() + span),
            reads: 0,
            cancel,
            cancelled: false,
        }
    }

    fn ticks(limit: u64, cancel: Option<(&'a CancelToken, Option<u64>)>) -> Self {
        Self {
            limit: ClockLimit::Ticks(limit),
            reads: 0,
            cancel,
            cancelled: false,
        }
    }

    /// One clock read: whether time is left.
    fn read(&mut self) -> bool {
        self.reads += 1;
        if self
            .cancel
            .is_some_and(|(token, mark)| token.is_cancelled(mark))
        {
            self.cancelled = true;
            return false;
        }
        match self.limit {
            ClockLimit::Deadline(deadline) => Instant::now() <= deadline,
            ClockLimit::Ticks(limit) => self.reads <= limit,
        }
    }

    /// `cpu_now() > deadline` of the source.
    fn expired(&mut self) -> bool {
        !self.read()
    }

    /// `cpu_now() < deadline` of the source.
    fn live(&mut self) -> bool {
        self.read()
    }
}

fn xs64(x: &mut u64) -> u64 {
    xorshift64_next(x)
}

/// The tables of the repair: the model, the unit moves with their internal
/// edges, the spin to move map, and the gadget neighbours.
#[derive(Debug)]
pub struct Repair {
    greedy: Greedy,
    n_moves: usize,
    sm_ptr: Vec<usize>,
    sm_idx: Vec<u32>,
    gm_ptr: Vec<usize>,
    gm_idx: Vec<u32>,
    n_starts: usize,
}

/// The options of one repair. The default is the selected policy: the
/// defaults of `run.py`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RepairOptions {
    /// The ejection chain depth. Chains run when it is at least 2.
    pub depth: i32,
    /// The base tabu tenure.
    pub tenure: i64,
    /// The random extra tenure is drawn from `0..=tenure_rand`.
    pub tenure_rand: u64,
    /// The tabu steps without a new best before the walk returns to the best
    /// state. Zero never returns.
    pub stall: i64,
    /// Which units start an ejection chain.
    pub starts: ChainStarts,
}

impl Default for RepairOptions {
    fn default() -> Self {
        Self {
            depth: 8,
            tenure: 12,
            tenure_rand: 6,
            stall: 2000,
            starts: ChainStarts::All,
        }
    }
}

/// Which units start an ejection chain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChainStarts {
    /// Every unit, pairs included: the `all` of `run.py`, the selected one.
    All,
    /// The singles and the chains only.
    Singles,
}

impl Repair {
    /// The tables for `ising` and `structure`.
    ///
    /// # Errors
    ///
    /// [`GadgetError::Moves`] when a unit names a spin outside the model.
    pub fn new(ising: Ising, structure: &Structure) -> Result<Self, GadgetError> {
        let n = ising.num_nodes();
        let greedy = Greedy::new(ising, &structure.units, false).map_err(GadgetError::Moves)?;
        let n_moves = greedy.num_moves();
        let mut sm: Vec<Vec<u32>> = vec![Vec::new(); n];
        for m in 0..n_moves {
            for &i in greedy.members(m) {
                sm[i as usize]
                    .push(u32::try_from(m).map_err(|_| GadgetError::Layout("too many moves"))?);
            }
        }
        let mut sm_ptr = vec![0];
        let mut sm_idx = Vec::new();
        for list in sm {
            sm_idx.extend(list);
            sm_ptr.push(sm_idx.len());
        }
        Ok(Self {
            greedy,
            n_moves,
            sm_ptr,
            sm_idx,
            gm_ptr: structure.gm_ptr.clone(),
            gm_idx: structure.gm_idx.clone(),
            n_starts: structure.n_starts,
        })
    }

    /// Check that every chain is a ferromagnetic coupler and that every arc
    /// couples its commodity 1 spin to its first chain spin.
    ///
    /// # Errors
    ///
    /// [`GadgetError::ChainCoupler`] or [`GadgetError::CapacityCoupler`].
    pub fn check_couplers(ising: &Ising, arcs: &[ArcMap]) -> Result<(), GadgetError> {
        for (arc, a) in arcs.iter().enumerate() {
            match ising.coupling(a.chain[0], a.chain[1]) {
                Some(j) if j < 0 => {}
                _ => return Err(GadgetError::ChainCoupler { arc }),
            }
            if ising.coupling(a.x1, a.chain[0]).is_none() {
                return Err(GadgetError::CapacityCoupler { arc });
            }
        }
        Ok(())
    }

    /// The model.
    #[must_use]
    pub fn ising(&self) -> &Ising {
        self.greedy.ising()
    }

    /// The number of unit moves.
    #[must_use]
    pub fn num_moves(&self) -> usize {
        self.n_moves
    }

    fn starts_for(&self, mode: ChainStarts) -> usize {
        match mode {
            ChainStarts::All => self.n_moves,
            ChainStarts::Singles => self.n_starts,
        }
    }
}

/// Best-so-far and tabu search counters carried across phases of a run.
struct SearchState {
    e: i64,
    best_e: i64,
    best: Vec<i8>,
    it: i64,
    steps: i64,
    new_bests: i64,
    since_best: i64,
}

/// The working state of one repair, `repair_run` of the source.
struct Run<'r, 'c> {
    repair: &'r Repair,
    ising: &'r Ising,
    s: Vec<i8>,
    f: Vec<i64>,
    eff: Vec<i64>,
    stamp: Vec<i32>,
    dirty: Vec<u32>,
    path: Vec<u32>,
    order: Vec<u32>,
    inpath: Vec<i32>,
    tabu_until: Vec<i64>,
    gen: i32,
    chain_id: i32,
    n_starts: usize,
    depth: i32,
    rng: u64,
    clock: Clock<'c>,
    chains_kept: i64,
    sweeps: i64,
}

impl<'r, 'c> Run<'r, 'c> {
    fn new(
        repair: &'r Repair,
        s: &[i8],
        options: &RepairOptions,
        seed: u64,
        clock: Clock<'c>,
    ) -> Self {
        let n = s.len();
        let n_moves = repair.n_moves;
        let mut run = Self {
            repair,
            ising: repair.greedy.ising(),
            s: s.to_vec(),
            f: vec![0; n],
            eff: vec![0; n_moves],
            stamp: vec![0; n_moves],
            dirty: Vec::new(),
            path: Vec::new(),
            order: Vec::with_capacity(n_moves),
            inpath: vec![0; n_moves],
            tabu_until: vec![0; n],
            gen: 0,
            chain_id: 0,
            n_starts: repair.starts_for(options.starts),
            depth: options.depth,
            rng: if seed == 0 {
                XORSHIFT64_ZERO_SEED
            } else {
                seed
            },
            clock,
            chains_kept: 0,
            sweeps: 0,
        };
        run.reload_fields();
        run
    }

    fn flip_spin(&mut self, u: usize) -> i64 {
        let old = i64::from(self.s[u]);
        let d = -2 * old * self.f[u];
        self.s[u] = -self.s[u];
        for &(v, j) in self.ising.row(u) {
            self.f[v as usize] -= 2 * j * old;
        }
        d
    }

    /// The effective energy change of move `m` at the current state.
    fn eff_delta(&self, m: usize) -> i64 {
        let mut d = 0;
        for &i in self.repair.greedy.members(m) {
            d += -2 * i64::from(self.s[i as usize]) * self.f[i as usize];
        }
        for &(a, b, j) in self.repair.greedy.inner(m) {
            d += 4 * j * i64::from(self.s[a as usize]) * i64::from(self.s[b as usize]);
        }
        d
    }

    /// Flip the members of `m`, push each on the undo path, and return the
    /// exact energy change.
    fn apply_move(&mut self, m: usize) -> i64 {
        let repair = self.repair;
        let mut d = 0;
        for &i in repair.greedy.members(m) {
            d += self.flip_spin(i as usize);
            self.path.push(i);
        }
        d
    }

    fn undo_all(&mut self) {
        while let Some(i) = self.path.pop() {
            self.flip_spin(i as usize);
        }
    }

    fn mark_spin(&mut self, x: usize) {
        let r = &self.repair;
        for &m in &r.sm_idx[r.sm_ptr[x]..r.sm_ptr[x + 1]] {
            if self.stamp[m as usize] != self.gen {
                self.stamp[m as usize] = self.gen;
                self.dirty.push(m);
            }
        }
    }

    /// Mark every move whose effective change may have moved after the spins
    /// of the undo path flipped, and refresh them.
    fn refresh_path(&mut self) {
        self.gen += 1;
        self.dirty.clear();
        let ising = self.ising;
        for t in 0..self.path.len() {
            let x = self.path[t] as usize;
            self.mark_spin(x);
            for &(y, _) in ising.row(x) {
                self.mark_spin(y as usize);
            }
        }
        for t in 0..self.dirty.len() {
            let m = self.dirty[t] as usize;
            self.eff[m] = self.eff_delta(m);
        }
    }

    fn is_tabu(&self, m: usize, it: i64) -> bool {
        self.repair
            .greedy
            .members(m)
            .iter()
            .any(|&i| self.tabu_until[i as usize] > it)
    }

    fn reload_fields(&mut self) {
        for i in 0..self.s.len() {
            self.f[i] = self.ising.field(&self.s, i);
        }
        for m in 0..self.repair.n_moves {
            self.eff[m] = self.eff_delta(m);
        }
    }

    fn shuffle_order(&mut self) {
        let n_moves = self.repair.n_moves;
        self.order.clear();
        self.order.extend((0..n_moves).map(|m| m as u32));
        for i in (1..n_moves).rev() {
            let k = (xs64(&mut self.rng) % (i as u64 + 1)) as usize;
            self.order.swap(i, k);
        }
    }

    fn best_gadget_neighbor(&mut self, cur: usize) -> Option<(usize, i64)> {
        let mut next: Option<usize> = None;
        let mut dnext = 0;
        let mut ties = 0_u64;
        let (lo, hi) = (self.repair.gm_ptr[cur], self.repair.gm_ptr[cur + 1]);
        for q in lo..hi {
            let v = self.repair.gm_idx[q] as usize;
            if self.inpath[v] == self.chain_id {
                continue;
            }
            let d = self.eff_delta(v);
            if next.is_none() || d < dnext {
                next = Some(v);
                dnext = d;
                ties = 1;
            } else if d == dnext {
                ties += 1;
                if xs64(&mut self.rng).is_multiple_of(ties) {
                    next = Some(v);
                }
            }
        }
        next.map(|v| (v, dnext))
    }

    fn try_ejection_chain(&mut self, m0: usize) -> Option<i64> {
        self.chain_id += 1;
        let mut cum = 0;
        let mut cur = m0;
        for step in 0..self.depth {
            cum += self.apply_move(cur);
            self.inpath[cur] = self.chain_id;
            if cum < 0 {
                return Some(cum);
            }
            match self.best_gadget_neighbor(cur) {
                Some((v, dnext)) if !(step + 2 >= self.depth && cum + dnext >= 0) => cur = v,
                _ => break,
            }
        }
        self.undo_all();
        None
    }

    /// One sweep of plain descent plus ejection chains over all moves in
    /// random order. Returns the energy change and whether a move or chain
    /// was kept.
    fn chain_sweep(&mut self) -> (i64, bool) {
        let n_moves = self.repair.n_moves;
        let mut total = 0;
        let mut improved = false;
        self.shuffle_order();
        for oi in 0..n_moves {
            if (oi & 255) == 0 && self.clock.expired() {
                break;
            }
            let m0 = self.order[oi] as usize;
            self.path.clear();
            if self.eff[m0] < 0 {
                total += self.apply_move(m0);
                self.refresh_path();
                improved = true;
                continue;
            }
            if self.depth < 2 || m0 >= self.n_starts {
                continue;
            }
            if let Some(cum) = self.try_ejection_chain(m0) {
                total += cum;
                self.chains_kept += 1;
                self.refresh_path();
                improved = true;
            }
        }
        (total, improved)
    }

    /// Phase 1: zero-temperature descent with chains.
    fn descent_phase(&mut self, state: &mut SearchState) {
        loop {
            let (d, improved) = self.chain_sweep();
            state.e += d;
            self.sweeps += 1;
            if state.e < state.best_e {
                state.best_e = state.e;
                state.best.clone_from(&self.s);
            }
            if !improved || self.clock.expired() {
                break;
            }
        }
    }

    fn pick_tabu_move(&mut self, e: i64, best_e: i64, it: i64) -> Option<usize> {
        let mut pick: Option<usize> = None;
        let mut dpick = 0;
        let mut ties = 0_u64;
        for m in 0..self.repair.n_moves {
            let d = self.eff[m];
            if pick.is_some() && d > dpick {
                continue;
            }
            if e + d >= best_e && self.is_tabu(m, it) {
                continue;
            }
            if pick.is_none() || d < dpick {
                pick = Some(m);
                dpick = d;
                ties = 1;
            } else {
                ties += 1;
                if xs64(&mut self.rng).is_multiple_of(ties) {
                    pick = Some(m);
                }
            }
        }
        pick
    }

    fn polish_best(&mut self, state: &mut SearchState) {
        if self.depth < 2 {
            return;
        }
        let mut improved = true;
        while improved && self.clock.live() {
            let (d, did) = self.chain_sweep();
            state.e += d;
            improved = did;
            self.sweeps += 1;
        }
        if state.e < state.best_e {
            state.best_e = state.e;
            state.best.clone_from(&self.s);
        }
    }

    fn restart_from_best(&mut self, state: &mut SearchState, tenure: i64) {
        let n = self.s.len();
        self.s.clone_from(&state.best);
        self.reload_fields();
        state.e = state.best_e;
        state.since_best = 0;
        for _ in 0..tenure {
            let x = (xs64(&mut self.rng) % n as u64) as usize;
            self.tabu_until[x] = state.it + tenure;
        }
    }

    fn tabu_block(&mut self, options: &RepairOptions, state: &mut SearchState) {
        for _ in 0..16 {
            let Some(pick) = self.pick_tabu_move(state.e, state.best_e, state.it) else {
                break;
            };
            self.path.clear();
            state.e += self.apply_move(pick);
            state.it += 1;
            state.steps += 1;
            for &i in self.repair.greedy.members(pick) {
                let extra = (xs64(&mut self.rng) % (options.tenure_rand + 1)) as i64;
                self.tabu_until[i as usize] = state.it + options.tenure + extra;
            }
            self.refresh_path();
            if state.e < state.best_e {
                state.best_e = state.e;
                state.best.clone_from(&self.s);
                state.new_bests += 1;
                state.since_best = 0;
                self.polish_best(state);
            } else {
                state.since_best += 1;
                if options.stall > 0 && state.since_best >= options.stall {
                    self.restart_from_best(state, options.tenure);
                }
            }
        }
    }
}

impl Repair {
    /// Run the repair on one state in place: unit moves, ejection chains over
    /// the gadget neighbourhood, and a tabu search. Returns the energy change
    /// of the best state found against the input state, and the statistics.
    /// The clock decides when to stop. The state holds the best state found.
    ///
    /// # Errors
    ///
    /// [`DescentError::Length`] or [`DescentError::Value`] when `s` does not
    /// fit the model, and [`DescentError::Cancelled`] when the token abandons
    /// the watermark.
    pub fn run(
        &self,
        s: &mut [i8],
        options: &RepairOptions,
        seed: u64,
        clock: ClockSpec<'_>,
    ) -> Result<(i64, RepairStats, u64), DescentError> {
        self.greedy.check(s)?;
        let mut r = Run::new(self, s, options, seed, Clock::from(clock));
        let mut state = SearchState {
            e: 0,
            best_e: 0,
            best: r.s.clone(),
            it: 0,
            steps: 0,
            new_bests: 0,
            since_best: 0,
        };
        r.descent_phase(&mut state);
        while r.clock.live() {
            r.tabu_block(options, &mut state);
        }
        if r.clock.cancelled {
            return Err(DescentError::Cancelled);
        }
        s.copy_from_slice(&state.best);
        let stats = RepairStats {
            iterations: state.it,
            chains_kept: r.chains_kept,
            sweeps: r.sweeps,
            steps: state.steps,
            new_bests: state.new_bests,
        };
        Ok((state.best_e, stats, r.clock.reads))
    }
}
