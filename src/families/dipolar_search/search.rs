use std::collections::VecDeque;
use std::time::Instant;

use quip_solver_core::CancelToken;
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};

use super::{
    DipolarError, MoveCounts, MoveFault, MoveKind, Problem, ReadOutcome, RunOutcome, Work,
    DIPOLAR_POLICY,
};

/// The clock and the cancel token are read once per this many proposals.
const POLL_EVERY: u64 = 64;

impl Problem {
    /// Check a move against a node state. A move is a list of link ids that
    /// forms a directed walk in the current orientation. It must be a simple
    /// directed cycle, or a simple directed path between two free vertices.
    /// It may not flip a pin.
    ///
    /// # Errors
    ///
    /// [`DipolarError::Spins`] for a malformed state, and
    /// [`DipolarError::Move`] with the first fault of the move.
    pub fn check_move(&self, spins: &[i8], links: &[u32]) -> Result<MoveKind, DipolarError> {
        let state = self.link_spins(spins)?;
        self.check_links(&state, links).map_err(DipolarError::Move)
    }

    fn check_link_set(&self, links: &[u32]) -> Result<u32, MoveFault> {
        let count = self.lattice.link_count();
        let first = *links.first().ok_or(MoveFault::Empty)?;
        if links.len() > count as usize {
            return Err(MoveFault::TooLong);
        }
        let mut used = vec![false; count as usize];
        for &e in links {
            let slot = used.get_mut(e as usize).ok_or(MoveFault::UnknownLink(e))?;
            if *slot {
                return Err(MoveFault::RepeatedLink(e));
            }
            *slot = true;
            if self.pinned[e as usize] {
                return Err(MoveFault::Pinned(e));
            }
        }
        Ok(first)
    }

    fn check_links(&self, state: &[i8], links: &[u32]) -> Result<MoveKind, MoveFault> {
        let first = self.check_link_set(links)?;
        let orient = |e: u32| {
            self.oriented(e, state[e as usize])
                .ok_or(MoveFault::UnknownLink(e))
        };
        let (start, _) = orient(first)?;
        let mut visited = vec![false; self.lattice.vertex_count() as usize];
        let mut at = start;
        for &e in links {
            let (from, to) = orient(e)?;
            if from != at {
                return Err(if to == at {
                    MoveFault::NotDirected(e)
                } else {
                    MoveFault::NotAdjacent(e)
                });
            }
            if visited[at as usize] {
                return Err(MoveFault::RepeatedVertex(at));
            }
            visited[at as usize] = true;
            at = to;
        }
        self.classify_walk(start, at, &visited)
    }

    fn classify_walk(&self, start: u32, end: u32, visited: &[bool]) -> Result<MoveKind, MoveFault> {
        if end == start {
            return Ok(MoveKind::Loop);
        }
        if visited[end as usize] {
            return Err(MoveFault::RepeatedVertex(end));
        }
        for v in [start, end] {
            if !self.free(v) {
                return Err(MoveFault::ChargeChanged(v));
            }
        }
        Ok(MoveKind::String)
    }

    /// The node of link `e`.
    fn node(&self, e: u32) -> usize {
        self.request.positions[e as usize] as usize
    }

    /// Propose a bounded move: a random directed walk from a random vertex.
    /// The walk never takes a pinned link. It stops at the first closed cycle,
    /// or at the first
    /// directed path between two free vertices, and it gives up after as many
    /// steps as the lattice has links or at a vertex with no way out.
    pub fn propose(&self, state: &State, rng: &mut SmallRng) -> Option<Vec<u32>> {
        let vertices = self.lattice.vertex_count() as usize;
        let v0 = *self
            .starts
            .get(rng.gen_range(0..self.starts.len().max(1)))?;
        let mut index: Vec<Option<usize>> = vec![None; vertices];
        let mut path = vec![v0];
        let mut links: Vec<u32> = Vec::new();
        index[v0 as usize] = Some(0);
        let mut first_free = self.free(v0).then_some(0usize);
        let mut out = Vec::with_capacity(4);
        while links.len() < self.lattice.link_count() as usize {
            let u = *path.last()?;
            out.clear();
            for &(e, _) in self.lattice.incident(u) {
                let s = state.spins[self.node(e)];
                let (from, to) = self.oriented(e, s)?;
                if from == u && !self.pinned[e as usize] {
                    out.push((e, to));
                }
            }
            if out.is_empty() {
                return None;
            }
            let (e, w) = out[rng.gen_range(0..out.len())];
            links.push(e);
            if let Some(k) = index[w as usize] {
                return Some(links.split_off(k));
            }
            index[w as usize] = Some(path.len());
            path.push(w);
            if self.free(w) {
                match first_free {
                    Some(k) => return Some(links.split_off(k)),
                    None => first_free = Some(path.len() - 1),
                }
            }
        }
        None
    }

    /// The shortest directed path of non-pinned links from `v`, forward
    /// along out-links or backward along in-links, to a vertex that `target`
    /// accepts.
    fn bfs(
        &self,
        links: &[i8],
        v: u32,
        forward: bool,
        target: &dyn Fn(u32) -> bool,
    ) -> Option<Vec<u32>> {
        let vertices = self.lattice.vertex_count() as usize;
        let mut via: Vec<Option<(u32, u32)>> = vec![None; vertices];
        let mut seen = vec![false; vertices];
        seen[v as usize] = true;
        let mut queue = VecDeque::from([v]);
        while let Some(u) = queue.pop_front() {
            for &(e, _) in self.lattice.incident(u) {
                if self.pinned[e as usize] {
                    continue;
                }
                let (from, to) = self.oriented(e, links[e as usize])?;
                let next = match (forward, from == u) {
                    (true, true) => to,
                    (false, false) if to == u => from,
                    _ => continue,
                };
                if seen[next as usize] {
                    continue;
                }
                seen[next as usize] = true;
                via[next as usize] = Some((u, e));
                if target(next) {
                    let mut path = Vec::new();
                    let mut at = next;
                    while let Some((prev, link)) = via[at as usize] {
                        path.push(link);
                        at = prev;
                    }
                    return Some(path);
                }
                queue.push_back(next);
            }
        }
        None
    }

    /// A feasible state near `spins`: every pin is set to `+1`, then each
    /// wrong label is fixed by flipping one shortest directed path to a
    /// vertex with the opposite error, or else to a free vertex. The result
    /// is checked directly.
    ///
    /// # Errors
    ///
    /// [`DipolarError::Spins`] for a malformed state, and
    /// [`DipolarError::Infeasible`] when no path fixes a label.
    pub fn repair(&self, spins: &[i8]) -> Result<Vec<i8>, DipolarError> {
        let mut links = self.link_spins(spins)?;
        for &e in &self.request.pins {
            links[e as usize] = 1;
        }
        let rounds = links.len() * 4 + 4;
        for _ in 0..rounds {
            let charges = self.charges(&links);
            let error = |v: u32| -> i32 {
                self.request.labels[v as usize]
                    .map_or(0, |want| charges[v as usize] - i32::from(want))
            };
            let Some(v) = (0..self.lattice.vertex_count()).find(|&v| error(v) != 0) else {
                return self.finish_repair(&links);
            };
            // A deficit gains in-links along a path out of `v`, a surplus
            // loses them along a path into `v`.
            let forward = error(v) < 0;
            let opposite = |w: u32| if forward { error(w) > 0 } else { error(w) < 0 };
            let either = |w: u32| opposite(w) || self.free(w);
            let path = self
                .bfs(&links, v, forward, &opposite)
                .or_else(|| self.bfs(&links, v, forward, &either));
            let Some(path) = path else {
                return Err(DipolarError::Infeasible(self.link_violations(&links)));
            };
            for e in path {
                links[e as usize] = -links[e as usize];
            }
        }
        Err(DipolarError::Infeasible(self.link_violations(&links)))
    }

    fn finish_repair(&self, links: &[i8]) -> Result<Vec<i8>, DipolarError> {
        let violations = self.link_violations(links);
        if !violations.feasible() {
            return Err(DipolarError::Infeasible(violations));
        }
        let mut spins = vec![0i8; self.nodes()];
        for (e, &s) in links.iter().enumerate() {
            spins[self.node(e as u32)] = s;
        }
        Ok(spins)
    }

    /// The feasible start of a search read: the reference state, with every
    /// link spin `+1`, repaired by paths between opposite labels.
    ///
    /// # Errors
    ///
    /// [`DipolarError::Infeasible`] when the repair fails.
    pub fn start_state(&self) -> Result<Vec<i8>, DipolarError> {
        self.repair(&vec![1; self.nodes()])
    }

    /// Run the search for one read from a feasible state.
    ///
    /// The proposals follow a geometric schedule of inverse temperatures
    /// over the work. A move is accepted with the Metropolis rule on its
    /// exact integer change. The read returns the lowest state it visited,
    /// after the incremental score, the full recomputation, the physical
    /// energy, and the direct constraint check agree.
    ///
    /// # Errors
    ///
    /// [`DipolarError::Infeasible`] for an infeasible start,
    /// [`DipolarError::Cancelled`], or a failed check.
    pub fn search_read(
        &self,
        start: &[i8],
        work: Work,
        seed: u64,
        cancel: Option<(&CancelToken, Option<u64>)>,
    ) -> Result<ReadOutcome, DipolarError> {
        let violations = self.violations(start)?;
        if !violations.feasible() {
            return Err(DipolarError::Infeasible(violations));
        }
        let started = Instant::now();
        let mut rng = SmallRng::seed_from_u64(seed);
        let mut state = State::new(self, start)?;
        let start_energy = state.score;
        let mut best = (state.score, state.spins.clone());
        let mut counts = MoveCounts::default();
        let mut fraction = 0.0;
        for t in 0u64.. {
            let Some(next) = next_fraction(work, t, started, fraction) else {
                break;
            };
            fraction = next;
            if t.is_multiple_of(POLL_EVERY)
                && cancel.is_some_and(|(token, mark)| token.is_cancelled(mark))
            {
                return Err(DipolarError::Cancelled);
            }
            self.step_proposal(&mut state, &mut best, &mut counts, &mut rng, fraction)?;
        }
        self.finish_read(&state, best, start_energy, counts, started)
    }

    fn step_proposal(
        &self,
        state: &mut State,
        best: &mut (i64, Vec<i8>),
        counts: &mut MoveCounts,
        rng: &mut SmallRng,
        fraction: f64,
    ) -> Result<(), DipolarError> {
        counts.proposed += 1;
        let Some(links) = self.propose(state, rng) else {
            counts.no_move += 1;
            return Ok(());
        };
        match self.check_links(&state.links(self), &links) {
            Ok(MoveKind::Loop) => counts.loops += 1,
            Ok(MoveKind::String) => counts.strings += 1,
            Err(_) => {
                counts.refused += 1;
                return Ok(());
            }
        }
        let delta = state.delta(self, &links)?;
        let (hot, cold) = self.beta;
        let beta = hot * (cold / hot).powf(fraction);
        if delta <= 0 || rng.gen::<f64>() < (-beta * delta as f64).exp() {
            state.apply(self, &links)?;
            counts.accepted += 1;
            if state.score < best.0 {
                *best = (state.score, state.spins.clone());
            }
        }
        Ok(())
    }

    fn finish_read(
        &self,
        state: &State,
        best: (i64, Vec<i8>),
        start_energy: i64,
        counts: MoveCounts,
        started: Instant,
    ) -> Result<ReadOutcome, DipolarError> {
        let full = self.energy(&state.spins)?;
        if full != state.score {
            return Err(DipolarError::ScoreMismatch {
                incremental: state.score,
                full,
            });
        }
        let (energy, spins) = best;
        self.checked_final(&spins, energy)?;
        let improvement = start_energy
            .checked_sub(energy)
            .ok_or(DipolarError::Overflow)?;
        Ok(ReadOutcome {
            physical_energy: energy
                .checked_add(self.offset)
                .ok_or(DipolarError::Overflow)?,
            resolved: improvement.unsigned_abs() > self.rounding_bound_milli(),
            spins,
            energy,
            improvement,
            feasible: true,
            repaired: false,
            counts,
            seconds: started.elapsed().as_secs_f64(),
        })
    }

    /// The checks of a returned state: the full score, the direct
    /// constraints, and the physical energy from the table.
    fn checked_final(&self, spins: &[i8], energy: i64) -> Result<(), DipolarError> {
        let full = self.energy(spins)?;
        if full != energy {
            return Err(DipolarError::ScoreMismatch {
                incremental: energy,
                full,
            });
        }
        let violations = self.violations(spins)?;
        if !violations.feasible() {
            return Err(DipolarError::Infeasible(violations));
        }
        let physical = self.physical_energy(spins)?;
        let shifted = energy
            .checked_add(self.offset)
            .ok_or(DipolarError::Overflow)?;
        if physical != shifted {
            return Err(DipolarError::ScoreMismatch {
                incremental: shifted,
                full: physical,
            });
        }
        Ok(())
    }

    /// Run a job. With `starts`, the postprocess mode runs one read from each
    /// supplied state, repaired first when it is infeasible. A state that
    /// cannot be repaired is returned unchanged and marked infeasible. Without
    /// `starts`, the search mode runs `reads` reads from [`Problem::start_state`].
    /// Read `r` seeds its generator from `seed` and `r` only. The result keeps
    /// the final state of every read, in order.
    ///
    /// # Errors
    ///
    /// [`DipolarError::Cancelled`] or a failed check.
    pub fn run(
        &self,
        starts: Option<&[Vec<i8>]>,
        reads: usize,
        work: Work,
        seed: u64,
        cancel: Option<(&CancelToken, Option<u64>)>,
    ) -> Result<RunOutcome, DipolarError> {
        let started = Instant::now();
        let owned;
        let (starts, warm) = match starts {
            Some(starts) => (starts, true),
            None => {
                owned = vec![self.start_state()?; reads];
                (owned.as_slice(), false)
            }
        };
        let mut outcomes = Vec::with_capacity(starts.len());
        for (r, start) in starts.iter().enumerate() {
            let read_seed = read_seed(seed, r as u64);
            let violations = self.violations(start)?;
            let repaired = !violations.feasible();
            let begin = if repaired {
                match self.repair(start) {
                    Ok(fixed) => fixed,
                    Err(DipolarError::Infeasible(_)) => {
                        outcomes.push(self.unrepaired(start)?);
                        continue;
                    }
                    Err(other) => return Err(other),
                }
            } else {
                start.clone()
            };
            let mut outcome = self.search_read(&begin, work, read_seed, cancel)?;
            outcome.repaired = repaired;
            outcomes.push(outcome);
        }
        Ok(RunOutcome {
            policy: DIPOLAR_POLICY,
            work,
            warm,
            reads: outcomes,
            elapsed_seconds: started.elapsed().as_secs_f64(),
        })
    }

    /// The capture of a supplied state that no repair could fix.
    fn unrepaired(&self, spins: &[i8]) -> Result<ReadOutcome, DipolarError> {
        Ok(ReadOutcome {
            energy: self.energy(spins)?,
            physical_energy: self.physical_energy(spins)?,
            spins: spins.to_vec(),
            improvement: 0,
            resolved: false,
            feasible: false,
            repaired: false,
            counts: MoveCounts::default(),
            seconds: 0.0,
        })
    }
}

fn next_fraction(work: Work, t: u64, started: Instant, current: f64) -> Option<f64> {
    match work {
        Work::Fixed { proposals } => (t < proposals).then(|| t as f64 / proposals as f64),
        Work::Budget { seconds } => {
            if !t.is_multiple_of(POLL_EVERY) {
                return Some(current);
            }
            let fraction = started.elapsed().as_secs_f64() / seconds;
            (fraction < 1.0).then_some(fraction)
        }
    }
}

/// The generator seed of read `r`: SplitMix64 of the job seed and the read
/// index. It never reads the instance nonce.
#[must_use]
pub const fn read_seed(seed: u64, r: u64) -> u64 {
    let mut z = seed.wrapping_add(r.wrapping_add(1).wrapping_mul(0x9e37_79b9_7f4a_7c15));
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// A search state: the node spins, the local field of each node, and the
/// instance energy without the offset.
#[derive(Clone, Debug)]
pub struct State {
    spins: Vec<i8>,
    field: Vec<i64>,
    score: i64,
}

impl State {
    /// The state of `spins` on `problem`, with its fields and score.
    ///
    /// # Errors
    ///
    /// [`DipolarError::Spins`] or [`DipolarError::Overflow`].
    pub fn new(problem: &Problem, spins: &[i8]) -> Result<Self, DipolarError> {
        let score = problem.energy(spins)?;
        let mut field = problem.h.clone();
        for (&(a, b), &j) in problem.edges.iter().zip(&problem.j) {
            let (a, b) = (a as usize, b as usize);
            field[a] = field[a]
                .checked_add(j * i64::from(spins[b]))
                .ok_or(DipolarError::Overflow)?;
            field[b] = field[b]
                .checked_add(j * i64::from(spins[a]))
                .ok_or(DipolarError::Overflow)?;
        }
        Ok(Self {
            spins: spins.to_vec(),
            field,
            score,
        })
    }

    /// The node spins.
    #[must_use]
    pub fn spins(&self) -> &[i8] {
        &self.spins
    }

    /// The incremental score: the instance energy without the offset.
    #[must_use]
    pub const fn score(&self) -> i64 {
        self.score
    }

    fn links(&self, problem: &Problem) -> Vec<i8> {
        problem
            .request
            .positions
            .iter()
            .map(|&p| self.spins[p as usize])
            .collect()
    }

    /// The exact change of the score when the links of `links` flip.
    ///
    /// # Errors
    ///
    /// [`DipolarError::Overflow`], or [`DipolarError::Move`] for an unknown
    /// link.
    pub fn delta(&self, problem: &Problem, links: &[u32]) -> Result<i64, DipolarError> {
        let overflow = DipolarError::Overflow;
        let mut flipped = vec![false; self.spins.len()];
        for &e in links {
            let node = *problem
                .request
                .positions
                .get(e as usize)
                .ok_or(DipolarError::Move(MoveFault::UnknownLink(e)))?;
            flipped[node as usize] = true;
        }
        let mut delta = 0i64;
        for (i, _) in flipped.iter().enumerate().filter(|(_, &f)| f) {
            let s = i64::from(self.spins[i]);
            delta = delta
                .checked_sub(
                    self.field[i]
                        .checked_mul(2 * s)
                        .ok_or_else(|| overflow.clone())?,
                )
                .ok_or_else(|| overflow.clone())?;
            // A coupling with both ends flipped does not change.
            for &(k, j) in &problem.neighbours[i] {
                if k > i && flipped[k] {
                    let pair = j * s * i64::from(self.spins[k]);
                    delta = delta
                        .checked_add(pair.checked_mul(4).ok_or_else(|| overflow.clone())?)
                        .ok_or_else(|| overflow.clone())?;
                }
            }
        }
        Ok(delta)
    }

    /// Flip the links of `links` and update the fields and the score.
    ///
    /// # Errors
    ///
    /// [`DipolarError::Overflow`], or [`DipolarError::Move`] for an unknown
    /// link.
    pub fn apply(&mut self, problem: &Problem, links: &[u32]) -> Result<i64, DipolarError> {
        let delta = self.delta(problem, links)?;
        for &e in links {
            let i = problem.node(e);
            self.spins[i] = -self.spins[i];
            let now = i64::from(self.spins[i]);
            for &(k, j) in &problem.neighbours[i] {
                self.field[k] = self.field[k]
                    .checked_add(2 * j * now)
                    .ok_or(DipolarError::Overflow)?;
            }
        }
        self.score = self
            .score
            .checked_add(delta)
            .ok_or(DipolarError::Overflow)?;
        Ok(delta)
    }
}
