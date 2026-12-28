//! The running state of one read and its moves: steepest descent over the
//! short cycles, worm walks, and repairs.

use std::time::Instant;

use super::{
    gap, gap_squares, Accepted, LoopError, LoopKernel, MoveKind, ReadRecord, Score, Stop,
    MAX_LOOP_LEN, MAX_SWEEPS, ZERO_BUDGET_PER_LINK,
};
use crate::kernel_common::{xorshift64_next, XORSHIFT64_ZERO_SEED};

/// The search hooks: the cancel check and the optional observer.
pub(super) struct Hooks<'c, 'o> {
    pub(super) cancelled: &'c mut dyn FnMut() -> bool,
    pub(super) observer: Option<&'o mut dyn FnMut(&Accepted<'_>)>,
}

/// The input of one read: its position, its state, and its deadline.
pub(super) struct ReadStart {
    pub(super) read: usize,
    pub(super) spins: Vec<i8>,
    pub(super) charges: Vec<i8>,
    pub(super) score: Score,
    pub(super) deadline: Option<Instant>,
}

/// The running state of one read.
pub(super) struct Walker<'k, 't> {
    kernel: &'k LoopKernel<'t>,
    read: usize,
    spins: Vec<i8>,
    charges: Vec<i8>,
    score: Score,
    deadline: Option<Instant>,
    rng: u64,
    /// The walk under construction.
    path: Vec<u32>,
    /// Per link, whether it is in the walk.
    in_path: Vec<bool>,
    /// The vertices the walk touched and their charges before it.
    touched: Vec<(u32, i8)>,
    record: ReadRecord,
}

/// The outcome of one proposal.
enum Proposal {
    Kept { strict: bool },
    Undone,
}

impl<'k, 't> Walker<'k, 't> {
    /// The walker of one read from `start`.
    pub(super) fn new(kernel: &'k LoopKernel<'t>, start: ReadStart) -> Self {
        let links = start.spins.len();
        Self {
            kernel,
            read: start.read,
            spins: start.spins,
            charges: start.charges,
            score: start.score,
            deadline: start.deadline,
            rng: XORSHIFT64_ZERO_SEED,
            path: Vec::with_capacity(MAX_LOOP_LEN),
            in_path: vec![false; links],
            touched: Vec::with_capacity(MAX_LOOP_LEN + 1),
            record: ReadRecord {
                parent: start.read,
                start: start.score,
                end: start.score,
                stop: Stop::Skipped,
                rounds: 0,
                cycle_moves: 0,
                worm_moves: 0,
                repair_moves: 0,
                zero_moves: 0,
                proposals: 0,
                seconds: 0.0,
            },
        }
    }

    /// Run the read unless its deadline has passed. Returns the final state
    /// and the record, with the measured time of the read.
    pub(super) fn search(
        mut self,
        rounds: usize,
        seed: u64,
        hooks: &mut Hooks<'_, '_>,
    ) -> Result<(Vec<i8>, ReadRecord), LoopError> {
        let read_started = Instant::now();
        if !self.out_of_time() {
            self.run(rounds, seed, hooks)?;
        }
        self.record.seconds = read_started.elapsed().as_secs_f64();
        Ok((self.spins, self.record))
    }

    fn draw(&mut self) -> u64 {
        xorshift64_next(&mut self.rng)
    }

    fn out_of_time(&self) -> bool {
        self.deadline.is_some_and(|d| Instant::now() >= d)
    }

    fn label(&self, v: u32) -> Option<i8> {
        self.kernel.task.labels().get(v as usize).copied().flatten()
    }

    /// Reverse link `e` and update the charges of its ends.
    fn reverse(&mut self, e: usize) {
        let (tail, head) = self.kernel.ends[e];
        let spin = self.spins[e];
        // Spin `+1` adds 1 to the head and takes 1 from the tail.
        self.charges[head as usize] -= 2 * spin;
        self.charges[tail as usize] += 2 * spin;
        self.spins[e] = -spin;
    }

    fn touch(&mut self, v: u32) {
        if !self.touched.iter().any(|&(u, _)| u == v) {
            self.touched.push((v, self.charges[v as usize]));
        }
    }

    /// Check the walk on the touched vertices: no pin gets further from its
    /// label, and the free boundary gains what the pins lose. Returns the
    /// change in gap squares, or `None` when a pin gets worse.
    fn admit(&self) -> Result<Option<i64>, LoopError> {
        let (mut pins, mut free, mut delta) = (0_i64, 0_i64, 0_i64);
        for &(v, before) in &self.touched {
            let after = self.charges[v as usize];
            let change = i64::from(after) - i64::from(before);
            match self.label(v) {
                Some(want) => {
                    let (was, now) = (gap(before, want), gap(after, want));
                    if now.abs() > was.abs() {
                        return Ok(None);
                    }
                    delta += now * now - was * was;
                    pins += change;
                }
                None => free += change,
            }
        }
        if free + pins != 0 {
            return Err(LoopError::Rescore("the boundary flux does not balance"));
        }
        Ok(Some(delta))
    }

    /// Run the direct check on the whole orientation, compare it with the
    /// running state, and tell the observer.
    fn commit(&mut self, kind: MoveKind, hooks: &mut Hooks<'_, '_>) -> Result<(), LoopError> {
        let task = self.kernel.task;
        let check = task
            .check(&self.spins)
            .ok_or(LoopError::Rescore("the orientation does not check"))?;
        if check.charges != self.charges {
            return Err(LoopError::Rescore("a running charge differs"));
        }
        let direct = Score {
            gap_squares: gap_squares(task.labels(), &check.charges)
                .ok_or(LoopError::Rescore("the gap squares overflow"))?,
            objective: check.objective,
        };
        if direct != self.score {
            return Err(LoopError::Rescore("the running score differs"));
        }
        if let Some(observer) = hooks.observer.as_mut() {
            observer(&Accepted {
                read: self.read,
                kind,
                links: &self.path,
                spins: &self.spins,
                before: self.record.end,
                after: direct,
            });
        }
        self.record.end = direct;
        Ok(())
    }

    fn apply_delta(&mut self, gaps: i64, objective: i64) -> Result<(), LoopError> {
        let bad = || LoopError::Rescore("a running score leaves its range");
        self.score.gap_squares = self
            .score
            .gap_squares
            .checked_add_signed(gaps)
            .ok_or_else(bad)?;
        self.score.objective = self
            .score
            .objective
            .checked_add_signed(objective)
            .ok_or_else(bad)?;
        Ok(())
    }

    /// Steepest descent over the short cycles: reverse the directed cycle of
    /// the lowest objective change, first index on ties, while it is
    /// negative.
    fn steepest(&mut self, hooks: &mut Hooks<'_, '_>) -> Result<bool, LoopError> {
        loop {
            if (hooks.cancelled)() {
                return Err(LoopError::Cancelled);
            }
            if self.out_of_time() {
                return Ok(false);
            }
            let best = (0..self.kernel.cycles.len())
                .filter_map(|i| self.kernel.cycle_delta(&self.spins, i).map(|d| (d, i)))
                .min();
            let Some((delta, i)) = best.filter(|&(d, _)| d < 0) else {
                return Ok(true);
            };
            let kernel = self.kernel;
            self.path.clear();
            self.touched.clear();
            for &(e, _) in &kernel.cycles[i].links {
                let (tail, head) = kernel.ends[e as usize];
                self.touch(tail);
                self.touch(head);
                self.reverse(e as usize);
                self.path.push(e);
            }
            if self.admit()? != Some(0) {
                return Err(LoopError::Rescore("a short cycle moves a charge"));
            }
            self.apply_delta(0, delta)?;
            self.record.cycle_moves += 1;
            self.commit(MoveKind::Cycle, hooks)?;
        }
    }

    /// One worm walk from link `e0`.
    fn propose(
        &mut self,
        e0: usize,
        zero_budget: &mut u64,
        hooks: &mut Hooks<'_, '_>,
    ) -> Result<Proposal, LoopError> {
        self.record.proposals += 1;
        let (closed, cum) = self.walk(e0);
        let gaps = if closed { self.admit()? } else { None };
        let len = self.path.len() as u64;
        let Some(strict) = gaps.and_then(|g| verdict(g, cum, *zero_budget, len)) else {
            self.undo();
            return Ok(Proposal::Undone);
        };
        if !strict {
            *zero_budget -= len;
            self.record.zero_moves += 1;
        }
        self.apply_delta(gaps.unwrap_or(0), cum)?;
        self.record.worm_moves += 1;
        self.commit(MoveKind::Worm, hooks)?;
        Ok(Proposal::Kept { strict })
    }

    /// Reverse `e0`, then follow the cheapest arrows out of the vertex left
    /// short. Returns whether the walk closed within [`MAX_LOOP_LEN`] links
    /// and its objective change. The walk stays applied.
    fn walk(&mut self, e0: usize) -> (bool, i64) {
        self.path.clear();
        self.touched.clear();
        let (tail, head) = self.kernel.ends[e0];
        // The arrow of `e0` runs from `from` to `to`. Reversing it leaves `to`
        // 2 short, so the walk continues along the arrows out of `to`.
        let (from, mut at) = if self.spins[e0] == 1 {
            (tail, head)
        } else {
            (head, tail)
        };
        self.touch(from);
        self.touch(at);
        let mut cum = self.kernel.reversal_cost(e0, self.spins[e0]);
        self.step(e0);
        let mut closed = true;
        // The walk stops on the free boundary, or at a pin whose gap closed.
        while let Some(want) = self.label(at) {
            if gap(self.charges[at as usize], want) >= 0 {
                break;
            }
            if self.path.len() >= MAX_LOOP_LEN {
                closed = false;
                break;
            }
            let Some((e, best)) = self.pick_arrow(at) else {
                closed = false;
                break;
            };
            let next = self.kernel.other(e, at);
            self.touch(next);
            cum += best;
            self.step(e);
            at = next;
        }
        for &e in &self.path {
            self.in_path[e as usize] = false;
        }
        (closed, cum)
    }

    /// Reverse link `e` and add it to the walk.
    fn step(&mut self, e: usize) {
        self.reverse(e);
        self.path.push(e as u32);
        self.in_path[e] = true;
    }

    /// The cheapest arrow out of `at` that the walk has not used, with its
    /// objective change. Ties are broken at random, one draw per tie.
    fn pick_arrow(&mut self, at: u32) -> Option<(usize, i64)> {
        let mut pick = None;
        let mut best = 0_i64;
        let mut ties = 0_u64;
        let kernel = self.kernel;
        for &(e, sign) in kernel.task.lattice().incident(at) {
            let e = e as usize;
            // An arrow leaves `at` when its contribution to the charge of
            // `at` is -1.
            if self.in_path[e] || sign * self.spins[e] != -1 {
                continue;
            }
            let d = kernel.reversal_cost(e, self.spins[e]);
            if pick.is_none() || d < best {
                pick = Some(e);
                best = d;
                ties = 1;
            } else if d == best {
                ties += 1;
                if self.draw().is_multiple_of(ties) {
                    pick = Some(e);
                }
            }
        }
        pick.map(|e| (e, best))
    }

    /// Reverse the walk back to the state before it.
    fn undo(&mut self) {
        for k in (0..self.path.len()).rev() {
            let e = self.path[k] as usize;
            self.reverse(e);
        }
    }

    /// Worm descent: sweeps over every link in a fresh random order until a
    /// sweep has no strict improvement. Returns `false` when the deadline
    /// stopped it.
    fn worm(&mut self, seed: u64, hooks: &mut Hooks<'_, '_>) -> Result<bool, LoopError> {
        self.rng = if seed == 0 {
            XORSHIFT64_ZERO_SEED
        } else {
            seed
        };
        let links = self.spins.len();
        let mut zero_budget = ZERO_BUDGET_PER_LINK.saturating_mul(links as u64);
        let mut order: Vec<usize> = (0..links).collect();
        for _ in 0..MAX_SWEEPS {
            let mut improved = false;
            for i in (1..links).rev() {
                let k = (self.draw() % (i as u64 + 1)) as usize;
                order.swap(i, k);
            }
            for &e0 in &order {
                if (hooks.cancelled)() {
                    return Err(LoopError::Cancelled);
                }
                if self.out_of_time() {
                    return Ok(false);
                }
                if let Proposal::Kept { strict: true } =
                    self.propose(e0, &mut zero_budget, hooks)?
                {
                    improved = true;
                }
            }
            if !improved {
                break;
            }
        }
        Ok(true)
    }

    /// The shortest directed path, at most [`MAX_LOOP_LEN`] links, from pin
    /// `v` along the arrows to a pin with an excess of 2 or more or to a free
    /// vertex, as links in walk order. `reach` holds the link that first
    /// reached each vertex and its depth.
    fn shortest_path(&self, v: u32, reach: &mut [Option<(u32, usize)>]) -> Option<Vec<u32>> {
        let kernel = self.kernel;
        reach.fill(None);
        let mut queue = std::collections::VecDeque::from([(v, 0_usize)]);
        let mut found = None;
        'search: while let Some((u, depth)) = queue.pop_front() {
            if depth >= MAX_LOOP_LEN {
                continue;
            }
            for &(e, sign) in kernel.task.lattice().incident(u) {
                // An arrow leaves `u` when its contribution to the charge of
                // `u` is -1.
                if sign * self.spins[e as usize] != -1 {
                    continue;
                }
                let w = kernel.other(e as usize, u);
                if w == v || reach[w as usize].is_some() {
                    continue;
                }
                reach[w as usize] = Some((e, depth + 1));
                let target = self
                    .label(w)
                    .is_none_or(|want| gap(self.charges[w as usize], want) >= 2);
                if target {
                    found = Some(w);
                    break 'search;
                }
                queue.push_back((w, depth + 1));
            }
        }
        let mut at = found?;
        let mut links = Vec::new();
        while at != v {
            let (e, _) = reach[at as usize]?;
            links.push(e);
            at = kernel.other(e as usize, at);
        }
        links.reverse();
        Some(links)
    }

    /// Repair pin gaps until no pin that is short by 2 or more has a path.
    /// Returns `false` when the deadline stopped it.
    fn repair(&mut self, hooks: &mut Hooks<'_, '_>) -> Result<bool, LoopError> {
        let kernel = self.kernel;
        let vertices = kernel.task.lattice().vertex_count();
        let mut reach = vec![None; vertices as usize];
        loop {
            let mut progressed = false;
            for v in 0..vertices {
                let short = self
                    .label(v)
                    .is_some_and(|want| gap(self.charges[v as usize], want) <= -2);
                if !short {
                    continue;
                }
                if (hooks.cancelled)() {
                    return Err(LoopError::Cancelled);
                }
                if self.out_of_time() {
                    return Ok(false);
                }
                let Some(links) = self.shortest_path(v, &mut reach) else {
                    continue;
                };
                self.path.clear();
                self.touched.clear();
                let mut cum = 0_i64;
                for &e in &links {
                    let (tail, head) = kernel.ends[e as usize];
                    self.touch(tail);
                    self.touch(head);
                    cum += kernel.reversal_cost(e as usize, self.spins[e as usize]);
                    self.reverse(e as usize);
                    self.path.push(e);
                }
                let gaps = self.admit()?.filter(|&g| g < 0).ok_or(LoopError::Rescore(
                    "a repair does not lower the gap squares",
                ))?;
                self.apply_delta(gaps, cum)?;
                self.record.repair_moves += 1;
                self.commit(MoveKind::Repair, hooks)?;
                progressed = true;
            }
            if !progressed {
                return Ok(true);
            }
        }
    }

    /// The `nat_loop` structure: repair and steepest descent, then rounds of
    /// worm, repair, and steepest descent until a round leaves the score
    /// unchanged.
    fn run(
        &mut self,
        rounds: usize,
        seed: u64,
        hooks: &mut Hooks<'_, '_>,
    ) -> Result<(), LoopError> {
        if !self.repair(hooks)? || !self.steepest(hooks)? {
            self.record.stop = Stop::Deadline;
            return Ok(());
        }
        let mut last = self.score;
        for round in 1..=rounds {
            self.record.rounds = round;
            let round_seed = seed.wrapping_add(round as u64);
            if !self.worm(round_seed, hooks)? || !self.repair(hooks)? || !self.steepest(hooks)? {
                self.record.stop = Stop::Deadline;
                return Ok(());
            }
            if self.score == last {
                self.record.stop = Stop::Converged;
                return Ok(());
            }
            last = self.score;
        }
        self.record.stop = Stop::Rounds;
        Ok(())
    }
}

/// Whether to keep a closed walk with gap change `gaps` and objective change
/// `cum`: `Some(true)` for a strict improvement, `Some(false)` for a
/// zero move the budget still covers, `None` to undo it.
fn verdict(gaps: i64, cum: i64, zero_budget: u64, len: u64) -> Option<bool> {
    if gaps < 0 || (gaps == 0 && cum < 0) {
        Some(true)
    } else if gaps == 0 && cum == 0 && zero_budget >= len {
        Some(false)
    } else {
        None
    }
}
