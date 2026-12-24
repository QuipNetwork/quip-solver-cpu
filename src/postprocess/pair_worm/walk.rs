//! Greedy and depth-limited branching worm walks for [`PairWorm`].

use super::{flip, PairWorm, WormOptions};
use crate::postprocess::greedy::Ising;

/// The research `dfs` gives up on a branch that would save more stack
/// entries than this.
const STACK_SAVE: usize = 64;

/// The xorshift64 state for a zero seed.
const ZERO_SEED: u64 = 0x9e37_79b9_7f4a_7c15;

/// The state of one worm descent: the source's `Walk`.
pub(super) struct Walk<'a> {
    m: &'a PairWorm,
    ising: &'a Ising,
    pub(super) s: &'a mut [i8],
    /// Local fields `h_i + sum_j J_ij s_j`.
    f: Vec<i64>,
    /// Nodes the current walk flipped.
    inpath: Vec<bool>,
    /// The flipped nodes in order.
    path: Vec<u32>,
    /// Tiles to check. Entries at and above `sp` are stale, as in the
    /// source, where a push overwrites them.
    stack: Vec<u32>,
    sp: usize,
    /// The exact energy change of the walk so far.
    cum: i64,
    max_len: usize,
    temp: f64,
    rng: u64,
}

impl<'a> Walk<'a> {
    pub(super) fn new(
        m: &'a PairWorm,
        ising: &'a Ising,
        s: &'a mut [i8],
        opts: &WormOptions,
        seed: u64,
    ) -> Self {
        let n = ising.num_nodes();
        let f = (0..n).map(|i| ising.field(s, i)).collect();
        Self {
            m,
            ising,
            s,
            f,
            inpath: vec![false; n],
            path: Vec::with_capacity(opts.max_len + 2),
            stack: Vec::with_capacity(6 * (opts.max_len + 2) + 8),
            sp: 0,
            cum: 0,
            max_len: opts.max_len,
            temp: opts.temp,
            rng: if seed == 0 { ZERO_SEED } else { seed },
        }
    }

    /// The source's xorshift64.
    pub(super) fn draw(&mut self) -> u64 {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 7;
        self.rng ^= self.rng << 17;
        self.rng
    }

    fn charge(&self, t: u32) -> i32 {
        self.m.charge(self.s, t as usize)
    }

    fn push(&mut self, t: u32) {
        if self.sp < self.stack.len() {
            self.stack[self.sp] = t;
        } else {
            self.stack.push(t);
        }
        self.sp += 1;
    }

    fn push_tiles(&mut self, u: u32) {
        for t in self.m.mtile[u as usize] {
            if let Ok(t) = u32::try_from(t) {
                self.push(t);
            }
        }
    }

    fn flip_one(&mut self, u: u32) {
        let i = u as usize;
        self.cum += -2 * i64::from(self.s[i]) * self.f[i];
        flip(self.ising, self.s, &mut self.f, i);
        self.inpath[i] = true;
        self.path.push(u);
        self.push_tiles(u);
    }

    /// Flip `u` as part of the walk, then its partner when the pair would
    /// otherwise break.
    fn walk_flip(&mut self, u: u32) {
        self.flip_one(u);
        if let Ok(p) = u32::try_from(self.m.partner[u as usize]) {
            if !self.inpath[p as usize] && self.s[u as usize] != self.s[p as usize] {
                self.flip_one(p);
            }
        }
    }

    /// The energy change of flipping `y` and, when the pair would break, its
    /// partner.
    pub(super) fn unit_delta(&self, y: u32) -> i64 {
        let (yi, s) = (y as usize, &self.s);
        let mut d = -2 * i64::from(s[yi]) * self.f[yi];
        if let Ok(p) = u32::try_from(self.m.partner[yi]) {
            let pi = p as usize;
            if !self.inpath[pi] && s[yi] == s[pi] {
                let jyp = self.ising.coupling(y, p).unwrap_or_default();
                d += -2 * i64::from(s[pi]) * self.f[pi] + 4 * jyp * i64::from(s[yi] * s[pi]);
            }
        }
        d
    }

    /// Unflip the walk back to `len` flips.
    fn rewind(&mut self, len: usize) {
        while self.path.len() > len {
            if let Some(u) = self.path.pop() {
                flip(self.ising, self.s, &mut self.f, u as usize);
                self.inpath[u as usize] = false;
            }
        }
    }

    fn undo(&mut self) {
        self.rewind(0);
        self.sp = 0;
        self.cum = 0;
    }

    fn commit(&mut self) {
        for &u in &self.path {
            self.inpath[u as usize] = false;
        }
        self.path.clear();
        self.sp = 0;
        self.cum = 0;
    }

    /// The candidates of charged tile `t` with charge sign `sg`: corners not
    /// in the walk whose gauged spin has that sign, with their unit changes.
    fn candidates(&self, t: u32, sg: i32) -> Vec<(u32, i64)> {
        let t = t as usize;
        (0..4)
            .filter_map(|k| {
                let y = self.m.tiles[t][k];
                let gs = i32::from(self.m.gauge[t][k]) * i32::from(self.s[y as usize]);
                (!self.inpath[y as usize] && gs == sg).then(|| (y, self.unit_delta(y)))
            })
            .collect()
    }

    /// The greedy walk from `u0` until every touched tile is neutral. `true`
    /// when the walk closed, `false` when it failed and was undone.
    fn worm(&mut self, u0: u32) -> bool {
        self.walk_flip(u0);
        while self.sp > 0 {
            self.sp -= 1;
            let t = self.stack[self.sp];
            let q = self.charge(t);
            if q == 0 {
                continue;
            }
            if self.path.len() >= self.max_len {
                self.undo();
                return false;
            }
            // The cheapest candidate. Ties go to a later corner with
            // probability one over the tie count, as in the source.
            let mut pick: Option<(u32, i64)> = None;
            let mut ties = 0_u64;
            for (y, d) in self.candidates(t, q.signum()) {
                match pick {
                    Some((_, best)) if d > best => {}
                    Some((_, best)) if d == best => {
                        ties += 1;
                        if self.draw().is_multiple_of(ties) {
                            pick = Some((y, d));
                        }
                    }
                    _ => {
                        pick = Some((y, d));
                        ties = 1;
                    }
                }
            }
            let Some((y, _)) = pick else {
                self.undo();
                return false;
            };
            // Re-check the tile: a charge of four needs two flips.
            self.push(t);
            self.walk_flip(y);
        }
        true
    }

    /// The Metropolis draw for an uphill walk.
    fn accept_uphill(&mut self) -> bool {
        if self.temp <= 0.0 || self.cum <= 0 {
            return false;
        }
        // A 53-bit uniform draw in [0, 1).
        let u = (self.draw() >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0);
        u < (-(self.cum as f64) / self.temp).exp()
    }

    /// Whether a closed walk is kept: downhill, zero within the budget, or a
    /// won Metropolis draw.
    fn keep(&mut self, budget: &mut i64, improved: &mut bool) -> bool {
        if self.cum < 0 {
            *improved = true;
            return true;
        }
        let len = self.path.len() as i64;
        if (self.cum == 0 && *budget >= len) || self.accept_uphill() {
            if self.cum == 0 {
                *budget -= len;
            }
            return true;
        }
        false
    }

    fn try_worm(&mut self, u0: u32, budget: &mut i64, improved: &mut bool) -> bool {
        if !self.worm(u0) {
            return false;
        }
        if self.keep(budget, improved) {
            self.commit();
            return true;
        }
        self.undo();
        false
    }

    /// The exhaustive depth-limited walk: at each charged tile, branch over
    /// the candidates, cheapest first, and backtrack. The stack entries above
    /// the first charged tile are saved and restored around the branch,
    /// because pushes overwrite them.
    fn dfs(&mut self, depth_left: u32, prune: i64, budget: &mut i64, improved: &mut bool) -> bool {
        let sp0 = self.sp;
        let mut charged = None;
        while self.sp > 0 {
            let t = self.stack[self.sp - 1];
            if self.charge(t) != 0 {
                charged = Some(t);
                break;
            }
            self.sp -= 1;
        }
        let Some(t) = charged else {
            if self.keep(budget, improved) {
                return true;
            }
            self.sp = sp0;
            return false;
        };
        if depth_left == 0 || self.path.len() >= self.max_len || self.cum > prune {
            self.sp = sp0;
            return false;
        }
        let nsave = sp0 - self.sp;
        if nsave > STACK_SAVE {
            self.sp = sp0;
            return false;
        }
        let save = self.stack[self.sp..sp0].to_vec();
        let mut cand = self.candidates(t, self.charge(t).signum());
        cand.sort_by_key(|&(_, d)| d);
        for (y, _) in cand {
            let (len0, cum0, sp1) = (self.path.len(), self.cum, self.sp);
            self.walk_flip(y);
            if self.dfs(depth_left - 1, prune, budget, improved) {
                return true;
            }
            self.rewind(len0);
            self.cum = cum0;
            self.sp = sp1;
        }
        let at = self.sp;
        self.stack[at..at + nsave].copy_from_slice(&save);
        self.sp = sp0;
        false
    }

    /// A worm from `u0`: the exhaustive walk when `depth > 0`, else the
    /// greedy walk.
    pub(super) fn try_move(
        &mut self,
        u0: u32,
        depth: u32,
        prune: i64,
        budget: &mut i64,
        improved: &mut bool,
    ) -> bool {
        if depth == 0 {
            return self.try_worm(u0, budget, improved);
        }
        self.walk_flip(u0);
        if self.dfs(depth, prune, budget, improved) {
            self.commit();
            return true;
        }
        self.undo();
        false
    }
}
