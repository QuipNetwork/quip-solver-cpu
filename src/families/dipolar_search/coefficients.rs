use std::collections::BTreeMap;

use quip_solver_core::ising_generators::dipolar::Entry;
use quip_solver_core::ising_generators::square::{Axis, SquareLattice};

use super::request::Request;

/// The weight `U` of the contract penalty bound.
pub(super) fn penalty_weight(request: &Request, links: u32, kept_magnitude: u64) -> Option<u64> {
    let per_axis = u64::from(links / 2);
    let field = u64::from(request.field_x.unsigned_abs())
        .checked_add(u64::from(request.field_y.unsigned_abs()))?;
    let magnitude = kept_magnitude.checked_add(per_axis.checked_mul(field)?)?;
    let mut weight = magnitude.checked_mul(2)? / 2 + 1;
    if weight % 2 == 1 {
        weight = weight.checked_add(1)?;
    }
    Some(weight)
}

/// The inverse temperatures in 1 / milli: hot accepts an uphill move of the
/// largest coefficient with probability one half, cold accepts an uphill
/// move of the smallest nonzero coefficient with probability 1 / 1000.
pub(super) fn schedule(kept: &[Entry], request: &Request) -> (f64, f64) {
    let magnitudes = kept
        .iter()
        .map(|e| e.q.unsigned_abs())
        .chain([
            request.field_x.unsigned_abs(),
            request.field_y.unsigned_abs(),
        ])
        .filter(|&m| m > 0);
    let (low, high) = magnitudes.fold((u32::MAX, 1), |(lo, hi), m| (lo.min(m), hi.max(m)));
    let low = if low == u32::MAX { 1 } else { low };
    (
        std::f64::consts::LN_2 / f64::from(high),
        1000f64.ln() / f64::from(low),
    )
}

/// The coefficients of step 6 of the contract.
pub(super) struct Coefficients {
    pub(super) h: Vec<i64>,
    pub(super) edges: Vec<(u32, u32)>,
    pub(super) j: Vec<i64>,
    pub(super) offset: i64,
}

struct Builder<'a> {
    positions: &'a [u32],
    h: Vec<i64>,
    pairs: BTreeMap<(u32, u32), i64>,
    offset: i64,
}

impl<'a> Builder<'a> {
    fn new(positions: &'a [u32]) -> Self {
        Self {
            positions,
            h: vec![0i64; positions.len()],
            pairs: BTreeMap::new(),
            offset: 0,
        }
    }

    fn pos(&self, e: u32) -> Option<usize> {
        self.positions.get(e as usize).map(|&p| p as usize)
    }

    fn sub_field(&mut self, e: u32, delta: i64) -> Option<()> {
        let idx = self.pos(e)?;
        let slot = self.h.get_mut(idx)?;
        *slot = slot.checked_sub(delta)?;
        Some(())
    }

    fn add_pair(&mut self, e: u32, f: u32, value: i64) -> Option<()> {
        let a = u32::try_from(self.pos(e)?).ok()?;
        let b = u32::try_from(self.pos(f)?).ok()?;
        let slot = self.pairs.entry((a.min(b), a.max(b))).or_default();
        *slot = slot.checked_add(value)?;
        Some(())
    }

    fn add_fields(&mut self, lattice: &SquareLattice, request: &Request) -> Option<()> {
        for e in 0..lattice.link_count() {
            let field = match lattice.link(e)?.axis {
                Axis::X => request.field_x,
                Axis::Y => request.field_y,
            };
            self.sub_field(e, i64::from(field))?;
        }
        Some(())
    }

    fn add_kept_couplings(&mut self, kept: &[Entry]) -> Option<()> {
        for entry in kept {
            self.add_pair(entry.i, entry.j, i64::from(entry.q))?;
        }
        Some(())
    }

    fn add_label_penalties(
        &mut self,
        lattice: &SquareLattice,
        labels: &[Option<i8>],
        u: i64,
    ) -> Option<()> {
        for (v, label) in (0u32..).zip(labels) {
            let Some(q) = label.map(i64::from) else {
                continue;
            };
            self.add_vertex_penalty(lattice.incident(v), q, u)?;
        }
        Some(())
    }

    fn add_vertex_penalty(&mut self, at: &[(u32, i8)], q: i64, u: i64) -> Option<()> {
        let degree = i64::try_from(at.len()).ok()?;
        let term = (u / 2).checked_mul(degree.checked_add(q * q)?)?;
        self.offset = self.offset.checked_add(term)?;
        for (k, &(e, ie)) in at.iter().enumerate() {
            self.sub_field(e, u.checked_mul(q * i64::from(ie))?)?;
            for &(f, jf) in at.get(k + 1..)? {
                let value = u.checked_mul(i64::from(ie) * i64::from(jf))?;
                self.add_pair(e, f, value)?;
            }
        }
        Some(())
    }

    fn add_pin_penalties(&mut self, pins: &[u32], u: i64) -> Option<()> {
        for &e in pins {
            self.sub_field(e, u)?;
            self.offset = self.offset.checked_add(u)?;
        }
        Some(())
    }

    fn finish(self) -> Coefficients {
        let (edges, j) = self.pairs.into_iter().filter(|&(_, v)| v != 0).unzip();
        Coefficients {
            h: self.h,
            edges,
            j,
            offset: self.offset,
        }
    }
}

impl Coefficients {
    pub(super) fn build(
        lattice: &SquareLattice,
        request: &Request,
        kept: &[Entry],
        weight: u64,
    ) -> Option<Self> {
        let u = i64::try_from(weight).ok()?;
        let mut builder = Builder::new(&request.positions);
        builder.add_fields(lattice, request)?;
        builder.add_kept_couplings(kept)?;
        builder.add_label_penalties(lattice, &request.labels, u)?;
        builder.add_pin_penalties(&request.pins, u)?;
        Some(builder.finish())
    }
}
