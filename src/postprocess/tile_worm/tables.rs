//! The research `TileTables`: tiles, per-tile energy tables, spin-to-tile
//! lists, free spins, and the strong pairs of a model.

use std::collections::HashMap;
use std::fmt;

use super::super::greedy::Ising;
use super::STRONG_PAIR_MIN;

/// Why tile metadata cannot drive the worm.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TileError {
    /// A tile names a node outside the model.
    Node {
        /// The node.
        node: u32,
    },
    /// A tile names a node twice.
    Repeat {
        /// The tile position.
        tile: usize,
    },
    /// The model has no tile, so the worm has no seed.
    NoTiles,
    /// Every coefficient is zero, so the schedule has no scale.
    NoScale,
}

impl fmt::Display for TileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Node { node } => write!(f, "node {node} is outside the model"),
            Self::Repeat { tile } => write!(f, "tile {tile} names a node twice"),
            Self::NoTiles => write!(f, "the job has no tile"),
            Self::NoScale => write!(f, "every coefficient is zero"),
        }
    }
}

impl std::error::Error for TileError {}

/// What the tile tables hold, as the research `counts`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TileCounts {
    /// Tiles.
    pub tiles: usize,
    /// Tiles with exactly two ground states.
    pub rigid_tiles: usize,
    /// Couplers that more than one tile holds.
    pub shared_tile_edges: usize,
    /// Spins in at least one tile.
    pub tiled_spins: usize,
    /// Spins in no tile.
    pub free_spins: usize,
    /// Strong couplers outside every tile.
    pub strong_pairs: usize,
    /// Spins with a rigid partner.
    pub partnered: usize,
    /// The most tiles that one spin is in.
    pub max_tiles_per_spin: usize,
}

/// The six corner pairs of a tile, in the order of the energy table.
const SIDES: [(usize, usize); 6] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];

/// How many tiles hold each coupler, keyed by the ordered node pair.
type Share = HashMap<(u32, u32), usize>;

/// Tiles, per-tile energy tables, spin-to-tile lists, free spins, and the
/// strong pairs of a model: the research `TileTables`.
///
/// Every tile row counts. Its 16-entry table comes from the model couplers
/// inside the tile, so a reversed-bond tile, a tile with a missing coupler,
/// and an overlapping tile each get their own ground set. Bit `k` of a table
/// index is set when corner `k` is `+1`.
#[derive(Clone, Debug)]
pub struct TileTables {
    pub(super) tiles: Vec<[u32; 4]>,
    /// The table of each tile, minus its minimum.
    pub(super) etab: Vec<[i64; 16]>,
    pub(super) st_ptr: Vec<usize>,
    pub(super) st_idx: Vec<u32>,
    tiled: Vec<u32>,
    pub(super) free: Vec<u32>,
    pub(super) all: Vec<u32>,
    strong_pairs: Vec<(u32, u32)>,
    /// The rigid partner of each spin, `-1` when none.
    pub(super) partner: Vec<i32>,
    pub(super) partner_j: Vec<i64>,
    counts: TileCounts,
}

/// Check that every tile names distinct nodes inside a model of `n` nodes.
fn validate(n: usize, tetrahedra: &[[u32; 4]]) -> Result<(), TileError> {
    for (at, tile) in tetrahedra.iter().enumerate() {
        if let Some(&node) = tile.iter().find(|&&node| node as usize >= n) {
            return Err(TileError::Node { node });
        }
        if (1..4).any(|k| tile[..k].contains(&tile[k])) {
            return Err(TileError::Repeat { tile: at });
        }
    }
    Ok(())
}

/// The table of a tile with side couplings `jt`, minus its minimum.
fn tile_row(jt: &[i64; 6]) -> [i64; 16] {
    let mut row = [0_i64; 16];
    for (idx, e) in row.iter_mut().enumerate() {
        let corner = |k: usize| if idx >> k & 1 == 1 { 1_i64 } else { -1 };
        *e = jt
            .iter()
            .zip(&SIDES)
            .map(|(&j, &(a, b))| j * corner(a) * corner(b))
            .sum();
    }
    let min = row.iter().copied().min().unwrap_or_default();
    for e in &mut row {
        *e -= min;
    }
    row
}

/// The table of every tile, and how many tiles hold each coupler.
fn tile_tables(ising: &Ising, tetrahedra: &[[u32; 4]]) -> (Vec<[i64; 16]>, Share) {
    let mut share = Share::new();
    let mut etab = Vec::with_capacity(tetrahedra.len());
    for tile in tetrahedra {
        let mut jt = [0_i64; 6];
        for (slot, &(a, b)) in jt.iter_mut().zip(&SIDES) {
            let (u, v) = (tile[a], tile[b]);
            if let Some(j) = ising.coupling(u, v) {
                *slot = j;
                *share.entry((u.min(v), u.max(v))).or_default() += 1;
            }
        }
        etab.push(tile_row(&jt));
    }
    (etab, share)
}

/// The tiles of each spin, in tile order.
fn spin_tiles(n: usize, tetrahedra: &[[u32; 4]]) -> Result<Vec<Vec<u32>>, TileError> {
    let mut per_spin: Vec<Vec<u32>> = vec![Vec::new(); n];
    for (t, tile) in tetrahedra.iter().enumerate() {
        let t = u32::try_from(t).map_err(|_| TileError::Node { node: u32::MAX })?;
        for &u in tile {
            per_spin[u as usize].push(t);
        }
    }
    Ok(per_spin)
}

/// The spin lists of the tables: tiled, free, and all spins, ascending.
struct Spins {
    tiled: Vec<u32>,
    free: Vec<u32>,
    all: Vec<u32>,
}

impl Spins {
    fn new(per_spin: &[Vec<u32>]) -> Result<Self, TileError> {
        let mut out = Self {
            tiled: Vec::new(),
            free: Vec::new(),
            all: Vec::with_capacity(per_spin.len()),
        };
        for (u, list) in per_spin.iter().enumerate() {
            let u = u32::try_from(u).map_err(|_| TileError::Node { node: u32::MAX })?;
            out.all.push(u);
            if list.is_empty() {
                out.free.push(u);
            } else {
                out.tiled.push(u);
            }
        }
        Ok(out)
    }
}

/// The strong couplers that no tile holds, in model edge order.
fn strong_pairs(ising: &Ising, share: &Share) -> Vec<(u32, u32)> {
    ising
        .edges()
        .iter()
        .copied()
        .filter(|&(u, v)| {
            !share.contains_key(&(u.min(v), u.max(v)))
                && ising
                    .coupling(u, v)
                    .is_some_and(|j| j.abs() >= STRONG_PAIR_MIN)
        })
        .collect()
}

/// The rigid partner of each spin and its coupling: the two ends of a strong
/// pair that touches no other strong pair.
fn partners(
    ising: &Ising,
    n: usize,
    strong_pairs: &[(u32, u32)],
) -> Result<(Vec<i32>, Vec<i64>), TileError> {
    let mut degree = vec![0_usize; n];
    for &(u, v) in strong_pairs {
        degree[u as usize] += 1;
        degree[v as usize] += 1;
    }
    let mut partner = vec![-1_i32; n];
    let mut partner_j = vec![0_i64; n];
    for &(u, v) in strong_pairs {
        if degree[u as usize] == 1 && degree[v as usize] == 1 {
            let j = ising.coupling(u, v).unwrap_or_default();
            partner[u as usize] = i32::try_from(v).map_err(|_| TileError::Node { node: v })?;
            partner[v as usize] = i32::try_from(u).map_err(|_| TileError::Node { node: u })?;
            partner_j[u as usize] = j;
            partner_j[v as usize] = j;
        }
    }
    Ok((partner, partner_j))
}

impl TileTables {
    /// Build the tables of `tetrahedra` over `ising`.
    ///
    /// # Errors
    ///
    /// [`TileError`] for a node outside the model or a tile that names a node
    /// twice.
    pub fn new(ising: &Ising, tetrahedra: &[[u32; 4]]) -> Result<Self, TileError> {
        let n = ising.num_nodes();
        validate(n, tetrahedra)?;
        let (etab, share) = tile_tables(ising, tetrahedra);
        let per_spin = spin_tiles(n, tetrahedra)?;
        let mut st_ptr = vec![0];
        let mut st_idx = Vec::new();
        for list in &per_spin {
            st_idx.extend_from_slice(list);
            st_ptr.push(st_idx.len());
        }
        let Spins { tiled, free, all } = Spins::new(&per_spin)?;
        let strong_pairs = strong_pairs(ising, &share);
        let (partner, partner_j) = partners(ising, n, &strong_pairs)?;
        let counts = TileCounts {
            tiles: tetrahedra.len(),
            rigid_tiles: etab
                .iter()
                .filter(|row| row.iter().filter(|&&e| e == 0).count() == 2)
                .count(),
            shared_tile_edges: share.values().filter(|&&c| c > 1).count(),
            tiled_spins: tiled.len(),
            free_spins: free.len(),
            strong_pairs: strong_pairs.len(),
            partnered: partner.iter().filter(|&&p| p >= 0).count(),
            max_tiles_per_spin: per_spin.iter().map(Vec::len).max().unwrap_or_default(),
        };
        Ok(Self {
            tiles: tetrahedra.to_vec(),
            etab,
            st_ptr,
            st_idx,
            tiled,
            free,
            all,
            strong_pairs,
            partner,
            partner_j,
            counts,
        })
    }

    /// What the tables hold.
    #[must_use]
    pub fn counts(&self) -> TileCounts {
        self.counts
    }

    /// The tiles, in input order.
    #[must_use]
    pub fn tiles(&self) -> &[[u32; 4]] {
        &self.tiles
    }

    /// The table of each tile: energy minus the tile minimum.
    #[must_use]
    pub fn tables(&self) -> &[[i64; 16]] {
        &self.etab
    }

    /// Spins in at least one tile, ascending.
    #[must_use]
    pub fn tiled(&self) -> &[u32] {
        &self.tiled
    }

    /// Spins in no tile, ascending.
    #[must_use]
    pub fn free(&self) -> &[u32] {
        &self.free
    }

    /// The strong couplers outside every tile, in model edge order.
    #[must_use]
    pub fn strong_pairs(&self) -> &[(u32, u32)] {
        &self.strong_pairs
    }

    /// The rigid partner of each spin, `-1` when none.
    #[must_use]
    pub fn partners(&self) -> &[i32] {
        &self.partner
    }

    /// The seed sets of the worm: tiled single spins, whole tiles repeated
    /// `tile_weight` times, and strong pairs, in that order.
    #[must_use]
    pub fn seeds(&self, tiles: bool, pairs: bool, tile_weight: usize) -> Vec<Vec<u32>> {
        let mut seeds: Vec<Vec<u32>> = self.tiled.iter().map(|&u| vec![u]).collect();
        if tiles {
            for _ in 0..tile_weight {
                seeds.extend(self.tiles.iter().map(|t| t.to_vec()));
            }
        }
        if pairs {
            seeds.extend(self.strong_pairs.iter().map(|&(u, v)| vec![u, v]));
        }
        seeds
    }
}
