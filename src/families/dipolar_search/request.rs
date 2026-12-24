use quip_solver_core::ising_generators::descriptor::{Params, Value};
use quip_solver_core::ising_generators::dipolar::{
    quantize, Axis as DipolarAxis, Calibration, Geometry, Island, Table,
};
use quip_solver_core::ising_generators::instance::Instance;
use quip_solver_core::ising_generators::square::{Axis, SquareLattice};

use super::DipolarError;
use crate::families::otsuka_sampler::section;

/// The dipolar constant `D` of revision 1.
const DIPOLAR_D: i32 = 1;
/// The dipolar scale `S` of revision 1: a table entry is milli of `D`.
const DIPOLAR_SCALE: u32 = 1000;
/// The squared truncation radius `R2` of revision 1.
const DIPOLAR_R2: u32 = 4;
/// The metadata value of a free vertex.
const FREE_LABEL: i8 = 127;
/// Metadata kind of the charge labels.
const KIND_CHARGES: u16 = 4;
/// Metadata kind of the window and the link positions.
const KIND_INCIDENCE: u16 = 5;
/// Metadata kind of the weight, the table summary, the obstacles, and the pins.
const KIND_DEFECTS: u16 = 8;
/// Parameter tags of revision 1.
const TAG_SIDE: u16 = 3;
const TAG_FIELD_X: u16 = 7;
const TAG_FIELD_Y: u16 = 8;

/// A defects-static request on the open lattice of side `side`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Request {
    /// The lattice side `L`.
    pub side: u16,
    /// One label per vertex in vertex order. `None` is a free vertex.
    pub labels: Vec<Option<i8>>,
    /// The dense node position of each link, in link order.
    pub positions: Vec<u32>,
    /// Obstacle vertices, strictly ascending.
    pub obstacles: Vec<u32>,
    /// Pinned links, strictly ascending.
    pub pins: Vec<u32>,
    /// The field along `+x` in milli.
    pub field_x: i32,
    /// The field along `+y` in milli.
    pub field_y: i32,
}

/// The values that kind 8 stores.
pub(super) struct Stored {
    pub(super) weight: u64,
    pub(super) dropped: u64,
    pub(super) commitment: [u8; 32],
}

/// A little-endian reader over one metadata payload.
struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let (head, tail) = self.0.split_at_checked(n)?;
        self.0 = tail;
        Some(head)
    }

    fn u16(&mut self) -> Option<u16> {
        Some(u16::from_le_bytes(self.take(2)?.try_into().ok()?))
    }

    fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }

    fn u64(&mut self) -> Option<u64> {
        Some(u64::from_le_bytes(self.take(8)?.try_into().ok()?))
    }

    fn ids(&mut self) -> Option<Vec<u32>> {
        let count = self.u16()?;
        (0..count).map(|_| self.u32()).collect()
    }
}

/// A signed parameter value.
fn signed(params: &Params<'_>, tag: u16) -> Option<i32> {
    match params.get(tag) {
        Some(Value::Signed(v)) => i32::try_from(v).ok(),
        _ => None,
    }
}

/// An unsigned parameter value.
fn unsigned(params: &Params<'_>, tag: u16) -> Option<u64> {
    match params.get(tag) {
        Some(Value::Unsigned(v)) => Some(v),
        _ => None,
    }
}

fn missing_section() -> DipolarError {
    DipolarError::Metadata("a section is missing or malformed")
}

fn parse_charges(region: &[u8], side: u16) -> Result<Vec<Option<i8>>, DipolarError> {
    let mut charges = Reader(section(region, KIND_CHARGES).ok_or_else(missing_section)?);
    if charges.u16() != Some(side) {
        return Err(DipolarError::Metadata("the charge side is not the side"));
    }
    Ok(charges
        .0
        .iter()
        .map(|&b| {
            let label = i8::from_le_bytes([b]);
            (label != FREE_LABEL).then_some(label)
        })
        .collect())
}

fn parse_incidence(region: &[u8]) -> Result<Vec<u32>, DipolarError> {
    let mut incidence = Reader(section(region, KIND_INCIDENCE).ok_or_else(missing_section)?);
    incidence.take(4).ok_or_else(missing_section)?;
    let (chunks, tail) = incidence.0.as_chunks::<4>();
    if !tail.is_empty() {
        return Err(missing_section());
    }
    Ok(chunks.iter().map(|c| u32::from_le_bytes(*c)).collect())
}

fn parse_defects(region: &[u8]) -> Result<(Vec<u32>, Vec<u32>, Stored), DipolarError> {
    let mut defects = Reader(section(region, KIND_DEFECTS).ok_or_else(missing_section)?);
    let weight = defects.u64().ok_or_else(missing_section)?;
    let dropped = defects.u64().ok_or_else(missing_section)?;
    let commitment: [u8; 32] = defects
        .take(32)
        .and_then(|c| c.try_into().ok())
        .ok_or_else(missing_section)?;
    let obstacles = defects.ids().ok_or_else(missing_section)?;
    let pins = defects.ids().ok_or_else(missing_section)?;
    if !defects.0.is_empty() {
        return Err(missing_section());
    }
    Ok((
        obstacles,
        pins,
        Stored {
            weight,
            dropped,
            commitment,
        },
    ))
}

impl Request {
    /// The request of a validated instance, and what kind 8 stores.
    pub(super) fn from_instance(
        params: &Params<'_>,
        instance: &Instance,
    ) -> Result<(Self, Stored), DipolarError> {
        let side = unsigned(params, TAG_SIDE)
            .and_then(|s| u16::try_from(s).ok())
            .ok_or(DipolarError::Params)?;
        let field_x = signed(params, TAG_FIELD_X).ok_or(DipolarError::Params)?;
        let field_y = signed(params, TAG_FIELD_Y).ok_or(DipolarError::Params)?;
        let region = instance.metadata();
        let labels = parse_charges(region, side)?;
        let positions = parse_incidence(region)?;
        let (obstacles, pins, stored) = parse_defects(region)?;
        Ok((
            Self {
                side,
                labels,
                positions,
                obstacles,
                pins,
                field_x,
                field_y,
            },
            stored,
        ))
    }
}

/// Whether vertex `v` of the open lattice of side `side` is on the border.
pub(super) fn on_border(side: u16, v: u32) -> bool {
    let width = u32::from(side) + 1;
    let (x, y) = (v % width, v / width);
    x == 0 || y == 0 || x == u32::from(side) || y == u32::from(side)
}

/// Whether `list` is strictly ascending.
pub(super) fn ascending(list: &[u32]) -> bool {
    list.windows(2).all(|w| matches!(w, [a, b] if a < b))
}

/// The oracle table over the link midpoints of `lattice`.
pub(super) fn oracle_table(lattice: &SquareLattice) -> Option<Table> {
    let width = u32::from(lattice.side()) + 1;
    let mut islands = Vec::new();
    for e in 0..lattice.link_count() {
        let link = lattice.link(e)?;
        let x = u16::try_from(link.tail % width).ok()?.checked_mul(2)?;
        let y = u16::try_from(link.tail / width).ok()?.checked_mul(2)?;
        islands.push(match link.axis {
            Axis::X => Island {
                x: x.checked_add(1)?,
                y,
                axis: DipolarAxis::PlusX,
                moment: 1,
            },
            Axis::Y => Island {
                x,
                y: y.checked_add(1)?,
                axis: DipolarAxis::PlusY,
                moment: 1,
            },
        });
    }
    let geometry = Geometry::new(islands, DIPOLAR_D, DIPOLAR_SCALE, DIPOLAR_R2).ok()?;
    let entries = quantize(&geometry).ok()?;
    Table::new(geometry, entries, Calibration::Oracle).ok()
}

/// Whether links `i` and `j` share a vertex.
pub(super) fn share_vertex(lattice: &SquareLattice, i: u32, j: u32) -> Option<bool> {
    let (a, b) = (lattice.link(i)?, lattice.link(j)?);
    Some(
        [a.tail, a.head]
            .iter()
            .any(|v| *v == b.tail || *v == b.head),
    )
}
