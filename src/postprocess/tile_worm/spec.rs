//! The option string of `method.py`, and the selected policies built on it.

use std::fmt;

/// The most worm legs a single flip list may hold. The source sizes its
/// buffers from `len`, and a walk needs room for a seed and a repair.
const MIN_LEN: usize = 8;

/// A selected postprocess policy: an id, the research option string, and the
/// declared budget. Versioned apart from any family revision.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Policy {
    /// The policy id.
    pub id: &'static str,
    /// The research option string.
    pub spec: &'static str,
    /// The declared budget in seconds.
    pub budget_seconds: f64,
}

/// Why an option string cannot be used.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SpecError {
    /// The method is not `anneal` or `desc`.
    Method(String),
    /// The key is not an option.
    Key(String),
    /// The value is not a finite number in range for its key.
    Value {
        /// The option key.
        key: String,
        /// The text after `=`.
        value: String,
    },
}

impl fmt::Display for SpecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Method(name) => write!(f, "unknown method {name}"),
            Self::Key(key) => write!(f, "unknown key {key}"),
            Self::Value { key, value } => write!(f, "bad value {value:?} for key {key}"),
        }
    }
}

impl std::error::Error for SpecError {}

/// What the worm does with a read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    /// Metropolis worm anneal on a geometric schedule, then zero-temperature
    /// worm descent for the rest of the budget.
    Anneal,
    /// Zero-temperature worm descent only.
    Descent,
}

/// The parsed option string of `method.py`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TileSpec {
    /// `anneal` or `desc`.
    pub method: Method,
    /// Scale of the schedule start, `ln 2 / (2 w)`.
    pub b0: f64,
    /// Scale of the schedule end, `ln 1000 / (2 w)`.
    pub b1: f64,
    /// The anneal share of a read's budget.
    pub frac: f64,
    /// Add whole tiles as seeds.
    pub tiles: bool,
    /// Add strong pairs as seeds.
    pub pairs: bool,
    /// Copies of each tile seed.
    pub tile_weight: usize,
    /// Probability of crossing a rigid tile.
    pub cross: f64,
    /// Scale of the leg-choice inverse temperature.
    pub guide: f64,
    /// Reads, best first, that share the budget evenly.
    pub reads: usize,
    /// Worms between free-spin sweeps. Zero disables the sweep.
    pub free_every: u64,
    /// The worm cap, in flips.
    pub len: usize,
    /// Flip every spin together with its rigid partner.
    pub pair_walk: bool,
    /// The periodic sweep visits every spin instead of the untiled spins.
    pub sweep_all: bool,
    /// Descend every read first and start from the lowest.
    pub nat48: bool,
}

/// The options before any key applies.
const DEFAULT_SPEC: TileSpec = TileSpec {
    method: Method::Anneal,
    b0: 1.0,
    b1: 1.0,
    frac: 0.8,
    tiles: false,
    pairs: false,
    tile_weight: 1,
    cross: 0.0,
    guide: 1.0,
    reads: 1,
    free_every: 16,
    len: 4096,
    pair_walk: false,
    sweep_all: false,
    nat48: false,
};

impl Default for TileSpec {
    fn default() -> Self {
        DEFAULT_SPEC
    }
}

impl std::str::FromStr for TileSpec {
    type Err = SpecError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

/// Applies a checked value to one option. `None` when the value is out of
/// range for the key.
type Setter = fn(&mut TileSpec, f64) -> Option<()>;

/// The value of an integer option. The source reads an integer option with
/// `int`, which truncates.
fn whole(x: f64) -> Option<u64> {
    let t = x.trunc();
    (t <= f64::from(u32::MAX)).then_some(t as u64)
}

/// The value of an integer option that counts items.
fn count(x: f64) -> Option<usize> {
    usize::try_from(whole(x)?).ok()
}

/// Store `value` in `slot`.
fn set<T>(slot: &mut T, value: T) -> Option<()> {
    *slot = value;
    Some(())
}

/// The setter of every option key.
const SETTERS: [(&str, Setter); 14] = [
    ("b0", |s, x| set(&mut s.b0, x)),
    ("b1", |s, x| set(&mut s.b1, x)),
    ("frac", |s, x| set(&mut s.frac, x)),
    ("tiles", |s, x| set(&mut s.tiles, x != 0.0)),
    ("pairs", |s, x| set(&mut s.pairs, x != 0.0)),
    ("tw", |s, x| set(&mut s.tile_weight, count(x)?)),
    ("cross", |s, x| set(&mut s.cross, x)),
    ("guide", |s, x| set(&mut s.guide, x)),
    ("reads", |s, x| set(&mut s.reads, count(x)?)),
    ("fe", |s, x| set(&mut s.free_every, whole(x)?)),
    ("len", |s, x| {
        s.len = count(x)?;
        (s.len >= MIN_LEN).then_some(())
    }),
    ("pw", |s, x| set(&mut s.pair_walk, x != 0.0)),
    ("sa", |s, x| set(&mut s.sweep_all, x != 0.0)),
    ("nat48", |s, x| set(&mut s.nat48, x != 0.0)),
];

impl TileSpec {
    /// Parse `name:key=value,...` as `method.py` does.
    ///
    /// # Errors
    ///
    /// [`SpecError`] for an unknown method or key, or a value that is not a
    /// finite non-negative number. A `len` below 8 is also a value error.
    pub fn parse(spec: &str) -> Result<Self, SpecError> {
        let (name, rest) = spec.split_once(':').unwrap_or((spec, ""));
        let mut out = DEFAULT_SPEC;
        for item in rest.split(',').filter(|item| !item.is_empty()) {
            out.apply(item)?;
        }
        out.method = match name {
            "anneal" => Method::Anneal,
            "desc" => Method::Descent,
            other => return Err(SpecError::Method(other.to_owned())),
        };
        Ok(out)
    }

    /// Apply one `key=value` item.
    fn apply(&mut self, item: &str) -> Result<(), SpecError> {
        let (key, text) = item.split_once('=').unwrap_or((item, ""));
        let bad = || SpecError::Value {
            key: key.to_owned(),
            value: text.to_owned(),
        };
        let x: f64 = text.parse().map_err(|_| bad())?;
        if !x.is_finite() || x < 0.0 {
            return Err(bad());
        }
        let (_, set) = SETTERS
            .iter()
            .find(|(name, _)| *name == key)
            .ok_or_else(|| SpecError::Key(key.to_owned()))?;
        set(self, x).ok_or_else(bad)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #![proptest_config(ProptestConfig {
            cases: 64,
            failure_persistence: None,
            ..ProptestConfig::default()
        })]

        #[test]
        fn tile_spec_parse_never_panics_on_arbitrary_text(
            spec in "\\PC{0,128}",
        ) {
            let _ = TileSpec::parse(&spec);
        }

        #[test]
        fn tile_spec_parse_accepts_valid_method_and_len(
            use_desc in any::<bool>(),
            len in MIN_LEN..=256usize,
            b0 in 0.0f64..10.0,
            b1 in 0.0f64..10.0,
        ) {
            let method = if use_desc { "desc" } else { "anneal" };
            let text = format!("{method}:len={len},b0={b0:.4},b1={b1:.4}");
            let parsed = TileSpec::parse(&text).expect("valid tile spec");
            prop_assert_eq!(
                parsed.method,
                if use_desc { Method::Descent } else { Method::Anneal }
            );
            prop_assert_eq!(parsed.len, len);
        }
    }

    #[test]
    fn tile_spec_default_and_from_str_match_parse() {
        assert_eq!(TileSpec::default(), DEFAULT_SPEC);
        let parsed: TileSpec = "anneal:len=64,tiles=1".parse().expect("valid spec");
        assert_eq!(parsed, TileSpec::parse("anneal:len=64,tiles=1").unwrap());
    }
}
