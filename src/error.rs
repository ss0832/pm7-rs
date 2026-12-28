// SPDX-License-Identifier: GPL-3.0-or-later

//! What can go wrong, and how it is said.
//!
//! A calculation that did not converge is an error and never a number with a flag beside it.

use std::fmt::{self, Display, Formatter};

/// The outcome of anything in this crate that can fail.
pub type Result<T> = std::result::Result<T, Pm7Error>;

/// Every way a call into this crate can fail.
#[derive(Debug)]
pub enum Pm7Error {
    /// A file could not be read or written.
    Io(std::io::Error),
    /// A line of an input file does not say what it should.
    Parse { line: usize, message: String },
    /// The request contradicts itself, or asks for something that has no meaning.
    InvalidInput(String),
    /// PM7 has no parameters for this atomic number.
    MissingElement(u8),
    /// A parameter that should come with an element or a pair is not in the tables.
    MissingParameter(String),
    /// The request is meaningful and this crate does not do it.
    UnsupportedFeature(String),
    /// A matrix was singular, or an eigenvalue iteration failed.
    LinearAlgebra(String),
    /// The SCF used up its iterations; `error` is the last change of the density.
    ScfNotConverged { iterations: usize, error: f64 },
    /// A linear response did not converge, or broke a symmetry that it has to have.
    ///
    /// Apart from [`Self::ScfNotConverged`] because it fails differently: the response is a linear
    /// fixed point, so an iteration that does not approach it leaves it geometrically, and the last
    /// iterate is not near anything.
    ResponseFailed(String),
    /// The calculation would need more memory than it may use. Found from the size of the system before
    /// anything large is allocated.
    InsufficientMemory {
        needed_mb: u64,
        budget_mb: u64,
        what: &'static str,
    },
}

impl Display for Pm7Error {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        use Pm7Error::*;
        match self {
            Io(cause) => cause.fmt(f),
            InvalidInput(message) => f.write_str(message),
            Parse { line, message } => write!(f, "parse error at line {line}: {message}"),
            MissingElement(z @ 58..=70) => write!(
                f,
                "missing PM7 parameter block for Z={z}: the lanthanides from cerium to ytterbium \
                 exist as 3+ sparkles only. Use the method `pm7-sparkle`"
            ),
            MissingElement(z) => write!(f, "missing PM7 parameter block for Z={z}"),
            MissingParameter(name) => write!(f, "missing PM7 parameter `{name}`"),
            UnsupportedFeature(what) => write!(f, "unsupported PM7 feature: {what}"),
            LinearAlgebra(what) => write!(f, "linear algebra error: {what}"),
            ResponseFailed(what) => write!(f, "linear response failed: {what}"),
            ScfNotConverged { iterations, error } => write!(
                f,
                "PM7 SCF did not converge after {iterations} iterations (error={error:.3e}); a larger max_scf \
                 allows more"
            ),
            InsufficientMemory {
                needed_mb,
                budget_mb,
                what,
            } => write!(
                f,
                "estimated {what} memory ~{needed_mb} MB exceeds the {budget_mb} MB budget; raise \
                 it via Pm7Options::max_memory_mb or the PM7_MEM_BUDGET_MB env var, or reduce the \
                 system size"
            ),
        }
    }
}

impl std::error::Error for Pm7Error {}

impl From<std::io::Error> for Pm7Error {
    fn from(cause: std::io::Error) -> Self {
        Pm7Error::Io(cause)
    }
}
