// SPDX-License-Identifier: GPL-3.0-or-later

//! k-resolved periodic SCF.
//!
//! # What changes relative to the Γ point
//!
//! At the Γ point the real-space density matrix is the same for every lattice translation, so
//! everything collapses to one matrix and the molecular SCF loop can be reused verbatim (see
//! [`crate::hamiltonian::build_core_periodic`]). With a k-point mesh the translation index
//! survives: the Hamiltonian and the density are held as **real-space blocks** `H(T)`, `P(T)`,
//! the Bloch matrix `H(k) = Σ_T H(T) e^{ik·T}` is diagonalized per k, and the density comes
//! back by `P(T) = Σ_k w_k Re[e^{−ik·T} P(k)]`.
//!
//! Two structural facts keep this manageable:
//!
//! * `H(−T) = H(T)ᵀ` by construction, which makes every `H(k)` Hermitian exactly rather than to
//!   rounding, and makes `P(T)` real.
//! * `H(T)` is real, so `H(−k) = H(k)*`: the two k points have identical eigenvalues and
//!   conjugate eigenvectors. [`crate::pbc::KPointSet`] folds them onto one representative with
//!   double weight, which halves the diagonalizations with no approximation.
//!
//! # Which terms carry the translation index
//!
//! | term | where it lives |
//! |---|---|
//! | one-centre `U`, electron–core `e1b`/`e2a` | `H(0)` |
//! | resonance `β·S` | `H(T)` |
//! | Coulomb `J` | `F(0)` — it contracts the *on-site* density block of each atom, which is `P(0)` |
//! | long-range Coulomb (Ewald) | `F(0)` — built from the Mulliken charges, which are `P(0)` quantities |
//! | exchange `K` | `F(T)` |
//! | long-range exchange tail | `F(T)`, at the nearest image of each residue class; see [`crate::hamiltonian::BvkExchange`] |
//!
//! The density of a k mesh repeats with the Born–von Kármán cell, so the long-range exchange with all the
//! images of one residue class is one lattice sum. It is written at the image where the two atoms are
//! nearest: that is where the exchange acts, and it is what makes the bands between the mesh points
//! independent of the order and the position of the atoms.

use std::collections::HashMap;

use crate::cmatrix::CMatrix;
use crate::error::{Pm7Error, Result};
use crate::hamiltonian::{residue, symmetric_residue};
use crate::linalg::Matrix;
use crate::pbc::{KPoint, KPointSet, Smearing};

/// A set of k points seen from a set of translations, which fall into classes of equal phases.
///
/// The mesh `n₁×n₂×n₃` has `n₁n₂n₃` classes, however many translations there are.
pub(crate) struct Sampling {
    /// One translation of each class.
    pub(crate) classes: Vec<[i32; 3]>,
    pub(crate) class_of: Vec<usize>,
    /// `(cos k·T, sin k·T)` for every point and class.
    pub(crate) phases: Vec<Vec<(f64, f64)>>,
    weights: Vec<f64>,
}

impl Sampling {
    fn new(kpoints: &KPointSet, translations: &[[i32; 3]]) -> Self {
        Self::of(kpoints.points.iter(), translations)
    }

    pub(crate) fn of<'a>(
        points: impl Iterator<Item = &'a KPoint>,
        translations: &[[i32; 3]],
    ) -> Self {
        let points: Vec<&KPoint> = points.collect();
        // After how many lattice vectors every phase is back where it was; none if that takes too many.
        let period = |axis: usize| -> i32 {
            let whole = |x: f64| (x - x.round()).abs() < 1.0e-11;
            (1..=4096)
                .find(|&n| points.iter().all(|k| whole(k.frac[axis] * n as f64)))
                .unwrap_or(i32::MAX)
        };
        let periods = [period(0), period(1), period(2)];
        let mut known: HashMap<[i32; 3], usize> = HashMap::new();
        let mut classes = Vec::new();
        let class_of = translations
            .iter()
            .map(|t| {
                let rest = [0, 1, 2].map(|k| t[k].rem_euclid(periods[k]));
                *known.entry(rest).or_insert_with(|| {
                    classes.push(*t);
                    classes.len() - 1
                })
            })
            .collect();
        let phase = |k: &KPoint, t: &[i32; 3]| {
            let phase = k.phase(*t);
            (phase.cos(), phase.sin())
        };
        Self {
            phases: points
                .iter()
                .map(|k| classes.iter().map(|t| phase(k, t)).collect())
                .collect(),
            weights: points.iter().map(|k| k.weight).collect(),
            classes,
            class_of,
        }
    }
}

/// Real-space matrix blocks indexed by lattice translation.
///
/// The translation list is fixed at construction and closed under negation, so `block(−T)` is
/// always available — which is what lets a pair contribution be written into both `H(T)` and
/// `H(−T)` and keeps every `H(k)` Hermitian.
#[derive(Clone, Debug)]
pub struct BlochBlocks {
    layout: std::sync::Arc<Layout>,
    blocks: Vec<Matrix>,
}

/// What every set of blocks over the same translations shares.
#[derive(Debug)]
struct Layout {
    translations: Vec<[i32; 3]>,
    index: HashMap<[i32; 3], usize>,
}

impl BlochBlocks {
    /// Allocate zero blocks for each translation. The list must contain `[0,0,0]` and be closed
    /// under negation; both are checked, because a violation would silently produce a
    /// non-Hermitian `H(k)`.
    pub fn new(translations: Vec<[i32; 3]>, nao: usize) -> Result<Self> {
        let index: HashMap<[i32; 3], usize> = translations
            .iter()
            .enumerate()
            .map(|(i, t)| (*t, i))
            .collect();
        if !index.contains_key(&[0, 0, 0]) {
            return Err(Pm7Error::InvalidInput(
                "translation set must contain the zero translation".into(),
            ));
        }
        for t in &translations {
            let neg = [-t[0], -t[1], -t[2]];
            if !index.contains_key(&neg) {
                return Err(Pm7Error::InvalidInput(format!(
                    "translation set is not closed under negation: {t:?} present, {neg:?} missing"
                )));
            }
        }
        let layout = Layout {
            translations,
            index,
        };
        Ok(Self::zeros(std::sync::Arc::new(layout), nao))
    }

    fn zeros(layout: std::sync::Arc<Layout>, nao: usize) -> Self {
        let blocks = vec![Matrix::zeros(nao, nao); layout.translations.len()];
        Self { layout, blocks }
    }

    /// Zero blocks of the same size over the same translations.
    pub fn zeros_like(&self) -> Self {
        Self::zeros(self.layout.clone(), self.nao())
    }

    pub fn translations(&self) -> &[[i32; 3]] {
        &self.layout.translations
    }

    pub fn len(&self) -> usize {
        self.blocks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.blocks.is_empty()
    }

    pub fn nao(&self) -> usize {
        self.blocks.first().map(|b| b.rows).unwrap_or(0)
    }

    /// Index of a translation, or `None` when it is outside the set.
    #[inline]
    pub fn position(&self, t: [i32; 3]) -> Option<usize> {
        self.layout.index.get(&t).copied()
    }

    #[inline]
    pub fn block(&self, i: usize) -> &Matrix {
        &self.blocks[i]
    }

    #[inline]
    pub fn block_mut(&mut self, i: usize) -> &mut Matrix {
        &mut self.blocks[i]
    }

    /// The block for translation `t`, or `None` when it is outside the set.
    #[inline]
    pub fn get(&self, t: [i32; 3]) -> Option<&Matrix> {
        self.position(t).map(|i| &self.blocks[i])
    }

    /// The block for translation `t`, folded into the Born–von Kármán residue range of an
    /// `n₁×n₂×n₃` mesh when `t` itself is not stored.
    ///
    /// Under Born–von Kármán boundary conditions `P(T + n_i a_i) = P(T)` exactly, so the fold is
    /// an identity rather than an approximation. It matters because the gradient's pair list can
    /// reach translations the density's block set does not name — the set covers the *core's*
    /// pairs and the residue representatives, and a wider correction cutoff can go further.
    pub fn folded(&self, t: [i32; 3], n: [usize; 3]) -> Option<&Matrix> {
        if let Some(b) = self.get(t) {
            return Some(b);
        }
        let fold = |x, m| symmetric_residue(residue(x, m), m);
        self.get([fold(t[0], n[0]), fold(t[1], n[1]), fold(t[2], n[2])])
    }

    /// The block for translation `t`, panicking if it is not in the set — a caller writing into
    /// a translation the list does not cover is a bug, not a runtime condition.
    #[inline]
    pub fn at_mut(&mut self, t: [i32; 3]) -> &mut Matrix {
        let i = self
            .position(t)
            .unwrap_or_else(|| panic!("translation {t:?} is not in the Bloch block set"));
        &mut self.blocks[i]
    }

    /// Set every element back to zero, reusing the allocation.
    pub fn clear(&mut self) {
        for b in &mut self.blocks {
            for v in b.as_mut_slice() {
                *v = 0.0;
            }
        }
    }

    /// `Σ_T block(T)` — the Γ-point matrix. Useful as a consistency check against the real Γ
    /// path, and as the starting guess.
    pub fn gamma_sum(&self) -> Matrix {
        let mut out = Matrix::zeros(self.nao(), self.nao());
        for b in &self.blocks {
            for (dst, src) in out.as_mut_slice().iter_mut().zip(b.as_slice()) {
                *dst += src;
            }
        }
        out
    }

    /// `M(k) = Σ_T M(T) e^{ik·T}`.
    pub fn at_k(&self, k: &KPoint) -> CMatrix {
        let mut out = CMatrix::zeros(self.nao());
        for (t, block) in self.translations().iter().zip(&self.blocks) {
            let phase = k.phase(*t);
            out.add_phase(block, phase.cos(), phase.sin());
        }
        out
    }

    /// Accumulate `w_k · Re[e^{−ik·T} P(k)]` into every block.
    ///
    /// With time-reversal folding the weight already stands for both `k` and `−k`, and
    /// `P(−k) = P(k)*` makes their sum exactly twice the real part — which is why only the real
    /// part is taken and no separate `−k` pass is needed.
    pub fn accumulate_from_k(&mut self, p_k: &CMatrix, k: &KPoint) {
        for (t, block) in self.layout.translations.iter().zip(&mut self.blocks) {
            let phase = -k.phase(*t);
            let (c, s) = (phase.cos(), phase.sin());
            for (dst, (re, im)) in block
                .as_mut_slice()
                .iter_mut()
                .zip(p_k.re.iter().zip(&p_k.im))
            {
                *dst += k.weight * (c * re - s * im);
            }
        }
    }

    /// [`Self::at_k`] at every point of `sampling`.
    fn at_points(&self, sampling: &Sampling) -> Vec<CMatrix> {
        use rayon::prelude::*;
        // `e^{ik·T}` is the same at every sampled point for all translations of a class.
        let mut of_class = vec![Matrix::zeros(self.nao(), self.nao()); sampling.classes.len()];
        for (block, &class) in self.blocks.iter().zip(&sampling.class_of) {
            for (sum, v) in of_class[class]
                .as_mut_slice()
                .iter_mut()
                .zip(block.as_slice())
            {
                *sum += v;
            }
        }
        sampling
            .phases
            .par_iter()
            .map(|phases| {
                let mut out = CMatrix::zeros(self.nao());
                for (block, &(cos, sin)) in of_class.iter().zip(phases) {
                    out.add_phase(block, cos, sin);
                }
                out
            })
            .collect()
    }

    /// The blocks of `like` that [`Self::accumulate_from_k`] leaves after every point of `sampling`.
    fn from_points(like: &BlochBlocks, sampling: &Sampling, p_k: &[CMatrix]) -> Self {
        use rayon::prelude::*;
        let nao = like.nao();
        let of_class: Vec<Matrix> = (0..sampling.classes.len())
            .into_par_iter()
            .map(|class| {
                let mut block = Matrix::zeros(nao, nao);
                for ((p, phases), weight) in p_k.iter().zip(&sampling.phases).zip(&sampling.weights)
                {
                    let (cos, sin) = phases[class];
                    let (cos, sin) = (weight * cos, weight * sin);
                    let values = block.as_mut_slice().iter_mut();
                    for ((sum, re), im) in values.zip(&p.re).zip(&p.im) {
                        *sum += cos * re + sin * im;
                    }
                }
                block
            })
            .collect();
        Self {
            layout: like.layout.clone(),
            blocks: sampling
                .class_of
                .iter()
                .map(|&class| of_class[class].clone())
                .collect(),
        }
    }

    /// `Σ_T Σ_{μν} a(T)[μν] b(T)[μν]` — the trace that the periodic energy expression needs.
    pub fn frobenius_dot(&self, other: &BlochBlocks) -> f64 {
        self.blocks
            .iter()
            .zip(&other.blocks)
            .map(|(a, b)| a.frobenius_dot(b))
            .sum()
    }

    /// Root-mean-square difference, for SCF convergence testing.
    pub fn rms_diff(&self, other: &BlochBlocks) -> f64 {
        let mut sum = 0.0;
        let mut count = 0usize;
        for (a, b) in self.blocks.iter().zip(&other.blocks) {
            for (x, y) in a.as_slice().iter().zip(b.as_slice()) {
                sum += (x - y) * (x - y);
                count += 1;
            }
        }
        (sum / count.max(1) as f64).sqrt()
    }

    /// Enforce `M(−T) = M(T)ᵀ` by averaging the two, and report how far the input was from it.
    ///
    /// Contributions are written into both `T` and `−T` as they are generated, so the property
    /// should already hold; symmetrizing removes the accumulated rounding and returns the
    /// residual so a caller can assert on it instead of assuming.
    pub fn symmetrize(&mut self) -> f64 {
        let n = self.nao();
        let mut worst = 0.0_f64;
        for i in 0..self.blocks.len() {
            let t = self.translations()[i];
            let neg = [-t[0], -t[1], -t[2]];
            let j = self.position(neg).expect("closed under negation");
            if j < i {
                continue;
            }
            for a in 0..n {
                for b in 0..n {
                    let x = self.blocks[i][(a, b)];
                    let y = self.blocks[j][(b, a)];
                    worst = worst.max((x - y).abs());
                    let mean = 0.5 * (x + y);
                    self.blocks[i][(a, b)] = mean;
                    self.blocks[j][(b, a)] = mean;
                }
            }
        }
        worst
    }
}

/// Occupation numbers and the Fermi level for one SCF iteration.
#[derive(Clone, Debug)]
pub struct Occupations {
    /// `occupations[k][band]`, in `[0, 1]` per spin channel.
    pub occupations: Vec<Vec<f64>>,
    /// Fermi level in eV.
    pub fermi_ev: f64,
    /// Electronic entropy contribution `−TS` in eV (zero without smearing).
    pub entropy_ev: f64,
}

/// Fill `n_electrons` states across a k-point mesh.
///
/// `energies[k]` are the eigenvalues at k point `k`, and `weights[k]` its integration weight.
/// `spin_factor` is 2 for a spin-restricted calculation (each state holds two electrons) and 1
/// for one spin channel of an unrestricted one.
///
/// Without smearing this is a plain aufbau fill, and a metal will simply refuse to converge —
/// which is the honest outcome, not a silently wrong number. With smearing the Fermi level is
/// found by bisection on the total electron count.
///
/// That count rises steadily with `E_F` for Fermi–Dirac and Gaussian broadening. For
/// Methfessel–Paxton of order one and up it does not: the occupation overshoots 1 below the level
/// and undershoots 0 above it, so an insulator has further solutions with the level pinned to a
/// band edge and the occupations off by a percent. The one wanted is the one the monotone Gaussian
/// count leads to, so that level is found first and the Methfessel–Paxton solution nearest to it is
/// taken.
pub fn fill_bands(
    energies: &[Vec<f64>],
    weights: &[f64],
    n_electrons: f64,
    spin_factor: f64,
    smearing: Smearing,
) -> Result<Occupations> {
    if energies.is_empty() {
        return Err(Pm7Error::InvalidInput("no k points to fill".into()));
    }
    let target = n_electrons / spin_factor;

    if matches!(smearing, Smearing::None) {
        // Aufbau: sort every (k, band) state by energy and fill in order.
        let mut states: Vec<(f64, usize, usize)> = Vec::new();
        for (ik, e) in energies.iter().enumerate() {
            for (ib, &v) in e.iter().enumerate() {
                states.push((v, ik, ib));
            }
        }
        states.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        let mut occ: Vec<Vec<f64>> = energies.iter().map(|e| vec![0.0; e.len()]).collect();
        let mut remaining = target;
        // The rounding of the subtractions so far, carried along (Kahan): thousands of small weights
        // would otherwise leave the last level full to only nine digits, which reads as a metal.
        let mut carried = 0.0;
        let mut fermi = states.first().map(|s| s.0).unwrap_or(0.0);
        for (energy, ik, ib) in states {
            let weight = weights[ik];
            // What is left of a level at this scale is rounding of the weights themselves.
            let nothing = 1.0e-6 * weight;
            if remaining <= nothing {
                break;
            }
            fermi = energy;
            if remaining < weight - nothing {
                occ[ik][ib] = remaining / weight;
                remaining = 0.0;
                break;
            }
            occ[ik][ib] = 1.0;
            let subtrahend = weight + carried;
            let next = remaining - subtrahend;
            carried = subtrahend - (remaining - next);
            remaining = next;
        }
        if remaining > 1.0e-8 {
            return Err(Pm7Error::InvalidInput(format!(
                "not enough bands to hold {n_electrons} electrons ({remaining} left over)"
            )));
        }
        return Ok(Occupations {
            occupations: occ,
            fermi_ev: fermi,
            entropy_ev: 0.0,
        });
    }

    let all: Vec<f64> = energies.iter().flatten().copied().collect();
    let lo = all.iter().cloned().fold(f64::INFINITY, f64::min) - 10.0 * smearing.width_ev() - 1.0;
    let hi =
        all.iter().cloned().fold(f64::NEG_INFINITY, f64::max) + 10.0 * smearing.width_ev() + 1.0;
    // A channel with every band full, or none, has no level to look for: the tails of a wide smearing
    // would keep a few electrons back and leave an entropy.
    let room: f64 = energies
        .iter()
        .zip(weights)
        .map(|(e, w)| w * e.len() as f64)
        .sum();
    for (whole, fermi_ev, occupation) in [
        (target >= room - 1.0e-9, hi, 1.0),
        (target <= 1.0e-9, lo, 0.0),
    ] {
        if whole && target <= room + 1.0e-6 {
            return Ok(Occupations {
                occupations: energies.iter().map(|e| vec![occupation; e.len()]).collect(),
                fermi_ev,
                entropy_ev: 0.0,
            });
        }
    }
    let count = |ef: f64, smearing: Smearing| -> f64 {
        energies
            .iter()
            .zip(weights)
            .map(|(e, w)| w * e.iter().map(|&x| occupation(x, ef, smearing)).sum::<f64>())
            .sum()
    };
    // `count(lo) < target ≤ count(hi)` on entry and at every step, whether or not the count is
    // monotone in between, so the limit is a crossing.
    let bisect = |mut lo: f64, mut hi: f64, smearing: Smearing| -> f64 {
        for _ in 0..200 {
            let mid = 0.5 * (lo + hi);
            if count(mid, smearing) < target {
                lo = mid;
            } else {
                hi = mid;
            }
            if (hi - lo).abs() < 1.0e-13 {
                break;
            }
        }
        0.5 * (lo + hi)
    };
    let fermi = match smearing {
        Smearing::MethfesselPaxton { width_ev, order } if order > 0 => {
            let start = bisect(lo, hi, Smearing::Gaussian { width_ev });
            let short = |ef: f64| count(ef, smearing) < target;
            if (count(start, smearing) - target).abs() < 1.0e-12 * target.max(1.0) {
                start
            } else {
                // Step outwards from the Gaussian level to the nearest crossing on either side.
                let step = 0.02 * width_ev;
                let from = short(start);
                (1..)
                    .map(|k| k as f64 * step)
                    .take_while(|d| start - d > lo || start + d < hi)
                    .find_map(|d| {
                        [start - d, start + d]
                            .into_iter()
                            .find(|&ef| short(ef) != from)
                            .map(|ef| {
                                let inner = if ef < start { ef + step } else { ef - step };
                                if from {
                                    bisect(inner, ef, smearing)
                                } else {
                                    bisect(ef, inner, smearing)
                                }
                            })
                    })
                    .unwrap_or_else(|| bisect(lo, hi, smearing))
            }
        }
        _ => bisect(lo, hi, smearing),
    };
    let occupations: Vec<Vec<f64>> = energies
        .iter()
        .map(|e| e.iter().map(|&x| occupation(x, fermi, smearing)).collect())
        .collect();
    let entropy_ev: f64 = energies
        .iter()
        .zip(weights)
        .map(|(e, w)| {
            w * spin_factor
                * e.iter()
                    .map(|&x| entropy_term(x, fermi, smearing))
                    .sum::<f64>()
        })
        .sum();
    Ok(Occupations {
        occupations,
        fermi_ev: fermi,
        entropy_ev,
    })
}

/// Occupation of a state at energy `e` for the given Fermi level and broadening.
pub fn occupation(e: f64, fermi: f64, smearing: Smearing) -> f64 {
    match smearing {
        Smearing::None => {
            if e < fermi {
                1.0
            } else {
                0.0
            }
        }
        Smearing::FermiDirac { width_ev } => {
            let x = (e - fermi) / width_ev;
            // Written to avoid overflow at large |x|.
            if x > 0.0 {
                let z = (-x).exp();
                z / (1.0 + z)
            } else {
                1.0 / (1.0 + x.exp())
            }
        }
        // Gaussian broadening is Methfessel–Paxton of order 0, so one implementation serves
        // both and they cannot drift apart.
        Smearing::Gaussian { width_ev } => methfessel_paxton((e - fermi) / width_ev, 0),
        Smearing::MethfesselPaxton { width_ev, order } => {
            methfessel_paxton((e - fermi) / width_ev, order)
        }
    }
}

/// `∂f/∂ε` of [`occupation`], in eV⁻¹; zero without smearing.
pub(crate) fn occupation_slope(e: f64, fermi: f64, smearing: Smearing) -> f64 {
    match smearing {
        Smearing::None => 0.0,
        Smearing::FermiDirac { width_ev } => {
            let f = occupation(e, fermi, smearing);
            -f * (1.0 - f) / width_ev
        }
        // `d/dx [½ erfc x + Σ A_n H_{2n−1} e^{−x²}] = −Σ_{n≥0} A_n H_{2n} e^{−x²}`.
        Smearing::Gaussian { .. } | Smearing::MethfesselPaxton { .. } => {
            let (width_ev, order) = match smearing {
                Smearing::MethfesselPaxton { width_ev, order } => (width_ev, order),
                _ => (smearing.width_ev(), 0),
            };
            let x = (e - fermi) / width_ev;
            let h = hermite_up_to(2 * order, x);
            let delta: f64 = mp_coefficients(order)
                .iter()
                .enumerate()
                .map(|(n, a)| a * h[2 * n])
                .sum();
            -delta * (-x * x).exp() / width_ev
        }
    }
}

/// Levels closer than this are the same level, as far as telling a gap from none goes. Symmetry-
/// equal levels come out of two diagonalizations about `1e-14` eV apart, and at a loosely converged
/// density perhaps `1e-8`; no material has a gap this small that a step occupation could describe.
const GAP_TOLERANCE_EV: f64 = 1.0e-6;

/// If an unsmeared fill left no gap, the highest occupied and the lowest not fully occupied level.
///
/// The usual sign of a metal: a level only partly filled, or an empty one next to a full one with
/// nothing between them. `None` for a gapped fill.
pub(crate) fn unsmeared_metal(
    occupations: &[Vec<f64>],
    energies: &[Vec<f64>],
) -> Option<(f64, f64)> {
    let mut homo = f64::NEG_INFINITY;
    let mut lumo = f64::INFINITY;
    for (&e, &f) in energies.iter().flatten().zip(occupations.iter().flatten()) {
        if f > 1.0e-9 {
            homo = homo.max(e);
        }
        if f < 1.0 - 1.0e-9 {
            lumo = lumo.min(e);
        }
    }
    (homo.is_finite() && lumo.is_finite() && lumo - homo <= GAP_TOLERANCE_EV)
        .then_some((homo, lumo))
}

/// Physicists' Hermite polynomials `H_0 … H_m` at `x`, from `H_{k+1} = 2x H_k − 2k H_{k−1}`.
fn hermite_up_to(m: usize, x: f64) -> Vec<f64> {
    let mut h = Vec::with_capacity(m + 1);
    h.push(1.0);
    if m == 0 {
        return h;
    }
    h.push(2.0 * x);
    for k in 1..m {
        let next = 2.0 * x * h[k] - 2.0 * (k as f64) * h[k - 1];
        h.push(next);
    }
    h
}

/// `A_n = (−1)ⁿ / (n! 4ⁿ √π)`, the Methfessel–Paxton expansion coefficients.
fn mp_coefficients(order: usize) -> Vec<f64> {
    let mut a = Vec::with_capacity(order + 1);
    let mut value = 1.0 / std::f64::consts::PI.sqrt();
    a.push(value);
    for n in 1..=order {
        value *= -1.0 / (4.0 * n as f64);
        a.push(value);
    }
    a
}

/// Methfessel–Paxton occupation of order `N`:
/// `f_N(x) = ½ erfc(x) + Σ_{n=1..N} A_n H_{2n−1}(x) e^{−x²}`.
///
/// Order 0 is plain Gaussian broadening. Higher orders make the occupation approach a step
/// function faster in the sense that the *integrated* density of states is accurate to higher
/// order in the width — at the price of occupations that can fall slightly outside `[0, 1]`,
/// which is expected and is left unclamped so a caller can see it.
fn methfessel_paxton(x: f64, order: usize) -> f64 {
    let mut f = 0.5 * crate::special::erfc(x);
    if order == 0 {
        return f;
    }
    let gauss = (-x * x).exp();
    let h = hermite_up_to(2 * order, x);
    let a = mp_coefficients(order);
    for n in 1..=order {
        f += a[n] * h[2 * n - 1] * gauss;
    }
    f
}

/// `−TS`-style entropy contribution of one state, in eV (already carrying the sign that makes
/// it lower the free energy).
///
/// For Fermi–Dirac this is the usual `k_BT [f ln f + (1−f) ln(1−f)]`. For Methfessel–Paxton of
/// order `N` (Gaussian being `N = 0`) it is `−½ width · A_N H_{2N}(x) e^{−x²}`, which for `N = 0`
/// reduces to the familiar `−width e^{−x²} / (2√π)`.
fn entropy_term(e: f64, fermi: f64, smearing: Smearing) -> f64 {
    match smearing {
        Smearing::None => 0.0,
        Smearing::FermiDirac { width_ev } => {
            let f = occupation(e, fermi, smearing);
            let s = |x: f64| if x > 1.0e-14 { x * x.ln() } else { 0.0 };
            width_ev * (s(f) + s(1.0 - f))
        }
        Smearing::Gaussian { width_ev } => {
            let x = (e - fermi) / width_ev;
            -0.5 * width_ev * mp_coefficients(0)[0] * (-x * x).exp()
        }
        Smearing::MethfesselPaxton { width_ev, order } => {
            let x = (e - fermi) / width_ev;
            let h = hermite_up_to(2 * order, x);
            let a = mp_coefficients(order);
            -0.5 * width_ev * a[order] * h[2 * order] * (-x * x).exp()
        }
    }
}

/// Bands and weights of a k-point set, in the order [`KPointSet`] stores them.
pub fn kpoint_weights(set: &KPointSet) -> Vec<f64> {
    set.points.iter().map(|p| p.weight).collect()
}

/// The converged state of a k-resolved SCF.
pub struct KScfState {
    /// Real-space total density blocks `P(T)`.
    pub density: BlochBlocks,
    /// Real-space spin-density blocks `Pα(T) − Pβ(T)`, or `None` for a closed shell.
    pub spin_density: Option<BlochBlocks>,
    /// Band energies per k point, ascending.
    pub band_energies: Vec<Vec<f64>>,
    /// Electronic energy per unit cell, in eV.
    pub electronic_ev: f64,
    /// Fermi level in eV; of the α electrons in an unrestricted run.
    pub fermi_ev: f64,
    pub entropy_ev: f64,
    pub iterations: usize,
    pub converged: bool,
    pub density_error: f64,
    pub unrestricted: bool,
    /// Number of k points diagonalized (after time-reversal folding).
    pub n_kpoints: usize,
}

impl KScfState {
    /// `[P^α, P^β]`.
    fn spins(&self) -> [BlochBlocks; 2] {
        let alpha = match &self.spin_density {
            Some(spin) => scale_blocks(&add_blocks(&self.density, spin), 0.5),
            None => scale_blocks(&self.density, 0.5),
        };
        let beta = sub_blocks(&self.density, &alpha);
        [alpha, beta]
    }
}

/// One spin channel's Γ-point orbitals: energies and coefficients.
pub struct GammaOrbitals {
    pub energies: Vec<f64>,
    pub coefficients: Matrix,
    pub energies_beta: Option<Vec<f64>>,
    pub coefficients_beta: Option<Matrix>,
}

/// The Γ-point eigenpair of the **converged** Hamiltonian, for molecular-style orbital reporting.
///
/// This exists because the obvious shortcuts are both wrong. Reporting the pre-SCF Γ solve's
/// coefficients gives eigenvectors of a Hamiltonian built from the *starting* density; pairing
/// them with `band_energies[0]` — the first expanded k point, which on a shifted mesh is not even
/// Γ — describes two different matrices at once. Rebuilding the Fock from the converged density
/// and diagonalizing it costs one Fock build and one diagonalization, which is nothing next to a
/// k-point SCF, and produces an eigenpair that actually belongs together.
///
/// The gap it reports is the **Γ** gap, not a zone-wide one; [`band_structure`] is the k-resolved
/// answer and `fermi_ev` the mesh-wide one. [`crate::scf::OrbitalSource`] labels which is which
/// so a caller cannot mistake them.
pub fn gamma_orbitals(
    molecule: &crate::system::Molecule,
    basis: &crate::basis::Basis,
    params: &crate::params::Pm7Parameters,
    core: &crate::hamiltonian::CoreHamiltonian,
    state: &KScfState,
) -> Result<GammaOrbitals> {
    use crate::linalg::symmetric_eigen;

    match &state.spin_density {
        None => {
            let half = scale_blocks(&state.density, 0.5);
            let fock = crate::fock::build_fock_spin_bloch(
                molecule,
                basis,
                params,
                core,
                &state.density,
                &half,
            )?;
            let (energies, coefficients) = symmetric_eigen(&fock.gamma_sum())?;
            Ok(GammaOrbitals {
                energies,
                coefficients,
                energies_beta: None,
                coefficients_beta: None,
            })
        }
        Some(spin) => {
            let alpha = scale_blocks(&add_blocks(&state.density, spin), 0.5);
            let beta = scale_blocks(&sub_blocks(&state.density, spin), 0.5);
            let fa = crate::fock::build_fock_spin_bloch(
                molecule,
                basis,
                params,
                core,
                &state.density,
                &alpha,
            )?;
            let fb = crate::fock::build_fock_spin_bloch(
                molecule,
                basis,
                params,
                core,
                &state.density,
                &beta,
            )?;
            let (energies, coefficients) = symmetric_eigen(&fa.gamma_sum())?;
            let (eb, cb) = symmetric_eigen(&fb.gamma_sum())?;
            Ok(GammaOrbitals {
                energies,
                coefficients,
                energies_beta: Some(eb),
                coefficients_beta: Some(cb),
            })
        }
    }
}

/// Diagonalize `F(k)` at every k, fill the bands, and rebuild the real-space density.
///
/// `spin_factor` is 2 for a spin-restricted run and 1 for one channel of an unrestricted one.
///
/// `per_k` adds a Hermitian operator to `H(k)`, one matrix per k point in the order of
/// `kpoints.points`. Only the Berry-phase finite field passes anything: its electric-enthalpy
/// term couples **neighbouring** k points, so it is a `k`-dependent operator that is not a Bloch
/// sum of any `H(T)` and cannot live where every other term does. `None` is the ordinary path.
#[allow(clippy::type_complexity)]
fn density_from_fock_with(
    fock: &BlochBlocks,
    kpoints: &KPointSet,
    sampling: &Sampling,
    n_electrons: f64,
    spin_factor: f64,
    smearing: Smearing,
    per_k: Option<&[CMatrix]>,
) -> Result<(BlochBlocks, Vec<Vec<f64>>, Occupations)> {
    use rayon::prelude::*;
    if let Some(terms) = per_k {
        if terms.len() != kpoints.points.len() {
            return Err(Pm7Error::InvalidInput(format!(
                "the per-k operator has {} matrices against {} k points",
                terms.len(),
                kpoints.points.len()
            )));
        }
    }
    // The k points are independent; diagonalizing them in parallel and collecting in order
    // keeps the result independent of the thread count.
    let solved: Vec<(Vec<f64>, CMatrix)> = fock
        .at_points(sampling)
        .into_par_iter()
        .enumerate()
        .map(|(index, mut hk)| {
            if let Some(terms) = per_k {
                let extra = &terms[index];
                for i in 0..hk.n {
                    for j in 0..hk.n {
                        let (ar, ai) = hk.get(i, j);
                        let (br, bi) = extra.get(i, j);
                        hk.set(i, j, ar + br, ai + bi);
                    }
                }
            }
            hk.hermitian_eigen()
        })
        .collect::<Result<Vec<_>>>()?;
    let energies: Vec<Vec<f64>> = solved.iter().map(|(e, _)| e.clone()).collect();
    let weights = kpoint_weights(kpoints);
    let occ = fill_bands(&energies, &weights, n_electrons, spin_factor, smearing)?;

    let p_k: Vec<CMatrix> = solved
        .par_iter()
        .zip(&occ.occupations)
        .map(|((_, c), occupations)| c.weighted_density(occupations, spin_factor))
        .collect();
    let mut density = BlochBlocks::from_points(fock, sampling, &p_k);
    density.symmetrize();
    Ok((density, energies, occ))
}

/// Total number of electrons represented by a real-space density's `T = 0` block.
pub fn electron_count(density: &BlochBlocks) -> f64 {
    let zero = density.position([0, 0, 0]).expect("zero translation");
    let block = density.block(zero);
    (0..block.rows).map(|i| block[(i, i)]).sum()
}

/// The density residual split into the three channels that fail for different reasons.
///
/// One RMS number cannot tell a mixing problem from a preconditioning one, or either from a fill
/// that is flipping an occupation. These can:
///
/// * `charge` is the per-atom Mulliken residual `r_A = Σ_{μ∈A} R(0)[μμ]`. It is the **only** part
///   the long-range Ewald term couples to — that term reaches the Fock matrix through the Mulliken
///   charges of `P(0)` and nothing else — so it is the only channel that can slosh, and the only
///   one a Kerker preconditioner could act on.
/// * `onsite` is the `T = 0` block with each atom's diagonal trace projected out: on-site
///   polarization and intra-cell bond order.
/// * `intercell` is the worst `T ≠ 0` block, the bond-order tail between cells.
///
/// # What this measured, and what it ruled out
///
/// `docs/performance.md` diagnosed the periodic SCF's slow cases as charge sloshing and prescribed
/// Kerker. On the case that actually stalls here — zinc-blende ZnS on a 3×3×3 mesh — that is not
/// what is happening. At iteration 200 of 200:
///
/// ```text
/// dP 2.739e-7   charge 5.300e-9   onsite 4.636e-6   intercell 3.605e-6   fractional 0
/// ```
///
/// The charge channel has fallen nine orders and is the **best** converged of the three. What is
/// stuck is bond order, creeping down 0.07 % per iteration — a spectral radius near 0.9993. The
/// occupations are integral at every iteration and the gap is 6.4 eV, so it is not an occupation
/// flip either, and Fermi smearing at 0.02 and 0.05 eV converges the same cell in 27 and 19
/// iterations to the same energy to 2e-11 eV.
///
/// So Kerker would precondition a channel that is already converged. The tool that measures the
/// stuck one is the commutator `[F(k), P(k)]`, and wiring that in needs the mixing scheme reworked
/// first: the loop mixes in *real space*, so the density a Fock was built from is not a projector
/// at any k, and CDIIS's (Fock, error) pairing has nothing consistent to stand on. Attempted and
/// backed out rather than shipped — it turned a monotone creep into an oscillation.
#[derive(Clone, Copy, Debug, Default)]
pub struct ResidualChannels {
    pub charge: f64,
    pub onsite: f64,
    pub intercell: f64,
}

/// Decompose `new − old` into [`ResidualChannels`].
pub fn residual_channels(
    old: &BlochBlocks,
    new: &BlochBlocks,
    basis: &crate::basis::Basis,
) -> ResidualChannels {
    let mut out = ResidualChannels::default();
    let home = old.position([0, 0, 0]);
    for (i, (a, b)) in old.blocks.iter().zip(&new.blocks).enumerate() {
        if Some(i) == home {
            let mut diagonal = vec![0.0; basis.atom_offset.len()];
            for (atom, slot) in diagonal.iter_mut().enumerate() {
                let start = basis.atom_offset[atom];
                for orbital in 0..basis.atom_norb[atom] {
                    let mu = start + orbital;
                    *slot += b[(mu, mu)] - a[(mu, mu)];
                }
            }
            out.charge = diagonal.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            let mut sum = 0.0;
            for (atom, &trace) in diagonal.iter().enumerate() {
                let start = basis.atom_offset[atom];
                let n = basis.atom_norb[atom];
                let mean = if n > 0 { trace / n as f64 } else { 0.0 };
                for orbital in 0..n {
                    let mu = start + orbital;
                    for nu in 0..a.cols {
                        let d = b[(mu, nu)] - a[(mu, nu)] - if mu == nu { mean } else { 0.0 };
                        sum += d * d;
                    }
                }
            }
            out.onsite = sum.sqrt();
        } else {
            let mut sum = 0.0;
            for (x, y) in a.as_slice().iter().zip(b.as_slice()) {
                sum += (y - x) * (y - x);
            }
            out.intercell = out.intercell.max(sum.sqrt());
        }
    }
    out
}

/// Periodic electronic energy per unit cell, `½ Σ_T Σ_{μν} P(T)[μν] (H(T) + F(T))[μν]`.
pub fn electronic_energy(density: &BlochBlocks, core: &BlochBlocks, fock: &BlochBlocks) -> f64 {
    0.5 * (density.frobenius_dot(core) + density.frobenius_dot(fock))
}

/// Spin-resolved periodic electronic energy,
/// `½ Σ_T [ P_tot(T)·H(T) + Σ_σ P^σ(T)·F^σ(T) ]`.
pub fn electronic_energy_spin(
    p_tot: &BlochBlocks,
    p_alpha: &BlochBlocks,
    p_beta: &BlochBlocks,
    core: &BlochBlocks,
    f_alpha: &BlochBlocks,
    f_beta: &BlochBlocks,
) -> f64 {
    0.5 * (p_tot.frobenius_dot(core)
        + p_alpha.frobenius_dot(f_alpha)
        + p_beta.frobenius_dot(f_beta))
}

/// Add two block sets elementwise into a fresh one.
pub fn add_blocks(a: &BlochBlocks, b: &BlochBlocks) -> BlochBlocks {
    let mut out = a.clone();
    for i in 0..out.len() {
        let src = b.block(i).as_slice();
        for (dst, s) in out.block_mut(i).as_mut_slice().iter_mut().zip(src) {
            *dst += s;
        }
    }
    out
}

/// Subtract `b` from `a` elementwise into a fresh set.
pub fn sub_blocks(a: &BlochBlocks, b: &BlochBlocks) -> BlochBlocks {
    let mut out = a.clone();
    for i in 0..out.len() {
        let src = b.block(i).as_slice();
        for (dst, s) in out.block_mut(i).as_mut_slice().iter_mut().zip(src) {
            *dst -= s;
        }
    }
    out
}

/// Linear mix `(1 − w)·old + w·new`.
pub fn mix_blocks(old: &BlochBlocks, new: &BlochBlocks, w: f64) -> BlochBlocks {
    let mut out = old.clone();
    for i in 0..out.len() {
        let src = new.block(i).as_slice();
        for (dst, s) in out.block_mut(i).as_mut_slice().iter_mut().zip(src) {
            *dst = (1.0 - w) * *dst + w * s;
        }
    }
    out
}

/// Pulay (Anderson) mixing of the real-space density blocks.
///
/// Plain linear damping does not converge the k-point SCF for a covalent solid: silicon stalls
/// at a density error of `3e-4` even after 200 iterations, and gets *worse* as the mesh is
/// refined, because each added k point adds another slowly-decaying mode. Pulay mixing on the
/// density residual `R_i = P_out(i) − P_in(i)` fixes that without needing a commutator error
/// vector per k point — the residual is already the natural error measure for a fixed-point
/// iteration on the density.
///
/// The next input is `Σ_i c_i (P_in(i) + β R_i)` with `c` minimizing `|Σ c_i R_i|²` subject to
/// `Σ c_i = 1`.
pub struct DensityMixer {
    /// One entry per iteration, each with the density of every spin that is mixed.
    inputs: Vec<Vec<BlochBlocks>>,
    residuals: Vec<Vec<BlochBlocks>>,
    /// `products[i][j]`, the inner product of residuals `i` and `j ≤ i`.
    products: Vec<Vec<f64>>,
    /// How much of the residual to fold in alongside the extrapolation.
    beta: f64,
    /// Longest history kept. Too long and the least-squares system goes singular.
    depth: usize,
    /// Smallest residual norm seen since the last restart, used to detect a history that has
    /// stopped helping.
    best: f64,
    /// Consecutive iterations without improvement.
    stalled: usize,
}

impl DensityMixer {
    pub fn new(beta: f64, depth: usize) -> Self {
        Self {
            inputs: Vec::new(),
            residuals: Vec::new(),
            products: Vec::new(),
            beta,
            depth: depth.max(1),
            best: f64::INFINITY,
            stalled: 0,
        }
    }

    /// Feed one iteration's input and output densities, and get the next input.
    pub fn next(&mut self, input: &BlochBlocks, output: &BlochBlocks) -> BlochBlocks {
        self.next_spins(&[input], &[output])
            .pop()
            .expect("one density in, one out")
    }

    /// [`Self::next`] for the densities of both spins at once, with one set of weights.
    ///
    /// The Coulomb term ties the two together, so weights chosen for each on its own put together a
    /// charge that belongs to neither, and an ordinary open-shell cell stalls or crawls.
    pub(crate) fn next_spins(
        &mut self,
        input: &[&BlochBlocks],
        output: &[&BlochBlocks],
    ) -> Vec<BlochBlocks> {
        let damped = |beta: f64| -> Vec<BlochBlocks> {
            input
                .iter()
                .zip(output)
                .map(|(i, o)| mix_blocks(i, o, beta))
                .collect()
        };
        let residual: Vec<BlochBlocks> = input
            .iter()
            .zip(output)
            .map(|(i, o)| sub_blocks(o, i))
            .collect();
        let norm = overlap(&residual, &residual).sqrt();
        // A history whose vectors have gone nearly linearly dependent extrapolates into noise
        // and the residual stops falling. Restarting costs a few iterations and is far better
        // than stalling just short of the tolerance, which is what happens without this.
        //
        // The 5 % threshold is deliberately kept. Relaxing it to "any new minimum is progress"
        // was tried, on the reasoning that a stiff iteration converging at 0.993 per step is
        // making progress and should not have its history wiped every six iterations. It does
        // help the stiff cases -- ZnS at 4x4x4 went from 135 iterations to 37 -- but it breaks
        // the *wandering* ones, where the residual keeps touching new minima while the energy is
        // still moving by 1e-3 eV, so the counter never fires and the run never recovers. ZnS at
        // 2x2x2 and 6x6x6 both converge with this threshold and both fail without it.
        //
        // What actually caused the fixed-rate creep is below, in `pulay_coefficients` and in the
        // pruning: the history was being rejected for being *small* rather than dependent, and
        // one rejection dropped the mixer to plain damping for the rest of the run. With those
        // fixed this threshold is doing the job it was written for.
        if norm < self.best * 0.95 {
            self.best = norm;
            self.stalled = 0;
        } else {
            self.stalled += 1;
            if self.stalled >= 6 {
                self.inputs.clear();
                self.residuals.clear();
                self.products.clear();
                self.best = norm;
                self.stalled = 0;
            }
        }
        self.inputs.push(input.iter().map(|&b| b.clone()).collect());
        self.residuals.push(residual);
        let last = self.residuals.last().expect("just pushed");
        let with_last = self.residuals.iter().map(|r| overlap(last, r)).collect();
        self.products.push(with_last);
        if self.inputs.len() > self.depth {
            self.forget(1);
        }
        let n = self.residuals.len();
        if n == 1 {
            // Nothing to extrapolate from yet: a plain damped step.
            return damped(self.beta);
        }
        // **Drop the oldest vector and retry rather than giving up on the whole history.** A
        // rejected solve means the *oldest* vectors have gone nearly dependent with the newest,
        // and the newest are the ones worth keeping. Falling straight back to a damped step, as
        // this did through v0.2.2, throws away a history that is still perfectly usable at depth
        // three or four -- and because the history then keeps growing, the next iteration is
        // rejected too, so one bad solve degraded the mixer to plain damping for the rest of the
        // run. That is the other half of the fixed-rate creep.
        let mut first = 0usize;
        let coefficients = loop {
            if n - first < 2 {
                break None;
            }
            if let Some(c) = pulay_coefficients(&self.products, first) {
                break Some(c);
            }
            first += 1;
        };
        let Some(c) = coefficients else {
            return damped(self.beta);
        };
        // Whatever prefix was dropped is dropped for good; keeping it would have the next
        // iteration re-derive the same rejection.
        if first > 0 {
            self.forget(first);
        }
        (0..input.len())
            .map(|spin| {
                let mut out = input[spin].zeros_like();
                for ((inputs, residuals), &ci) in self.inputs.iter().zip(&self.residuals).zip(&c) {
                    for b in 0..out.len() {
                        let was = inputs[spin].block(b).as_slice();
                        let change = residuals[spin].block(b).as_slice();
                        for ((dst, w), r) in out
                            .block_mut(b)
                            .as_mut_slice()
                            .iter_mut()
                            .zip(was)
                            .zip(change)
                        {
                            *dst += ci * (w + self.beta * r);
                        }
                    }
                }
                out
            })
            .collect()
    }

    /// Drop the oldest `count` iterations.
    fn forget(&mut self, count: usize) {
        self.inputs.drain(..count);
        self.residuals.drain(..count);
        self.products.drain(..count);
        for row in &mut self.products {
            row.drain(..count);
        }
    }

    /// Drop the history, e.g. after a step that made things worse.
    pub fn reset(&mut self) {
        self.inputs.clear();
        self.residuals.clear();
        self.products.clear();
        self.best = f64::INFINITY;
        self.stalled = 0;
    }
}

/// The inner product of two sets of spin densities.
fn overlap(a: &[BlochBlocks], b: &[BlochBlocks]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x.frobenius_dot(y)).sum()
}

/// A larger coefficient is the noise of a dependent history. Smaller ones up to here are real: a density
/// that can turn at almost no cost moves a small part in ten thousand of its way per iteration, and the
/// extrapolation is what takes it there.
const LARGEST_COEFFICIENT: f64 = 1.0e5;

/// Solve the Pulay least-squares problem `min |Σ c_i R_i|²` with `Σ c_i = 1`.
///
/// Returns `None` when the bordered system is singular or the coefficients come out
/// unreasonably large, which is the signal that the history has gone linearly dependent and the
/// caller should fall back to a damped step.
///
/// `products[i][j]` with `j ≤ i` is `⟨R_i|R_j⟩`; the residuals before `first` are left out.
fn pulay_coefficients(products: &[Vec<f64>], first: usize) -> Option<Vec<f64>> {
    let n = products.len() - first;
    let product = |i: usize, j: usize| products[first + i.max(j)][first + i.min(j)];
    // **Scale the Gram matrix to a unit diagonal.** Its raw entries are `<r_i, r_j>`, which
    // shrink like the residual squared -- by the time the SCF is at 1e-12 they are around 1e-24,
    // and `solve_linear`'s pivot guard is an *absolute* test. So a perfectly well-conditioned
    // history was being rejected for being small rather than for being dependent, `next` fell
    // back to a plain damped step, and the run crept to the iteration limit at a fixed rate.
    //
    // `docs/performance.md` records this exact fix being made for the molecular CDIIS ("the `B`
    // matrix is now scaled to a unit diagonal so its pivot guard is a relative test"); the
    // periodic mixer never received it. With the scaling the test measures conditioning, which
    // is what it was always meant to measure.
    let diagonal: Vec<f64> = (0..n).map(|i| product(i, i)).collect();
    if diagonal.iter().any(|d| !d.is_finite() || *d <= 0.0) {
        return None;
    }
    let scale: Vec<f64> = diagonal.iter().map(|d| d.sqrt()).collect();
    let smallest = scale.iter().copied().fold(f64::INFINITY, f64::min);

    let mut a = crate::linalg::Matrix::zeros(n + 1, n + 1);
    for i in 0..n {
        for j in 0..n {
            a[(i, j)] = product(i, j) / (scale[i] * scale[j]);
        }
        // In the scaled unknowns `c_i |R_i|` the constraint is `sum (c_i |R_i|) / |R_i| = 1`. Leaving
        // the border at one asks for the sum of the scaled ones instead, whose solution favours
        // the old, large residuals and is not the smallest combination.
        let border = -smallest / scale[i];
        a[(i, n)] = border;
        a[(n, i)] = border;
    }
    a[(n, n)] = 0.0;
    let mut b = vec![0.0; n + 1];
    b[n] = -1.0;
    let solution = crate::linalg::solve_linear(&a, &b).ok()?;
    // Undo the scaling: the constraint is `sum c_i = 1` on the *unscaled* coefficients.
    let mut c: Vec<f64> = (0..n).map(|i| solution[i] / scale[i]).collect();
    let total: f64 = c.iter().sum();
    if !total.is_finite() || total.abs() < 1.0e-12 {
        return None;
    }
    for v in c.iter_mut() {
        *v /= total;
    }
    if c.iter()
        .any(|v| !v.is_finite() || v.abs() > LARGEST_COEFFICIENT)
    {
        return None;
    }
    Some(c)
}

/// Scale every block by `s`.
pub fn scale_blocks(blocks: &BlochBlocks, s: f64) -> BlochBlocks {
    let mut out = blocks.clone();
    for i in 0..out.len() {
        for v in out.block_mut(i).as_mut_slice() {
            *v *= s;
        }
    }
    out
}

/// Run the k-resolved SCF to convergence.
///
/// Restricted and unrestricted are handled by the same loop: RHF is the special case
/// `Pα = Pβ = ½P`, and the only branch is whether the two spin channels get their own Fock and
/// their own filling. The multiplicity fixes how many electrons each spin has, so each is filled to
/// **its own Fermi level**; [`KScfState::fermi_ev`] is that of the α electrons.
#[allow(clippy::too_many_arguments)]
pub fn run_kpoint_scf(
    molecule: &crate::system::Molecule,
    basis: &crate::basis::Basis,
    params: &crate::params::Pm7Parameters,
    core: &crate::hamiltonian::CoreHamiltonian,
    kpoints: &KPointSet,
    n_alpha: usize,
    n_beta: usize,
    options: &crate::scf::Pm7Options,
) -> Result<KScfState> {
    run_kpoint_scf_with_terms(
        molecule, basis, params, core, kpoints, n_alpha, n_beta, options, None,
    )
}

/// [`run_kpoint_scf_with_terms`] of a cell that is not magnetic, started from a solution on the same mesh, which
/// it then stays with.
#[allow(clippy::too_many_arguments)]
pub(crate) fn follow_kpoint_scf(
    molecule: &crate::system::Molecule,
    basis: &crate::basis::Basis,
    params: &crate::params::Pm7Parameters,
    core: &crate::hamiltonian::CoreHamiltonian,
    kpoints: &KPointSet,
    n_occ: usize,
    options: &crate::scf::Pm7Options,
    per_k: &[CMatrix],
    from: &KScfState,
) -> Result<KScfState> {
    let complaints = Complaints::default();
    let start = Start::State(from);
    let (state, _) = run_kpoint_scf_once(
        molecule,
        basis,
        params,
        core,
        kpoints,
        n_occ,
        n_occ,
        options,
        Some(per_k),
        start,
        &complaints,
    )?;
    Ok(state)
}

/// [`run_kpoint_scf`], with an optional Hermitian operator added to `H(k)` at every k point.
///
/// One matrix per point of `kpoints`, in order. Only the Berry-phase finite field uses this: its
/// electric-enthalpy term couples **neighbouring** k points, so it is a `k`-dependent operator
/// that is not a Bloch sum of any `H(T)` and cannot live where every other term does. The operator
/// is held fixed across the SCF and updated by an outer loop; see [`crate::pbc::finite_field`].
///
/// `None` is the ordinary path and is bit-identical to not having the parameter.
///
/// # Several starts
///
/// The iteration takes one path to one solution, and there may be lower ones, or it may stop on the way.
/// So a run without smearing and an open shell that is no metal are solved from other densities as well,
/// that of the Γ point and those of wide smearings, and the lowest result is kept: zinc-blende GaSb on a
/// 2x2x2 mesh otherwise ends 1.8 eV above its insulating solution, and an atom in a box several eV above
/// the free atom. Without smearing the energy of the lowest is then followed down directly, as a function
/// of the orbitals (`src/descent.rs`), from a density pushed off all symmetry. That finishes what the
/// iteration did not, and leaves a stationary solution that is no minimum. The iteration has to confirm
/// the result to the same tolerance as any other.
///
/// A metal with a smearing keeps the solution that the guess leads to.
///
/// If the unsmeared run still does not converge, or its filling differs from one k point to another, this
/// goes down a ladder of Fermi widths and keeps the first that converges, or the lower result; the
/// fallback reports itself on stderr. [`crate::scf::Pm7Options::initial_density`] replaces all of these
/// starts.
///
/// The ladder is here because an unsmeared aufbau fill does not merely converge slowly on a hard cell --
/// it can converge to a solution that **breaks the crystal's symmetry**. Zinc-blende ZnS at a
/// 4x4x4 mesh is the case that found it. Its zone-centre valence triplet, which cubic Td requires
/// to be threefold degenerate, comes out as
///
/// ```text
/// unsmeared   -7.68230600  -7.40549900  -7.40549900     split by 0.28 eV
/// smeared     -7.35428100  -7.35428100  -7.35428100     degenerate
/// ```
///
/// and the splitting wanders with the mesh (1.15 eV at 2x2x2, 0.016 eV at 6x6x6) rather than
/// converging away. Everything downstream inherits it: the dynamical matrix then fails
/// `R D R^T = D` by more than its own norm, and the triply degenerate optical phonon splits into a
/// singlet and a doublet. Diamond, GaAs and CdS are exactly symmetric on the same tests.
///
/// The gap is 6.4 eV, so smearing cannot change an occupation *in the converged solution* -- the
/// entropy term is zero and the answer is the unsmeared one. What it changes is the path: the
/// aufbau fill is discontinuous in the band energies, and on the way to convergence it makes hard
/// choices between states that are momentarily near-degenerate, which is what locks in the broken
/// solution. This is the standard remedy and the standard reason for it.
///
/// The entropy is checked rather than assumed. A cell that genuinely needs the smearing -- a metal
/// -- keeps a non-zero `entropy_ev`, and that is reported instead of being passed off as a
/// zero-temperature answer.
#[allow(clippy::too_many_arguments)]
pub fn run_kpoint_scf_with_terms(
    molecule: &crate::system::Molecule,
    basis: &crate::basis::Basis,
    params: &crate::params::Pm7Parameters,
    core: &crate::hamiltonian::CoreHamiltonian,
    kpoints: &KPointSet,
    n_alpha: usize,
    n_beta: usize,
    options: &crate::scf::Pm7Options,
    per_k: Option<&[CMatrix]>,
) -> Result<KScfState> {
    let complaints = Complaints::default();
    let quiet = std::env::var_os("PM7_QUIET").is_some();
    let state = solve_on_the_mesh(
        molecule,
        basis,
        params,
        core,
        kpoints,
        n_alpha,
        n_beta,
        options,
        per_k,
        &complaints,
        quiet,
    )?;
    if !state.converged && !quiet {
        // The runs that were only starts for another one failed in silence.
        let about = |(error, _): &&(u64, String)| *error == state.density_error.to_bits();
        if let Some((_, text)) = complaints.borrow().iter().rev().find(about) {
            eprintln!("{text}");
        }
    }
    Ok(state)
}

/// What each unconverged run has to say, with the bits of its error to know it by.
type Complaints = std::cell::RefCell<Vec<(u64, String)>>;

#[allow(clippy::too_many_arguments)]
fn solve_on_the_mesh(
    molecule: &crate::system::Molecule,
    basis: &crate::basis::Basis,
    params: &crate::params::Pm7Parameters,
    core: &crate::hamiltonian::CoreHamiltonian,
    kpoints: &KPointSet,
    n_alpha: usize,
    n_beta: usize,
    options: &crate::scf::Pm7Options,
    per_k: Option<&[CMatrix]>,
    complaints: &Complaints,
    quiet: bool,
) -> Result<KScfState> {
    let run = |options: &crate::scf::Pm7Options, start: Start| {
        run_kpoint_scf_once(
            molecule, basis, params, core, kpoints, n_alpha, n_beta, options, per_k, start,
            complaints,
        )
    };
    // A caller's own density says which solution is wanted: no other start is tried.
    let given = (options.initial_density.is_some() || options.initial_spin_density.is_some())
        .then(|| {
            crate::scf::initial_spin_densities(molecule, basis, params, n_alpha, n_beta, options)
        })
        .transpose()?;
    let with = |smearing: Smearing| -> Option<crate::scf::Pm7Options> {
        let mut changed = options.clone();
        let mut pbc = changed.pbc_for(molecule)?;
        pbc.smearing = smearing;
        changed.pbc = Some(pbc);
        Some(changed)
    };
    // Per cell, up to what does not depend on the density: enough to tell which solution is lower.
    let free_energy = |state: &KScfState| {
        state.electronic_ev + electrons_and_cores(core, basis, &state.density) + state.entropy_ev
    };
    let smearing = options
        .pbc_for(molecule)
        .map_or(Smearing::None, |p| p.smearing);

    if let Some(density) = &given {
        return Ok(run(options, Start::Cell(density))?.0);
    }
    // The one case that is kept although a lower solution may exist, see `Case`: say so.
    let warn_of_a_gap_below = |state: &KScfState| {
        let insulator = with(Smearing::None).and_then(|mut whole| {
            whole.max_scf = whole.max_scf.min(UNSMEARED_ITERATIONS);
            run(&whole, Start::Guess).ok()
        });
        if let Some((other, its_fill)) = insulator {
            let below = free_energy(state) - free_energy(&other);
            if other.converged && !its_fill.gapless && !its_fill.uneven && below > LOWER_SOLUTION_EV
            {
                eprintln!(
                    "pm7-rs: bands cross the Fermi level in this solution, and one with a gap lies \
                     {below:.3} eV lower. The smearing keeps the solution with the symmetry of the \
                     lattice, and a slightly different geometry may end in the other one. Leave the \
                     smearing out to get the lower one. Set PM7_QUIET to silence this."
                );
            }
        }
    };
    let case = Case {
        open_shell: n_alpha != n_beta,
        unsmeared: matches!(smearing, Smearing::None),
        in_a_field: per_k.is_some(),
    };
    let mut found = Found {
        best: run(options, Start::Guess)?,
        converged: None,
        energy: &free_energy,
    };
    let (converged, fill) = (found.best.0.converged, found.best.1);
    let wide = |width_ev: f64| {
        let start = with(match smearing {
            Smearing::None | Smearing::FermiDirac { .. } => Smearing::FermiDirac { width_ev },
            _ => Smearing::Gaussian { width_ev },
        })?;
        let (state, _) = run(&start, Start::Guess).ok()?;
        state.converged.then_some(state)
    };
    let capped = |max_scf: usize| {
        let mut short = options.clone();
        short.max_scf = short.max_scf.min(max_scf);
        short
    };
    // The filling of a run that did not end is that of its last step, which may be anything. The first step
    // fills the bands of the guess.
    let may_be_a_metal = !case.unsmeared && !case.in_a_field && (fill.metallic || !converged);
    let first = may_be_a_metal
        .then(|| run(&capped(1), Start::Guess))
        .transpose()?;
    let a_metal = first
        .as_ref()
        .is_some_and(|(_, at_first)| fill.metallic || at_first.metallic);
    // A run that takes long can lose the symmetry of the lattice to rounding and end without it.
    let lost = |state: &KScfState| {
        first
            .as_ref()
            .is_some_and(|(guess, _)| !keeps_the_symmetry_of(guess, state))
    };
    let astray = converged && lost(&found.best.0);
    if !astray && !case.needs_another_start(converged, fill) {
        if !case.in_a_field && case.may_have_stayed_uneven(fill) {
            // An insulator whose bands crossed on the way can have stayed so, volts too high (AlAs at
            // 3x3x3, by 5.5 eV). A wider smearing does not commit itself on the way, and it has the symmetry
            // of the lattice too.
            if smearing.width_ev() < WIDE_SMEARING_EV {
                if let Some(from) = wide(WIDE_SMEARING_EV) {
                    let next = run(options, Start::State(&from))?;
                    if next.0.converged && !lost(&next.0) {
                        found.keep_the_lower(next);
                    }
                }
            }
            let (state, fill) = found.answer(quiet);
            if fill.uneven && !quiet {
                warn_of_a_gap_below(&state);
            }
            return Ok(state);
        }
        return Ok(found.best.0);
    }

    // A metal whose run did not end goes on from where it stopped, or from the density of a wider
    // smearing. Both have the symmetry of the lattice as the guess has. The first that ends is taken: which
    // solution is lowest is not the question there, see `Case::needs_another_start`.
    //
    // One that did end, with the symmetry, but without a level that is partly filled may be a semiconductor whose
    // bands were filled in the wrong order (GaSb at 2x2x2, by 1.8 eV), or a metal on a coarse mesh. It is compared with
    // the other solutions that have the symmetry, and those without it are left out.
    let symmetric = a_metal && converged && !astray;
    if a_metal && !symmetric {
        // It has to be a metal still, what stopped halfway need not have been one, and to have the
        // symmetry of the lattice still. Without a level that is partly filled the bands can be filled in the
        // wrong order, volts too high.
        let ended = |(state, fill): &(KScfState, Filling)| {
            state.converged && fill.metallic && fill.partial && !lost(state)
        };
        // Next to a geometry where a solution ends, the iteration is held where it was: the density
        // still changes least there, and the mixing looks for the least change. What is left of the change
        // after a few steps without mixing points along the way out, and a longer step takes it. A run
        // that is held for long loses the symmetry of the lattice to rounding, so all of them are short.
        let one_step = capped(1);
        let mut here = run(&capped(HELD_AFTER), Start::Guess)?.0;
        let mut before = here.spins();
        for _ in 0..STEPS_WITHOUT_MIXING {
            before = here.spins();
            here = run(&one_step, Start::State(&here))?.0;
        }
        let after = here.spins();
        for stride in [3.0, 10.0, 30.0, 100.0, 300.0] {
            let further = |k: usize| {
                let change = sub_blocks(&after[k], &before[k]);
                add_blocks(&after[k], &scale_blocks(&change, stride))
            };
            let start = Start::Blocks(&[further(0), further(1)]);
            let next = run(&capped(UNSMEARED_ITERATIONS), start)?;
            if ended(&next) {
                return Ok(next.0);
            }
            found.keep_the_lower(next);
        }
        for width_ev in WIDE_SMEARINGS_EV {
            if smearing.width_ev() < width_ev {
                if let Some(from) = wide(width_ev) {
                    let next = run(options, Start::State(&from))?;
                    if ended(&next) {
                        return Ok(next.0);
                    }
                    found.keep_the_lower(next);
                }
            }
        }
    }

    // The guess is spherical at every atom, and an open shell can converge to occupations that differ
    // from one k point to the next instead of pointing the same way everywhere, volts above the ground
    // state of a molecule in a box. The Γ-point SCF has a direct minimization behind it and settles
    // on one direction, so its density is a second place to start from.
    // Without smearing a closed shell needs it as well: whole occupations taken in the wrong order on
    // the way can stay so, with the same number of electrons at every k point and nothing to show for it.
    // Rutile stops 0.7 eV too high that way. The one-point mesh at Γ is the Γ-point SCF, which also looks
    // at the curvature of what it finds.
    let at_gamma = (!case.in_a_field)
        .then(|| gamma_density(molecule, params, options))
        .flatten();
    if let Some(density) = &at_gamma {
        let (mut second, mut its_fill) = run(options, Start::Cell(density))?;
        // Where the unpaired electron can turn at almost no cost the last digits take hundreds of
        // iterations. With a smearing there is nothing else to finish them.
        for _ in 0..if case.unsmeared { 0 } else { CONTINUATIONS } {
            if second.converged || !found.would_keep(&second) {
                break;
            }
            let spent = second.iterations;
            (second, its_fill) = run(options, Start::State(&second))?;
            second.iterations += spent;
        }
        if !(symmetric && lost(&second)) {
            found.keep_the_lower((second, its_fill));
        }
    }
    let mut patience = options.clone();
    patience.max_scf = patience.max_scf.min(UNSMEARED_ITERATIONS);
    if !case.unsmeared {
        // Whole occupations, whose energy is an upper bound for the free energy, and a wider smearing.
        if let Some(whole) = with(Smearing::None).filter(|_| case.open_shell) {
            let from = solve_on_the_mesh(
                molecule, basis, params, core, kpoints, n_alpha, n_beta, &whole, per_k, complaints,
                true,
            );
            if let Some(from) = from.ok().filter(|from| from.converged) {
                found.keep_the_lower(run(options, Start::State(&from))?);
            }
        }
        for width_ev in WIDE_SMEARINGS_EV {
            if smearing.width_ev() < width_ev && (case.open_shell || width_ev == WIDE_SMEARING_EV) {
                if let Some(from) = wide(width_ev) {
                    let next = run(options, Start::State(&from))?;
                    if !(symmetric && lost(&next.0)) {
                        found.keep_the_lower(next);
                    }
                }
            }
        }
        return Ok(found.answer(quiet).0);
    }
    // The density of a wide smearing does not commit itself on the way.
    if !is_gamma_alone(kpoints) && !case.in_a_field {
        for width_ev in WIDE_SMEARINGS_EV {
            if case.open_shell || width_ev == WIDE_SMEARING_EV {
                if let Some(from) = wide(width_ev) {
                    found.keep_the_lower(run(&patience, Start::State(&from))?);
                }
            }
        }
    }
    // What is lowest may not have converged: the energy can be so flat along some rotation of the
    // orbitals that the iteration takes thousands of steps. Or its bands may be filled unevenly although
    // the electrons would fill the same number at every k point. Or it is no minimum: every start has the
    // symmetry of the crystal, and what is stationary with it can lie 0.1 eV above what is lowest, which
    // the rounding of a coordinate then finds or misses. Following the energy down from a density that is
    // pushed off all symmetry, with the same filling at every k point, ends all three, and the iteration
    // has the last word on where it ends. An unfinished run that is unevenly filled may be the lowest all
    // the same, and is finished with the filling it has.
    if !case.in_a_field && !is_gamma_alone(kpoints) {
        let from = &found.best.0;
        let mut ways = vec![Bands::SameEverywhere];
        if !from.converged && found.best.1.uneven {
            ways.push(Bands::AsTheyAre);
        }
        let known = if from.converged {
            free_energy(from)
        } else {
            f64::NAN
        };
        let ends: Vec<_> = ways
            .into_iter()
            .filter_map(|bands| {
                let (density, energy) = follow_down(
                    molecule, basis, params, core, kpoints, n_alpha, n_beta, options, from, bands,
                    known,
                )
                .ok()?;
                // For less than that the symmetry is worth more than the energy.
                if energy > known - LOWER_SOLUTION_EV {
                    return None;
                }
                run(&patience, Start::Blocks(&density)).ok()
            })
            .collect();
        let spent = from.iterations;
        for (mut state, fill) in ends {
            if state.converged {
                state.iterations += spent;
                found.keep_the_lower((state, fill));
            }
        }
    }
    // Last, a ladder of Fermi widths.
    if !found.best.0.converged || found.best.1.uneven {
        // Widest first: a wide window is the one most likely to converge, and each rung narrows the
        // approximation. The ladder stops at the first success rather than walking to the end,
        // because a converged wide run says nothing a converged narrow one does not.
        for width_ev in [WIDE_SMEARING_EV, 0.10, 0.05, 0.02, 0.01] {
            let rung = with(Smearing::FermiDirac { width_ev });
            let Some(rung) = rung.and_then(|o| run(&o, Start::Guess).ok()) else {
                continue;
            };
            // **A rung that converges is not automatically an answer.** Only a solution whose entropy
            // vanishes has every state fully occupied or empty, and only then is the smeared result
            // *identical* to the zero-temperature one the caller asked for -- the smearing having
            // changed the path and not the result. That is the whole justification for substituting
            // it silently, so it is checked rather than assumed.
            //
            // The check is not academic. On ZnS at a 4x4x4 mesh the 0.20 eV rung converges in 20
            // iterations with a *non-zero* entropy, and its zone-centre triplet is split by 1.19 eV;
            // the 0.10 eV rung converges to the symmetric solution with zero entropy. Accepting the
            // first rung that merely converged would have returned a free energy dressed as an energy,
            // and a broken spectrum with it.
            if !rung.0.converged || rung.0.entropy_ev.abs() > 1.0e-9 {
                continue;
            }
            if !found.would_keep(&rung.0) {
                found.keep_the_lower(rung);
                continue;
            }
            let (before, after) = (&found.best.0, &rung.0);
            if !before.converged && !quiet {
                eprintln!(
                    "pm7-rs: the unsmeared k-point SCF stopped at {:.3e} after {} iterations; a Fermi \
                     smearing of {width_ev} eV converged it in {} iterations, with zero entropy -- every \
                     state is fully occupied or empty, so this is the zero-temperature answer and the \
                     smearing changed the path rather than the result. An unsmeared aufbau fill is \
                     discontinuous in the band energies and can settle into a symmetry-broken \
                     solution; that is what this avoids. Pass --smearing to choose the width yourself.",
                    before.density_error, before.iterations, after.iterations
                );
            }
            found.keep_the_lower(rung);
            break;
        }
    }
    let (first, fill) = found.answer(quiet);
    if first.converged {
        if (fill.gapless || fill.uneven) && !quiet {
            eprintln!(
                "pm7-rs: {}, and there is no smearing. The energy is that of one way of filling the \
                 levels, which another run or a slightly different geometry may fill differently. Use a \
                 Fermi smearing of 0.05-0.2 eV for a metal: `smearing={{\"kind\": \"fermi\", \
                 \"width_ev\": 0.1}}` in Python, `--smearing fermi 0.0037` (Hartree) on the command line. \
                 Set PM7_QUIET to silence this.",
                if fill.uneven {
                    "the bands of this cell cross the Fermi level on this k mesh"
                } else {
                    "this cell has no band gap on this k mesh"
                }
            );
        }
        return Ok(first);
    }

    Ok(first)
}
/// Whether points of the mesh that have the same bands in the field of spherical atoms have the same bands still.
///
/// The density of the guess has the whole symmetry of the lattice, whatever that is, and so do its bands: the
/// points that a symmetry takes into each other are those that agree there.
fn keeps_the_symmetry_of(guess: &KScfState, state: &KScfState) -> bool {
    let apart = |a: &[f64], b: &[f64]| {
        a.iter()
            .zip(b)
            .fold(0.0_f64, |most, (x, y)| most.max((x - y).abs()))
    };
    let (then, now) = (&guess.band_energies, &state.band_energies);
    (0..then.len()).all(|i| {
        // The first of its kind stands for all of them.
        (0..i)
            .find(|&j| apart(&then[i], &then[j]) < 1.0e-7)
            .is_none_or(|j| apart(&now[i], &now[j]) < 1.0e-3)
    })
}

/// How much lower, in eV, a solution without the symmetry of the crystal, or an unfinished run, has to be
/// to count as another one.
const LOWER_SOLUTION_EV: f64 = 1.0e-3;

/// How often a run from the Γ-point density that has not converged yet is continued.
const CONTINUATIONS: usize = 4;

/// How many steps are taken without mixing to find the way that a run of a metal was going.
const STEPS_WITHOUT_MIXING: usize = 3;

/// Iterations after which a run of a metal that has not ended is one that is held.
const HELD_AFTER: usize = 40;

/// Iterations of an unsmeared run that only provides a start for a smeared one, and of a metal's run from beyond
/// where it was held.
const UNSMEARED_ITERATIONS: usize = 80;

/// What decides where else a k-point SCF starts from.
#[derive(Clone, Copy)]
struct Case {
    open_shell: bool,
    unsmeared: bool,
    /// An electric enthalpy is minimized. Its solutions are not compared, and it has one start.
    in_a_field: bool,
}

impl Case {
    /// Whether the solution from the guess may not be the one to report.
    ///
    /// Not without a smearing, where a lower one may exist whatever this one looks like. With one, a metal is
    /// left at the solution that has the symmetry of the lattice: it is what a smearing is asked for. Below it
    /// there are others that gave that up, and with it the degeneracies of every phonon, so many that which of
    /// them a run finds changes with the last digit of a coordinate. An open shell that is no metal, a radical
    /// in a box, is the other way round: the symmetric solution shares its electron out among levels of one
    /// atom. And whole occupations that differ between k points are a mistake of the filling.
    fn needs_another_start(self, converged: bool, fill: Filling) -> bool {
        !self.in_a_field && (self.unsmeared || !converged || self.is_doubtful(fill))
            || self.in_a_field && self.unsmeared && !converged
    }

    fn is_doubtful(self, fill: Filling) -> bool {
        if self.open_shell {
            !fill.metallic
        } else {
            fill.uneven && !fill.partial
        }
    }

    /// Whether a solution with the symmetry of the lattice may be that of an insulator filled in the wrong order.
    ///
    /// An open shell has levels that are partly filled when it is a metal, or a mesh too coarse to show them.
    fn may_have_stayed_uneven(self, fill: Filling) -> bool {
        fill.uneven && !(self.open_shell && fill.partial)
    }
}

/// The lowest solution so far.
struct Found<'a> {
    best: (KScfState, Filling),
    /// The lowest that converged, when `best` has not.
    converged: Option<(KScfState, Filling)>,
    energy: &'a dyn Fn(&KScfState) -> f64,
}

impl Found<'_> {
    /// Whether `other` is the better one to go on from. A run that is nearly there but has not converged is,
    /// if it is lower: it may yet be finished.
    fn would_keep(&self, other: &KScfState) -> bool {
        let nearly = |state: &KScfState| state.density_error < 1.0e-4;
        let below = (self.energy)(&self.best.0) - (self.energy)(other);
        match (self.best.0.converged, other.converged) {
            (true, true) => below > 1.0e-6,
            (true, false) => nearly(other) && below > LOWER_SOLUTION_EV,
            (false, true) => !nearly(&self.best.0) || below > -LOWER_SOLUTION_EV,
            (false, false) => match (nearly(&self.best.0), nearly(other)) {
                (true, true) => below > LOWER_SOLUTION_EV,
                (false, false) => other.density_error < self.best.0.density_error,
                (_, other_is_nearly) => other_is_nearly,
            },
        }
    }

    fn keep_the_lower(&mut self, other: (KScfState, Filling)) {
        let passed_over = if self.would_keep(&other.0) {
            std::mem::replace(&mut self.best, other)
        } else {
            other
        };
        let lowest =
            |held: &(KScfState, Filling)| (self.energy)(&passed_over.0) < (self.energy)(&held.0);
        if passed_over.0.converged && self.converged.as_ref().is_none_or(lowest) {
            self.converged = Some(passed_over);
        }
    }

    /// The solution to report: the lowest that converged. That a lower one was not finished is said.
    fn answer(self, quiet: bool) -> (KScfState, Filling) {
        let Some(converged) = self.converged.filter(|_| !self.best.0.converged) else {
            return self.best;
        };
        let below = (self.energy)(&converged.0) - (self.energy)(&self.best.0);
        if !quiet && self.best.0.density_error < 1.0e-4 && below > LOWER_SOLUTION_EV {
            eprintln!(
                "pm7-rs: a k-point SCF from another start stopped at {:.3e} on the way to a solution \
                 {below:.3} eV lower than the one reported, which converged. Set PM7_QUIET to silence \
                 this.",
                self.best.0.density_error
            );
        }
        converged
    }
}

/// How many bands [`follow_down`] fills at each k point.
#[derive(Clone, Copy)]
enum Bands {
    SameEverywhere,
    /// As many as lie below the Fermi level of the state it starts from.
    AsTheyAre,
}

/// `[P^α, P^β]` of the lowest energy that following it down from near `state` reaches, with a fixed number
/// of `bands` filled at every k point, and that energy. `known` is that of `state` if it is a solution.
#[allow(clippy::too_many_arguments)]
fn follow_down(
    molecule: &crate::system::Molecule,
    basis: &crate::basis::Basis,
    params: &crate::params::Pm7Parameters,
    core: &crate::hamiltonian::CoreHamiltonian,
    kpoints: &KPointSet,
    n_alpha: usize,
    n_beta: usize,
    options: &crate::scf::Pm7Options,
    state: &KScfState,
    bands: Bands,
    known: f64,
) -> Result<([BlochBlocks; 2], f64)> {
    let core_bloch = core.bloch.as_ref().ok_or_else(|| {
        Pm7Error::InvalidInput("k-point SCF needs the translation-resolved core".into())
    })?;
    // One block per k point, of both spins in turn where they differ.
    let spins = if state.unrestricted { 2 } else { 1 };
    let sampling = Sampling::new(kpoints, core_bloch.translations());
    let of_k = |blocks: &BlochBlocks| -> Vec<Matrix> {
        let blocks = blocks.at_points(&sampling);
        blocks.iter().map(CMatrix::as_real).collect()
    };
    let energy = |[alpha, beta]: &[BlochBlocks; 2]| -> Result<(f64, Vec<Matrix>)> {
        let total = add_blocks(alpha, beta);
        let fock = |p: &BlochBlocks| {
            crate::fock::build_fock_spin_bloch(molecule, basis, params, core, &total, p)
        };
        let f_alpha = fock(alpha)?;
        let f_beta = if spins == 2 {
            fock(beta)?
        } else {
            f_alpha.clone()
        };
        let electronic = electronic_energy_spin(&total, alpha, beta, core_bloch, &f_alpha, &f_beta);
        let mut focks = of_k(&f_alpha);
        if spins == 2 {
            focks.extend(of_k(&f_beta));
        }
        Ok((electronic + electrons_and_cores(core, basis, &total), focks))
    };
    let from_projectors = |projectors: &[Matrix]| -> [BlochBlocks; 2] {
        let mut of_spin = projectors.chunks(kpoints.points.len()).map(|of_k| {
            let p_k: Vec<CMatrix> = of_k.iter().map(CMatrix::from_real).collect();
            let mut p = BlochBlocks::from_points(core_bloch, &sampling, &p_k);
            p.symmetrize();
            p
        });
        let alpha = of_spin.next().expect("one spin at least");
        let beta = of_spin.next().unwrap_or_else(|| alpha.clone());
        [alpha, beta]
    };
    let mut focks = energy(&state.spins())?.1;
    // A trace over a real block is twice that over the complex one, and a restricted block is both spins.
    let weight = |k: &KPoint| k.weight / spins as f64;
    let weights: Vec<f64> = (0..spins)
        .flat_map(|_| kpoints.points.iter().map(weight))
        .collect();
    let electrons = &[n_alpha, n_beta][..spins];
    let points = kpoints.points.len();
    // Twice the bands of the complex blocks.
    let filled: Vec<usize> = match bands {
        Bands::SameEverywhere => electrons
            .iter()
            .flat_map(|&n| vec![2 * n; points])
            .collect(),
        Bands::AsTheyAre => {
            let levels = focks
                .iter()
                .map(|f| {
                    Ok(crate::linalg::symmetric_eigen(f)?
                        .0
                        .into_iter()
                        .step_by(2)
                        .collect())
                })
                .collect::<Result<Vec<Vec<f64>>>>()?;
            let of_k = kpoint_weights(kpoints);
            let mut filled = Vec::with_capacity(levels.len());
            for (levels, &n) in levels.chunks(points).zip(electrons) {
                let occupied =
                    fill_bands(levels, &of_k, n as f64, 1.0, Smearing::None)?.occupations;
                for bands in occupied {
                    if bands.iter().any(|f| f.fract() > 1.0e-6) {
                        return Err(Pm7Error::InvalidInput("a level is partly filled".into()));
                    }
                    filled.push(2 * bands.iter().filter(|&&f| f > 0.5).count());
                }
            }
            filled
        }
    };
    for (block, fock) in focks.iter_mut().enumerate() {
        push_off_symmetry(fock, block / points);
    }
    let (projectors, reached) = crate::descent::minimize_on_a_mesh(
        &|projectors| energy(&from_projectors(&projectors)),
        &weights,
        &focks,
        &filled,
        known,
        options.max_scf,
    )?;
    Ok((from_projectors(&projectors), reached))
}

/// Adds a potential of up to 0.3 eV within the cell that has no symmetry at all to the real form of a Bloch
/// matrix: the same at every k point, always the same, and another one for the second spin.
fn push_off_symmetry(fock: &mut Matrix, spin: usize) {
    let n = fock.rows / 2;
    for i in 0..n {
        for j in 0..=i {
            // The digits of a sine far behind the point, a usual source of numbers without a pattern.
            let seed = (7919 * i + 104_729 * j + 1_299_709 * spin + 13) as f64;
            let push = 0.3 * (seed.sin() * 43_758.545_3).fract();
            for at in [0, n] {
                fock[(at + i, at + j)] += push;
                if i != j {
                    fock[(at + j, at + i)] += push;
                }
            }
        }
    }
}

/// The energy of the electrons of a cell in the potential of all cores of the lattice, which the electronic
/// energy leaves out.
fn electrons_and_cores(
    core: &crate::hamiltonian::CoreHamiltonian,
    basis: &crate::basis::Basis,
    density: &BlochBlocks,
) -> f64 {
    let zero = density.position([0, 0, 0]).expect("zero translation");
    core.ewald.as_ref().map_or(0.0, |ewald| {
        let charges = ewald.charges(basis, density.block(zero));
        crate::scf::lattice_energy(ewald, &charges).half_z_v
    })
}

/// What a k-point SCF begins with.
#[derive(Clone, Copy)]
enum Start<'a> {
    /// MOPAC's smeared atomic density.
    Guess,
    /// Another solution on the same mesh.
    State(&'a KScfState),
    /// `[P^α, P^β]` with the density between cells.
    Blocks(&'a [BlochBlocks; 2]),
    /// `[P^α, P^β]` of one cell.
    Cell(&'a [Matrix; 2]),
}

fn is_gamma_alone(kpoints: &KPointSet) -> bool {
    kpoints
        .points
        .iter()
        .all(|k| k.frac.iter().all(|x| x.abs() < 1.0e-12))
}

/// The density of the same cell at the Γ point, where that SCF converges.
fn gamma_density(
    molecule: &crate::system::Molecule,
    params: &crate::params::Pm7Parameters,
    options: &crate::scf::Pm7Options,
) -> Option<[Matrix; 2]> {
    let mut at_gamma = options.clone();
    let mut pbc = at_gamma.pbc_for(molecule)?;
    pbc.kmesh = crate::pbc::KMesh::Gamma;
    pbc.smearing = Smearing::None;
    at_gamma.pbc = Some(pbc);
    let found = crate::scf::run_pm7_or_minimize(molecule, params, &at_gamma)
        .and_then(|found| crate::stability::settle(molecule, params, &at_gamma, found))
        .ok()?;
    let half = |sign: f64| {
        let mut p = found.density.clone();
        for v in p.as_mut_slice() {
            *v *= 0.5;
        }
        if let Some(spin) = &found.spin_density {
            for (v, s) in p.as_mut_slice().iter_mut().zip(spin.as_slice()) {
                *v += sign * 0.5 * s;
            }
        }
        p
    };
    Some([half(1.0), half(-1.0)])
}

/// The smearing (eV) whose path to a solution is taken when a narrower one, or none, went wrong.
const WIDE_SMEARING_EV: f64 = 0.20;

/// The widths an open shell starts from. The wider one decides between the levels of an atom last of all.
const WIDE_SMEARINGS_EV: [f64; 2] = [WIDE_SMEARING_EV, 0.50];

/// What the filling of a k-point solution says about it.
#[derive(Clone, Copy, Debug, Default)]
struct Filling {
    /// The last filled and the first empty level coincide.
    gapless: bool,
    /// Some k points hold more electrons than others: bands cross the Fermi level.
    uneven: bool,
    /// By more than a twentieth of an electron, which narrow bands of a radical in a box do not do.
    metallic: bool,
    /// Some level is partly filled, beyond the tail a smearing gives the levels near a gap.
    partial: bool,
}

impl Filling {
    fn of(occupations: &[Vec<f64>], energies: &[Vec<f64>]) -> Self {
        Self {
            gapless: unsmeared_metal(occupations, energies).is_some(),
            uneven: spread(occupations) > 1.0e-6,
            metallic: spread(occupations) > 0.05,
            partial: occupations.iter().flatten().any(|&f| f > 0.01 && f < 0.99),
        }
    }

    fn or(self, other: Self) -> Self {
        Self {
            gapless: self.gapless || other.gapless,
            uneven: self.uneven || other.uneven,
            metallic: self.metallic || other.metallic,
            partial: self.partial || other.partial,
        }
    }
}

/// Do some k points hold more electrons than others?
pub(crate) fn unevenly_filled<'a>(occupations: impl IntoIterator<Item = &'a Vec<f64>>) -> bool {
    spread(occupations) > 1.0e-6
}

/// How many electrons some k point holds more than another.
fn spread<'a>(occupations: impl IntoIterator<Item = &'a Vec<f64>>) -> f64 {
    let (mut least, mut most) = (f64::INFINITY, f64::NEG_INFINITY);
    for bands in occupations {
        let held: f64 = bands.iter().sum();
        least = least.min(held);
        most = most.max(held);
    }
    most - least
}

#[allow(clippy::too_many_arguments)]
fn run_kpoint_scf_once(
    molecule: &crate::system::Molecule,
    basis: &crate::basis::Basis,
    params: &crate::params::Pm7Parameters,
    core: &crate::hamiltonian::CoreHamiltonian,
    kpoints: &KPointSet,
    n_alpha: usize,
    n_beta: usize,
    options: &crate::scf::Pm7Options,
    per_k: Option<&[CMatrix]>,
    start: Start,
    complaints: &Complaints,
) -> Result<(KScfState, Filling)> {
    let core_bloch = core.bloch.as_ref().ok_or_else(|| {
        Pm7Error::InvalidInput("k-point SCF needs the translation-resolved core".into())
    })?;
    let pbc = options
        .pbc_for(molecule)
        .ok_or_else(|| Pm7Error::InvalidInput("k-point SCF needs a periodic cell".into()))?;
    let translations = core_bloch.translations().to_vec();
    let unrestricted =
        n_alpha != n_beta || options.reference == crate::scf::ScfReference::Unrestricted;

    // Initial guess: MOPAC's smeared atomic density on the T = 0 block and nothing between
    // cells. Starting with `P(T) = P(0)` for every T would be the Γ-point guess, which for a
    // small cell is a *worse* starting point than no inter-cell density at all.
    let n_electrons = (n_alpha + n_beta) as f64;
    let sad = crate::scf::sad_density(molecule, basis, params, n_electrons)?;
    let sampling = Sampling::new(kpoints, &translations);
    let mut p_alpha = core_bloch.zeros_like();
    let mut p_beta = core_bloch.zeros_like();
    if let Start::Cell([alpha, beta]) = start {
        // At the Γ point alone every cell repeats this one, `P(T) = P(0)`. On a mesh nothing is known
        // about the density between cells.
        let gamma_only = is_gamma_alone(kpoints);
        for t in &translations {
            if gamma_only || *t == [0, 0, 0] {
                *p_alpha.at_mut(*t) = alpha.clone();
                *p_beta.at_mut(*t) = beta.clone();
            }
        }
    } else if let Start::State(state) = start {
        [p_alpha, p_beta] = state.spins();
    } else if let Start::Blocks([alpha, beta]) = start {
        (p_alpha, p_beta) = (alpha.clone(), beta.clone());
    } else {
        let scale = if unrestricted {
            (
                n_alpha as f64 / n_electrons.max(1.0),
                n_beta as f64 / n_electrons.max(1.0),
            )
        } else {
            (0.5, 0.5)
        };
        let za = p_alpha.at_mut([0, 0, 0]);
        for (dst, src) in za.as_mut_slice().iter_mut().zip(sad.as_slice()) {
            *dst = scale.0 * src;
        }
        let zb = p_beta.at_mut([0, 0, 0]);
        for (dst, src) in zb.as_mut_slice().iter_mut().zip(sad.as_slice()) {
            *dst = scale.1 * src;
        }
    }

    let mut energies_alpha: Vec<Vec<f64>> = Vec::new();
    let mut fermi_ev = 0.0;
    let mut entropy_ev = 0.0;
    let mut converged = false;
    let mut density_error = f64::INFINITY;
    let mut iterations = 0usize;
    // Pulay mixing on the density residual. Plain damping does not converge a covalent solid
    // here — silicon stalls at 3e-4 and degrades as the mesh is refined.
    let mut mixer = DensityMixer::new(0.7, 12);
    // Per-iteration trace to stderr, the k-point twin of the molecular one in `scf.rs`, and
    // hoisted out of the loop for the same reason. It reports the residual **by channel** and the
    // fractional-occupation count, because a stalled periodic SCF has three distinct causes and
    // one RMS number distinguishes none of them. See [`ResidualChannels`].
    let trace = std::env::var_os("PM7_SCF_TRACE").is_some();
    let mut previous_energy = f64::NAN;
    let mut last_channels = ResidualChannels::default();
    let mut last_energy_step = f64::NAN;
    let mut last_fractional = 0usize;
    let mut fill = Filling::default();

    for iteration in 1..=options.max_scf {
        iterations = iteration;
        let p_tot = add_blocks(&p_alpha, &p_beta);
        let f_alpha =
            crate::fock::build_fock_spin_bloch(molecule, basis, params, core, &p_tot, &p_alpha)?;
        let (new_alpha, e_alpha, occ_alpha) = density_from_fock_with(
            &f_alpha,
            kpoints,
            &sampling,
            n_alpha as f64,
            1.0,
            pbc.smearing,
            per_k,
        )?;
        // The β Fock is needed only to fill that channel; the reported energy is rebuilt at the
        // converged density after the loop, so nothing here has to survive the iteration.
        let (new_beta, occ_beta) = if unrestricted {
            let f_beta =
                crate::fock::build_fock_spin_bloch(molecule, basis, params, core, &p_tot, &p_beta)?;
            let (nb, e_beta, ob) = density_from_fock_with(
                &f_beta,
                kpoints,
                &sampling,
                n_beta as f64,
                1.0,
                pbc.smearing,
                per_k,
            )?;
            fill = Filling::of(&ob.occupations, &e_beta);
            (nb, ob)
        } else {
            fill = Filling::default();
            (new_alpha.clone(), occ_alpha.clone())
        };
        fill = fill.or(Filling::of(&occ_alpha.occupations, &e_alpha));

        let new_tot = add_blocks(&new_alpha, &new_beta);
        // Each spin as well as their sum: a spin density can still be moving when the charge
        // density has settled. For a closed shell the sum is the largest of the three.
        density_error = crate::math::worst(
            new_tot.rms_diff(&p_tot),
            crate::math::worst(new_alpha.rms_diff(&p_alpha), new_beta.rms_diff(&p_beta)),
        );
        energies_alpha = e_alpha;
        fermi_ev = occ_alpha.fermi_ev;
        // Each channel was filled on its own (`spin_factor` 1), so both count; in a restricted run
        // the β one is a copy of the α.
        entropy_ev = occ_alpha.entropy_ev + occ_beta.entropy_ev;

        // The diagnosis is collected whether or not it is printed, because it is what the failure
        // message needs and re-running a 200-iteration stall to find out is not a diagnosis.
        last_channels = residual_channels(&p_tot, &new_tot, basis);
        last_fractional = occ_alpha
            .occupations
            .iter()
            .flatten()
            .filter(|&&f| f > 1.0e-9 && f < 1.0 - 1.0e-9)
            .count();
        let e_elec = electronic_energy(&p_tot, core_bloch, &f_alpha);
        last_energy_step = (e_elec - previous_energy).abs();
        previous_energy = e_elec;
        if trace {
            eprintln!(
                "pm7-rs kscf {iteration:4}  dP {density_error:.6e}  dE {last_energy_step:.3e}  \
                 charge {:.3e}  onsite {:.3e}  intercell {:.3e}  \
                 E_F {fermi_ev:10.6}  fractional {last_fractional}",
                last_channels.charge, last_channels.onsite, last_channels.intercell
            );
        }

        // A run that stops here is reported at the density its Fock matrix gives, whether or not that is
        // the same: no filling of any orbitals leads to a mixed one, and its energy can lie below all of
        // them, so that no solution would look as low as a run that never arrived at one.
        converged = density_error < options.p_tol;
        if converged || iteration == options.max_scf {
            p_alpha = new_alpha;
            p_beta = new_beta;
            break;
        }
        if unrestricted {
            let next = mixer.next_spins(&[&p_alpha, &p_beta], &[&new_alpha, &new_beta]);
            let [alpha, beta] = <[BlochBlocks; 2]>::try_from(next).expect("two spins");
            (p_alpha, p_beta) = (alpha, beta);
        } else {
            p_alpha = mixer.next(&p_alpha, &new_alpha);
            p_beta = p_alpha.clone();
        }
    }

    if !converged {
        // "did not converge (error=2.739e-7)" says nothing a user can act on. The channel
        // decomposition does: it names which of the three failure modes this is, and each has a
        // different remedy. Printed here rather than folded into `Pm7Error::ScfNotConverged`,
        // whose shape is shared with the molecular path.
        let ResidualChannels {
            charge,
            onsite,
            intercell,
        } = last_channels;
        let culprit = if last_fractional > 0 {
            "fractional occupations: states are partly filled, so the fill is deciding an \
             occupation that the k mesh cannot resolve. Add a Fermi smearing of 0.05 eV (`--smearing \
             fermi 0.0018`, in Hartree) or a width suited to the band width -- for a metal that is not a workaround but the definition"
        } else if charge > onsite.max(intercell) {
            "the Mulliken charge channel, which is long-wavelength charge transfer between atoms \
             -- the mode a denser k mesh and a smaller mixing weight help with"
        } else {
            "the bond-order channels, not the charge channel. Density mixing accelerates this \
             poorly; a Fermi smearing of 0.02-0.05 eV usually converges the same cell in a tenth \
             of the iterations and, across a gap, to the same energy"
        };
        let text = format!(
            "pm7-rs: the k-point SCF stopped at {density_error:.3e} after {iterations} \
             iterations, against p_tol {:.1e}. The last energy step was {last_energy_step:.3e} eV, \
             and the residual splits as charge {charge:.3e}, on-site {onsite:.3e}, inter-cell \
             {intercell:.3e}, with {last_fractional} fractionally occupied states. What is stuck \
             is {culprit}. Set PM7_QUIET to silence this, or PM7_SCF_TRACE=1 for the whole \
             iteration history.",
            options.p_tol
        );
        complaints
            .borrow_mut()
            .push((density_error.to_bits(), text));
    }

    let density = add_blocks(&p_alpha, &p_beta);
    let spin_density = unrestricted.then(|| sub_blocks(&p_alpha, &p_beta));

    // One more Fock build, at the density actually being reported.
    //
    // The loop above contracts the **output** density against a Fock built from the **input** one,
    // and those differ by the density step. `E[P] = ½ Tr[P(H + F[P])]` is stationary only on the
    // idempotent manifold, so evaluating it with a mismatched pair leaves an error that is
    // **first order** in the residual, not second — and it is invisible, because the number looks
    // like an energy either way. The molecular path has always spent this extra build
    // (`scf.rs`, `f_final`); the k-point path did not, so the two were not computing the same
    // quantity.
    //
    // At the default tolerance the difference is small, which is why it survived. It is not small
    // for a loose `p_tol` — the case molecular dynamics runs on purpose — and it is exactly the
    // inconsistency that shows up as a gap between the analytic gradient and a finite difference
    // of the energy.
    let electronic_ev = {
        let f_alpha =
            crate::fock::build_fock_spin_bloch(molecule, basis, params, core, &density, &p_alpha)?;
        let f_beta = if unrestricted {
            crate::fock::build_fock_spin_bloch(molecule, basis, params, core, &density, &p_beta)?
        } else {
            f_alpha.clone()
        };
        electronic_energy_spin(&density, &p_alpha, &p_beta, core_bloch, &f_alpha, &f_beta)
    };

    let state = KScfState {
        density,
        spin_density,
        band_energies: energies_alpha,
        electronic_ev,
        fermi_ev,
        entropy_ev,
        iterations,
        converged,
        density_error,
        unrestricted,
        n_kpoints: kpoints.len(),
    };
    Ok((state, fill))
}

/// Band energies along an arbitrary path in the Brillouin zone.
#[derive(Clone, Debug)]
pub struct BandStructure {
    /// The path, in fractional reciprocal coordinates, as given.
    pub kpoints: Vec<[f64; 3]>,
    /// `energies[k]` are the eigenvalues at `kpoints[k]`, ascending, in Hartree.
    pub energies: Vec<Vec<f64>>,
    /// Spin-β eigenvalues for an unrestricted run; `None` for a restricted one.
    pub energies_beta: Option<Vec<Vec<f64>>>,
    /// The Fermi level from the **sampling mesh**, in eV.
    pub fermi_ev: f64,
}

impl BandStructure {
    /// [`Self::fermi_ev`] in Hartree.
    pub fn fermi_hartree(&self) -> f64 {
        self.fermi_ev * crate::constants::EV_TO_HARTREE
    }
}

/// Diagonalize the converged Fock along a k path.
///
/// This is deliberately **not** an SCF. A band path runs along high-symmetry lines, which is the
/// wrong set of points to build a density from — it weights those lines as though they were the
/// whole zone. The density and the Fermi level come from the sampling mesh in `options`, and the
/// path only asks the converged Hamiltonian what its eigenvalues are elsewhere. That is what a
/// band structure is, and doing it the other way produces a plot that is subtly wrong everywhere.
pub fn band_structure(
    molecule: &crate::system::Molecule,
    params: &crate::params::Pm7Parameters,
    options: &crate::scf::Pm7Options,
    path: &[[f64; 3]],
) -> Result<BandStructure> {
    let cell = molecule.cell.ok_or_else(|| {
        Pm7Error::InvalidInput("a band structure needs a periodic cell".to_string())
    })?;
    for k in path {
        crate::dfpt::first_zone(*k, &cell)?;
    }
    let scf = crate::scf::run_pm7(molecule, params, options)?;
    let density = scf.bloch_density.as_ref().ok_or_else(|| {
        Pm7Error::InvalidInput(
            "a band structure needs the translation-resolved density; run with a k mesh"
                .to_string(),
        )
    })?;
    let basis = crate::basis::Basis::build(molecule, params)?;
    let pbc = options
        .pbc_for(molecule)
        .ok_or_else(|| Pm7Error::InvalidInput("a band structure needs PBC options".to_string()))?;
    let core = crate::hamiltonian::build_core_periodic_field(
        molecule,
        &basis,
        params,
        false,
        &pbc,
        options.active_field(),
    )?;

    // The same Fock the SCF converged to, rebuilt once from its own density.
    let build = |spin: &BlochBlocks| {
        crate::fock::build_fock_spin_bloch(molecule, &basis, params, &core, density, spin)
    };
    let (fock_alpha, fock_beta) = match scf.bloch_spin_density.as_ref() {
        Some(spin) => {
            // `spin` holds `P_α − P_β`, so the two channels are `(P ± Δ)/2`.
            let alpha = scale_blocks(&add_blocks(density, spin), 0.5);
            let beta = scale_blocks(&sub_blocks(density, spin), 0.5);
            (build(&alpha)?, Some(build(&beta)?))
        }
        None => (build(&scale_blocks(density, 0.5))?, None),
    };

    let b = cell.reciprocal_2pi();
    let mut energies = Vec::with_capacity(path.len());
    let mut energies_beta = fock_beta.as_ref().map(|_| Vec::with_capacity(path.len()));
    for frac in path {
        let cart = b[0] * frac[0] + b[1] * frac[1] + b[2] * frac[2];
        let k = crate::pbc::kpoints::KPoint {
            frac: *frac,
            cart,
            weight: 1.0,
            time_reversal_pair: false,
        };
        energies.push(crate::scf::in_hartree(
            &fock_alpha.at_k(&k).hermitian_eigen()?.0,
        ));
        if let (Some(fb), Some(store)) = (fock_beta.as_ref(), energies_beta.as_mut()) {
            store.push(crate::scf::in_hartree(&fb.at_k(&k).hermitian_eigen()?.0));
        }
    }

    Ok(BandStructure {
        kpoints: path.to_vec(),
        energies,
        energies_beta,
        // A Γ-only run has no Fermi level of its own; the HOMO is the honest stand-in there.
        fermi_ev: scf
            .fermi_ev
            .unwrap_or_else(|| scf.homo_ev.unwrap_or(f64::NAN)),
    })
}

#[cfg(test)]
mod scf_helpers_tests {
    use super::*;
    use crate::cell::Cell;
    use crate::pbc::KMesh;

    /// `docs/pbc.md`, "Metals need smearing": what is solved from several starts, and what keeps the
    /// symmetry of its lattice.
    #[test]
    fn each_condition_of_a_second_start_decides_by_itself() {
        let (t, f) = (true, false);
        crate::condition_table::check(
            ["open shell", "uneven", "metallic", "partial"],
            &[
                // A closed shell with a smearing: whole occupations that differ between k points are a mistake.
                ([f, t, f, f], true),
                ([f, f, f, f], false),
                ([f, t, f, t], false),
                // An open shell: only a metal is none.
                ([t, t, t, t], false),
                ([f, t, t, t], false),
                ([t, t, f, t], true),
                // A metal is one without a level in the tail of the smearing too, on a coarse mesh.
                ([t, t, t, f], false),
                // For a closed shell that may be a semiconductor filled in the wrong order.
                ([f, t, t, f], true),
            ],
            |[open_shell, uneven, metallic, partial]| {
                let fill = Filling {
                    uneven,
                    metallic,
                    partial,
                    ..Filling::default()
                };
                Case {
                    open_shell,
                    unsmeared: false,
                    in_a_field: false,
                }
                .is_doubtful(fill)
            },
        );
        crate::condition_table::check(
            ["unsmeared", "field", "converged", "doubtful"],
            &[
                // A smeared run that converged without doubt is the one that needs no other start.
                ([f, f, t, f], false),
                ([t, f, t, f], true),
                ([f, f, f, f], true),
                ([f, f, t, t], true),
                // In an electric field only a failure without smearing is tried again.
                ([t, t, t, f], false),
                ([t, t, f, f], true),
                ([f, t, f, f], false),
                ([f, t, t, t], false),
            ],
            |[unsmeared, in_a_field, converged, doubtful]| {
                let fill = Filling {
                    uneven: doubtful,
                    ..Filling::default()
                };
                Case {
                    open_shell: false,
                    unsmeared,
                    in_a_field,
                }
                .needs_another_start(converged, fill)
            },
        );
    }

    /// The thresholds are those of the definitions: 1e-6 electrons between k points, a hundredth of a level.
    #[test]
    fn a_filling_is_described_by_its_occupations() {
        let of = |a: f64, b: f64| {
            Filling::of(
                &[vec![1.0, a], vec![1.0, b]],
                &[vec![0.0, 1.0], vec![0.0, 2.0]],
            )
        };
        assert!(!of(0.0, 0.0).uneven && !of(0.0, 0.0).partial);
        assert!(!of(0.0, 0.9e-6).uneven && of(0.0, 1.1e-6).uneven);
        assert!(!of(0.0, 0.009).partial && of(0.0, 0.011).partial);
        assert!(of(0.0, 0.989).partial && !of(0.0, 0.991).partial);
        assert!(!of(0.0, 0.049).metallic && of(0.0, 0.051).metallic);
        let both = of(0.5, 0.5).or(of(0.0, 1.0));
        assert!(both.uneven && both.partial && both.metallic);
    }

    /// A channel with no empty level, or no electron, has whole occupations and no entropy at any width.
    #[test]
    fn a_full_or_empty_channel_has_no_entropy() {
        let energies = [vec![-3.0, -1.0], vec![-2.0, 4.0]];
        for smearing in [
            Smearing::FermiDirac { width_ev: 5.0 },
            Smearing::Gaussian { width_ev: 5.0 },
            Smearing::MethfesselPaxton {
                width_ev: 5.0,
                order: 1,
            },
        ] {
            for (electrons, occupation) in [(0.0, 0.0), (2.0, 1.0)] {
                let found = fill_bands(&energies, &[0.5, 0.5], electrons, 1.0, smearing).unwrap();
                assert_eq!(found.entropy_ev, 0.0);
                assert!(found.occupations.iter().flatten().all(|&f| f == occupation));
            }
            // One electron short of full is a filling to be looked for, and keeps its number.
            let found = fill_bands(&energies, &[0.5, 0.5], 1.0, 1.0, smearing).unwrap();
            let held: f64 = found.occupations.iter().flatten().map(|f| 0.5 * f).sum();
            assert!((held - 1.0).abs() < 1e-10);
        }
    }

    #[test]
    fn density_from_fock_conserves_electrons_and_reproduces_a_known_band_structure() {
        // A one-orbital-per-cell tight-binding chain: H(0) = ε, H(±1) = t. Its exact band is
        // ε + 2t cos(k a), so the eigenvalues from the Bloch machinery can be checked against a
        // closed form rather than against another run of the same code.
        let a = 5.0_f64;
        let cell = Cell::new(&[crate::math::Vec3::new(a, 0.0, 0.0)]).unwrap();
        let (eps, t) = (-2.0_f64, -0.5_f64);
        let ts = vec![[0, 0, 0], [1, 0, 0], [-1, 0, 0]];
        let mut h = BlochBlocks::new(ts, 1).unwrap();
        h.at_mut([0, 0, 0])[(0, 0)] = eps;
        h.at_mut([1, 0, 0])[(0, 0)] = t;
        h.at_mut([-1, 0, 0])[(0, 0)] = t;

        let set = KMesh::grid(8, 1, 1).expand(&cell).unwrap();
        let (density, energies, occ) = density_from_fock_with(
            &h,
            &set,
            &Sampling::new(&set, h.translations()),
            1.0,
            2.0,
            Smearing::None,
            None,
        )
        .unwrap();

        for (k, e) in set.points.iter().zip(&energies) {
            let ka = k.phase([1, 0, 0]);
            let exact = eps + 2.0 * t * ka.cos();
            assert!(
                (e[0] - exact).abs() < 1e-12,
                "band at k={:?}: {} vs exact {exact}",
                k.frac,
                e[0]
            );
        }
        assert!(
            (electron_count(&density) - 1.0).abs() < 1e-10,
            "electron count {} should be 1",
            electron_count(&density)
        );
        // Half filling of a single band puts the Fermi level at the band centre.
        assert!(occ.fermi_ev <= eps + 1e-9 && occ.fermi_ev >= eps + 2.0 * t - 1e-9);
    }

    #[test]
    fn block_arithmetic_round_trips() {
        let ts = vec![[0, 0, 0], [1, 0, 0], [-1, 0, 0]];
        let mut a = BlochBlocks::new(ts.clone(), 2).unwrap();
        let mut b = BlochBlocks::new(ts, 2).unwrap();
        for i in 0..a.len() {
            for k in 0..4 {
                a.block_mut(i).as_mut_slice()[k] = (i * 4 + k) as f64;
                b.block_mut(i).as_mut_slice()[k] = (k as f64) * 0.5;
            }
        }
        let sum = add_blocks(&a, &b);
        let back = sub_blocks(&sum, &b);
        assert!(back.rms_diff(&a) < 1e-15);
        let mixed = mix_blocks(&a, &b, 1.0);
        assert!(mixed.rms_diff(&b) < 1e-15);
        let unmixed = mix_blocks(&a, &b, 0.0);
        assert!(unmixed.rms_diff(&a) < 1e-15);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cell::Cell;
    use crate::math::Vec3;
    use crate::pbc::KMesh;

    fn coefficients_of(residuals: &[Vec<BlochBlocks>]) -> Option<Vec<f64>> {
        let products: Vec<Vec<f64>> = (0..residuals.len())
            .map(|i| {
                (0..=i)
                    .map(|j| overlap(&residuals[i], &residuals[j]))
                    .collect()
            })
            .collect();
        pulay_coefficients(&products, 0)
    }

    /// Build a residual history whose blocks carry the given values, for the Pulay tests.
    fn residuals(values: &[[f64; 4]]) -> Vec<Vec<BlochBlocks>> {
        values
            .iter()
            .map(|v| {
                let mut b = BlochBlocks::new(vec![[0, 0, 0]], 2).unwrap();
                let block = b.at_mut([0, 0, 0]);
                block[(0, 0)] = v[0];
                block[(0, 1)] = v[1];
                block[(1, 0)] = v[2];
                block[(1, 1)] = v[3];
                vec![b]
            })
            .collect()
    }

    /// The Pulay coefficients minimize `|Σ c_i r_i|²` subject to `Σ c_i = 1`, so scaling every
    /// residual by a common factor cannot change them: the objective is homogeneous and the
    /// constraint does not involve the residuals at all.
    ///
    /// Through v0.2.2 it *did* change them, because the Gram matrix was built from raw
    /// `<r_i, r_j>` and handed to a solver whose pivot guard is an absolute test. By the time an
    /// SCF reaches a residual of `1e-12` those entries are around `1e-24`, so a perfectly
    /// well-conditioned history was rejected for being small. The mixer then fell back to a plain
    /// damped step -- and, because the history kept growing, went on being rejected -- which is a
    /// residual that creeps toward the tolerance at a fixed rate and never arrives.
    ///
    /// A scale sweep is the sharpest statement of the fix: nothing about the answer may depend on
    /// how far the SCF has already converged.
    #[test]
    fn the_pulay_coefficients_do_not_depend_on_how_small_the_residuals_are() {
        let base = [
            [1.0, 0.5, 0.5, -0.25],
            [0.6, -0.3, -0.3, 0.4],
            [0.2, 0.15, 0.15, -0.05],
        ];
        let reference =
            coefficients_of(&residuals(&base)).expect("a well-conditioned history solves");
        assert!((reference.iter().sum::<f64>() - 1.0).abs() < 1.0e-12);

        for scale in [1.0e-3, 1.0e-6, 1.0e-9, 1.0e-12] {
            let scaled: Vec<[f64; 4]> = base
                .iter()
                .map(|r| [r[0] * scale, r[1] * scale, r[2] * scale, r[3] * scale])
                .collect();
            let c = coefficients_of(&residuals(&scaled))
                .unwrap_or_else(|| panic!("history rejected at scale {scale:e}"));
            for (a, b) in reference.iter().zip(&c) {
                assert!(
                    (a - b).abs() < 1.0e-9,
                    "coefficients moved when the residuals were scaled by {scale:e}: \
                     {reference:?} against {c:?}"
                );
            }
        }
    }

    /// The weights are the ones that make the combined residual smallest, whatever the lengths of the
    /// residuals they combine.
    #[test]
    fn pulay_weights_minimize_the_residual() {
        let blocks = |x: f64, y: f64| {
            let mut b = BlochBlocks::new(vec![[0, 0, 0]], 2).unwrap();
            let m = b.at_mut([0, 0, 0]);
            (m[(0, 0)], m[(1, 1)]) = (x, y);
            vec![b]
        };
        let c = coefficients_of(&[blocks(1.0, 0.0), blocks(0.0, 0.1)]).unwrap();
        // min c²·1 + (1 − c)²·0.01.
        assert!((c[0] - 0.01 / 1.01).abs() < 1.0e-12, "{c:?}");
        assert!((c[1] - 1.0 / 1.01).abs() < 1.0e-12, "{c:?}");
    }

    /// A genuinely dependent history is still refused, so the scaling did not simply disable the
    /// guard: two identical residuals leave the bordered system singular at any scale.
    #[test]
    fn a_linearly_dependent_pulay_history_is_still_refused() {
        let repeated = [[1.0, 0.5, 0.5, -0.25], [1.0, 0.5, 0.5, -0.25]];
        assert!(coefficients_of(&residuals(&repeated)).is_none());
    }

    #[test]
    fn bloch_blocks_reject_a_set_that_is_not_closed_under_negation() {
        assert!(BlochBlocks::new(vec![[0, 0, 0], [1, 0, 0]], 2).is_err());
        assert!(BlochBlocks::new(vec![[1, 0, 0], [-1, 0, 0]], 2).is_err());
        assert!(BlochBlocks::new(vec![[0, 0, 0], [1, 0, 0], [-1, 0, 0]], 2).is_ok());
    }

    /// The sums over classes of equal phases against those over every translation, on meshes through Γ and
    /// beside it, where a translation by the whole mesh changes the sign, and on points of no mesh.
    #[test]
    fn sums_over_classes_are_those_over_all_translations() {
        let cell = Cell::new(&[
            crate::math::Vec3::new(5.0, 0.0, 0.0),
            crate::math::Vec3::new(0.7, 6.0, 0.0),
            crate::math::Vec3::new(0.0, 0.4, 7.0),
        ])
        .unwrap();
        let mut ts = Vec::new();
        for i in -5..=5 {
            for j in -3..=3 {
                for k in -2..=2 {
                    ts.push([i, j, k]);
                }
            }
        }
        let n = 3;
        let mut h = BlochBlocks::new(ts, n).unwrap();
        for i in 0..h.len() {
            for (e, v) in h.block_mut(i).as_mut_slice().iter_mut().enumerate() {
                *v = ((i * 31 + e * 7) as f64).sin();
            }
        }
        let shifted = |s: [f64; 3]| KMesh::MonkhorstPack {
            n: [3, 2, 1],
            gamma_centred: true,
            shift: s,
        };
        let mut nowhere = KMesh::grid(3, 1, 1).expand(&cell).unwrap();
        nowhere.points[1].frac = [0.1234567891, 0.2718281828, 0.0];
        for (set, classes) in [
            (KMesh::grid(3, 2, 1).expand(&cell).unwrap(), 6),
            (shifted([0.5, 0.5, 0.0]).expand(&cell).unwrap(), 24),
            (nowhere, h.len() / 5),
        ] {
            let sampling = Sampling::new(&set, h.translations());
            assert_eq!(sampling.classes.len(), classes);
            let points = h.at_points(&sampling);
            let mut direct = h.zeros_like();
            for (k, fast) in set.points.iter().zip(&points) {
                let slow = h.at_k(k);
                for (a, b) in fast
                    .re
                    .iter()
                    .chain(&fast.im)
                    .zip(slow.re.iter().chain(&slow.im))
                {
                    assert!((a - b).abs() < 1.0e-12, "{a} {b}");
                }
                direct.accumulate_from_k(&slow, k);
            }
            let summed = BlochBlocks::from_points(&h, &sampling, &points);
            assert!(summed.rms_diff(&direct) < 1.0e-12 && direct.rms_diff(&h.zeros_like()) > 0.1);
        }
    }

    #[test]
    fn the_gamma_point_of_the_bloch_sum_is_the_plain_block_sum() {
        let cell = Cell::cubic(8.0).unwrap();
        let mut b = BlochBlocks::new(vec![[0, 0, 0], [1, 0, 0], [-1, 0, 0]], 2).unwrap();
        b.at_mut([0, 0, 0])[(0, 0)] = 1.0;
        b.at_mut([1, 0, 0])[(0, 1)] = 0.5;
        b.at_mut([-1, 0, 0])[(1, 0)] = 0.5;
        let set = KMesh::Gamma.expand(&cell).unwrap();
        let hk = b.at_k(&set.points[0]);
        let gamma = b.gamma_sum();
        for i in 0..2 {
            for j in 0..2 {
                let (re, im) = hk.get(i, j);
                assert!((re - gamma[(i, j)]).abs() < 1e-14);
                assert!(im.abs() < 1e-14, "Γ must be real");
            }
        }
    }

    #[test]
    fn bloch_matrices_are_hermitian_at_every_k() {
        let cell = Cell::new(&[
            Vec3::new(6.0, 0.0, 0.0),
            Vec3::new(1.0, 5.5, 0.0),
            Vec3::new(0.0, 0.5, 7.0),
        ])
        .unwrap();
        let ts = vec![
            [0, 0, 0],
            [1, 0, 0],
            [-1, 0, 0],
            [0, 1, 0],
            [0, -1, 0],
            [1, 1, 0],
            [-1, -1, 0],
        ];
        let n = 4;
        let mut b = BlochBlocks::new(ts.clone(), n).unwrap();
        // Fill with H(-T) = H(T)^T, as the builders do.
        for (idx, t) in ts.iter().enumerate() {
            let neg = [-t[0], -t[1], -t[2]];
            for i in 0..n {
                for j in 0..n {
                    let v = ((idx * 3 + i * 5 + j * 7) % 13) as f64 - 6.0;
                    b.at_mut(*t)[(i, j)] += v;
                    b.at_mut(neg)[(j, i)] += v;
                }
            }
        }
        for mesh in [KMesh::grid(3, 3, 3), KMesh::grid(4, 2, 1)] {
            let set = mesh.expand(&cell).unwrap();
            for k in &set.points {
                let hk = b.at_k(k);
                assert!(
                    hk.hermiticity_error() < 1e-12,
                    "H(k) not Hermitian at {:?}: {:.3e}",
                    k.frac,
                    hk.hermiticity_error()
                );
            }
        }
    }

    /// The weights of a fine mesh add up to one only to rounding, and the last level came out full to
    /// nine digits: diamond on a 10×10×10 mesh was refused as a metal.
    #[test]
    fn an_insulator_on_a_fine_mesh_is_filled_to_the_last_digit() {
        for n in [7, 10, 13, 24] {
            let points = n * n * n;
            let energies: Vec<Vec<f64>> = (0..points)
                .map(|k| {
                    (0..5)
                        .map(|b| (k as f64 * 0.37).sin() + 3.0 * b as f64)
                        .collect()
                })
                .collect();
            // Folded pairs beside single points.
            let weights: Vec<f64> = (0..points).map(|k| (1 + k % 2) as f64).collect();
            let total: f64 = weights.iter().sum();
            let weights: Vec<f64> = weights.iter().map(|w| w / total).collect();
            let filled = fill_bands(&energies, &weights, 8.0, 2.0, Smearing::None).unwrap();
            let expected = [1.0, 1.0, 1.0, 1.0, 0.0];
            assert!(filled.occupations.iter().all(|f| f[..] == expected), "{n}");
            assert!(unsmeared_metal(&filled.occupations, &energies).is_none());
        }
    }

    #[test]
    fn aufbau_filling_conserves_the_electron_count() {
        let energies = vec![
            vec![-5.0, -3.0, 1.0, 4.0],
            vec![-4.5, -2.0, 0.5, 3.0],
            vec![-4.0, -2.5, 1.5, 2.5],
        ];
        let weights = vec![0.25, 0.5, 0.25];
        for n_elec in [2.0_f64, 4.0, 5.0, 8.0] {
            let occ = fill_bands(&energies, &weights, n_elec, 2.0, Smearing::None).unwrap();
            let total: f64 = occ
                .occupations
                .iter()
                .zip(&weights)
                .map(|(o, w)| 2.0 * w * o.iter().sum::<f64>())
                .sum();
            assert!(
                (total - n_elec).abs() < 1e-9,
                "aufbau filled {total} electrons, wanted {n_elec}"
            );
            assert!(occ
                .occupations
                .iter()
                .flatten()
                .all(|f| (0.0..=1.0).contains(f)));
            assert_eq!(occ.entropy_ev, 0.0);
        }
        // Too many electrons for the available bands must be an error, not a silent overfill.
        assert!(fill_bands(&energies, &weights, 100.0, 2.0, Smearing::None).is_err());
    }

    #[test]
    fn smeared_filling_conserves_the_electron_count_and_lowers_the_free_energy() {
        let energies = vec![
            vec![-5.0, -3.0, -0.2, 0.2, 4.0],
            vec![-4.5, -2.0, -0.1, 0.4, 3.0],
        ];
        let weights = vec![0.5, 0.5];
        for smearing in [
            Smearing::FermiDirac { width_ev: 0.2 },
            Smearing::Gaussian { width_ev: 0.2 },
        ] {
            let occ = fill_bands(&energies, &weights, 6.0, 2.0, smearing).unwrap();
            let total: f64 = occ
                .occupations
                .iter()
                .zip(&weights)
                .map(|(o, w)| 2.0 * w * o.iter().sum::<f64>())
                .sum();
            assert!(
                (total - 6.0).abs() < 1e-8,
                "{smearing:?}: filled {total} electrons, wanted 6"
            );
            // With states straddling E_F the entropy term must be non-zero and negative.
            assert!(
                occ.entropy_ev < 0.0,
                "{smearing:?}: entropy {} should lower the free energy",
                occ.entropy_ev
            );
        }
    }

    #[test]
    fn occupations_are_monotone_and_have_the_right_limits() {
        for smearing in [
            Smearing::FermiDirac { width_ev: 0.3 },
            Smearing::Gaussian { width_ev: 0.3 },
        ] {
            let mut previous = 1.1_f64;
            let mut e = -5.0_f64;
            while e < 5.0 {
                let f = occupation(e, 0.0, smearing);
                assert!((0.0..=1.0).contains(&f), "{smearing:?}: f({e}) = {f}");
                assert!(f <= previous + 1e-12, "{smearing:?}: not monotone at {e}");
                previous = f;
                e += 0.05;
            }
            assert!(occupation(-50.0, 0.0, smearing) > 1.0 - 1e-12);
            assert!(occupation(50.0, 0.0, smearing) < 1e-12);
            assert!((occupation(0.0, 0.0, smearing) - 0.5).abs() < 1e-12);
        }
    }

    #[test]
    fn methfessel_paxton_reduces_to_gaussian_at_order_zero_and_sharpens_above_it() {
        // Order 0 must be exactly the Gaussian form, and higher orders must approach a step
        // function: the integrated occupancy error against a hard step shrinks with the order.
        for x in [-2.0_f64, -0.5, 0.0, 0.5, 2.0] {
            let g = occupation(x, 0.0, Smearing::Gaussian { width_ev: 1.0 });
            let mp0 = occupation(
                x,
                0.0,
                Smearing::MethfesselPaxton {
                    width_ev: 1.0,
                    order: 0,
                },
            );
            assert!(
                (g - mp0).abs() < 1e-15,
                "order 0 differs from Gaussian at {x}"
            );
        }
        // ∫ f(x) dx over a symmetric window approximates the step's ∫ = window/2 better as the
        // order rises; this is the property the expansion is built to have.
        let window = 6.0;
        let n = 4001;
        let integral = |order: usize| -> f64 {
            let mut s = 0.0;
            for i in 0..n {
                let x = -window + 2.0 * window * i as f64 / (n - 1) as f64;
                let w = if i == 0 || i == n - 1 { 0.5 } else { 1.0 };
                s += w * occupation(
                    x,
                    0.0,
                    Smearing::MethfesselPaxton {
                        width_ev: 1.0,
                        order,
                    },
                );
            }
            s * 2.0 * window / (n - 1) as f64
        };
        let exact = window; // ∫_{-6}^{0} 1 dx
        let e0 = (integral(0) - exact).abs();
        let e2 = (integral(2) - exact).abs();
        assert!(
            e2 <= e0 + 1e-12,
            "order 2 ({e2:.3e}) should not be worse than order 0 ({e0:.3e})"
        );
    }

    #[test]
    fn accumulating_over_a_k_mesh_gives_a_real_density_obeying_p_minus_t_equals_p_t_transposed() {
        // Sanity for the k → real-space transform: whatever comes back must be a real matrix
        // with P(−T) = P(T)ᵀ, or the periodic energy expression is not even well defined.
        let cell = Cell::cubic(7.0).unwrap();
        let ts = vec![[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]];
        let n = 3;
        let mut h = BlochBlocks::new(ts.clone(), n).unwrap();
        for (idx, t) in ts.iter().enumerate() {
            let neg = [-t[0], -t[1], -t[2]];
            for i in 0..n {
                for j in 0..n {
                    let v = ((idx * 5 + i * 3 + j) % 7) as f64 - 3.0;
                    h.at_mut(*t)[(i, j)] += v;
                    h.at_mut(neg)[(j, i)] += v;
                }
            }
        }
        let set = KMesh::grid(4, 4, 1).expand(&cell).unwrap();
        let mut p = BlochBlocks::new(ts.clone(), n).unwrap();
        let mut energies = Vec::new();
        let mut vectors = Vec::new();
        for k in &set.points {
            let (e, c) = h.at_k(k).hermitian_eigen().unwrap();
            energies.push(e);
            vectors.push(c);
        }
        let weights = kpoint_weights(&set);
        let occ = fill_bands(&energies, &weights, 2.0, 2.0, Smearing::None).unwrap();
        for (ik, k) in set.points.iter().enumerate() {
            let pk = vectors[ik].weighted_density(&occ.occupations[ik], 2.0);
            p.accumulate_from_k(&pk, k);
        }
        let residual = p.symmetrize();
        assert!(
            residual < 1e-10,
            "P(-T) != P(T)^T by {residual:.3e}; the k-space transform is inconsistent"
        );
        // The T = 0 trace is the electron count per cell.
        let trace: f64 = (0..n).map(|i| p.at_mut([0, 0, 0])[(i, i)]).sum();
        assert!(
            (trace - 2.0).abs() < 1e-9,
            "P(0) trace {trace} should be the 2 electrons per cell"
        );
    }
}
