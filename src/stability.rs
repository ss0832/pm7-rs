// SPDX-License-Identifier: GPL-3.0-or-later
//! Is the converged SCF solution a **minimum**, or only a stationary point?
//!
//! An SCF iteration finds a solution of `[F, P] = 0`. That is a stationary condition, not a
//! minimum one, and nothing in the iteration distinguishes the two: a saddle point converges as
//! cleanly as a minimum, to as tight a residual, and reports the same `converged: true`.
//!
//! So this module asks. [`check`] reports the lowest curvature in each channel, and
//! [`ScfStability::Follow`] acts on it.
//!
//! # The textbook case, and the UHF guess
//!
//! Two channels have to be asked, not one. The **singlet** channel asks whether the solution is a
//! minimum among closed-shell solutions; the **triplet** channel asks whether it is still one when
//! the α and β orbitals are allowed to differ. Stretched H₂ is the case every textbook uses, and it
//! is stable in the first and unstable in the second.
//!
//! | H₂ | singlet | triplet | ΔHf |
//! |---|---|---|---|
//! | 0.74 Å | +13.64 | **+8.23** | −31.748, unchanged |
//! | 1.50 Å | +10.36 | **−2.04** | 85.93 → 78.17 |
//! | 2.50 Å | +9.63 | **−7.99** | 187.08 → 103.48 |
//! | 4.00 Å | +10.70 | **−10.60** | 225.79 → **104.19** |
//!
//! That last number is the check. Two hydrogen atoms are `2 × 52.102 = 104.204` kcal/mol, so the
//! escaped solution dissociates correctly, while the restricted one sits 121.6 kcal/mol above it —
//! the classic RHF dissociation failure, found and removed.
//!
//! **And it could not have been removed without a change to the SCF's guess.** `uhf_loop` scales
//! the atomic density by `n_α/n` and `n_β/n`, which for a closed shell is the *same* number twice:
//! the spin density starts at exactly zero and the UHF equations keep it there forever. So
//! `reference = "uhf"` on stretched H₂ returned the restricted energy, and no amount of level
//! shifting or DIIS tuning changed that. [`crate::scf::Pm7Options::initial_spin_density`] is the
//! way in, and the triplet eigenvector is what to put there — the analysis does not merely report
//! the instability, it supplies the direction out of it.
//!
//! # The test
//!
//! At a stationary point the energy's second derivative with respect to occupied–virtual orbital
//! rotations is the **orbital Hessian**
//!
//! ```text
//! A U = (ε_a − ε_i) U + [G(ΔP(U))]_ov
//! ```
//!
//! which is exactly the operator the CPHF already applies — `crate::hessian::cphf_ov_with_kernel`
//! solves `A U = −G_skel` with it. So the stability analysis needs no new integrals and no new
//! kernel: it needs the **lowest eigenvalue** of an operator the crate can already multiply by.
//! Positive means a minimum; negative means a saddle, and its eigenvector is the direction out.
//!
//! # Which of Seeger and Pople's channels this is
//!
//! The framework is theirs — R. Seeger and J. A. Pople, *J. Chem. Phys.* **66** (1977) 3045,
//! "Self-consistent molecular orbital methods. XVIII. Constraints and stability in Hartree–Fock
//! theory". They classify the ways a converged solution can fail to be a minimum by which
//! constraint the lower solution breaks, and this module implements two of the three:
//!
//! | channel | constraint broken | operator | here |
//! |---|---|---|---|
//! | singlet, real | none — RHF→RHF | `A + B`, full `G` | [`check`], `lowest_ev` |
//! | triplet, real | `α = β` — RHF→UHF | `A + B`, exchange only | [`check`], `lowest_triplet_ev` |
//! | complex | real orbitals — RHF→CHF | `A − B` | **not implemented** |
//! | UHF internal | none — UHF→UHF | `A + B`, both spin blocks | [`check`], `lowest_ev` |
//!
//! The operator above is `A + B`, which is the second derivative with respect to **real** orbital
//! rotations; `A − B` governs imaginary ones and is what would find a complex instability. That
//! channel is left out deliberately rather than overlooked: the rest of the crate is real
//! throughout — the molecular Fock matrix, the CPHF, the Hessian — so a complex solution is not
//! one any other part of pm7-rs could carry, and reporting an instability that cannot be followed
//! would be worse than not reporting it. `docs/scope.md` says so in the same words.
//!
//! Two departures from the 1977 paper, both mechanical. The lowest eigenpair comes from a
//! preconditioned Rayleigh-quotient iteration rather than a full diagonalization of the rotation
//! space, because the question is a sign. And **following** the instability — rotating along the
//! eigenvector and re-converging — is not in that paper at all; it is the standard practice that
//! grew up around it.
//!
//! # Following it
//!
//! Given an unstable direction `U`, rotating the occupied orbitals by `exp(κ)` with `κ` the
//! antisymmetric extension of `U` moves off the saddle. Rather than exponentiate, this mixes a step
//! of the virtual into the occupied and re-orthonormalizes, which is the same motion to first order
//! and cannot leave the manifold. The SCF then re-converges from that density; if it lands lower,
//! that is the answer, and if it does not, the original stands. **The lower of the two is always
//! what is returned**, so following an instability can never make an answer worse.

use crate::error::Result;
use crate::linalg::Matrix;
use crate::scf::{Pm7Options, Pm7Result};
use crate::system::Molecule;

/// What to do about an SCF solution that is not a minimum.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ScfStability {
    /// Do not run the analysis; [`Pm7Result::stability`] stays `None`.
    ///
    /// The SCF still asks one question for itself when the solution is unrestricted, the molecule is
    /// small or the frontier gap is below 10 eV: is this a saddle among solutions of the *same* spin
    /// treatment (RHF, or UHF)? If it is, the SCF leaves
    /// it for the lower solution. The spin-breaking channel is only ever left on request.
    #[default]
    Off,
    /// Look and report through [`Pm7Result::stability`], but keep the solution.
    Check,
    /// Look, and if the solution is a saddle, follow the unstable direction and re-converge.
    Follow,
}

/// What the analysis found, in both channels.
///
/// **Both, because they are different questions.** The singlet channel asks whether the solution is
/// a minimum among *closed-shell* solutions; the triplet channel asks whether it is a minimum once
/// the α and β orbitals are allowed to differ. A closed-shell molecule can be perfectly stable in
/// the first and unstable in the second — stretched H₂ is the textbook case — and an analysis that
/// only ran the first would report it as a minimum.
#[derive(Clone, Copy, Debug)]
pub struct Stability {
    /// Lowest eigenvalue of the **singlet** (spin-preserving, RHF→RHF) orbital Hessian, in eV.
    pub lowest_ev: f64,
    /// Lowest eigenvalue of the **triplet** (spin-breaking, RHF→UHF) orbital Hessian, in eV.
    ///
    /// `None` for a solution that is already unrestricted, where the question does not arise.
    pub lowest_triplet_ev: Option<f64>,
    /// Whether either eigenvalue is negative beyond the tolerance.
    pub unstable: bool,
    /// Whether following the instability reached a lower solution, and by how much (eV).
    pub lowered_ev: Option<f64>,
}

impl Stability {
    /// [`Self::lowest_ev`] in Hartree.
    pub fn lowest_hartree(&self) -> f64 {
        self.lowest_ev * crate::constants::EV_TO_HARTREE
    }

    /// [`Self::lowest_triplet_ev`] in Hartree.
    pub fn lowest_triplet_hartree(&self) -> Option<f64> {
        self.lowest_triplet_ev
            .map(|e| e * crate::constants::EV_TO_HARTREE)
    }

    /// [`Self::lowered_ev`] in Hartree.
    pub fn lowered_hartree(&self) -> Option<f64> {
        self.lowered_ev.map(|e| e * crate::constants::EV_TO_HARTREE)
    }
}

/// Say that the spin reference changed underneath the caller. `PM7_QUIET` silences it.
///
/// A `follow` run that escapes through the triplet channel returns an **unrestricted** solution
/// where the caller asked for a restricted one, and the two are not interchangeable: a geometry
/// scan that switches at one point and not the next has a discontinuous energy. The switch is the
/// right answer and it is also a change of model, so it is reported rather than implied by
/// `result.unrestricted` — with the `⟨S²⟩` that was actually reached, because the escape does not
/// always end on a spin-broken state.
fn warn_switched_to_unrestricted(triplet_ev: f64, lowered_ev: f64, spin_squared: f64) {
    if std::env::var_os("PM7_QUIET").is_some() {
        return;
    }
    let nature = if spin_squared.abs() < 1.0e-4 {
        "Its <S^2> is 0: the two spins ended up equal again, on a lower closed-shell solution."
            .to_string()
    } else {
        format!(
            "Its <S^2> is {spin_squared:.4}: a broken-symmetry solution, not a spin eigenfunction."
        )
    };
    eprintln!(
        "pm7-rs: the restricted solution is triplet-unstable ({triplet_ev:.4} eV in the \
         RHF->UHF channel), so `stability = follow` escaped along that direction and this result \
         is now UNRESTRICTED, {lowered_ev:.4} eV ({:.4} kcal/mol) below the restricted one. \
         {nature} The energy is not comparable with a restricted energy at a neighbouring \
         geometry -- a scan that switches partway through is discontinuous there. Use \
         `stability = check` to be told without being moved, or `off` to keep the restricted \
         solution. Set PM7_QUIET to silence this.",
        lowered_ev * crate::constants::EV_TO_KCAL,
    );
}

/// Say that the solution handed back is still a saddle. `PM7_QUIET` silences it.
fn warn_still_unstable(stability: &Stability, followed: bool) {
    if std::env::var_os("PM7_QUIET").is_some() {
        return;
    }
    let triplet = stability
        .lowest_triplet_ev
        .map(|v| format!(", {v:.4} eV in the RHF->UHF channel"))
        .unwrap_or_default();
    let advice = if followed {
        "`stability = follow` could not leave it"
    } else {
        "`stability = follow` would try to leave it"
    };
    eprintln!(
        "pm7-rs: the converged SCF solution is NOT a minimum (lowest orbital-Hessian eigenvalue \
         {:.4} eV{triplet}); a lower solution exists. {advice}. Set PM7_QUIET to silence this.",
        stability.lowest_ev,
    );
}

/// Say that the default SCF recognized a saddle and found no way down. `PM7_QUIET` silences it.
fn warn_saddle_kept(value: f64) {
    if std::env::var_os("PM7_QUIET").is_some() {
        return;
    }
    eprintln!(
        "pm7-rs: warning: the converged SCF solution is a saddle and not a minimum (orbital-Hessian \
         eigenvalue {value:.2} eV), and no lower solution was found from it. A lower one exists; \
         compare other starting points, multiplicities or geometries. Set PM7_QUIET to silence this."
    );
}

/// Below this the solution is a saddle rather than a minimum, in eV.
///
/// A converged minimum's lowest orbital-Hessian eigenvalue is the HOMO–LUMO gap plus a
/// two-electron term, which is electron-volts for anything with a gap; a saddle's is negative by a
/// comparable amount. A degenerate solution has a zero mode, which is not an instability, so the
/// line sits below zero by more than the error of such a mode, 1e-8 eV in a converged solution. Saddles
/// as shallow as −4e-4 eV exist, 0.005 kcal/mol above their minimum.
const INSTABILITY_TOLERANCE_EV: f64 = -1.0e-5;

/// Above this a saddle that no way leads down from is not reported, in eV.
const SHALLOW_SADDLE_EV: f64 = -1.0e-3;

/// Operator applications the eigenvalue search may spend.
const SEARCH_APPLICATIONS: usize = 160;

/// Subspace size at which the eigenvalue search restarts from its best vectors.
const SEARCH_SUBSPACE: usize = 40;

/// Single rotations the search starts from.
const SEARCH_STARTS: usize = 8;

/// Lowest roots followed together. More than one, because the search converges a root of one
/// symmetry without noticing that a root of another lies lower.
const SEARCH_ROOTS: usize = 3;

/// Frontier gap below which a closed-shell SCF checks that it has not stopped on a saddle, in eV.
///
/// The orbital Hessian's diagonal is the gap less the attraction of the electron to the hole it left,
/// which is about 10 eV inside one small group of atoms, and an eigenvalue can only turn negative
/// **within** one spin treatment where the two are close. Unrestricted solutions are always checked:
/// a third of the small radical ions end on a saddle, some with a gap of 15 eV. See [`settle`].
const SMALL_GAP_EV: f64 = 10.0;

/// The lowest value above which a search that only asks for the sign may stop early, in eV.
///
/// Where the bands of a transition metal are close, a root below zero can hide behind one that is just above it. In
/// 630 solutions of random clusters of two to six atoms the search missed 7 saddles when it stopped early at any
/// positive value, and it stopped below this one each time.
const CLEARLY_A_MINIMUM_EV: f64 = 1.0;

/// Orbitals up to which a closed shell is checked whatever its gap, because it costs nothing.
const SMALL_BASIS: usize = 36;

/// How many times an escape may be repeated. Each round is a strictly lower solution.
const FOLLOW_ROUNDS: usize = 12;

/// What the caller of [`lowest_eigenpair`] is going to do with the answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Accuracy {
    /// Report the eigenvalue.
    Value,
    /// Only ask whether it is negative, which takes a fraction of the work.
    Sign,
}

/// The lowest eigenvalue of an orbital Hessian, and its eigenvector, on a flat vector.
///
/// A small block-Davidson iteration preconditioned with an estimate of the operator's diagonal.
/// It starts from the single rotations `starts`, one of which should be near every candidate. It carries the
/// lowest [`SEARCH_ROOTS`] roots until all of them have converged: with one root, a start vector
/// that happens to have little of the unstable direction in it converges to a higher root and
/// reports a saddle as a minimum.
///
/// Flat rather than a `Matrix` because the unrestricted rotation space is two blocks of different
/// shapes — `n_vir^α × n_occ^α` and `n_vir^β × n_occ^β` — and one vector holds both without the
/// caller pretending they are one matrix.
fn lowest_eigenpair(
    apply: &dyn Fn(&[f64]) -> Result<Vec<f64>>,
    diagonal: &[f64],
    starts: &[usize],
    accuracy: Accuracy,
) -> Result<(f64, Vec<f64>)> {
    let n = diagonal.len();
    if n == 0 {
        return Ok((f64::INFINITY, Vec::new()));
    }
    if n <= SEARCH_SUBSPACE {
        // No larger than the subspace the iteration would build.
        let (values, vectors) = crate::linalg::symmetric_eigen(&whole(apply, n)?)?;
        return Ok((values[0], (0..n).map(|k| vectors[(k, 0)]).collect()));
    }
    let mut basis: Vec<Vec<f64>> = Vec::new();
    let mut images: Vec<Vec<f64>> = Vec::new();

    // The caller's guesses, plus one vector with every component in it: the first are close to the
    // answer, and the last is what keeps a symmetry from hiding it.
    let mut pending: Vec<Vec<f64>> = starts
        .iter()
        .map(|&k| {
            let mut v = vec![0.0; n];
            v[k] = 1.0;
            v
        })
        .collect();
    pending.push(
        (0..n)
            .map(|k| (((k * 7 + 3) % 13) as f64 - 6.0 + 0.5) / diagonal[k].abs().max(0.5))
            .collect(),
    );

    let mut applications = 0;
    let mut best = (f64::INFINITY, vec![0.0; n]);
    let _t = crate::profile::stage("scf: saddle check");
    loop {
        for mut v in pending.drain(..) {
            normalize(&mut v);
            // Twice, because one pass of Gram–Schmidt leaves a remainder when `v` is nearly in the
            // span already.
            for _ in 0..2 {
                for b in &basis {
                    let overlap = dot(b, &v);
                    for (x, y) in v.iter_mut().zip(b) {
                        *x -= overlap * y;
                    }
                }
            }
            if norm(&v) < 1.0e-7 {
                continue;
            }
            normalize(&mut v);
            images.push(apply(&v)?);
            applications += 1;
            basis.push(v);
        }
        let m = basis.len();
        let mut small = Matrix::zeros(m, m);
        for i in 0..m {
            for j in 0..=i {
                let h = 0.5 * (dot(&basis[i], &images[j]) + dot(&basis[j], &images[i]));
                small[(i, j)] = h;
                small[(j, i)] = h;
            }
        }
        let (values, vectors) = crate::linalg::symmetric_eigen(&small)?;
        let ritz = |stack: &[Vec<f64>], root: usize| {
            let mut out = vec![0.0; n];
            for (k, v) in stack.iter().enumerate() {
                let c = vectors[(k, root)];
                for (o, x) in out.iter_mut().zip(v) {
                    *o += c * x;
                }
            }
            out
        };
        let roots = SEARCH_ROOTS.min(m);
        for root in 0..roots {
            let x = ritz(&basis, root);
            let mut residual = ritz(&images, root);
            for (r, xv) in residual.iter_mut().zip(&x) {
                *r -= values[root] * *xv;
            }
            // An eigenvalue lies within the residual norm of every Ritz value, so a small residual
            // settles the sign of that one. It says nothing of others lower down: those are found
            // because `starts` has a vector near each. Where the value itself is reported, the
            // lowest root is held to more digits than the others, which are only there to show
            // that nothing lies below it.
            let tolerance = match (accuracy, root) {
                (Accuracy::Sign, _) if values[root] > CLEARLY_A_MINIMUM_EV => 0.1,
                // A Ritz value is never below the eigenvalue: this one is negative for certain.
                (Accuracy::Sign, _) if values[root] < INSTABILITY_TOLERANCE_EV => 1.0e-2,
                (Accuracy::Sign, _) => (0.1 * values[root].abs()).clamp(1.0e-6, 1.0e-3),
                (Accuracy::Value, 0) => 1.0e-6,
                (Accuracy::Value, _) => 1.0e-3,
            };
            if norm(&residual) > tolerance {
                for (r, d) in residual.iter_mut().zip(diagonal) {
                    let shift = d - values[root];
                    *r /= if shift.abs() < 0.1 {
                        0.1_f64.copysign(shift)
                    } else {
                        shift
                    };
                }
                pending.push(residual);
            }
            if root == 0 {
                best = (values[0], x);
            }
        }
        if pending.is_empty() || m >= n || applications >= SEARCH_APPLICATIONS {
            return Ok(best);
        }
        if m + pending.len() > SEARCH_SUBSPACE.max(2 * SEARCH_ROOTS) {
            let keep = (2 * SEARCH_ROOTS).min(m);
            let (b, i): (Vec<_>, Vec<_>) = (0..keep)
                .map(|k| (ritz(&basis, k), ritz(&images, k)))
                .unzip();
            basis = b;
            images = i;
        }
        let before = basis.len();
        // Every new direction may already be in the span; then nothing more can be learnt.
        if pending.iter().all(|v| {
            let mut left = v.clone();
            normalize(&mut left);
            for b in &basis {
                let overlap = dot(b, &left);
                for (x, y) in left.iter_mut().zip(b) {
                    *x -= overlap * y;
                }
            }
            norm(&left) < 1.0e-7
        }) && before > 0
        {
            return Ok(best);
        }
    }
}

/// The operator's whole matrix, a column at a time.
fn whole(apply: &dyn Fn(&[f64]) -> Result<Vec<f64>>, n: usize) -> Result<Matrix> {
    let mut full = Matrix::zeros(n, n);
    for k in 0..n {
        let mut unit = vec![0.0; n];
        unit[k] = 1.0;
        for (row, v) in apply(&unit)?.iter().enumerate() {
            full[(row, k)] = *v;
        }
    }
    Ok(full)
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

fn normalize(a: &mut [f64]) {
    let n = norm(a);
    if n > 0.0 {
        for v in a.iter_mut() {
            *v /= n;
        }
    }
}

/// A flat slice viewed as an `rows × cols` matrix.
fn as_matrix(flat: &[f64], rows: usize, cols: usize) -> Matrix {
    let mut m = Matrix::zeros(rows, cols);
    m.as_mut_slice().copy_from_slice(&flat[..rows * cols]);
    m
}

/// The pieces one spin channel contributes to the orbital Hessian.
struct Channel {
    /// Occupied and virtual MO coefficient blocks.
    occupied: Matrix,
    virtual_: Matrix,
    /// `ε_i − ε_a`, so the Hessian's diagonal is its negation.
    denominators: Matrix,
    n_occ: usize,
    n_vir: usize,
}

impl Channel {
    fn of(coefficients: &Matrix, energies: &[f64], n_occ: usize, nao: usize) -> Self {
        let n_vir = nao.saturating_sub(n_occ);
        Self {
            occupied: crate::hessian::submatrix_cols(coefficients, 0, n_occ),
            virtual_: crate::hessian::submatrix_cols(coefficients, n_occ, n_vir),
            denominators: crate::hessian::ov_denominators(energies, n_occ, n_vir),
            n_occ,
            n_vir,
        }
    }

    fn len(&self) -> usize {
        self.n_occ * self.n_vir
    }

    /// The AO-basis density this rotation produces, at the given per-spin weight.
    fn density(&self, u: &Matrix, weight: f64) -> Matrix {
        crate::hessian::ao_response_density_w(u, &self.virtual_, &self.occupied, weight)
    }

    fn project(&self, g: &Matrix) -> Matrix {
        crate::hessian::project_ov(g, &self.virtual_, &self.occupied)
    }

    /// The density of the occupied space after a **finite** rotation of length `step` along `u`:
    /// `C_occ + step · C_vir U`, orthonormalized, so the guess has the right number of electrons
    /// and is idempotent.
    fn rotated_density(&self, u: &Matrix, step: f64) -> Matrix {
        let nao = self.occupied.rows;
        let mut columns: Vec<Vec<f64>> = (0..self.n_occ)
            .map(|i| {
                (0..nao)
                    .map(|mu| {
                        let mixed: f64 = (0..self.n_vir)
                            .map(|a| u[(a, i)] * self.virtual_[(mu, a)])
                            .sum();
                        self.occupied[(mu, i)] + step * mixed
                    })
                    .collect()
            })
            .collect();
        for i in 0..columns.len() {
            let (done, rest) = columns.split_at_mut(i);
            for _ in 0..2 {
                for d in done.iter() {
                    let overlap = dot(d, &rest[0]);
                    for (x, y) in rest[0].iter_mut().zip(d) {
                        *x -= overlap * y;
                    }
                }
            }
            normalize(&mut rest[0]);
        }
        let mut density = Matrix::zeros(nao, nao);
        for column in &columns {
            for mu in 0..nao {
                for nu in 0..nao {
                    density[(mu, nu)] += column[mu] * column[nu];
                }
            }
        }
        density
    }
}

/// Which orbital rotations are being asked about.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Rotation {
    /// Both spins together in a restricted solution, or each on its own in an unrestricted one:
    /// every rotation that stays inside the current spin treatment.
    Internal,
    /// α one way and β the other, out of a restricted solution (RHF→UHF).
    SpinBreaking,
}

/// The orbital Hessian of one converged solution of a molecule, or of a cell at the Γ point.
struct OrbitalHessian<'a> {
    molecule: &'a Molecule,
    params: &'a crate::params::Pm7Parameters,
    options: &'a Pm7Options,
    basis: crate::basis::Basis,
    core: crate::hamiltonian::CoreHamiltonian,
    /// The Fock matrix of no electrons at all: the core Hamiltonian, and in a crystal the potential of the
    /// bare cores with it.
    empty: Matrix,
    /// One channel for a restricted solution, `[α, β]` for an unrestricted one.
    spins: Vec<Channel>,
}

impl<'a> OrbitalHessian<'a> {
    /// `None` when the question does not apply; see [`check`].
    fn of(
        molecule: &'a Molecule,
        params: &'a crate::params::Pm7Parameters,
        options: &'a Pm7Options,
        result: &Pm7Result,
    ) -> Result<Option<Self>> {
        let pbc = options.pbc_for(molecule);
        let sampled = |p: &crate::pbc::PbcOptions| !matches!(p.kmesh, crate::pbc::KMesh::Gamma);
        if !result.converged || pbc.as_ref().is_some_and(sampled) {
            return Ok(None);
        }
        let basis = crate::basis::Basis::build(molecule, params)?;
        let nao = basis.nao;
        let mut spins = vec![Channel::of(
            &result.mo_coeff,
            &result.mo_energies_ev(),
            result.n_occ,
            nao,
        )];
        if result.unrestricted {
            let (Some(coefficients), Some(energies), Some(n_occ)) = (
                result.mo_coeff_beta.as_ref(),
                result.mo_energies_beta_ev(),
                result.n_occ_beta,
            ) else {
                return Ok(None);
            };
            spins.push(Channel::of(coefficients, &energies, n_occ, nao));
        }
        if spins.iter().all(|c| c.len() == 0) {
            return Ok(None);
        }
        let field = options.active_field();
        let core = match &pbc {
            None => crate::hamiltonian::build_core_field(
                molecule,
                &basis,
                params,
                options.force_dpath,
                field,
            )?,
            Some(p) => crate::hamiltonian::build_core_periodic_field(
                molecule,
                &basis,
                params,
                options.force_dpath,
                p,
                field,
            )?,
        };
        let empty = match &core.ewald {
            None => core.h_core.clone(),
            Some(_) => {
                let none = Matrix::zeros(nao, nao);
                crate::fock::build_fock_spin_x(molecule, &basis, params, &core, &none, &none, None)?
            }
        };
        Ok(Some(Self {
            molecule,
            params,
            options,
            basis,
            core,
            empty,
            spins,
        }))
    }

    fn diagonal(&self) -> Vec<f64> {
        self.spins
            .iter()
            .flat_map(|c| c.denominators.as_slice().iter().map(|d| -d))
            .collect()
    }

    /// Split a flat rotation into one `n_vir × n_occ` block per spin channel.
    fn blocks(&self, flat: &[f64]) -> Vec<Matrix> {
        let mut at = 0;
        self.spins
            .iter()
            .map(|c| {
                let block = as_matrix(&flat[at..], c.n_vir, c.n_occ);
                at += c.len();
                block
            })
            .collect()
    }

    /// The two-electron part of the Fock matrix a (total, own-spin) density pair produces.
    fn response(&self, total: &Matrix, own: &Matrix) -> Result<Matrix> {
        let mut g = crate::fock::build_fock_spin_x(
            self.molecule,
            &self.basis,
            self.params,
            &self.core,
            total,
            own,
            None,
        )?;
        for (x, h) in g.as_mut_slice().iter_mut().zip(self.empty.as_slice()) {
            *x -= *h;
        }
        Ok(g)
    }

    fn apply(&self, rotation: Rotation, flat: &[f64], diagonal: &[f64]) -> Result<Vec<f64>> {
        let blocks = self.blocks(flat);
        let mut out = Vec::with_capacity(flat.len());
        if let [channel] = self.spins.as_slice() {
            let g = match rotation {
                // The closed-shell response kernel, which is the CPHF's own operator.
                Rotation::Internal => {
                    let rho = channel.density(&blocks[0], 2.0);
                    let mut g = crate::fock::build_fock_x(
                        self.molecule,
                        &self.basis,
                        self.params,
                        &self.core,
                        &rho,
                        None,
                    )?;
                    for (x, h) in g.as_mut_slice().iter_mut().zip(self.empty.as_slice()) {
                        *x -= *h;
                    }
                    g
                }
                // `J` cancels for a spin-flip rotation, leaving exchange alone — which the spin
                // kernel gives by being handed a zero *total* density and the perturbation as the
                // *spin* one. Weight one, not two: that kernel applies `−K` with no
                // compensating half.
                Rotation::SpinBreaking => {
                    let zero = Matrix::zeros(self.basis.nao, self.basis.nao);
                    self.response(&zero, &channel.density(&blocks[0], 1.0))?
                }
            };
            out.extend_from_slice(channel.project(&g).as_slice());
        } else {
            // Each spin's own density at weight one, and their sum as the total the Coulomb term
            // sees.
            let own: Vec<Matrix> = self
                .spins
                .iter()
                .zip(&blocks)
                .map(|(c, u)| c.density(u, 1.0))
                .collect();
            let mut total = own[0].clone();
            for (t, v) in total.as_mut_slice().iter_mut().zip(own[1].as_slice()) {
                *t += *v;
            }
            for (channel, own) in self.spins.iter().zip(&own) {
                out.extend_from_slice(channel.project(&self.response(&total, own)?).as_slice());
            }
        }
        for ((v, u), d) in out.iter_mut().zip(flat).zip(diagonal) {
            *v += d * u;
        }
        Ok(out)
    }

    /// The orbital Hessian's diagonal to within its exchange part: `ε_a − ε_i − (ii|aa)`.
    ///
    /// The Coulomb term is what tells the candidates apart. A rotation inside one fragment gains
    /// some 10 eV from it and a charge transfer between distant ones next to nothing, so ordering
    /// them by orbital energies alone puts the ones that turn negative far down the list.
    fn estimated_diagonal(&self) -> Vec<f64> {
        let atoms = &self.molecule.atoms;
        let widths: Vec<f64> = atoms
            .iter()
            .map(|a| {
                let gss: f64 = self.params.element(a.z).map_or(0.0, |e| e.g_ss);
                0.5 * crate::constants::PM7_EV / gss.max(1.0)
            })
            .collect();
        let gamma = |a: usize, b: usize| {
            let r2 = (atoms[a].position - atoms[b].position).norm2();
            crate::constants::PM7_EV / (r2 + (widths[a] + widths[b]).powi(2)).sqrt()
        };
        let populations = |block: &Matrix, column: usize| -> Vec<f64> {
            (0..atoms.len())
                .map(|a| {
                    let start = self.basis.atom_offset[a];
                    (start..start + self.basis.atom_norb[a])
                        .map(|mu| block[(mu, column)].powi(2))
                        .sum()
                })
                .collect()
        };
        let mut out = Vec::new();
        for channel in &self.spins {
            let potentials: Vec<Vec<f64>> = (0..channel.n_occ)
                .map(|i| {
                    let q = populations(&channel.occupied, i);
                    (0..atoms.len())
                        .map(|a| q.iter().enumerate().map(|(b, w)| w * gamma(a, b)).sum())
                        .collect()
                })
                .collect();
            for a in 0..channel.n_vir {
                let q = populations(&channel.virtual_, a);
                for (i, potential) in potentials.iter().enumerate() {
                    out.push(-channel.denominators[(a, i)] - dot(&q, potential));
                }
            }
        }
        out
    }

    fn lowest(&self, rotation: Rotation, accuracy: Accuracy) -> Result<(f64, Vec<f64>)> {
        let diagonal = self.diagonal();
        let estimate = self.estimated_diagonal();
        let ranked = |values: &[f64]| {
            let mut order: Vec<usize> = (0..values.len()).collect();
            order.sort_by(|&a, &b| values[a].total_cmp(&values[b]).then(a.cmp(&b)));
            order
        };
        let mut starts: Vec<usize> = ranked(&estimate).into_iter().take(SEARCH_STARTS).collect();
        for k in ranked(&diagonal).into_iter().take(2) {
            if !starts.contains(&k) {
                starts.push(k);
            }
        }
        lowest_eigenpair(
            &|flat| self.apply(rotation, flat, &diagonal),
            &estimate,
            &starts,
            accuracy,
        )
    }

    /// The lowest eigenvalue from the whole matrix.
    #[cfg(test)]
    fn lowest_exact(&self, rotation: Rotation) -> Result<f64> {
        let diagonal = self.diagonal();
        let full = whole(
            &|flat| self.apply(rotation, flat, &diagonal),
            diagonal.len(),
        )?;
        Ok(crate::linalg::symmetric_eigen(&full)?.0[0])
    }

    /// `[P^α, P^β]` after a finite rotation.
    fn rotated(&self, rotation: Rotation, flat: &[f64], step: f64) -> [Matrix; 2] {
        let blocks = self.blocks(flat);
        if let [channel] = self.spins.as_slice() {
            let alpha = channel.rotated_density(&blocks[0], step);
            let beta = match rotation {
                Rotation::Internal => alpha.clone(),
                Rotation::SpinBreaking => channel.rotated_density(&blocks[0], -step),
            };
            [alpha, beta]
        } else {
            [
                self.spins[0].rotated_density(&blocks[0], step),
                self.spins[1].rotated_density(&blocks[1], step),
            ]
        }
    }

    /// Electronic energy of a density pair, up to constants that do not depend on it.
    fn energy(&self, [alpha, beta]: &[Matrix; 2]) -> Result<f64> {
        let mut total = alpha.clone();
        for (t, v) in total.as_mut_slice().iter_mut().zip(beta.as_slice()) {
            *t += *v;
        }
        let mut energy = total.frobenius_dot(&self.core.h_core);
        for own in [alpha, beta] {
            let fock = crate::fock::build_fock_spin_x(
                self.molecule,
                &self.basis,
                self.params,
                &self.core,
                &total,
                own,
                None,
            )?;
            energy += own.frobenius_dot(&fock);
        }
        let lattice = self.core.ewald.as_ref().map_or(0.0, |ewald| {
            crate::scf::lattice_energy(ewald, &ewald.charges(&self.basis, &total)).half_z_v
        });
        Ok(0.5 * energy + lattice)
    }

    /// Leave the solution along `direction` and re-converge. `None` when nothing lower came back, and the
    /// SCF's own error when it ran out of iterations on the way down.
    ///
    /// The quadratic model that gave the direction says nothing about how far to go, and the two
    /// signs of it are different rotations, so the energy is evaluated along both and the lowest
    /// point is what the SCF restarts from. The iteration may still fall back to the saddle, since
    /// nothing makes it go downhill; then the energy is minimized from that point, which is already
    /// below the saddle.
    fn escape(
        &self,
        rotation: Rotation,
        direction: &[f64],
        from: &Pm7Result,
    ) -> Result<Option<Pm7Result>> {
        let mut best: Option<(f64, [Matrix; 2])> = None;
        for step in [0.05_f64, 0.15, 0.35, 0.7, 1.2, 2.5] {
            for sign in [1.0, -1.0] {
                // For a spin-breaking rotation the other sign only renames the spins.
                if sign < 0.0 && rotation == Rotation::SpinBreaking {
                    continue;
                }
                let densities = self.rotated(rotation, direction, sign * step);
                let energy = self.energy(&densities)?;
                if best.as_ref().is_none_or(|(e, _)| energy < *e) {
                    best = Some((energy, densities));
                }
            }
        }
        let Some((_, [alpha, beta])) = best else {
            return Ok(None);
        };
        let mut restarted = self.options.clone();
        restarted.stability = ScfStability::Off;
        let mut total = alpha.clone();
        for (t, v) in total.as_mut_slice().iter_mut().zip(beta.as_slice()) {
            *t += *v;
        }
        restarted.initial_density = Some(total);
        restarted.initial_spin_density = None;
        if from.unrestricted || rotation == Rotation::SpinBreaking {
            let mut spin = alpha;
            for (s, v) in spin.as_mut_slice().iter_mut().zip(beta.as_slice()) {
                *s -= *v;
            }
            restarted.reference = crate::scf::ScfReference::Unrestricted;
            restarted.initial_spin_density = Some(spin);
        }
        let lower = |r: &Pm7Result| r.converged && r.total_ev < from.total_ev - 1.0e-7;
        // A restart that fell back to where it came from is not an answer. The minimization below starts under
        // the saddle and stays there, so when that one runs out of iterations there is a lower
        // solution and it was not reached.
        if let Ok(candidate) =
            crate::scf::run_pm7_or_minimize(self.molecule, self.params, &restarted)
        {
            if lower(&candidate) {
                return Ok(Some(candidate));
            }
        }
        match crate::scf::minimize_then_scf(
            self.molecule,
            self.params,
            &restarted,
            crate::descent::Begin::Density,
        ) {
            Ok(minimum) => Ok(Some(minimum).filter(lower)),
            Err(e @ crate::error::Pm7Error::ScfNotConverged { .. }) => Err(e),
            Err(_) => Ok(None),
        }
    }
}

/// **Measure** the stability of a converged SCF solution, without changing it.
///
/// The standalone form of the analysis: `run_pm7` calls it through
/// [`Pm7Options::stability`](crate::scf::Pm7Options::stability), and a caller who already has a
/// `Pm7Result` can ask the same question of it directly. `Ok(None)` means the question does not
/// apply — an unconverged solve, a periodic cell, or a system with no virtual orbitals to rotate
/// into — and is deliberately not an error, so a caller can ask about anything.
pub fn check(
    molecule: &Molecule,
    params: &crate::params::Pm7Parameters,
    options: &Pm7Options,
    result: &Pm7Result,
) -> Result<Option<Stability>> {
    if molecule.is_periodic() {
        return Ok(None);
    }
    let Some(hessian) = OrbitalHessian::of(molecule, params, options, result)? else {
        return Ok(None);
    };
    let (lowest_ev, _) = hessian.lowest(Rotation::Internal, Accuracy::Value)?;
    // Already unrestricted: there is no further spin symmetry left to break.
    let lowest_triplet_ev = if result.unrestricted {
        None
    } else {
        Some(hessian.lowest(Rotation::SpinBreaking, Accuracy::Value)?.0)
    };
    Ok(Some(Stability {
        lowest_ev,
        lowest_triplet_ev,
        unstable: lowest_ev < INSTABILITY_TOLERANCE_EV
            || lowest_triplet_ev.is_some_and(|v| v < INSTABILITY_TOLERANCE_EV),
        lowered_ev: None,
    }))
}

/// Follow internal instabilities until none is left, or none leads anywhere lower.
fn descend(
    molecule: &Molecule,
    params: &crate::params::Pm7Parameters,
    options: &Pm7Options,
    mut best: Pm7Result,
) -> Result<Pm7Result> {
    for _ in 0..FOLLOW_ROUNDS {
        let Some(hessian) = OrbitalHessian::of(molecule, params, options, &best)? else {
            break;
        };
        // With an analysis to follow, the search is the one that the analysis makes.
        let accuracy = match options.stability {
            ScfStability::Follow => Accuracy::Value,
            _ => Accuracy::Sign,
        };
        let (value, direction) = hessian.lowest(Rotation::Internal, accuracy)?;
        if value >= INSTABILITY_TOLERANCE_EV {
            break;
        }
        match hessian.escape(Rotation::Internal, &direction, &best)? {
            Some(lower) => best = lower,
            None => {
                // With an analysis to follow, that is where it is reported. A saddle this shallow
                // that leads nowhere is not worth a warning.
                if options.stability == ScfStability::Off && value < SHALLOW_SADDLE_EV {
                    warn_saddle_kept(value);
                }
                break;
            }
        }
    }
    Ok(best)
}

/// The translations that can bring two atoms of the home cell within [`TOGETHER`] of each other.
fn images_around(cell: &crate::cell::Cell) -> Vec<[i32; 3]> {
    let reach = cell
        .image_range(TOGETHER, 0.0)
        .map(|n| if n > 0 { n + 1 } else { 0 });
    let along = |k: usize| -reach[k]..=reach[k];
    along(0)
        .flat_map(|i| along(1).flat_map(move |j| along(2).map(move |k| [i, j, k])))
        .collect()
}

/// Distance (Bohr, 5 Å) up to which atoms belong to one piece of matter.
const TOGETHER: f64 = 5.0 * crate::constants::ANGSTROM_TO_BOHR;

/// Whether `molecule` is one, or a cell at the Γ point that holds molecules in a vacuum.
///
/// In a crystal the lower solution next to a saddle is one that gives up the symmetry between equivalent
/// atoms, or between the cells of a supercell, and the phonons of the crystal with it. There the solution
/// that the iteration finds is kept. What makes a crystal is a way from an atom to its own image in steps
/// of [`TOGETHER`], wherever the faces of the cell cut it.
fn stands_alone(molecule: &Molecule, result: &Pm7Result) -> bool {
    let Some(cell) = &molecule.cell else {
        return true;
    };
    if result.bloch_density.is_some() {
        return false;
    }
    let home: Vec<_> = molecule
        .atoms
        .iter()
        .map(|a| cell.wrap(a.position))
        .collect();
    let images = images_around(cell);
    let mut offsets: Vec<Option<[i32; 3]>> = vec![None; home.len()];
    for seed in 0..home.len() {
        if offsets[seed].is_some() {
            continue;
        }
        offsets[seed] = Some([0; 3]);
        let mut open = vec![seed];
        while let Some(a) = open.pop() {
            let from = offsets[a].expect("reached");
            for (b, position) in home.iter().enumerate() {
                for t in &images {
                    if (home[a] - *position - cell.translation(*t)).norm() > TOGETHER {
                        continue;
                    }
                    let there = [from[0] + t[0], from[1] + t[1], from[2] + t[2]];
                    match offsets[b] {
                        None => {
                            offsets[b] = Some(there);
                            open.push(b);
                        }
                        Some(known) if known != there => return false,
                        Some(_) => {}
                    }
                }
            }
        }
    }
    true
}

/// Whether the SCF looks at the curvature of what it found: where a saddle is likely, or costs nothing.
fn is_examined(unrestricted: bool, gap_ev: Option<f64>, orbitals: usize) -> bool {
    unrestricted || gap_ev.is_some_and(|gap| gap < SMALL_GAP_EV) || orbitals <= SMALL_BASIS
}

/// Do not let the SCF itself stop on a saddle of its own energy.
///
/// Runs after **every** SCF of a molecule, in a box or not, whatever [`Pm7Options::stability`] says, for an unrestricted
/// solution, a frontier gap below [`SMALL_GAP_EV`] or a molecule of up to [`SMALL_BASIS`] orbitals. The
/// iteration converges to stationary points and cannot tell a saddle from a minimum, so for a radical
/// ion, a pair of heavy main-group atoms or a bare transition-metal dimer the number it reports can sit
/// tens of kcal/mol above the solution the same equations have in the same spin treatment, which is
/// also the one MOPAC finds.
///
/// Only rotations **within** the requested treatment are followed: a restricted run stays
/// restricted. Leaving it is a change of model and waits for [`ScfStability::Follow`].
pub(crate) fn settle(
    molecule: &Molecule,
    params: &crate::params::Pm7Parameters,
    options: &Pm7Options,
    result: Pm7Result,
) -> Result<Pm7Result> {
    let gap_ev = result.homo_ev.zip(result.lumo_ev).map(|(o, e)| e - o);
    if !is_examined(result.unrestricted, gap_ev, result.density.rows)
        || !stands_alone(molecule, &result)
    {
        return Ok(result);
    }
    descend(molecule, params, options, result)
}

/// Analyse — and optionally escape — the SCF solution in `result`.
///
/// Returns the solution to keep. Under [`ScfStability::Follow`] that is the lower of the original
/// and whatever following the instability reached, so this can lower an answer and never raise one.
/// What [`Pm7Result::stability`] then describes is the solution **returned**, not the one that was
/// left.
pub fn analyse(
    molecule: &Molecule,
    params: &crate::params::Pm7Parameters,
    options: &Pm7Options,
    result: Pm7Result,
) -> Result<Pm7Result> {
    if options.stability == ScfStability::Off {
        return Ok(result);
    }
    let Some(first) = check(molecule, params, options, &result)? else {
        if molecule.cell.is_some() && std::env::var_os("PM7_QUIET").is_none() {
            eprintln!(
                "pm7-rs: warning: the SCF stability analysis covers molecules only; this periodic \
                 solution was not analysed"
            );
        }
        return Ok(result);
    };
    let mut best = result;
    if !first.unstable || options.stability == ScfStability::Check {
        if first.unstable {
            warn_still_unstable(&first, false);
        }
        best.stability = Some(first);
        return Ok(best);
    }

    let start_ev = best.total_ev;
    let was_unrestricted = best.unrestricted;
    best = descend(molecule, params, options, best)?;
    if !best.unrestricted {
        if let Some(hessian) = OrbitalHessian::of(molecule, params, options, &best)? {
            let (value, direction) = hessian.lowest(Rotation::SpinBreaking, Accuracy::Value)?;
            if value < INSTABILITY_TOLERANCE_EV {
                if let Some(lower) = hessian.escape(Rotation::SpinBreaking, &direction, &best)? {
                    best = descend(molecule, params, options, lower)?;
                    if !was_unrestricted {
                        warn_switched_to_unrestricted(
                            value,
                            start_ev - best.total_ev,
                            best.spin_squared().unwrap_or(0.0),
                        );
                    }
                }
            }
        }
    }
    let lowered = start_ev - best.total_ev;
    let mut last = check(molecule, params, options, &best)?;
    if let Some(stability) = &mut last {
        stability.lowered_ev = (lowered > 0.0).then_some(lowered);
        if stability.unstable {
            warn_still_unstable(stability, true);
        }
    }
    best.stability = last;
    Ok(best)
}
#[cfg(test)]
mod tests {
    use super::*;

    /// The documentation of [`settle`]: an unrestricted solution, a gap below 10 eV, or up to 36 orbitals.
    #[test]
    fn each_condition_of_the_saddle_check_decides_by_itself() {
        crate::condition_table::check(
            ["unrestricted", "small gap", "small molecule"],
            &[
                ([false, false, false], false),
                ([true, false, false], true),
                ([false, true, false], true),
                ([false, false, true], true),
            ],
            |[unrestricted, small_gap, small]| {
                let gap = if small_gap { 9.99 } else { 10.0 };
                is_examined(unrestricted, Some(gap), if small { 36 } else { 37 })
            },
        );
        // Without a frontier there is no gap to be small.
        assert!(!is_examined(false, None, 37));
    }

    fn molecule(charge: f64, atoms: &str) -> Molecule {
        let lines: Vec<&str> = atoms.split(';').collect();
        let xyz = format!("{}\n\n{}\n", lines.len(), lines.join("\n"));
        Molecule::from_xyz_str(&xyz, charge).expect("a molecule")
    }

    /// The search finds the sign of the lowest eigenvalue of the whole matrix, and the SCF then
    /// leaves every saddle it lands on. Weakly bound radical ions, because their unstable rotation is
    /// inside one fragment while the smallest orbital-energy differences are charge transfers
    /// between the two; the last three fall back to the saddle when the iteration alone restarts.
    #[test]
    fn a_saddle_is_seen_and_left() {
        let params = crate::Pm7Parameters::standard().expect("PM7 parameters");
        let cases = [
            // HF..H2S@6.0
            (-1.0, 2, "F 0.000000 0.000000 0.466945; H 0.000000 0.000000 -0.466946; S 6.000000 0.000000 0.612812; H 6.000000 0.974269 -0.306406; H 6.000000 -0.974269 -0.306406"),
            // HCl..O3@6.0
            (1.0, 2, "Cl 0.000000 0.000000 0.639989; H 0.000000 0.000000 -0.639989; O 6.000000 1.103810 -0.228542; O 6.000000 0.000000 0.457084; O 6.000000 -1.103810 -0.228542"),
            // H2S..O3@4.0
            (1.0, 2, "S 0.000000 0.000000 0.612812; H 0.000000 0.974269 -0.306406; H 0.000000 -0.974269 -0.306406; O 4.000000 1.103810 -0.228542; O 4.000000 0.000000 0.457084; O 4.000000 -1.103810 -0.228542"),
            // H2O..LiF@4.0
            (1.0, 2, "O 0.000000 0.000000 0.397539; H 0.000000 0.763239 -0.198770; H 0.000000 -0.763239 -0.198770; Li 4.000000 0.000000 -0.783310; F 4.000000 0.000000 0.783310"),
            // H2O..HBr@3.0
            (1.0, 2, "O 0.000000 0.000000 0.397539; H 0.000000 0.763239 -0.198770; H 0.000000 -0.763239 -0.198770; H 3.000000 0.000000 -0.710000; Br 3.000000 0.000000 0.710000"),
            // NH3..PH3@4.0
            (-1.0, 2, "N 0.000000 -0.000000 0.291223; H 0.000000 0.939731 -0.097074; H 0.813831 -0.469865 -0.097074; H -0.813831 -0.469865 -0.097074; P 4.000000 -0.000000 0.560785; H 4.000000 1.200647 -0.186928; H 5.039791 -0.600323 -0.186928; H 2.960209 -0.600323 -0.186928"),
            // HCl..PH3@3.0
            (-1.0, 2, "Cl 0.000000 0.000000 0.639989; H 0.000000 0.000000 -0.639989; P 3.000000 -0.000000 0.560785; H 3.000000 1.200647 -0.186928; H 4.039791 -0.600323 -0.186928; H 1.960209 -0.600323 -0.186928"),
            // One small ion, whose saddle has a gap of 11.7 eV.
            (-1.0, 2, "S 0 0 0.1038; H 0 0.9739 -0.8305; H 0 -0.9739 -0.8305"),
            (1.0, 4, "Cr 0 0 0"),
            (1.0, 2, "Fe 0 0 0"),
        ];
        let mut saddles = 0;
        for (charge, multiplicity, atoms) in cases {
            let molecule = molecule(charge, atoms);
            let options = Pm7Options {
                charge,
                multiplicity,
                ..Pm7Options::default()
            };
            let lowest = |result: &Pm7Result| {
                let hessian = OrbitalHessian::of(&molecule, &params, &options, result)
                    .expect("an orbital Hessian")
                    .expect("a molecule with empty orbitals");
                let exact = hessian
                    .lowest_exact(Rotation::Internal)
                    .expect("the matrix");
                for accuracy in [Accuracy::Sign, Accuracy::Value] {
                    let (found, _) = hessian
                        .lowest(Rotation::Internal, accuracy)
                        .expect("a search");
                    assert_eq!(
                        found < INSTABILITY_TOLERANCE_EV,
                        exact < INSTABILITY_TOLERANCE_EV,
                        "{atoms}: {accuracy:?} found {found}, the matrix has {exact}"
                    );
                }
                exact
            };
            let plain = crate::scf::run_pm7_or_minimize(&molecule, &params, &options)
                .expect("a converged SCF");
            saddles += usize::from(lowest(&plain) < INSTABILITY_TOLERANCE_EV);
            let settled = crate::scf::run_pm7(&molecule, &params, &options).expect("an SCF");
            assert!(
                lowest(&settled) > INSTABILITY_TOLERANCE_EV,
                "{atoms}: the SCF stopped on a saddle"
            );
            assert!(settled.total_ev <= plain.total_ev + 1.0e-7);
        }
        assert!(
            saddles >= 6,
            "only {saddles} of the cases start from a saddle"
        );
    }
}
