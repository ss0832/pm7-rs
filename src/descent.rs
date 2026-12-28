// SPDX-License-Identifier: GPL-3.0-or-later
//! Direct minimization of the SCF energy, for a molecule, or a crystal at the Γ point, whose SCF
//! iteration does not converge. [`minimize_on_a_mesh`] does the same for a k mesh, with a fixed number of
//! bands filled at every k point: partly filled levels are not variables here.
//!
//! The iteration in [`crate::scf`] looks for a density that reproduces itself and has nothing that
//! forces it to arrive: it can circle for as long as it is allowed to. The energy is a function of
//! the occupied orbitals and bounded below, so following it downhill does arrive. It costs more Fock
//! builds than an SCF that converges, which is why it is only used after one that did not.
//!
//! The variables are the rotations between occupied and empty orbitals, one block per spin:
//! `C_o → orth(C_o + C_v U)`. The step is L-BFGS, preconditioned with the orbital-energy differences
//! and limited by a line search. Directions and gradients are kept in the AO basis as `C_v U C_oᵀ`,
//! so moving one to the next set of orbitals is a projection onto the new occupied and empty spaces.

use crate::basis::Basis;
use crate::error::Result;
use crate::hamiltonian::CoreHamiltonian;
use crate::hessian::submatrix_cols;
use crate::linalg::{symmetric_eigen, Matrix, Side};
use crate::params::Pm7Parameters;
use crate::system::Molecule;

/// `‖[F, P]‖` at which the density is handed back, in eV: the SCF's own convergence test.
const RESIDUAL: f64 = 5.0e-8;
/// Steps the L-BFGS model remembers, and how many when each is a pair of large matrices. Near-degenerate
/// orbitals make the energy flat along some rotations and steep along others, and a short memory then
/// takes thousands of steps.
const HISTORY: usize = 30;
const HISTORY_LARGE: usize = 12;
/// Orbitals above which the shorter memory is used.
const LARGE: usize = 300;
/// Largest single rotation (radians, to first order) a step may contain.
const MAX_ROTATION: f64 = 0.4;

/// One spin's orbitals, with the Fock matrix diagonal inside the occupied and the empty space.
struct Orbitals {
    occupied: Matrix,
    empty: Matrix,
    occupied_ev: Vec<f64>,
    empty_ev: Vec<f64>,
}

impl Orbitals {
    fn from_fock(fock: &Matrix, n_occ: usize) -> Result<Self> {
        let (energies, c) = symmetric_eigen(fock)?;
        let n = fock.rows;
        Ok(Self {
            occupied: submatrix_cols(&c, 0, n_occ),
            empty: submatrix_cols(&c, n_occ, n - n_occ),
            occupied_ev: energies[..n_occ].to_vec(),
            empty_ev: energies[n_occ..].to_vec(),
        })
    }

    /// The orbitals of an idempotent density itself, whose energy is then the one to improve on.
    fn from_density(density: &Matrix, n_occ: usize) -> Result<Self> {
        let mut negated = density.clone();
        for v in negated.as_mut_slice() {
            *v = -*v;
        }
        Self::from_fock(&negated, n_occ)
    }

    fn canonicalize(&mut self, fock: &Matrix) -> Result<()> {
        for (c, ev) in [
            (&mut self.occupied, &mut self.occupied_ev),
            (&mut self.empty, &mut self.empty_ev),
        ] {
            if c.cols == 0 {
                continue;
            }
            let half = fock.gemm(Side::Normal, c, Side::Normal, false);
            let block = c.gemm(Side::Transposed, &half, Side::Normal, false);
            let (values, vectors) = symmetric_eigen(&block)?;
            *c = c.gemm(Side::Normal, &vectors, Side::Normal, false);
            *ev = values;
        }
        Ok(())
    }

    /// `C_vᵀ A C_o`.
    fn project(&self, a: &Matrix) -> Matrix {
        let half = a.gemm(Side::Normal, &self.occupied, Side::Normal, false);
        self.empty
            .gemm(Side::Transposed, &half, Side::Normal, false)
    }

    /// `C_v U C_oᵀ`.
    fn lift(&self, u: &Matrix) -> Matrix {
        let half = self.empty.gemm(Side::Normal, u, Side::Normal, false);
        half.gemm(Side::Normal, &self.occupied, Side::Transposed, false)
    }

    /// The orbitals after a rotation by `step · u`.
    fn rotated(&self, u: &Matrix, step: f64) -> Self {
        let up = self.empty.gemm(Side::Normal, u, Side::Normal, false);
        let down = self.occupied.gemm(Side::Normal, u, Side::Transposed, false);
        let mut occupied = self.occupied.clone();
        for (c, d) in occupied.as_mut_slice().iter_mut().zip(up.as_slice()) {
            *c += step * d;
        }
        let mut empty = self.empty.clone();
        for (c, d) in empty.as_mut_slice().iter_mut().zip(down.as_slice()) {
            *c -= step * d;
        }
        let n_occ = occupied.cols;
        let mut columns: Vec<Vec<f64>> = [&occupied, &empty]
            .iter()
            .flat_map(|m| (0..m.cols).map(|k| (0..m.rows).map(|i| m[(i, k)]).collect()))
            .collect();
        orthonormalize(&mut columns);
        for (k, column) in columns.iter().enumerate() {
            for (i, v) in column.iter().enumerate() {
                if k < n_occ {
                    occupied[(i, k)] = *v;
                } else {
                    empty[(i, k - n_occ)] = *v;
                }
            }
        }
        Self {
            occupied,
            empty,
            occupied_ev: self.occupied_ev.clone(),
            empty_ev: self.empty_ev.clone(),
        }
    }

    fn projector(&self) -> Matrix {
        self.occupied
            .gemm(Side::Normal, &self.occupied, Side::Transposed, false)
    }
}

/// Modified Gram–Schmidt, twice over.
fn orthonormalize(columns: &mut [Vec<f64>]) {
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    for k in 0..columns.len() {
        let (done, rest) = columns.split_at_mut(k);
        let current = &mut rest[0];
        for _ in 0..2 {
            for d in done.iter() {
                let overlap = dot(d, current);
                for (x, y) in current.iter_mut().zip(d) {
                    *x -= overlap * y;
                }
            }
        }
        let norm = dot(current, current).sqrt();
        for x in current.iter_mut() {
            *x /= norm;
        }
    }
}

/// The energy of a set of spin densities (one for a restricted run), with its Fock matrices.
struct Surface<'a> {
    molecule: &'a Molecule,
    basis: &'a Basis,
    params: &'a Pm7Parameters,
    core: &'a CoreHamiltonian,
    /// Electrons per occupied orbital: two for a restricted run.
    weight: f64,
}

impl Surface<'_> {
    /// The part of the lattice's electrostatic energy that `½ Tr P(H + F)` leaves out: the cores in
    /// the potential of the electrons. Zero for a molecule.
    fn lattice(&self, total: &Matrix) -> f64 {
        self.core.ewald.as_ref().map_or(0.0, |ew| {
            crate::scf::lattice_energy(ew, &ew.charges(self.basis, total)).half_z_v
        })
    }

    fn evaluate(&self, densities: &[Matrix]) -> Result<(f64, Vec<Matrix>)> {
        if let [p] = densities {
            let f = crate::fock::build_fock(self.molecule, self.basis, self.params, self.core, p)?;
            let energy = 0.5 * (p.frobenius_dot(&self.core.h_core) + p.frobenius_dot(&f));
            return Ok((energy + self.lattice(p), vec![f]));
        }
        let mut total = densities[0].clone();
        for (t, v) in total.as_mut_slice().iter_mut().zip(densities[1].as_slice()) {
            *t += *v;
        }
        let mut energy = total.frobenius_dot(&self.core.h_core);
        let mut focks = Vec::with_capacity(2);
        for p in densities {
            let f = crate::fock::build_fock_spin(
                self.molecule,
                self.basis,
                self.params,
                self.core,
                &total,
                p,
            )?;
            energy += p.frobenius_dot(&f);
            focks.push(f);
        }
        Ok((0.5 * energy + self.lattice(&total), focks))
    }
}

fn times(mut a: Matrix, factor: f64) -> Matrix {
    for v in a.as_mut_slice() {
        *v *= factor;
    }
    a
}

fn inner(a: &[Matrix], b: &[Matrix]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x.frobenius_dot(y)).sum()
}

fn add(a: &mut [Matrix], factor: f64, b: &[Matrix]) {
    for (x, y) in a.iter_mut().zip(b) {
        for (u, v) in x.as_mut_slice().iter_mut().zip(y.as_slice()) {
            *u += factor * v;
        }
    }
}

/// The orbitals an idempotent density is made of, occupied ones first, each half with the Fock matrix
/// diagonal in it. When the density is stationary they are eigenvectors of the whole matrix.
pub(crate) fn orbitals_of(
    density: &Matrix,
    fock: &Matrix,
    n_occ: usize,
) -> Result<(Vec<f64>, Matrix)> {
    let mut orbitals = Orbitals::from_density(density, n_occ)?;
    orbitals.canonicalize(fock)?;
    let mut energies = orbitals.occupied_ev;
    energies.extend_from_slice(&orbitals.empty_ev);
    let mut coefficients = Matrix::zeros(fock.rows, fock.cols);
    for i in 0..fock.rows {
        for j in 0..fock.cols {
            coefficients[(i, j)] = if j < n_occ {
                orbitals.occupied[(i, j)]
            } else {
                orbitals.empty[(i, j - n_occ)]
            };
        }
    }
    Ok((energies, coefficients))
}

/// What a minimization begins with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Begin {
    /// The orbitals of the start's Fock matrix: one ordinary iteration, for a start that is a guess.
    Fock,
    /// The orbitals the start is made of, so that what comes back is not above it.
    Density,
}

/// Minimize the energy from the densities `start` (one matrix for a restricted run, `[α, β]` for an
/// unrestricted one) at fixed numbers of occupied orbitals.
///
/// What comes back, with the number of steps, is the lowest point reached in `max_steps`; a hard molecule
/// takes on the order of a hundred. The caller's SCF starts from it and has the last word on whether it is a
/// solution.
pub(crate) fn minimize(
    molecule: &Molecule,
    basis: &Basis,
    params: &Pm7Parameters,
    core: &CoreHamiltonian,
    start: &[Matrix],
    n_occ: &[usize],
    begin: Begin,
    max_steps: usize,
) -> Result<(Vec<Matrix>, usize)> {
    let surface = Surface {
        molecule,
        basis,
        params,
        core,
        weight: if start.len() == 1 { 2.0 } else { 1.0 },
    };
    let orbitals = match begin {
        Begin::Fock => orbitals_below(&surface.evaluate(start)?.1, n_occ)?,
        Begin::Density => start
            .iter()
            .zip(n_occ)
            .map(|(p, &n)| Orbitals::from_density(p, n))
            .collect::<Result<Vec<_>>>()?,
    };
    let weighted = |projectors: Vec<Matrix>| -> Vec<Matrix> {
        let scaled = projectors.into_iter().map(|p| times(p, surface.weight));
        scaled.collect()
    };
    let evaluate = |projectors: Vec<Matrix>| surface.evaluate(&weighted(projectors));
    let weights = vec![surface.weight; start.len()];
    let (projectors, _, steps) = follow(&evaluate, &weights, orbitals, f64::NAN, max_steps)?;
    Ok((weighted(projectors), steps))
}

/// The orbitals of each Fock matrix, the lowest `n_occ` of them occupied.
fn orbitals_below(focks: &[Matrix], n_occ: &[usize]) -> Result<Vec<Orbitals>> {
    focks
        .iter()
        .zip(n_occ)
        .map(|(f, &n)| Orbitals::from_fock(f, n))
        .collect()
}

/// [`minimize`] for a crystal on a mesh, where every spin has one block per k point.
///
/// `evaluate` gives the energy per cell and the Fock matrices of a set of projectors, and `weights` how
/// often each block counts. The start is given by its Fock matrices. A complex block is a real one of twice
/// the size, see [`crate::cmatrix::CMatrix::as_real`]: the energy depends on it through what it stands for,
/// so every gradient, and with it every step, keeps that form. `known` is the energy of a solution: when
/// the way down arrives there again, it does not matter by how many digits. Returns the energy as well.
pub(crate) fn minimize_on_a_mesh(
    evaluate: Evaluate,
    weights: &[f64],
    focks: &[Matrix],
    n_occ: &[usize],
    known: f64,
    max_steps: usize,
) -> Result<(Vec<Matrix>, f64)> {
    let orbitals = orbitals_below(focks, n_occ)?;
    let (projectors, energy, _) = follow(evaluate, weights, orbitals, known, max_steps)?;
    Ok((projectors, energy))
}

/// The energy of a set of projectors on occupied orbitals, with its Fock matrices.
type Evaluate<'a> = &'a dyn Fn(Vec<Matrix>) -> Result<(f64, Vec<Matrix>)>;

/// Go down from `orbitals`. `dE = Σ_b w_b Tr F^b dP^b` for the projectors `P^b`.
fn follow(
    evaluate: Evaluate,
    weights: &[f64],
    mut orbitals: Vec<Orbitals>,
    known: f64,
    max_steps: usize,
) -> Result<(Vec<Matrix>, f64, usize)> {
    let at = |orbitals: &[Orbitals]| evaluate(orbitals.iter().map(Orbitals::projector).collect());
    let (mut energy, mut focks) = at(&orbitals)?;
    let mut history: Vec<(Vec<Matrix>, Vec<Matrix>)> = Vec::new();
    let sizes = || orbitals.iter().map(|o| o.occupied.rows);
    let keep = if sizes().any(|n| n > LARGE)
        || sizes().map(|n| n * n).sum::<usize>() > 4 * LARGE * LARGE
    {
        HISTORY_LARGE
    } else {
        HISTORY
    };
    // The step that led here and the gradient it started from.
    let mut last: Option<(Vec<Matrix>, Vec<Matrix>)> = None;

    let mut steps = 0;
    while steps < max_steps {
        steps += 1;
        for (o, f) in orbitals.iter_mut().zip(&focks) {
            o.canonicalize(f)?;
        }
        let transport = |stack: &[Matrix]| -> Vec<Matrix> {
            stack
                .iter()
                .zip(&orbitals)
                .map(|(a, o)| o.lift(&o.project(a)))
                .collect()
        };
        let gradient: Vec<Matrix> = orbitals
            .iter()
            .zip(&focks)
            .zip(weights)
            // dP = C_v U C_oᵀ + transpose.
            .map(|((o, f), w)| o.lift(&times(o.project(f), 2.0 * w)))
            .collect();
        // ‖[F, P]‖ = √2 w ‖C_vᵀ F C_o‖ = ‖gradient‖ / √2.
        let residual = inner(&gradient, &gradient).sqrt() / 2.0_f64.sqrt();
        if residual < RESIDUAL || residual < 1.0e-3 && (energy - known).abs() < 1.0e-5 {
            break;
        }

        history = history
            .iter()
            .map(|(s, y)| (transport(s), transport(y)))
            .collect();
        if let Some((step, before)) = last.take() {
            let mut y = gradient.clone();
            add(&mut y, -1.0, &transport(&before));
            history.push((transport(&step), y));
            if history.len() > keep {
                history.remove(0);
            }
        }
        history.retain(|(s, y)| inner(s, y) > 1.0e-12 * inner(y, y));

        let precondition = |a: &[Matrix]| -> Vec<Matrix> {
            a.iter()
                .zip(&orbitals)
                .zip(weights)
                .map(|((a, o), w)| {
                    let mut u = o.project(a);
                    for (r, ea) in o.empty_ev.iter().enumerate() {
                        for (c, ei) in o.occupied_ev.iter().enumerate() {
                            u[(r, c)] /= 2.0 * w * (ea - ei).max(1.0);
                        }
                    }
                    o.lift(&u)
                })
                .collect()
        };
        let mut direction = gradient.clone();
        let mut alphas = Vec::with_capacity(history.len());
        for (s, y) in history.iter().rev() {
            let alpha = inner(s, &direction) / inner(s, y);
            add(&mut direction, -alpha, y);
            alphas.push(alpha);
        }
        direction = precondition(&direction);
        for ((s, y), alpha) in history.iter().zip(alphas.iter().rev()) {
            let beta = inner(y, &direction) / inner(s, y);
            add(&mut direction, alpha - beta, s);
        }
        if inner(&direction, &gradient) <= 0.0 {
            history.clear();
            direction = precondition(&gradient);
        }
        let mut rotation: Vec<Matrix> = direction
            .iter()
            .zip(&orbitals)
            .map(|(d, o)| o.project(d))
            .collect();
        let largest = rotation
            .iter()
            .flat_map(|u| u.as_slice())
            .fold(0.0_f64, |m, v| m.max(v.abs()));
        let shrink = if largest > MAX_ROTATION {
            MAX_ROTATION / largest
        } else {
            1.0
        };
        for v in rotation.iter_mut().flat_map(|u| u.as_mut_slice()) {
            *v *= -shrink;
        }
        let slope = -shrink * inner(&direction, &gradient);
        let shrunk_largest = shrink * largest;

        // Backtracking line search. Close to the answer the energy change drops below its own
        // rounding, and the full step is taken on trust.
        let mut step = 1.0;
        let mut taken = None;
        for _ in 0..14 {
            let trial: Vec<Orbitals> = orbitals
                .iter()
                .zip(&rotation)
                .map(|(o, u)| o.rotated(u, step))
                .collect();
            let (e, f) = at(&trial)?;
            if e <= energy + 1.0e-4 * step * slope || (step * slope).abs() < 1.0e-9 {
                taken = Some((trial, e, f));
                break;
            }
            let parabola = -slope * step * step / (2.0 * (e - energy - slope * step));
            step = if parabola.is_finite() {
                parabola.clamp(0.1 * step, 0.5 * step)
            } else {
                0.3 * step
            };
        }
        // Where the slope steepens on the way the surface bends down, the model has learnt nothing there and
        // its step is as short as the slope: go further as long as that pays.
        while let Some((_, e, _)) = &taken {
            let reached = *e;
            if reached > energy + step * slope || 2.0 * step * shrunk_largest > MAX_ROTATION {
                break;
            }
            let trial: Vec<Orbitals> = orbitals
                .iter()
                .zip(&rotation)
                .map(|(o, u)| o.rotated(u, 2.0 * step))
                .collect();
            let (e, f) = at(&trial)?;
            if e >= reached {
                break;
            }
            step *= 2.0;
            taken = Some((trial, e, f));
        }
        let Some((next, e, f)) = taken else {
            if history.is_empty() {
                break;
            }
            history.clear();
            continue;
        };
        let moved: Vec<Matrix> = rotation
            .iter()
            .zip(&orbitals)
            .map(|(u, o)| times(o.lift(u), step))
            .collect();
        last = Some((moved, gradient));
        orbitals = next;
        energy = e;
        focks = f;
    }
    let projectors = orbitals.iter().map(Orbitals::projector).collect();
    Ok((projectors, energy, steps))
}
