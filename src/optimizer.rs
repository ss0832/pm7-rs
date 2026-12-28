// SPDX-License-Identifier: GPL-3.0-or-later

//! Geometry optimization: the coordinates, and on request the lattice, that minimize the energy.
//!
//! The method is limited-memory BFGS with a backtracking line search (Nocedal and Wright, *Numerical
//! Optimization*, algorithms 7.4 and 3.1) on the analytic gradient of [`crate::gradient`] and the
//! stress of [`crate::stress`]. The options and the results are in atomic units; the search itself
//! runs on lengths in Bohr and energies in eV.

use crate::cell::Cell;
use crate::constants::{EV_TO_HARTREE, HARTREE_TO_EV};
use crate::error::{Pm7Error, Result};
use crate::gradient::closed_form_gradient;
use crate::linalg::Matrix;
use crate::math::{Mat3, Vec3};
use crate::params::Pm7Parameters;
use crate::scf::{run_pm7, Pm7Options, Pm7Result};
use crate::stability::ScfStability;
use crate::system::Molecule;
use std::collections::VecDeque;

#[derive(Clone, Debug)]
pub struct OptOptions {
    pub max_iter: usize,
    /// Convergence on the max gradient component (Hartree/Bohr).
    pub gtol: f64,
    /// L-BFGS history length.
    pub history: usize,
    /// Run an SCF stability analysis every `n` steps, and switch to following instabilities for the
    /// rest of the run once one is found. `0` (the default) never looks.
    ///
    /// **Because a geometry optimization can walk into an instability it did not start with.** The
    /// classic case is a bond stretching: H₂ is a perfectly good closed shell at 0.74 Å and is
    /// triplet-unstable by 1.5 Å, so an optimization that begins stable can end on a solution
    /// 100 kcal/mol above the right one, with every step converged and every gradient consistent.
    /// Checking periodically costs about one CPHF solve per check, which is why it is periodic
    /// rather than every step — and why finding one instability turns following on permanently
    /// instead of re-deciding each time. The geometry the run converges to is always checked: an
    /// optimization does not stop at a stationary point of the wrong solution.
    ///
    /// Refused together with [`Self::dandc`], which has no orbitals to analyse.
    pub stability_every: usize,
    /// Relax the **lattice** as well as the atoms. Opt-in, so no published number moves.
    ///
    /// Off, the optimizer relaxes atomic coordinates in a fixed cell and can leave an arbitrarily
    /// large stress standing. Measured: a diamond cell at `a = 3.75 Å` on a 2×2×2 mesh reports
    /// `converged: true after 0 iterations` with a max gradient of `7e-16 Hartree/Bohr` — and −29.6 GPa
    /// of pressure. Both statements are true; the atoms genuinely are at their minimum *for that
    /// cell*, and the cell is 2 % too big. Turning this on relaxes it in four iterations to
    /// `a = 3.6751 Å`, 0.076 eV lower — and in six from a compressed `a = 3.40 Å` start, to the
    /// same lattice constant within 6e-6 relative.
    ///
    /// The variables are the symmetric strains within the periodic directions.
    ///
    /// Requires a stress, so it is refused for a molecule, for `PbcMode::MopacCluster`, and under
    /// an external field — [`crate::stress::analytic_stress`]'s own refusals, surfaced here rather
    /// than silently becoming an atoms-only run.
    pub relax_cell: bool,
    /// Convergence on the largest free stress component, Hartree/Bohr^dim. Only read when
    /// [`Self::relax_cell`] is on.
    ///
    /// **Separate from `gtol` on purpose.** The two quantities have different units and different
    /// magnitudes, so a single mixed norm over the combined L-BFGS vector would let a converged
    /// force hide an unconverged stress — the run would stop, report success, and leave a cell
    /// under pressure.
    pub stress_tol: f64,
    /// Drive the optimization with the **divide-and-conquer** SCF instead of the exact cubic one.
    ///
    /// The energy and the gradient then come from [`crate::dandc::run_dandc`] and
    /// [`crate::dandc::dandc_derivatives`], which is the whole point: a geometry optimization is
    /// tens to hundreds of energy-and-gradient evaluations, so it is exactly the workload where
    /// linear scaling pays, and it was the one driver divide and conquer could not reach.
    ///
    /// The assembled density is not the exact SCF density, so the energy and gradient carry a
    /// residual that shrinks with the buffer (`docs/divide_and_conquer.md`). Below a 7 Å buffer the
    /// accuracy falls off a cliff, and below roughly 350 atoms the exact SCF is both faster *and*
    /// exact — so this is opt-in and stays opt-in.
    pub dandc: Option<crate::dandc::DandcOptions>,
}

impl Default for OptOptions {
    fn default() -> Self {
        Self {
            max_iter: 200,
            // 0.001 eV/Bohr.
            gtol: 1.0e-3 * EV_TO_HARTREE,
            history: 8,
            relax_cell: false,
            // 5e-6 eV/Bohr^3, and 1 eV/Bohr^3 is about 1081 GPa, so this is roughly 0.005 GPa: tight enough that a relaxed
            // cell is relaxed, loose enough not to chase SCF noise, since a stress is a derivative
            // of the density and inherits its convergence.
            stress_tol: 5.0e-6 * EV_TO_HARTREE,
            dandc: None,
            stability_every: 0,
        }
    }
}

/// The lattice degrees of freedom, when `--opt-cell` is on.
///
/// # Strain, not lattice vectors
///
/// The variables are the six (or three, or one) components of a symmetric strain `ε`, with the
/// cell `h = (I + ε)h₀` and the atoms carried along affinely, `R_A = (I + ε)q_A`. Two things make
/// that the right parameterization rather than "optimize the nine numbers in `h`":
///
/// * **the stress is exactly conjugate to it.** `σ = (1/Ω)∂E/∂ε` is the definition of the stress
///   tensor, so `∂E/∂ε = Ωσ` needs no chain rule and no finite difference — `analytic_stress`
///   already computes it. Against the lattice vectors themselves the derivative would have to be
///   assembled, and would be a second implementation of the same quantity.
/// * **fractional coordinates stay fixed under a pure cell step.** Optimizing `h` with Cartesian
///   atomic coordinates held fixed would shear the atoms out of the cell; carrying them affinely
///   is what makes a cell step and an atomic step independent directions rather than two
///   descriptions of the same motion.
///
/// # Which components are free
///
/// A slab has no lattice vector along its normal, so straining that direction is not a degree of
/// freedom — it is a request to stretch vacuum. The free components are those inside the span of
/// the periodic lattice vectors, so the generators are built in an **orthonormal basis of that
/// span** (Gram–Schmidt on the lattice vectors), giving `dim(dim+1)/2` of them: 6 in 3-D, 3 in
/// 2-D, 1 in 1-D.
///
/// # Units
///
/// The nuclear gradient is eV/Bohr and `∂E/∂ε` is an energy, so putting both into one L-BFGS
/// vector needs a length. The strain variables are `s_k = L·ε_k` with `L = Ω^(1/dim)`, which makes
/// `∂E/∂s = Ωσ/L` an eV/Bohr in **every** dimension — `Ω/L` is Bohr² in 3-D against a σ in
/// eV/Bohr³, Bohr in 2-D against eV/Bohr², and dimensionless in 1-D against eV/Bohr. The two
/// convergence tests stay separate regardless, because a mixed norm lets a converged force hide an
/// unconverged stress.
struct CellDof {
    /// The cell at `ε = 0`.
    reference: Cell,
    /// Symmetric, trace-orthonormal generators of the admissible strains.
    generators: Vec<Mat3>,
    /// `Ω^(1/dim)` at the reference cell, in Bohr.
    length: f64,
}

impl CellDof {
    fn new(molecule: &Molecule) -> Result<Option<Self>> {
        let Some(cell) = molecule.cell else {
            return Ok(None);
        };
        let dim = cell.dim();
        // `measure`, not `volume`: the latter returns `None` for anything but a 3-D cell, on
        // purpose, so a caller who needs a volume cannot silently be handed an area. Here the
        // dimension-appropriate measure is exactly what is wanted — `σ` is eV/Bohr^dim and
        // `∂E/∂ε = Ωσ` holds with Ω a length in 1-D and an area in 2-D.
        let measure = cell.measure();
        if !(measure.is_finite() && measure > 0.0) {
            return Err(Pm7Error::InvalidInput(
                "a variable-cell optimization needs a cell with a non-zero measure".into(),
            ));
        }

        // Gram-Schmidt on the lattice vectors: an orthonormal basis of the periodic subspace.
        let mut basis: Vec<Vec3> = Vec::with_capacity(dim);
        for a in cell.vectors() {
            let mut v = *a;
            for u in &basis {
                v = v - *u * u.dot(v);
            }
            let norm = v.norm();
            if norm < 1.0e-10 {
                return Err(Pm7Error::InvalidInput(
                    "the lattice vectors are linearly dependent; a strain basis cannot be built"
                        .into(),
                ));
            }
            basis.push(v / norm);
        }

        // Symmetric generators, orthonormal under the Frobenius inner product so the L-BFGS metric
        // is the obvious one.
        let mut generators = Vec::new();
        for i in 0..dim {
            for j in i..dim {
                let (u, v) = (basis[i], basis[j]);
                let mut g = Mat3::zero();
                for a in 0..3 {
                    for b in 0..3 {
                        let value = if i == j {
                            u.get(a) * v.get(b)
                        } else {
                            (u.get(a) * v.get(b) + v.get(a) * u.get(b)) / std::f64::consts::SQRT_2
                        };
                        g.set(a, b, value);
                    }
                }
                generators.push(g);
            }
        }

        Ok(Some(Self {
            reference: cell,
            generators,
            length: measure.powf(1.0 / dim as f64),
        }))
    }

    fn count(&self) -> usize {
        self.generators.len()
    }

    /// `ε` from the scaled variables.
    fn strain(&self, s: &[f64]) -> Mat3 {
        let mut eps = Mat3::zero();
        for (value, generator) in s.iter().zip(&self.generators) {
            for a in 0..3 {
                for b in 0..3 {
                    eps.set(
                        a,
                        b,
                        eps.get(a, b) + value / self.length * generator.get(a, b),
                    );
                }
            }
        }
        eps
    }

    /// `∂E/∂s_k = Ω⟨σ, G_k (I + ε)⁻¹⟩ / L`, and the largest free stress component for the separate
    /// test.
    ///
    /// The stress is the derivative with respect to a further strain of the **current** cell,
    /// `h → (I + δ)h`, while the variable is the strain of the reference one, `h = (I + ε)h₀`.
    /// `δ = dε (I + ε)⁻¹` connects them.
    fn gradient(&self, stress: &Mat3, strain: &Mat3, measure: f64) -> (Vec<f64>, f64) {
        let inverse = Mat3::identity().plus(strain).inverse();
        let mut out = Vec::with_capacity(self.generators.len());
        // The stress within the directions that repeat, put together again from its components along the
        // generators: those depend on the order of the lattice vectors, and its elements do not.
        let mut free = Mat3::zero();
        for generator in &self.generators {
            let pulled = generator.mul_mat(&inverse);
            let (mut component, mut contracted) = (0.0_f64, 0.0_f64);
            for a in 0..3 {
                for b in 0..3 {
                    component += stress.get(a, b) * generator.get(a, b);
                    contracted += stress.get(a, b) * pulled.get(a, b);
                }
            }
            free = free.plus(&generator.scaled(component));
            out.push(measure * contracted / self.length);
        }
        let elements = (0..3).flat_map(|a| (0..3).map(move |b| (a, b)));
        let worst = elements.fold(0.0_f64, |worst, (a, b)| worst.max(free.get(a, b).abs()));
        (out, worst)
    }
}

/// One energy-and-gradient evaluation, from whichever driver `opt` selects, in eV and Bohr.
struct Evaluation {
    energy_ev: f64,
    /// What the forces and the stress are the derivative of, and so what the line search compares:
    /// the electronic free energy. It is `energy_ev` unless the occupations are smeared.
    free_energy_ev: f64,
    heat_of_formation_kcal: f64,
    gradient: Vec<Vec3>,
    max_gradient: f64,
    /// The exact SCF, when that is what produced this. `None` under divide and conquer, which has
    /// no `Pm7Result` to hand back.
    scf: Option<Pm7Result>,
    /// `σ` in eV/Bohr^dim, computed only when the cell is being relaxed. Both drivers can supply
    /// one for a periodic cell.
    stress: Option<Mat3>,
}

fn evaluate(
    molecule: &Molecule,
    params: &Pm7Parameters,
    scf_options: &Pm7Options,
    opt: &OptOptions,
    want_stress: bool,
) -> Result<Evaluation> {
    let Some(dandc) = opt.dandc.as_ref() else {
        let g = closed_form_gradient(molecule, params, scf_options)?;
        let stress = if want_stress {
            // `analytic_stress`'s refusals — an external field, `PbcMode::MopacCluster` — reach
            // the caller here rather than being swallowed into an atoms-only run that reports
            // success.
            let found = crate::stress::analytic_stress(molecule, params, scf_options, &g.scf)?;
            Some(found.stress.scaled(HARTREE_TO_EV))
        } else {
            None
        };
        return Ok(Evaluation {
            energy_ev: g.energy_ev,
            free_energy_ev: g.scf.free_energy_ev(),
            heat_of_formation_kcal: g.scf.heat_of_formation_kcal,
            max_gradient: g.max_gradient * HARTREE_TO_EV,
            gradient: g.gradient.iter().map(|v| *v * HARTREE_TO_EV).collect(),
            scf: Some(g.scf),
            stress,
        });
    };
    let result = crate::dandc::run_dandc(molecule, params, scf_options, dandc)?;
    let d = crate::dandc::dandc_derivatives(molecule, params, scf_options, &result)?;
    let gradient: Vec<Vec3> = d.gradient.iter().map(|v| *v * HARTREE_TO_EV).collect();
    let max_gradient = gradient
        .iter()
        .flat_map(|v| [v.x, v.y, v.z])
        .fold(0.0_f64, |m, v| m.max(v.abs()));
    let stress = if want_stress {
        let found = d.stress.ok_or_else(|| {
            Pm7Error::InvalidInput(
                "a variable-cell optimization needs a stress, and divide and conquer returns one \
                 only for a periodic cell"
                    .into(),
            )
        })?;
        Some(found.scaled(HARTREE_TO_EV))
    } else {
        None
    };
    Ok(Evaluation {
        heat_of_formation_kcal: crate::scf::heat_of_formation_from_total(
            molecule,
            params,
            scf_options,
            d.energy_ev,
        )?,
        energy_ev: d.energy_ev,
        free_energy_ev: d.free_energy_ev,
        gradient,
        max_gradient,
        scf: None,
        stress,
    })
}

/// Whether the SCF solution is examined at this step: every `every` steps and at the end, once.
fn check_is_due(
    every: usize,
    follows: bool,
    at_the_end: bool,
    iterations: usize,
    checked: Option<usize>,
) -> bool {
    every > 0 && !follows && (at_the_end || iterations % every == 0) && checked != Some(iterations)
}

/// Say that a calculation of its own at the final structure ends higher than the solution followed to
/// it, by `above` eV. `PM7_QUIET` silences it.
fn warn_not_the_solution_of_a_new_run(above: f64) {
    if above <= LOWER_SOLUTION_EV || std::env::var_os("PM7_QUIET").is_some() {
        return;
    }
    eprintln!(
        "pm7-rs: the optimization followed an SCF solution to this structure that a new calculation there \
         does not find: that one ends {above:.3} eV higher. The structure is the minimum of the lower \
         solution. A gradient, frequencies or another optimization started from it use the higher one. \
         Set PM7_QUIET to silence this."
    );
}

/// The energy alone, for the line search: [`Evaluation::free_energy_ev`].
fn evaluate_energy(
    molecule: &Molecule,
    params: &Pm7Parameters,
    scf_options: &Pm7Options,
    opt: &OptOptions,
) -> Result<f64> {
    let Some(dandc) = opt.dandc.as_ref() else {
        return Ok(run_pm7(molecule, params, scf_options)?.free_energy_ev());
    };
    let result = crate::dandc::run_dandc(molecule, params, scf_options, dandc)?;
    Ok(crate::dandc::dandc_derivatives(molecule, params, scf_options, &result)?.free_energy_ev)
}

#[derive(Clone, Debug)]
pub struct OptStep {
    pub energy_ev: f64,
    pub heat_of_formation_kcal: f64,
    /// Largest gradient component at this step, Hartree/Bohr.
    pub max_gradient: f64,
    /// Largest free stress component at this step, Hartree/Bohr^dim. Zero when the cell is fixed —
    /// there is no stress *degree of freedom* then, and reporting the fixed-cell stress here would
    /// read as something the optimizer was working on.
    pub max_stress: f64,
    pub positions: Vec<Vec3>,
    /// The cell at this step, so a variable-cell trajectory can be replayed. `None` for a
    /// molecule, and constant through a fixed-cell run.
    pub cell: Option<Cell>,
}

impl OptStep {
    /// [`Self::energy_ev`] in Hartree.
    pub fn energy_hartree(&self) -> f64 {
        self.energy_ev * crate::constants::EV_TO_HARTREE
    }
}

#[derive(Clone, Debug)]
pub struct OptResult {
    pub molecule: Molecule,
    /// The exact SCF at the final geometry. `None` under [`OptOptions::dandc`], which produces no
    /// [`Pm7Result`] -- use `energy_ev` and `heat_of_formation_kcal`, which are always present.
    pub scf: Option<Pm7Result>,
    /// Total energy at the final geometry, eV. Available from either driver.
    pub energy_ev: f64,
    /// Heat of formation at the final geometry, kcal/mol. Available from either driver.
    pub heat_of_formation_kcal: f64,
    pub converged: bool,
    /// Steps taken: zero when the starting geometry already satisfied the thresholds.
    pub iterations: usize,
    pub trajectory: Vec<OptStep>,
}

impl OptResult {
    /// [`Self::energy_ev`] in Hartree.
    pub fn energy_hartree(&self) -> f64 {
        self.energy_ev * crate::constants::EV_TO_HARTREE
    }
}

/// Minimize the energy over the atomic coordinates and, with [`OptOptions::relax_cell`], the lattice.
///
/// Running out of iterations, or of steps that lower the energy, is not an error:
/// [`OptResult::converged`] says whether the thresholds were met.
pub fn optimize(
    molecule: &Molecule,
    params: &Pm7Parameters,
    scf_options: &Pm7Options,
    opt: &OptOptions,
) -> Result<OptResult> {
    refuse_a_check_that_would_not_happen(molecule, opt)?;
    for (name, value) in [("gtol", opt.gtol), ("stress_tol", opt.stress_tol)] {
        if !value.is_finite() || value <= 0.0 {
            return Err(Pm7Error::InvalidInput(format!(
                "{name} must be finite and positive, not {value}"
            )));
        }
    }
    let mut surface = Surface {
        params,
        scf_options: scf_options.clone(),
        opt,
        reference: molecule.clone(),
        lattice: lattice_variables(molecule, opt)?,
        first_density: (
            scf_options.initial_density.clone(),
            scf_options.initial_spin_density.clone(),
        ),
        following: false,
    };
    let mut here = surface.visit(surface.start())?;
    surface.stay_on_the_solution_of(&here);
    let mut trajectory = vec![here.record()];
    let mut model = CurvatureModel::new(opt.history);
    let mut iterations = 0;
    // The step whose geometry was last found to sit on a minimum of the SCF.
    let mut checked = None;

    loop {
        // Ask, every so often and before stopping, whether the SCF solution the gradients belong to is
        // a minimum. Once one is not, the rest of the run follows instabilities.
        let follows = surface.scf_options.stability == ScfStability::Follow;
        if check_is_due(
            opt.stability_every,
            follows,
            here.converged(opt),
            iterations,
            checked,
        ) {
            checked = Some(iterations);
            if surface.is_on_an_unstable_solution(&mut here)? {
                surface.scf_options.stability = ScfStability::Follow;
                // Energy, gradient and curvature all belong to the solution being left.
                here = surface.visit(here.x)?;
                trajectory.push(here.record());
                model = CurvatureModel::new(opt.history);
            }
        }
        let mut onward = None;
        if !here.converged(opt) && iterations < opt.max_iter {
            let mut direction = model.descent_direction(&here.slope);
            surface.limit_step(&mut direction);
            // `None` where nothing along the direction is lower: as far as the gradient leads.
            onward = surface.search_along(&here, &direction);
            if onward.is_none() && !model.is_empty() {
                // The curvature learnt on the way may be of another place. The slope itself is not.
                model = CurvatureModel::new(opt.history);
                let mut direction = model.descent_direction(&here.slope);
                surface.limit_step(&mut direction);
                onward = surface.search_along(&here, &direction);
            }
        }
        let Some(x) = onward else {
            // A calculation of its own at this structure may find a lower solution than the one followed.
            if let Some(lower) = surface.lower_solution_at(&here)? {
                surface.stay_on_the_solution_of(&lower);
                here = lower;
                trajectory.push(here.record());
                model = CurvatureModel::new(opt.history);
                continue;
            }
            break;
        };
        let next = surface.visit(x)?;
        surface.stay_on_the_solution_of(&next);
        model.learn(&here, &next);
        here = next;
        iterations += 1;
        trajectory.push(here.record());

        // Strains are counted from the reference cell. Well before their range ends, count from here.
        if surface.lattice.is_some() && surface.strain(&here.x).max_abs() > MAX_STRAIN / 2.0 {
            surface.lattice = lattice_variables(&here.molecule, opt)?;
            surface.reference = here.molecule;
            here = surface.visit(surface.start())?;
            model = CurvatureModel::new(opt.history);
        }
    }

    Ok(OptResult {
        converged: here.converged(opt),
        molecule: here.molecule,
        scf: here.at.scf,
        energy_ev: here.at.energy_ev,
        heat_of_formation_kcal: here.at.heat_of_formation_kcal,
        iterations,
        trajectory,
    })
}

/// `stability_every` where the analysis has nothing to look at would be a check that never happens.
fn refuse_a_check_that_would_not_happen(molecule: &Molecule, opt: &OptOptions) -> Result<()> {
    if opt.stability_every == 0 {
        return Ok(());
    }
    if opt.dandc.is_some() {
        return Err(Pm7Error::InvalidInput(
            "`stability_every` analyses the orbitals of the exact SCF, and a divide-and-conquer \
             optimization has none. Drop one of the two."
                .into(),
        ));
    }
    if molecule.cell.is_some() {
        return Err(Pm7Error::InvalidInput(
            "`stability_every` runs the SCF stability analysis, which covers molecules only".into(),
        ));
    }
    Ok(())
}

fn lattice_variables(molecule: &Molecule, opt: &OptOptions) -> Result<Option<CellDof>> {
    if !opt.relax_cell {
        return Ok(None);
    }
    if molecule.cell.is_none() {
        return Err(Pm7Error::InvalidInput(
            "`relax_cell` asks for the lattice to be optimized and this system has none. Give it a \
             cell, or drop the flag for an ordinary geometry optimization."
                .into(),
        ));
    }
    CellDof::new(molecule)
}

/// The energy as a function of one vector: three coordinates per atom, then the strains when the
/// lattice is free.
///
/// The coordinates are those of the unstrained cell, so a change of a strain carries the atoms along
/// with the lattice instead of shearing them out of it.
struct Surface<'a> {
    params: &'a Pm7Parameters,
    scf_options: Pm7Options,
    opt: &'a OptOptions,
    /// The structure at the origin of the strains.
    reference: Molecule,
    lattice: Option<CellDof>,
    /// The starting densities the caller gave, if any.
    first_density: (Option<Matrix>, Option<Matrix>),
    /// Whether the SCF starts from the density of the last structure.
    following: bool,
}

/// A point of the [`Surface`] and what was computed there.
struct Point {
    x: Vec<f64>,
    /// The derivative of the energy with respect to `x`.
    slope: Vec<f64>,
    molecule: Molecule,
    at: Evaluation,
    /// The largest free stress component; zero in a fixed cell.
    max_stress: f64,
}

impl Point {
    /// Both thresholds, separately: in a mixed norm a converged force would hide an unconverged stress.
    fn converged(&self, opt: &OptOptions) -> bool {
        self.at.max_gradient < opt.gtol * HARTREE_TO_EV
            && self.max_stress < opt.stress_tol * HARTREE_TO_EV
    }

    fn record(&self) -> OptStep {
        OptStep {
            energy_ev: self.at.energy_ev,
            heat_of_formation_kcal: self.at.heat_of_formation_kcal,
            max_gradient: self.at.max_gradient * EV_TO_HARTREE,
            max_stress: self.max_stress * EV_TO_HARTREE,
            positions: self.molecule.atoms.iter().map(|a| a.position).collect(),
            cell: self.molecule.cell,
        }
    }
}

/// How much lower, in eV, another solution has to be to be another solution.
const LOWER_SOLUTION_EV: f64 = 1.0e-5;
/// Largest displacement of one atom in one step, in Bohr (0.3 Å).
const MAX_ATOM_STEP: f64 = 0.3 * crate::constants::ANGSTROM_TO_BOHR;
/// Largest change of a strain component in one step.
const MAX_STRAIN_STEP: f64 = 0.05;
/// Largest strain component, counted from the starting cell, that is still evaluated.
const MAX_STRAIN: f64 = 0.5;
/// The part of the decrease the slope promises that a step has to deliver (Armijo's condition).
const SUFFICIENT_DECREASE: f64 = 1.0e-4;
/// The line search gives up below this fraction of the proposed step.
const SMALLEST_STEP: f64 = 1.0e-8;

impl Surface<'_> {
    fn coordinates(&self) -> usize {
        3 * self.reference.atoms.len()
    }

    /// The structure the optimization was given: its coordinates, unstrained.
    fn start(&self) -> Vec<f64> {
        let atoms = self.reference.atoms.iter();
        let mut x: Vec<f64> = atoms.flat_map(|a| a.position.to_array()).collect();
        x.resize(
            x.len() + self.lattice.as_ref().map_or(0, CellDof::count),
            0.0,
        );
        x
    }

    fn strain(&self, x: &[f64]) -> Mat3 {
        match &self.lattice {
            Some(lattice) => lattice.strain(&x[self.coordinates()..]),
            None => Mat3::zero(),
        }
    }

    /// The structure at `x`: `R = (I + ε) q` in the cell `(I + ε) h₀`.
    fn structure(&self, x: &[f64]) -> Result<Molecule> {
        let mut out = self.reference.clone();
        for (atom, q) in out.atoms.iter_mut().zip(x.chunks_exact(3)) {
            atom.position = Vec3::new(q[0], q[1], q[2]);
        }
        if let Some(lattice) = &self.lattice {
            let strain = self.strain(x);
            // A cell a hundred times too small is not degenerate, only absurd: its image lists alone
            // would take minutes before the line search could turn the step down.
            if strain.max_abs() > MAX_STRAIN {
                return Err(Pm7Error::InvalidInput(format!(
                    "a strain component of {:.3} is outside the range a relaxation should pass \
                     through",
                    strain.max_abs()
                )));
            }
            out.cell = Some(lattice.reference.strained(&strain)?);
            for atom in &mut out.atoms {
                atom.position += strain.mul_vec(atom.position);
            }
        }
        Ok(out)
    }

    /// Energy and slope at `x`.
    fn visit(&self, x: Vec<f64>) -> Result<Point> {
        let molecule = self.structure(&x)?;
        let free = self.lattice.is_some();
        let at = evaluate(&molecule, self.params, &self.scf_options, self.opt, free)?;
        let strain = self.strain(&x);
        // The chain rule through `R = (I + ε) q`, in which `I + ε` is symmetric.
        let pulled_back = |force: &Vec3| (*force + strain.mul_vec(*force)).to_array();
        let mut slope: Vec<f64> = at.gradient.iter().flat_map(pulled_back).collect();
        let mut max_stress = 0.0;
        if let (Some(lattice), Some(stress), Some(cell)) = (&self.lattice, at.stress, molecule.cell)
        {
            let (by_strain, largest) = lattice.gradient(&stress, &strain, cell.measure());
            slope.extend(by_strain);
            max_stress = largest;
        }
        Ok(Point {
            x,
            slope,
            molecule,
            at,
            max_stress,
        })
    }

    /// Start the SCF of every structure from here on from the density found at `here`.
    ///
    /// Where the equations have several solutions, a fresh start at each structure lands now on one and now
    /// on another, and a search over a surface with steps in it cannot converge.
    fn stay_on_the_solution_of(&mut self, here: &Point) {
        let Some(scf) = here.at.scf.as_ref() else {
            return;
        };
        let molecular_path = self
            .scf_options
            .pbc_for(&here.molecule)
            .is_none_or(|p| matches!(p.kmesh, crate::pbc::KMesh::Gamma));
        let asked_for_two_spins = self.scf_options.multiplicity > 1
            || self.scf_options.reference == crate::scf::ScfReference::Unrestricted;
        if !molecular_path || scf.unrestricted != asked_for_two_spins {
            return;
        }
        self.scf_options.initial_density = Some(scf.density.clone());
        if scf.unrestricted {
            self.scf_options.initial_spin_density = scf.spin_density.clone();
        }
        self.following = true;
    }

    /// The same structure solved from the caller's own starting point, if that ends lower than `here`.
    fn lower_solution_at(&mut self, here: &Point) -> Result<Option<Point>> {
        if !self.following {
            return Ok(None);
        }
        let followed = self.scf_options.clone();
        (
            self.scf_options.initial_density,
            self.scf_options.initial_spin_density,
        ) = self.first_density.clone();
        let fresh = evaluate_energy(&here.molecule, self.params, &self.scf_options, self.opt);
        let lower = match fresh {
            Ok(energy) if energy < here.at.free_energy_ev - LOWER_SOLUTION_EV => {
                Some(self.visit(here.x.clone())?)
            }
            Ok(energy) => {
                warn_not_the_solution_of_a_new_run(energy - here.at.free_energy_ev);
                None
            }
            Err(_) => None,
        };
        self.scf_options = followed;
        Ok(lower)
    }

    /// Analyse the SCF solution at `here`, and leave the verdict in it if it is a minimum.
    fn is_on_an_unstable_solution(&self, here: &mut Point) -> Result<bool> {
        let Some(scf) = here.at.scf.as_mut() else {
            return Ok(false);
        };
        let found = crate::stability::check(&here.molecule, self.params, &self.scf_options, scf)?;
        if found.as_ref().is_some_and(|found| found.unstable) {
            return Ok(true);
        }
        scf.stability = found;
        Ok(false)
    }

    /// Shorten a step, keeping its direction, to what a local model can be trusted with. Where the
    /// surface is flat — two fragments far apart — the quadratic model puts the next point arbitrarily
    /// far away, on top of another atom included.
    fn limit_step(&self, step: &mut [f64]) {
        let (atoms, strains) = step.split_at(self.coordinates());
        let mut excess = 1.0_f64;
        for d in atoms.chunks_exact(3) {
            excess = excess.max(Vec3::new(d[0], d[1], d[2]).norm() / MAX_ATOM_STEP);
        }
        if let Some(lattice) = &self.lattice {
            for d in strains {
                excess = excess.max(d.abs() / lattice.length / MAX_STRAIN_STEP);
            }
        }
        if excess > 1.0 {
            step.iter_mut().for_each(|d| *d /= excess);
        }
    }

    /// The first of the full step, its half, its quarter, … that lowers the energy enough. A point that
    /// cannot be computed (a collapsed cell, an SCF that does not converge) is a step too long.
    fn search_along(&self, here: &Point, direction: &[f64]) -> Option<Vec<f64>> {
        let promised = dot(&here.slope, direction);
        let mut length = 1.0;
        while length >= SMALLEST_STEP {
            let mut x = here.x.clone();
            add_scaled(&mut x, length, direction);
            let energy = self.structure(&x).and_then(|molecule| {
                evaluate_energy(&molecule, self.params, &self.scf_options, self.opt)
            });
            let ceiling = here.at.free_energy_ev + SUFFICIENT_DECREASE * length * promised;
            if energy.is_ok_and(|energy| energy <= ceiling) {
                return Some(x);
            }
            length *= 0.5;
        }
        None
    }
}

/// What the last few steps say about the second derivatives: the limited-memory BFGS approximation to
/// the inverse Hessian.
struct CurvatureModel {
    /// Oldest first.
    pairs: VecDeque<SecantPair>,
    limit: usize,
}

/// A step, the change of the slope over it, and the reciprocal of their product.
struct SecantPair {
    step: Vec<f64>,
    change: Vec<f64>,
    rho: f64,
}

impl CurvatureModel {
    fn new(limit: usize) -> Self {
        Self {
            pairs: VecDeque::new(),
            limit,
        }
    }

    fn is_empty(&self) -> bool {
        self.pairs.is_empty()
    }

    /// Keep the pair of a step along which the slope grew; any other would make the model indefinite.
    fn learn(&mut self, from: &Point, to: &Point) {
        let difference =
            |b: &[f64], a: &[f64]| -> Vec<f64> { b.iter().zip(a).map(|(b, a)| b - a).collect() };
        let step = difference(&to.x, &from.x);
        let change = difference(&to.slope, &from.slope);
        let curvature = dot(&step, &change);
        if curvature > 1.0e-10 {
            self.pairs.push_back(SecantPair {
                step,
                change,
                rho: 1.0 / curvature,
            });
            if self.pairs.len() > self.limit {
                self.pairs.pop_front();
            }
        }
    }

    /// `−H g` by the two-loop recursion, or steepest descent should that point uphill.
    fn descent_direction(&self, slope: &[f64]) -> Vec<f64> {
        let mut r = slope.to_vec();
        let mut weights = Vec::with_capacity(self.pairs.len());
        for pair in self.pairs.iter().rev() {
            let weight = pair.rho * dot(&pair.step, &r);
            add_scaled(&mut r, -weight, &pair.change);
            weights.push(weight);
        }
        let scale = self.initial_scale(slope);
        r.iter_mut().for_each(|v| *v *= scale);
        for (pair, weight) in self.pairs.iter().zip(weights.into_iter().rev()) {
            let correction = pair.rho * dot(&pair.change, &r);
            add_scaled(&mut r, weight - correction, &pair.step);
        }
        if dot(&r, slope) < 0.0 {
            r = slope.to_vec();
        }
        r.iter_mut().for_each(|v| *v = -*v);
        r
    }

    /// The multiple of the identity the recursion starts from: the curvature along the last step, or
    /// before the first one whatever makes the largest component of the step 0.1.
    ///
    /// The largest component of the whole slope and not of the nuclear gradient, which is zero by
    /// symmetry in a strained diamond while the slope along the strain is not.
    fn initial_scale(&self, slope: &[f64]) -> f64 {
        match self.pairs.back() {
            Some(last) => dot(&last.step, &last.change) / dot(&last.change, &last.change),
            None => 0.1 / slope.iter().fold(1.0e-6, |m: f64, v| m.max(v.abs())),
        }
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// `y += a x`.
fn add_scaled(y: &mut [f64], a: f64, x: &[f64]) {
    for (y, x) in y.iter_mut().zip(x) {
        *y += a * x;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `OptOptions::stability_every`: every n-th step and the last one, not twice, and not in a run that follows
    /// instabilities anyway.
    #[test]
    fn each_condition_of_the_stability_check_decides_by_itself() {
        crate::condition_table::check(
            [
                "asked for",
                "follows",
                "at the end",
                "its turn",
                "checked before",
            ],
            &[
                ([true, false, false, true, false], true),
                ([false, false, false, true, false], false),
                ([true, true, false, true, false], false),
                ([true, false, false, false, false], false),
                ([true, false, true, false, false], true),
                ([true, false, false, true, true], false),
            ],
            |[asked, follows, end, turn, before]| {
                let step = if turn { 6 } else { 7 };
                let checked = Some(if before { step } else { step - 1 });
                check_is_due(if asked { 3 } else { 0 }, follows, end, step, checked)
            },
        );
    }

    #[test]
    fn optimizes_water() {
        // Start from a distorted water; expect relaxation toward the PM7 minimum
        // (dHf about -59.24 kcal/mol, r(OH) about 0.96 A, angle about 103.5 deg).
        let xyz = "3\nwater\nO 0.0 0.0 0.0\nH 1.05 0.0 0.0\nH -0.30 1.02 0.0\n";
        let mol = Molecule::from_xyz_str(xyz, 0.0).unwrap();
        let params = Pm7Parameters::standard().unwrap();
        let res = optimize(
            &mol,
            &params,
            &Pm7Options::default(),
            &OptOptions::default(),
        )
        .unwrap();
        eprintln!(
            "opt H2O: converged={} iters={} dHf={:.3} kcal/mol maxgrad={:.2e}",
            res.converged,
            res.iterations,
            res.heat_of_formation_kcal,
            res.trajectory.last().unwrap().max_gradient
        );
        assert!(res.converged);
        assert!((res.heat_of_formation_kcal - (-57.8)).abs() < 0.5);
        assert!(res.trajectory.last().unwrap().energy_ev < res.trajectory[0].energy_ev);
    }
}
