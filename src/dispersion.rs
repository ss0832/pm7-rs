// SPDX-License-Identifier: GPL-3.0-or-later

//! PM7 post-SCF dispersion correction (D2-style), ported from MOPAC v23.2.5
//! `src/corrections/H_bond_correction_PM6_DH_Dispersion.F90`.
//!
//! `E_disp = −cscale · Σ_{i<j} C6_ij / R_ij⁶ · f_damp(R_ij)` with a Fermi damping
//! function and a Slater–Kirkwood C6 combination rule. The energy is a pairwise
//! function of the interatomic distance, so it is written generically over
//! [`crate::dual::Scalar`] and its analytic gradient/Hessian follow directly.
//!
//! Reference: Korth, Pitoňák, Řezáč, Hobza, *J. Chem. Theory Comput.* **6**, 344
//! (2010). Provenance: MOPAC, Apache-2.0 (c) 2021 Virginia Tech.

use crate::constants::PM7_A0;
use crate::dual::{Dual, Scalar};
use crate::math::{Mat3, Vec3};
use crate::system::Molecule;

// PM7 damping / scaling constants.
const ALPHA: f64 = 15.450118;
const S: f64 = 1.226593;
const CSCALE: f64 = 2.286419;

/// C6 dispersion coefficients (J·nm⁶/mol), index 1..=86; 0 = no parameters.
static C6: [f64; 87] = [
    0.0, 0.16, 0.084, 0.0, 0.0, 5.79, 1.65, 1.11, 0.70, 0.57, 0.45, 0.0, 0.0, 0.0, 0.0, 3.25, 5.79,
    5.97, 3.71, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.04, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    11.60, 4.47, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    25.80, 16.50, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
];

/// R0 van der Waals radii (pm), index 1..=86.
static R0: [f64; 87] = [
    0.0, 156.0, 140.0, 0.0, 0.0, 180.0, 170.0, 155.0, 152.0, 147.0, 154.0, 0.0, 0.0, 0.0, 0.0,
    180.0, 180.0, 175.0, 188.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 140.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 185.0, 202.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 198.0, 216.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
];

/// Slater–Kirkwood effective electron numbers, index 1..=86.
static NEFF: [f64; 87] = [
    0.0, 0.80, 1.42, 0.0, 0.0, 2.16, 2.50, 2.82, 3.15, 3.48, 3.81, 0.0, 0.0, 0.0, 0.0, 4.50, 4.80,
    5.10, 5.40, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.90, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    6.00, 6.30, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    6.95, 7.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
];

#[inline]
fn has_params(z: u8) -> bool {
    let z = z as usize;
    (1..=86).contains(&z) && C6[z] != 0.0 && R0[z] != 0.0 && NEFF[z] != 0.0
}

/// Effective C6 of an atom: a carbon with four bonds (saturated sp³) uses 0.95,
/// otherwise 1.65 (MOPAC `nbonds`-dependent selection).
#[inline]
fn c6_atom(z: u8, nbonds: usize) -> f64 {
    if z == 6 {
        if nbonds == 4 {
            0.95
        } else {
            1.65
        }
    } else {
        C6[z as usize]
    }
}

/// Covalent radii (Å) of MOPAC's `set_up_dentate`, `atomradii_C.F90` `atom_radius_covalent`.
///
/// Not a general-purpose radius table: these numbers decide which carbons PM7 calls saturated,
/// so they are part of the method. MOPAC has no radius for Po, At and most actinides and refuses
/// them; they get 1.5 here, which only matters for a carbon bonded to one.
static BOND_RADIUS: [f64; 87] = [
    0.0, 0.37, 0.32, 1.34, 0.90, 0.82, 0.77, 0.75, 0.73, 0.71, 0.69, 1.54, 1.30, 1.18, 1.11, 1.06,
    1.02, 0.99, 0.97, 1.96, 1.74, 1.44, 1.36, 1.25, 1.27, 1.39, 1.25, 1.26, 1.21, 1.38, 1.31, 1.26,
    1.22, 1.19, 1.16, 1.14, 1.10, 2.11, 1.92, 1.62, 1.48, 1.37, 1.45, 1.56, 1.26, 1.35, 1.31, 1.53,
    1.48, 1.44, 1.41, 1.38, 1.35, 1.33, 1.30, 2.25, 1.98, 1.69, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.60, 1.50, 1.38, 1.46, 1.59, 1.28, 1.37, 1.28, 1.44, 1.49, 1.48,
    1.47, 1.46, 1.5, 1.5, 1.45,
];

/// The separation (Å) below which MOPAC calls two atoms bonded (`set_up_dentate.F90`), zero for
/// a pair that never is.
///
/// `1.1` times the sum of the covalent radii, with exceptions for the pairs that need them. The
/// alkali and heavier alkaline-earth metals make no covalent bonds at all: the carbon of CH3MgCl
/// has three neighbours, not four, and takes the unsaturated `C6`.
fn bond_threshold_angstrom(zi: u8, zj: u8) -> f64 {
    let metal = |z: u8| matches!(z, 3 | 11 | 12 | 19 | 20 | 37 | 38 | 55 | 56);
    if metal(zi) || metal(zj) {
        return 0.0;
    }
    let safety = match (zi.min(zj), zi.max(zj)) {
        (1, 6) => 1.25,
        (5, 7) => 1.0,
        (6, 6 | 7) => 1.2,
        (16, 16) => 1.2,
        _ => 1.1,
    };
    let radius = |z: u8| BOND_RADIUS.get(z as usize).copied().unwrap_or(1.5);
    safety * (radius(zi) + radius(zj))
}

/// Sharpness of the smooth neighbour count, per unit of `r_cut/r − 1`.
///
/// This sets the **width** of the transition, and it is the only thing that does. At a C–H contact
/// (threshold 1.425 Å) the weight runs 0.992 at 1.20 Å, 0.809 at 1.35 Å, 0.500 at the threshold
/// and 0.214 at 1.50 Å — a crossing about 0.1 Å wide, which is broad enough that no force spike
/// replaces the step it removes.
///
/// It does **not** control fidelity to the discrete rule. At an equilibrium C–H of 1.09 Å the
/// weight is 1 − 3.4e-4, so a methane carbon counts 3.99865 rather than 4, and raising this
/// constant to 100 only moves that to 4.00000 while leaving the C6 error unchanged at 0.18 %.
/// That error is the switch below, not the counting, and it was worth measuring before turning a
/// knob that could not have fixed it.
const COUNT_SHARPNESS: f64 = 26.0;

/// Sharpness of the C6 switch, per neighbour.
///
/// This is what sets **fidelity** to the discrete rule, and it needs to be steep. Centred at 3.5
/// neighbours, between the saturated 4 and unsaturated 3 that MOPAC distinguishes:
///
/// | sharpness | C6 at count 4 | error against the discrete 0.95 |
/// |---|---|---|
/// | 12 | 0.951731 | 1.7e-3 |
/// | 25 | 0.950003 | 2.6e-6 |
/// | **40** | **0.950000001** | **1.4e-9** |
///
/// At 40 an integer count reproduces the discrete coefficient to nine digits, so the smooth path
/// differs from the discrete one only where the discrete one has no derivative. Steepness here
/// costs nothing in smoothness: the count it acts on is already spread over ~0.1 Å, so the
/// composite is differentiable in the geometry however sharp this is in count space.
const C6_SWITCH_SHARPNESS: f64 = 40.0;

/// A neighbour's smooth contribution to a coordination number, and its derivative in `r`.
///
/// `1/(1 + exp(−k(r_cut/r − 1)))`, which is 1 well inside the threshold, ½ at it, and 0 outside.
/// The reciprocal argument rather than a plain difference is what keeps the transition width
/// proportional to the bond length rather than fixed in Bohr.
#[inline]
fn count_weight(r: f64, r_cut: f64) -> (f64, f64) {
    let w = count_weight_scalar(Dual::var(r, 0), r_cut);
    (w.v, w.d[0])
}

/// The weight of [`count_weight`] on any scalar, which is where its derivatives come from.
fn count_weight_scalar<T: Scalar>(r: T, r_cut: f64) -> T {
    if r_cut <= 0.0 {
        return T::cst(0.0);
    }
    let x = r.recip() * r_cut - 1.0;
    if -COUNT_SHARPNESS * x.val() > 300.0 {
        // Far outside the threshold the exponential overflows; the weight and its derivatives are
        // zero there, which is the limit rather than an approximation of it.
        return T::cst(0.0);
    }
    ((x * -COUNT_SHARPNESS).exp() + 1.0).recip()
}

/// `C6` as a **continuous** function of a smooth neighbour count, and `dC6/dcount`.
///
/// The discrete `c6_atom` is a step: a carbon with four neighbours takes 0.95 and anything else
/// 1.65, so the energy jumps by 74 % of the carbon dispersion coefficient when a distance crosses
/// the bonding threshold and the force is undefined there. Measured on a methane whose fourth C–H bond
/// is stretched across the threshold, the post-SCF correction steps by **0.086 meV** against a
/// smooth trend of 0.0002 meV per 0.002 Å — 430 times the local slope, at a single point.
///
/// That is small, and it is a step. An optimizer that lands on it sees a force that does not
/// describe the energy either side, and an MD run that crosses it repeatedly injects energy.
#[inline]
pub fn c6_atom_smooth(z: u8, count: f64) -> (f64, f64) {
    let c = c6_switch(z, Dual::var(count, 0));
    (c.v, c.d[0])
}

fn c6_switch<T: Scalar>(z: u8, count: T) -> T {
    if z != 6 {
        return T::cst(C6[z as usize]);
    }
    let s = (((count - 3.5) * -C6_SWITCH_SHARPNESS).exp() + 1.0).recip();
    s * (0.95 - 1.65) + 1.65
}

/// Smooth coordination numbers, the continuous counterpart of [`bond_counts`].
///
/// Same threshold, same pair enumeration; only the step is replaced by `count_weight`. At a
/// relaxed geometry every weight is within 1e-7 of 0 or 1, so this agrees with the integer count
/// to well past the precision anything downstream needs.
pub fn smooth_counts(molecule: &Molecule) -> Vec<f64> {
    let n = molecule.atoms.len();
    let mut counts = vec![0.0_f64; n];
    let cut = |i: usize, j: usize| {
        bond_threshold_angstrom(molecule.atoms[i].z, molecule.atoms[j].z) / PM7_A0
    };
    match molecule.cell {
        None => {
            for i in 0..n {
                for j in (i + 1)..n {
                    let r = (molecule.atoms[j].position - molecule.atoms[i].position).norm();
                    let (w, _) = count_weight(r, cut(i, j));
                    counts[i] += w;
                    counts[j] += w;
                }
            }
        }
        Some(_) => {
            let cutoff = 5.0 * crate::constants::ANGSTROM_TO_BOHR;
            for p in &crate::pbc::PairList::cached(molecule, cutoff).pairs {
                let (w, _) = count_weight(p.r, cut(p.a, p.b));
                counts[p.a] += w;
                counts[p.b] += w;
            }
        }
    }
    counts
}
/// Number of covalent neighbours of each atom (MOPAC `nbonds`), by MOPAC's own bonding rule. A saturated sp³ carbon (4 neighbours, e.g. CH₄) takes C6 = 0.95, an
/// unsaturated carbon (e.g. aromatic, 3 neighbours) takes 1.65.
///
/// **Periodic systems count neighbours across cell boundaries.** Without that, every carbon in
/// diamond would be perceived as under-coordinated and take the unsaturated C6 of 1.65 instead
/// of the saturated 0.95 — a silent 74 % error in the dispersion coefficient of exactly the
/// systems where periodicity matters. MOPAC does the same, with a minimum-image search in
/// `set_up_dentate.F90:53-59`.
pub fn bond_counts(molecule: &Molecule) -> Vec<usize> {
    let n = molecule.atoms.len();
    let mut counts = vec![0usize; n];
    let bonded = |i: usize, j: usize, r_bohr: f64| {
        r_bohr * PM7_A0 < bond_threshold_angstrom(molecule.atoms[i].z, molecule.atoms[j].z)
    };
    match molecule.cell {
        None => {
            for i in 0..n {
                for j in (i + 1)..n {
                    let d = (molecule.atoms[j].position - molecule.atoms[i].position).norm();
                    if bonded(i, j, d) {
                        counts[i] += 1;
                        counts[j] += 1;
                    }
                }
            }
        }
        Some(_) => {
            // A covalent contact is at most a few Angstrom, so a short image list is enough —
            // and includes an atom bonded to its own image, which happens in a 1-D chain.
            let cutoff = 5.0 * crate::constants::ANGSTROM_TO_BOHR;
            let list = crate::pbc::PairList::cached(molecule, cutoff);
            for p in &list.pairs {
                if !bonded(p.a, p.b, p.r) {
                    continue;
                }
                counts[p.a] += 1;
                counts[p.b] += 1;
            }
        }
    }
    counts
}

/// Pairwise dispersion energy `−cscale·C6/R⁶·damp` (kcal/mol) as a function of the
/// interatomic distance `r` (Bohr), generic over the scalar type. Returns 0 for a
/// pair lacking parameters.
pub fn pair_dispersion_scalar<T: Scalar>(zi: u8, zj: u8, nb_i: usize, nb_j: usize, r: T) -> T {
    if !has_params(zi) || !has_params(zj) {
        return T::cst(0.0);
    }
    let (ni, nj) = (NEFF[zi as usize], NEFF[zj as usize]);
    let (c6i, c6j) = (c6_atom(zi, nb_i), c6_atom(zj, nb_j));
    // Slater–Kirkwood combination rule.
    let c6 = 2.0 * (c6i * c6i * c6j * c6j * ni * nj).powf(1.0 / 3.0)
        / ((c6i * nj * nj).powf(1.0 / 3.0) + (c6j * ni * ni).powf(1.0 / 3.0));
    let (ri, rj) = (R0[zi as usize], R0[zj as usize]);
    // Effective R0 (pm → nm).
    let r0 = (ri * ri * ri + rj * rj * rj) / (ri * ri + rj * rj) / 1000.0 * 2.0;
    // r: Bohr → Angstrom → nm.
    let rij_nm = r * (PM7_A0 * 0.1);
    // Fermi damping denominator 1 + exp(−α·(R/(s·R0) − 1)); E ∝ 1/denominator.
    let damp_denom = ((rij_nm * (1.0 / (S * r0)) - 1.0) * (-ALPHA)).exp() + 1.0;
    let e = rij_nm.powi(6).recip() * (c6 / (1000.0 * 4.184)) / damp_denom;
    // E_disp = −cscale·Σ e.
    e * (-CSCALE)
}

/// Total PM7 dispersion energy (kcal/mol), summing every pair of a molecule.
pub fn dispersion_energy(molecule: &Molecule) -> f64 {
    dispersion_energy_cut(molecule, f64::INFINITY)
}

/// Dispersion energy with an explicit image cutoff (Bohr), per unit cell for a periodic system.
///
/// `−C6/R⁶` converges absolutely, so the cutoff is a truncation whose error falls off as
/// `R_cut⁻³` rather than a convergence trick. For a molecule the cutoff is ignored and every
/// pair is summed, so the molecular result is unchanged.
pub fn dispersion_energy_cut(molecule: &Molecule, cutoff: f64) -> f64 {
    use rayon::prelude::*;
    let nb = bond_counts(molecule);
    let list = crate::pbc::PairList::cached(molecule, cutoff);
    let r_on = crate::pbc::taper_onset(cutoff);
    // Per-pair energies in parallel, summed in list order for a stable result.
    let terms: Vec<f64> = list
        .pairs
        .par_iter()
        .map(|p| {
            let (w, _) = crate::pbc::taper(p.r, r_on, cutoff);
            if w == 0.0 {
                return 0.0;
            }
            p.weight
                * w
                * pair_dispersion_scalar::<f64>(
                    molecule.atoms[p.a].z,
                    molecule.atoms[p.b].z,
                    nb[p.a],
                    nb[p.b],
                    p.r,
                )
        })
        .collect();
    terms.iter().sum()
}

/// Analytic Cartesian gradient of the dispersion energy (kcal/mol per Bohr).
pub fn dispersion_gradient(molecule: &Molecule) -> Vec<Vec3> {
    dispersion_gradient_cut(molecule, f64::INFINITY).0
}

/// Dispersion gradient and virial with an explicit image cutoff.
///
/// The virial is `Σ (∂E/∂d) ⊗ d` over the same pairs, which is the exact strain derivative
/// because the term depends on the atoms only through their separations. A self-image pair
/// contributes nothing to the gradient (both ends are the same atom) but does contribute to the
/// virial — that asymmetry is real, and getting it wrong would leave a periodic dispersion
/// stress silently short.
pub fn dispersion_gradient_cut(molecule: &Molecule, cutoff: f64) -> (Vec<Vec3>, Mat3) {
    use rayon::prelude::*;
    let nb = bond_counts(molecule);
    let n = molecule.atoms.len();
    let list = crate::pbc::PairList::cached(molecule, cutoff);
    let r_on = crate::pbc::taper_onset(cutoff);
    let contribs: Vec<(usize, usize, Vec3, Vec3)> = list
        .pairs
        .par_iter()
        .map(|p| {
            // dE/dr via a 1-D dual on the distance.
            let e = pair_dispersion_scalar::<Dual>(
                molecule.atoms[p.a].z,
                molecule.atoms[p.b].z,
                nb[p.a],
                nb[p.b],
                Dual::var(p.r, 0),
            );
            // Product rule through the taper: d(w·e)/dr = w' e + w e'.
            let (w, dw) = crate::pbc::taper(p.r, r_on, cutoff);
            let dedr = dw * e.v + w * e.d[0];
            let dedd = p.d / p.r * (p.weight * dedr);
            (p.a, p.b, dedd, p.d)
        })
        .collect();
    let mut grad = vec![Vec3::zero(); n];
    let mut virial = Mat3::zero();
    for (i, j, dedd, d) in contribs {
        grad[i] -= dedd;
        grad[j] += dedd;
        virial = virial.plus(&Mat3::outer(dedd, d));
    }
    (grad, virial)
}

/// [`pair_dispersion_scalar`] with the two `C6` coefficients supplied directly.
///
/// The discrete path derives them from an integer bond count; the smooth path from a continuous
/// coordination number. Both end here, so there is one copy of the Slater-Kirkwood rule and the
/// Fermi damping rather than two that could drift.
pub fn pair_dispersion_with_c6<T: Scalar>(zi: u8, zj: u8, c6i: f64, c6j: f64, r: T) -> T {
    pair_dispersion_with_c6_scalar(zi, zj, T::cst(c6i), T::cst(c6j), r)
}

/// [`pair_dispersion_with_c6`] with coefficients that carry derivatives of their own.
fn pair_dispersion_with_c6_scalar<T: Scalar>(zi: u8, zj: u8, c6i: T, c6j: T, r: T) -> T {
    if !has_params(zi) || !has_params(zj) {
        return T::cst(0.0);
    }
    let (ni, nj) = (NEFF[zi as usize], NEFF[zj as usize]);
    // Slater–Kirkwood combination rule.
    let c6 = (c6i * c6i * c6j * c6j * (ni * nj)).powf(1.0 / 3.0) * 2.0
        / ((c6i * (nj * nj)).powf(1.0 / 3.0) + (c6j * (ni * ni)).powf(1.0 / 3.0));
    let (ri, rj) = (R0[zi as usize], R0[zj as usize]);
    let r0 = (ri * ri * ri + rj * rj * rj) / (ri * ri + rj * rj) / 1000.0 * 2.0;
    let rij_nm = r * (PM7_A0 * 0.1);
    let damp_denom = ((rij_nm * (1.0 / (S * r0)) - 1.0) * (-ALPHA)).exp() + 1.0;
    let e = rij_nm.powi(6).recip() * c6 / (1000.0 * 4.184) / damp_denom;
    e * (-CSCALE)
}

/// `∂c6/∂c6i` and `∂c6/∂c6j` for the Slater-Kirkwood combination, divided by `c6` itself.
///
/// Returned scaled by `c6` because the pair energy is **linear** in the combined coefficient —
/// `e = K(r)·c6` with `K` independent of it — so `∂E/∂c6i = E · (∂c6/∂c6i)/c6` and the caller
/// never needs `c6` or `K` separately. That linearity is why this needs no dual number: a factor
/// the energy is proportional to has a derivative the energy already contains.
///
/// With `A = (c6i² c6j² ni nj)^⅓`, `B = (c6i nj²)^⅓`, `C = (c6j ni²)^⅓` and `c6 = 2A/(B+C)`:
///
/// ```text
/// (∂c6/∂c6i)/c6 = [⅔ − ⅓·B/(B+C)] / c6i
/// ```
#[inline]
fn slater_kirkwood_logderiv(zi: u8, zj: u8, c6i: f64, c6j: f64) -> (f64, f64) {
    let (ni, nj) = (NEFF[zi as usize], NEFF[zj as usize]);
    let b = (c6i * nj * nj).cbrt();
    let c = (c6j * ni * ni).cbrt();
    let s = b + c;
    if s <= 0.0 || c6i <= 0.0 || c6j <= 0.0 {
        return (0.0, 0.0);
    }
    (
        (2.0 / 3.0 - b / (3.0 * s)) / c6i,
        (2.0 / 3.0 - c / (3.0 * s)) / c6j,
    )
}

/// Dispersion energy with the **continuous** `C6`, per unit cell.
///
/// See [`crate::scf::Pm7Options::smooth_dispersion`] for why this is opt-in.
pub fn dispersion_energy_smooth_cut(molecule: &Molecule, cutoff: f64) -> f64 {
    use rayon::prelude::*;
    let counts = smooth_counts(molecule);
    let c6: Vec<f64> = molecule
        .atoms
        .iter()
        .zip(&counts)
        .map(|(a, &n)| c6_atom_smooth(a.z, n).0)
        .collect();
    let list = crate::pbc::PairList::cached(molecule, cutoff);
    let r_on = crate::pbc::taper_onset(cutoff);
    let terms: Vec<f64> = list
        .pairs
        .par_iter()
        .map(|p| {
            let (w, _) = crate::pbc::taper(p.r, r_on, cutoff);
            if w == 0.0 {
                return 0.0;
            }
            p.weight
                * w
                * pair_dispersion_with_c6::<f64>(
                    molecule.atoms[p.a].z,
                    molecule.atoms[p.b].z,
                    c6[p.a],
                    c6[p.b],
                    p.r,
                )
        })
        .collect();
    terms.iter().sum()
}

/// Gradient and virial of the smooth dispersion energy, **including** the coordination chain rule.
///
/// Two passes, which is what a coordination-dependent coefficient costs and why the smooth path is
/// not a two-line change:
///
/// 1. the ordinary pair loop, which also accumulates `∂E/∂cn_i` for every atom;
/// 2. a loop over the **counting** pairs, distributing that against `∂cn_i/∂R`.
///
/// Leaving the second pass out gives a continuous energy with a gradient that is not its
/// derivative — trading a rare discontinuity for a systematic force error everywhere a
/// coordination number is in transition, which is worse and much harder to notice.
/// `tests/dispersion_smooth.rs` compares against a finite difference for exactly that reason.
pub fn dispersion_gradient_smooth_cut(molecule: &Molecule, cutoff: f64) -> (Vec<Vec3>, Mat3) {
    let n = molecule.atoms.len();
    let counts = smooth_counts(molecule);
    let c6: Vec<(f64, f64)> = molecule
        .atoms
        .iter()
        .zip(&counts)
        .map(|(a, &cn)| c6_atom_smooth(a.z, cn))
        .collect();

    let list = crate::pbc::PairList::cached(molecule, cutoff);
    let r_on = crate::pbc::taper_onset(cutoff);
    let mut grad = vec![Vec3::zero(); n];
    let mut virial = Mat3::zero();
    // `∂E/∂cn_i`, accumulated over the pairs atom `i` takes part in.
    let mut dedcn = vec![0.0_f64; n];

    for p in &list.pairs {
        let (zi, zj) = (molecule.atoms[p.a].z, molecule.atoms[p.b].z);
        let (c6i, c6j) = (c6[p.a].0, c6[p.b].0);
        let e = pair_dispersion_with_c6::<Dual>(zi, zj, c6i, c6j, Dual::var(p.r, 0));
        let (w, dw) = crate::pbc::taper(p.r, r_on, cutoff);
        let dedr = dw * e.v + w * e.d[0];
        let dedd = p.d / p.r * (p.weight * dedr);
        grad[p.a] -= dedd;
        grad[p.b] += dedd;
        virial = virial.plus(&Mat3::outer(dedd, p.d));

        // The chain-rule half. `e` is linear in the combined `c6`, so `∂E/∂c6i = E · dlog`.
        if w != 0.0 {
            let (li, lj) = slater_kirkwood_logderiv(zi, zj, c6i, c6j);
            let scaled = p.weight * w * e.v;
            dedcn[p.a] += scaled * li * c6[p.a].1;
            dedcn[p.b] += scaled * lj * c6[p.b].1;
        }
    }

    // Second pass: distribute `∂E/∂cn` through `∂cn/∂R`. The counting pair list has its own,
    // shorter cutoff — a covalent contact is a few Angstrom — and must match `smooth_counts`
    // exactly, or the gradient is of a different coordination number than the energy used.
    let count_cutoff = 5.0 * crate::constants::ANGSTROM_TO_BOHR;
    let cut = |i: usize, j: usize| {
        bond_threshold_angstrom(molecule.atoms[i].z, molecule.atoms[j].z) / PM7_A0
    };
    match molecule.cell {
        None => {
            for i in 0..n {
                for j in (i + 1)..n {
                    let d = molecule.atoms[j].position - molecule.atoms[i].position;
                    let r = d.norm();
                    let (_, dw) = count_weight(r, cut(i, j));
                    if dw == 0.0 {
                        continue;
                    }
                    let f = d / r * ((dedcn[i] + dedcn[j]) * dw);
                    grad[i] -= f;
                    grad[j] += f;
                    virial = virial.plus(&Mat3::outer(f, d));
                }
            }
        }
        Some(_) => {
            for p in &crate::pbc::PairList::cached(molecule, count_cutoff).pairs {
                let (_, dw) = count_weight(p.r, cut(p.a, p.b));
                if dw == 0.0 {
                    continue;
                }
                let f = p.d / p.r * ((dedcn[p.a] + dedcn[p.b]) * dw * p.weight);
                grad[p.a] -= f;
                grad[p.b] += f;
                virial = virial.plus(&Mat3::outer(f, p.d));
            }
        }
    }
    (grad, virial)
}

/// Second derivatives of the smooth dispersion energy, kcal/mol/Bohr², for a displacement
/// `u_a(T) = ε_a e^{iq·T}` of the atoms: the `3N × 3N` matrix `Σ_T ∂²E/∂u_a(0)∂u_b(T) e^{iq·T}`.
/// `phase(T)` is `e^{iq·T}` as `[re, im]`; constant 1 gives the ordinary Hessian, of a molecule or of
/// the zone centre of a crystal.
///
/// The energy is `Σ_pairs e(r, n_a, n_b)` with `n` the coordination numbers, themselves pair sums, so
/// the second derivative is the chain rule carried out once:
///
/// * the pair term proper, `e_rr` and `e_r` through the distance;
/// * `e_{r n}` and `e_{n n'}`, contracted with the first-order change of the counts, which reaches
///   atoms outside the pair;
/// * `∂E/∂n` times the second derivative of the counts.
///
/// An atom in cell `T` changes its count by `e^{iq·T}` times what its copy in the home cell does, and
/// that is the whole difference between a zone-centre and a general wavevector.
pub fn dispersion_hessian_smooth_phased(
    molecule: &Molecule,
    cutoff: f64,
    phase: impl Fn([i32; 3]) -> [f64; 2],
) -> crate::cmatrix::CMatrix {
    use crate::cmatrix::CMatrix;
    use crate::dual2::Dual2;
    type C = [f64; 2];
    let mul = |a: C, b: C| [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]];
    let conj = |a: C| [a[0], -a[1]];
    let real = |x: f64| [x, 0.0];

    let n = molecule.atoms.len();
    let ndof = 3 * n;
    let mut out = CMatrix::zeros(ndof);
    let bump = |m: &mut CMatrix, r: usize, c: usize, v: C| {
        let (re, im) = m.get(r, c);
        m.set(r, c, re + v[0], im + v[1]);
    };
    // `f'' d̂d̂ᵀ + f'/r (1 − d̂d̂ᵀ)` between the two ends of a pair, home atom `a` and `b` in cell `T`.
    let central =
        |m: &mut CMatrix, a: usize, b: usize, d: Vec3, r: f64, f1: f64, f2: f64, ph: C| {
            for x in 0..3 {
                for y in 0..3 {
                    let along = d.get(x) * d.get(y) / (r * r);
                    let v = f2 * along + f1 / r * (if x == y { 1.0 } else { 0.0 } - along);
                    bump(m, 3 * a + x, 3 * a + y, real(v));
                    bump(m, 3 * b + x, 3 * b + y, real(v));
                    bump(m, 3 * a + x, 3 * b + y, mul(real(-v), ph));
                    bump(m, 3 * b + x, 3 * a + y, mul(real(-v), conj(ph)));
                }
            }
        };

    let counts = smooth_counts(molecule);
    let r_on = crate::pbc::taper_onset(cutoff);
    let mut dedcn = vec![0.0_f64; n];
    // `∂²E/∂n_i∂n_j` between a home atom and every image of `j`, phased; and `∂²E/∂u∂n_i`.
    let mut count_count = vec![[0.0_f64; 2]; n * n];
    let mut dof_count = vec![[0.0_f64; 2]; ndof * n];
    let add = |v: &mut [C], i: usize, x: C| {
        v[i][0] += x[0];
        v[i][1] += x[1];
    };
    for p in &crate::pbc::PairList::cached(molecule, cutoff).pairs {
        let (a, b) = (p.a, p.b);
        let (za, zb) = (molecule.atoms[a].z, molecule.atoms[b].z);
        let r = Dual2::var(p.r, 0);
        let ca = c6_switch(za, Dual2::var(counts[a], 1));
        let cb = c6_switch(zb, Dual2::var(counts[b], 2));
        let e = pair_dispersion_with_c6_scalar(za, zb, ca, cb, r)
            * crate::pbc::taper_scalar(r, r_on, cutoff)
            * p.weight;
        if e.v == 0.0 {
            continue;
        }
        let ph = phase(p.t);
        central(&mut out, a, b, p.d, p.r, e.g[0], e.h[0][0], ph);
        dedcn[a] += e.g[1];
        dedcn[b] += e.g[2];
        add(&mut count_count, a * n + a, real(e.h[1][1]));
        add(&mut count_count, b * n + b, real(e.h[2][2]));
        add(&mut count_count, a * n + b, mul(real(e.h[1][2]), ph));
        add(&mut count_count, b * n + a, mul(real(e.h[1][2]), conj(ph)));
        for x in 0..3 {
            let u = p.d.get(x) / p.r;
            add(&mut dof_count, (3 * a + x) * n + a, real(-u * e.h[0][1]));
            add(
                &mut dof_count,
                (3 * b + x) * n + a,
                mul(real(u * e.h[0][1]), conj(ph)),
            );
            add(
                &mut dof_count,
                (3 * a + x) * n + b,
                mul(real(-u * e.h[0][2]), ph),
            );
            add(&mut dof_count, (3 * b + x) * n + b, real(u * e.h[0][2]));
        }
    }

    // The coordination numbers: their first-order change `changes[i][dof]` for a home atom, and the
    // second derivative weighted by `∂E/∂n`.
    let mut changes = vec![[0.0_f64; 2]; n * ndof];
    let count_cutoff = match molecule.cell {
        None => f64::INFINITY,
        Some(_) => 5.0 * crate::constants::ANGSTROM_TO_BOHR,
    };
    for p in &crate::pbc::PairList::cached(molecule, count_cutoff).pairs {
        let (a, b) = (p.a, p.b);
        let r_cut = bond_threshold_angstrom(molecule.atoms[a].z, molecule.atoms[b].z) / PM7_A0;
        let w = count_weight_scalar(Dual2::var(p.r, 0), r_cut);
        if w.g[0] == 0.0 && w.h[0][0] == 0.0 {
            continue;
        }
        let ph = phase(p.t);
        let slope = dedcn[a] + dedcn[b];
        central(
            &mut out,
            a,
            b,
            p.d,
            p.r,
            slope * w.g[0],
            slope * w.h[0][0],
            ph,
        );
        for x in 0..3 {
            let u = w.g[0] * p.d.get(x) / p.r;
            add(&mut changes, a * ndof + 3 * b + x, mul(real(u), ph));
            add(&mut changes, a * ndof + 3 * a + x, real(-u));
            add(&mut changes, b * ndof + 3 * b + x, real(u));
            add(&mut changes, b * ndof + 3 * a + x, mul(real(-u), conj(ph)));
        }
    }

    // `changes† · count_count · changes + dof_count · changes + h.c.` Most atoms are not carbon, and
    // most counts do not depend on most atoms, so the empty rows are skipped.
    for i in 0..n {
        let row: Vec<(usize, C)> = (0..ndof)
            .map(|c| (c, changes[i * ndof + c]))
            .filter(|(_, v)| *v != [0.0; 2])
            .collect();
        for r in 0..ndof {
            let mut left = dof_count[r * n + i];
            // Half of the count–count term from each side keeps the sum Hermitian with the one
            // `h.c.` below.
            for j in 0..n {
                let x = changes[j * ndof + r];
                if x != [0.0; 2] {
                    let v = mul(conj(x), count_count[j * n + i]);
                    left[0] += 0.5 * v[0];
                    left[1] += 0.5 * v[1];
                }
            }
            if left == [0.0; 2] {
                continue;
            }
            for (c, v) in &row {
                let v = mul(left, *v);
                bump(&mut out, r, *c, v);
                bump(&mut out, *c, r, conj(v));
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dispersion_is_attractive_and_small_for_water_dimer() {
        // Two water molecules ~2.9 Å apart: dispersion is negative (attractive).
        let mol = Molecule::from_xyz_str(
            "6\nwater dimer\nO 0.0 0.0 0.0\nH 0.96 0.0 0.0\nH -0.24 0.93 0.0\nO 2.9 0.0 0.0\nH 3.2 0.9 0.0\nH 3.2 -0.9 0.0\n",
            0.0,
        )
        .unwrap();
        let e = dispersion_energy(&mol);
        assert!(e < 0.0, "dispersion should be attractive, got {e}");
        assert!(e > -10.0, "dispersion magnitude unreasonable: {e}");
    }

    #[test]
    fn pair_dispersion_exact_value() {
        // Isolated C–C at 4.0 Å (not bonded → carbon C6 = 1.65). Hand value from the
        // exact MOPAC formula: C6=1.65, R0=0.34 nm, damp=0.3479, cscale=2.286419.
        let mol = Molecule::from_xyz_str("2\nCC\nC 0.0 0.0 0.0\nC 4.0 0.0 0.0\n", 0.0).unwrap();
        let e = dispersion_energy(&mol);
        // Reference computed independently from the ported formula.
        let r_nm = 0.4;
        let r0 = 0.34;
        let damp = 1.0 / (1.0 + (-15.450118 * (r_nm / (1.226593 * r0) - 1.0)).exp());
        let ref_e = -2.286419 * 1.65 / r_nm.powi(6) * damp / (1000.0 * 4.184);
        assert!((e - ref_e).abs() < 1e-9, "disp {e} vs ref {ref_e}");
    }

    #[test]
    fn dispersion_gradient_matches_fd() {
        let mol = Molecule::from_xyz_str(
            "4\ntest\nC 0.0 0.0 0.0\nO 0.0 0.0 3.0\nN 2.5 0.0 0.5\nH 1.0 1.0 1.0\n",
            0.0,
        )
        .unwrap();
        let g = dispersion_gradient(&mol);
        let step = 1.0e-5;
        for atom in 0..mol.atoms.len() {
            for axis in 0..3 {
                let mut mp = mol.clone();
                let mut mm = mol.clone();
                match axis {
                    0 => {
                        mp.atoms[atom].position.x += step;
                        mm.atoms[atom].position.x -= step;
                    }
                    1 => {
                        mp.atoms[atom].position.y += step;
                        mm.atoms[atom].position.y -= step;
                    }
                    _ => {
                        mp.atoms[atom].position.z += step;
                        mm.atoms[atom].position.z -= step;
                    }
                }
                let fd = (dispersion_energy(&mp) - dispersion_energy(&mm)) / (2.0 * step);
                assert!(
                    (g[atom].get(axis) - fd).abs() < 1.0e-6,
                    "dispersion gradient mismatch atom {atom} axis {axis}: {} vs {fd}",
                    g[atom].get(axis)
                );
            }
        }
    }
}
