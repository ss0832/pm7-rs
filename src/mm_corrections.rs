// SPDX-License-Identifier: GPL-3.0-or-later
//! MOPAC's molecular-mechanics corrections to the **heat of formation**.
//!
//! These are not part of the SCF and not part of the core–core repulsion. MOPAC adds them straight
//! to `atheat` in `compfg.F90:370-378`, under the comment "Add in any molecular-mechanics type
//! corrections here", so they change the heat of formation and the gradient while leaving every
//! orbital energy, every Mulliken charge and the whole energy partition untouched.
//!
//! That is exactly how they were found. The hundred-case oracle had `pm7-rs` and MOPAC disagreeing
//! on acetylene by 12.00000 kcal/mol, allene by 1.87, furan by 1.02 and silanol by 1.10, while
//! agreeing on **all eight orbital energies to five decimals and every Mulliken charge to six** —
//! and, once MOPAC was asked for its energy partition with `ENPART`, agreeing on the total energy
//! (`−237.4756 eV` against `−237.475790`) and on the nuclear–nuclear repulsion (`149.8327` against
//! `149.83265541`) as well. Same energy, different heat of formation: the difference had to be
//! something added to one and not the other.
//!
//! Two corrections apply to PM7:
//!
//! * [`c_triple_bond_energy`] — an empirical stabilization of acetylenic C–C bonds, switched on
//!   below 1.33 Å and full below 1.21 Å;
//! * [`si_o_h_energy`] — a bending penalty on Si–O–H, which PM7 alone carries.
//!
//! Two others in the same MOPAC block are deliberately **not** implemented, for different reasons:
//!
//! * `nsp2_correction` is PM6-only (`method_pm6 .and. N_3_present`), so PM7 never reaches it;
//! * the **MMOK amide correction** — `sum_dihed`, `htype·sin²(dihedral)` over every N–H–C=O
//!   linkage — is one MOPAC *does* apply by default to PM7 (`htype = 3.1595`, `moldat.F90:1517`;
//!   the check that would have demanded an explicit `MMOK`/`NOMM` keyword is commented out). It is
//!   off here **by choice**, not by oversight. It is an explicit molecular-mechanics term on a
//!   dihedral, MOPAC itself offers `NOMM` to switch it off, and a peptide energy that depends on a
//!   torsional fudge is not the semiempirical answer a caller of this crate is asking for.
//!
//!   The consequence is a **known divergence on amides**, recorded in `docs/fidelity.md`: a
//!   molecule with an N–H–C=O linkage will differ from a default MOPAC run by
//!   `3.1595 · Σ sin²(dihedral)` kcal/mol, and the two agree exactly when MOPAC is given `NOMM`.
//!   No case in the oracle set contains an amide, so the set stays exact either way.

use crate::constants::BOHR_TO_ANGSTROM;
use crate::dual2n::{Dual2N, HbScalar};
use crate::math::{Mat3, Vec3};
use crate::pbc::{ImagePair, PairList};
use crate::system::Molecule;

/// Below this C–C separation (Å) the acetylenic correction is at full strength.
const YNE_MIN: f64 = 1.21;
/// Above this C–C separation (Å) it is off. MOPAC's comment: a C–C double bond is 1.34 Å.
const YNE_MAX: f64 = 1.33;
/// kcal/mol per acetylenic bond. MOPAC: "(The value 12 was determined empirically".
const YNE_SCALE: f64 = 12.0;
const YNE_P1: f64 = -5.0;
const YNE_P2: f64 = 25.0;

/// The per-bond weight, 1 below [`YNE_MIN`] and 0 at [`YNE_MAX`].
///
/// A quintic smoothstep plus a linear-in-`x` cubic tail, exactly as MOPAC writes it. Reproducing
/// the polynomial rather than substituting a smoother one matters: the measured discrepancies were
/// `12.00000`, `9.92044` and `2.32983` kcal/mol at 1.20, 1.25 and 1.30 Å, and this form gives
/// `12.00000`, `9.92044` and `2.32983`.
fn yne_weight(r: f64) -> f64 {
    if r < YNE_MIN {
        return 1.0;
    }
    if r >= YNE_MAX {
        return 0.0;
    }
    let x = (r - YNE_MIN) / (YNE_MAX - YNE_MIN);
    let (x3, x4, x5, x6) = (x * x * x, x.powi(4), x.powi(5), x.powi(6));
    let smooth = 1.0 - 10.0 * x3 + 15.0 * x4 - 6.0 * x5;
    let tail = x3 - 3.0 * x4 + 3.0 * x5 - x6;
    smooth + (YNE_P1 + YNE_P2 * x) * tail
}

/// Every carbon pair within reach of the acetylenic correction, each counted once per cell.
///
/// MOPAC walks its own connectivity table (`ibonds`) and then applies a weight that is zero beyond
/// 1.33 Å. Any two carbons within 1.33 Å are bonded under any criterion — a C–C double bond is
/// 1.34 — so the distance test alone selects the same set, without needing a bond perception pass
/// whose disagreements would be invisible. In a periodic system the pair may straddle a cell
/// boundary, so the enumeration is the image pair list every other pair term uses.
fn carbon_pairs(molecule: &Molecule) -> Vec<ImagePair> {
    PairList::cached(molecule, YNE_MAX / BOHR_TO_ANGSTROM)
        .pairs
        .iter()
        .filter(|p| {
            molecule.atoms[p.a].z == 6
                && molecule.atoms[p.b].z == 6
                && p.r * BOHR_TO_ANGSTROM < YNE_MAX
                && p.r > 1.0e-12
        })
        .copied()
        .collect()
}

/// MOPAC's `C_triple_bond_C`, in **kcal/mol**.
pub fn c_triple_bond_energy(molecule: &Molecule) -> f64 {
    let sum: f64 = carbon_pairs(molecule)
        .iter()
        .map(|p| yne_weight(p.r * BOHR_TO_ANGSTROM))
        .sum();
    sum * YNE_SCALE
}

/// The gradient of [`c_triple_bond_energy`] in kcal/mol/Bohr, with its virial.
///
/// Analytic rather than differenced, and in the same call as the virial because a periodic stress
/// needs both from one pass over the pairs.
pub fn c_triple_bond_gradient_and_virial(molecule: &Molecule) -> (Vec<Vec3>, Mat3) {
    let mut grad = vec![Vec3::zero(); molecule.atoms.len()];
    let mut virial = Mat3::zero();
    for p in carbon_pairs(molecule) {
        // Below `YNE_MIN` the weight is the constant 1 and its derivative is zero, which is
        // MOPAC's behaviour too — the correction is flat there, not merely large.
        let (slope, _) = yne_weight_derivatives(p.r * BOHR_TO_ANGSTROM);
        let force = p.d * (slope * YNE_SCALE * BOHR_TO_ANGSTROM / p.r);
        grad[p.a] -= force;
        grad[p.b] += force;
        virial = virial.plus(&Mat3::outer(force, p.d));
    }
    (grad, virial)
}

/// First and second derivative of [`yne_weight`] in Å⁻¹ and Å⁻².
fn yne_weight_derivatives(r: f64) -> (f64, f64) {
    if r <= YNE_MIN || r >= YNE_MAX {
        return (0.0, 0.0);
    }
    let span = YNE_MAX - YNE_MIN;
    let x = (r - YNE_MIN) / span;
    let (x2, x3, x4, x5) = (x * x, x * x * x, x * x * x * x, x * x * x * x * x);
    let d_smooth = -30.0 * x2 + 60.0 * x3 - 30.0 * x4;
    let d2_smooth = -60.0 * x + 180.0 * x2 - 120.0 * x3;
    let tail = x3 - 3.0 * x4 + 3.0 * x5 - x5 * x;
    let d_tail = 3.0 * x2 - 12.0 * x3 + 15.0 * x4 - 6.0 * x5;
    let d2_tail = 6.0 * x - 36.0 * x2 + 60.0 * x3 - 30.0 * x4;
    let scale = YNE_P1 + YNE_P2 * x;
    (
        (d_smooth + YNE_P2 * tail + scale * d_tail) / span,
        (d2_smooth + 2.0 * YNE_P2 * d_tail + scale * d2_tail) / (span * span),
    )
}

// --- Si-O-H ----------------------------------------------------------------------------------

/// The reference Si–O–H angle, in degrees. MOPAC's comment says 115 and its code says 125; the
/// code is what produces MOPAC's numbers, so the code is what is reproduced.
const SI_O_H_REFERENCE_DEGREES: f64 = 125.0;
/// kcal/mol per radian², MOPAC `Si_O_H_bond_correction`.
const SI_O_H_FORCE: f64 = 15.0;

/// MOPAC's bond test, 1.1 times the sum of the covalent radii (Si 1.11, O 0.73, H 0.37 Å).
///
/// The Gaussians `exp(-33 max(0, r_SiO^2 - 1.7^2))` and `exp(-68 max(0, r_OH^2 - 1.0^2))` are below
/// 1e-13 there, so nothing jumps when a bond is lost.
const SI_O_CUTOFF: f64 = 1.1 * (1.11 + 0.73);
const O_H_CUTOFF: f64 = 1.1 * (0.37 + 0.73);

/// One Si–O–H linkage: the three atoms, with the silicon and the hydrogen given by their
/// displacement from the oxygen (Bohr) and the lattice translation that image carries.
struct SiOH {
    /// Atom indices, `[Si, O, H]`.
    atoms: [usize; 3],
    /// Lattice translation of each atom relative to the oxygen.
    translations: [[i32; 3]; 3],
    /// `R_Si + T − R_O`.
    si: Vec3,
    /// `R_H + T − R_O`.
    h: Vec3,
}

/// Every Si–O–H linkage the correction applies to: one per oxygen.
///
/// Where an oxygen carries two silicons or two hydrogens, as in a protonated siloxane or `Si–OH₂⁺`,
/// MOPAC keeps the last of each in its bond list, which is the one that comes last in the input.
/// Following it keeps the energy continuous: the nearest one changes over exactly where two bonds
/// are equal, at the symmetric structure. In a crystal the image of that atom is the nearest one.
fn si_o_h_linkages(molecule: &Molecule) -> Vec<SiOH> {
    let has = |z: u8| molecule.atoms.iter().any(|a| a.z == z);
    if !(has(14) && has(8) && has(1)) {
        return Vec::new();
    }
    let list = PairList::cached(molecule, SI_O_CUTOFF / BOHR_TO_ANGSTROM);
    // Per oxygen: (distance, atom, translation, displacement) of each partner.
    type Partner = Option<(f64, usize, [i32; 3], Vec3)>;
    let mut last: Vec<[Partner; 2]> = vec![[None, None]; molecule.atoms.len()];
    let mut offer = |o: usize, k: usize, t: [i32; 3], d: Vec3, r: f64| {
        if molecule.atoms[o].z != 8 {
            return;
        }
        let r = r * BOHR_TO_ANGSTROM;
        let (slot, cutoff) = match molecule.atoms[k].z {
            14 => (0, SI_O_CUTOFF),
            1 => (1, O_H_CUTOFF),
            _ => return,
        };
        let held = &mut last[o][slot];
        if r < cutoff
            && held
                .as_ref()
                .is_none_or(|(d, held, ..)| k > *held || (k == *held && r < *d))
        {
            *held = Some((r, k, t, d));
        }
    };
    for p in &list.pairs {
        offer(p.a, p.b, p.t, p.d, p.r);
        offer(p.b, p.a, [-p.t[0], -p.t[1], -p.t[2]], p.d * -1.0, p.r);
    }
    last.into_iter()
        .enumerate()
        .filter_map(|(o, pair)| match pair {
            [Some((_, si, t_si, d_si)), Some((_, h, t_h, d_h))] => Some(SiOH {
                atoms: [si, o, h],
                translations: [t_si, [0, 0, 0], t_h],
                si: d_si,
                h: d_h,
            }),
            _ => None,
        })
        .collect()
}

/// One linkage's contribution in kcal/mol, from the displacements of Si and H from O (Bohr).
fn si_o_h_term<S: HbScalar>(si: [S; 3], h: [S; 3]) -> S {
    let dot = |a: &[S; 3], b: &[S; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let a2 = BOHR_TO_ANGSTROM * BOHR_TO_ANGSTROM;
    let (si2, h2) = (dot(&si, &si), dot(&h, &h));
    let zero = S::cst(0.0);
    let damp = (((si2 * a2 - 1.7 * 1.7).max(zero)) * -33.0).exp()
        * (((h2 * a2 - 1.0).max(zero)) * -68.0).exp();
    let cosine = dot(&si, &h) / (si2 * h2).sqrt();
    let bend = cosine.clamp2(-1.0, 1.0).acos() - SI_O_H_REFERENCE_DEGREES.to_radians();
    damp * bend * bend * SI_O_H_FORCE
}

/// MOPAC's `Si_O_H_Correction`, in **kcal/mol**. PM7 only.
pub fn si_o_h_energy(molecule: &Molecule) -> f64 {
    si_o_h_linkages(molecule)
        .iter()
        .map(|l| si_o_h_term([l.si.x, l.si.y, l.si.z], [l.h.x, l.h.y, l.h.z]))
        .sum()
}

/// One linkage evaluated with exact derivatives in the six displacement components
/// `(Si − O, H − O)`.
fn si_o_h_derivatives(l: &SiOH) -> Dual2N<6> {
    let v = |x: f64, i: usize| Dual2N::<6>::var(x, i);
    si_o_h_term(
        [v(l.si.x, 0), v(l.si.y, 1), v(l.si.z, 2)],
        [v(l.h.x, 3), v(l.h.y, 4), v(l.h.z, 5)],
    )
}

/// The gradient of [`si_o_h_energy`] in kcal/mol/Bohr, with its virial.
pub fn si_o_h_gradient_and_virial(molecule: &Molecule) -> (Vec<Vec3>, Mat3) {
    let mut grad = vec![Vec3::zero(); molecule.atoms.len()];
    let mut virial = Mat3::zero();
    for l in si_o_h_linkages(molecule) {
        let g = si_o_h_derivatives(&l).g;
        let on_si = Vec3::new(g[0], g[1], g[2]);
        let on_h = Vec3::new(g[3], g[4], g[5]);
        grad[l.atoms[0]] += on_si;
        grad[l.atoms[2]] += on_h;
        grad[l.atoms[1]] -= on_si + on_h;
        virial = virial
            .plus(&Mat3::outer(on_si, l.si))
            .plus(&Mat3::outer(on_h, l.h));
    }
    (grad, virial)
}

/// Every second-derivative entry of both corrections, in **kcal/mol/Bohr²**, as
/// `emit(row, column, T_column − T_row, value)` over Cartesian degrees of freedom.
///
/// The translation is what a dynamical matrix at finite `q` phases by; a force constant at the
/// zone centre ignores it and adds every entry up.
pub fn for_each_second_derivative(
    molecule: &Molecule,
    mut emit: impl FnMut(usize, usize, [i32; 3], f64),
) {
    let negate = |t: [i32; 3]| [-t[0], -t[1], -t[2]];
    for p in carbon_pairs(molecule) {
        let (d1, d2) = yne_weight_derivatives(p.r * BOHR_TO_ANGSTROM);
        if d1 == 0.0 && d2 == 0.0 {
            continue;
        }
        let first = d1 * YNE_SCALE * BOHR_TO_ANGSTROM / p.r;
        let second = d2 * YNE_SCALE * BOHR_TO_ANGSTROM * BOHR_TO_ANGSTROM;
        for i in 0..3 {
            for j in 0..3 {
                let along = p.d.get(i) * p.d.get(j) / (p.r * p.r);
                let across = if i == j { 1.0 } else { 0.0 } - along;
                let v = second * along + first * across;
                emit(3 * p.a + i, 3 * p.a + j, [0; 3], v);
                emit(3 * p.b + i, 3 * p.b + j, [0; 3], v);
                emit(3 * p.a + i, 3 * p.b + j, p.t, -v);
                emit(3 * p.b + i, 3 * p.a + j, negate(p.t), -v);
            }
        }
    }
    for l in si_o_h_linkages(molecule) {
        let block = si_o_h_derivatives(&l).h;
        // Chain rule from the two displacements onto the three atoms: each displacement moves
        // with its own end and against the oxygen.
        let ends: [(usize, usize, f64); 4] = [(0, 0, 1.0), (1, 0, -1.0), (2, 1, 1.0), (1, 1, -1.0)];
        for &(row, dr, sr) in &ends {
            for &(col, dc, sc) in &ends {
                let (tr, tc) = (l.translations[row], l.translations[col]);
                let shift = [tc[0] - tr[0], tc[1] - tr[1], tc[2] - tr[2]];
                for i in 0..3 {
                    for j in 0..3 {
                        emit(
                            3 * l.atoms[row] + i,
                            3 * l.atoms[col] + j,
                            shift,
                            sr * sc * block[3 * dr + i][3 * dc + j],
                        );
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cell::Cell;

    fn silanol() -> Molecule {
        Molecule::from_xyz_str(
            "7\n\nSi 0 0 0\nO 1.72 0 0\nH 2.1 0.92 0.1\nH -0.5 1.4 0\nH -0.5 -0.7 1.21\nH -0.5 -0.7 -1.21\nC 5 5 5\n",
            0.0,
        )
        .unwrap()
    }

    fn propyne_like() -> Molecule {
        Molecule::from_xyz_str("3\n\nC 0 0 0\nC 1.02 0.7 0.2\nC 2.0 1.5 0.5\n", 0.0).unwrap()
    }

    fn energy(m: &Molecule) -> f64 {
        c_triple_bond_energy(m) + si_o_h_energy(m)
    }

    fn gradient(m: &Molecule) -> Vec<Vec3> {
        let (a, _) = c_triple_bond_gradient_and_virial(m);
        let (b, _) = si_o_h_gradient_and_virial(m);
        a.into_iter().zip(b).map(|(x, y)| x + y).collect()
    }

    #[test]
    fn first_and_second_derivatives_match_finite_differences() {
        for m in [silanol(), propyne_like()] {
            let n = m.atoms.len();
            let mut hess = vec![vec![0.0; 3 * n]; 3 * n];
            for_each_second_derivative(&m, |r, c, _, v| hess[r][c] += v);
            let g0 = gradient(&m);
            let h = 1.0e-5;
            let mut largest = 0.0_f64;
            for dof in 0..3 * n {
                let moved = |s: f64| {
                    let mut q = m.clone();
                    let p = &mut q.atoms[dof / 3].position;
                    *p += Vec3::new(
                        if dof % 3 == 0 { s } else { 0.0 },
                        if dof % 3 == 1 { s } else { 0.0 },
                        if dof % 3 == 2 { s } else { 0.0 },
                    );
                    q
                };
                let (plus, minus) = (moved(h), moved(-h));
                let fd = (energy(&plus) - energy(&minus)) / (2.0 * h);
                assert!((fd - g0[dof / 3].get(dof % 3)).abs() < 1.0e-6);
                let (gp, gm) = (gradient(&plus), gradient(&minus));
                for c in 0..3 * n {
                    let fd = (gp[c / 3].get(c % 3) - gm[c / 3].get(c % 3)) / (2.0 * h);
                    assert!(
                        (fd - hess[dof][c]).abs() < 1.0e-4,
                        "{dof},{c}: {fd} {}",
                        hess[dof][c]
                    );
                    largest = largest.max(fd.abs());
                }
            }
            assert!(
                largest > 1.0,
                "the correction is switched off here: {largest}"
            );
        }
    }

    #[test]
    fn a_bond_across_the_cell_boundary_counts_the_same() {
        for m in [silanol(), propyne_like()] {
            let cell = Cell::cubic(17.0).unwrap();
            let whole = m.with_cell(cell);
            let mut torn = whole.clone();
            for (i, atom) in torn.atoms.iter_mut().enumerate() {
                atom.position += cell.translation([(i % 2) as i32, 0, -((i % 3) as i32)]);
            }
            let (e0, e1) = (energy(&whole), energy(&torn));
            assert!(
                e0.abs() > 1.0e-6,
                "the correction is switched off here: {e0}"
            );
            assert!((e0 - e1).abs() < 1.0e-9, "{e0} vs {e1}");
            for (a, b) in gradient(&whole).iter().zip(gradient(&torn)) {
                assert!((*a - b).norm() < 1.0e-8);
            }
        }
    }
}
