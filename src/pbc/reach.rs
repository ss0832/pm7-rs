// SPDX-License-Identifier: GPL-3.0-or-later

//! How far the resonance integral `β·S` reaches between two elements.
//!
//! The two-electron integrals become exact point charges past the 7 Å feather range, and from
//! there on the Ewald sum carries them. The **overlap** has no such range. It decays with the
//! Slater exponents of the two shells, and for a diffuse valence shell it is still electronvolts
//! at 7 Å: 3.6 eV for Li₂, 14 eV for K₂, 2 eV for Pt₂. So the periodic pair list cannot stop at
//! the feather range; it has to run to where the overlap itself has died away, which this module
//! measures per pair of elements.

use super::{PairList, FEATHER_RANGE_BOHR};
use crate::error::Result;
use crate::math::Vec3;
use crate::params::{Pm7Element, Pm7Parameters};
use crate::system::Molecule;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

/// Resonance integrals smaller than this (eV) are dropped. Four orders below the energy
/// agreement the crate holds itself to, so the step at the cutoff is invisible.
const NEGLIGIBLE_EV: f64 = 1.0e-9;
/// Never look further than this (Bohr). The most diffuse PM7 shell is negligible well inside it.
const FARTHEST: f64 = 190.0;
const STEP: f64 = 0.5;

/// The largest `|½(β_μ + β_ν) S_μν|` of one element pair at separation `r`.
fn resonance_at(ea: &Pm7Element, eb: &Pm7Element, r: f64) -> Result<f64> {
    // A direction with no zero component, so that no angular factor vanishes.
    let d = [0.36 * r, 0.48 * r, 0.8 * r];
    let s = crate::overlap_d::pair_overlap::<f64>(ea, eb, d)?;
    let beta = |e: &Pm7Element, k: usize| match k {
        0 => e.beta_s,
        1..=3 => e.beta_p,
        _ => e.beta_d,
    };
    let mut worst = 0.0_f64;
    for (i, row) in s.iter().enumerate().take(ea.n_orb) {
        for (j, value) in row.iter().enumerate().take(eb.n_orb) {
            worst = worst.max((0.5 * (beta(ea, i) + beta(eb, j)) * value).abs());
        }
    }
    Ok(worst)
}

type ReachKey = [u64; 14];

fn reach_key(ea: &Pm7Element, eb: &Pm7Element) -> ReachKey {
    let one = |e: &Pm7Element| {
        [
            u64::from(e.z) << 8 | e.n_orb as u64,
            e.zeta_s.to_bits(),
            e.zeta_p.to_bits(),
            e.zeta_d.to_bits(),
            e.beta_s.to_bits(),
            e.beta_p.to_bits(),
            e.beta_d.to_bits(),
        ]
    };
    let (a, b) = (one(ea), one(eb));
    let (a, b) = if a <= b { (a, b) } else { (b, a) };
    let mut key = [0u64; 14];
    key[..7].copy_from_slice(&a);
    key[7..].copy_from_slice(&b);
    key
}

/// The separation (Bohr) beyond which the resonance between two elements is negligible.
///
/// Never less than the feather range: inside it every pair is evaluated in full anyway.
pub fn resonance_reach(ea: &Pm7Element, eb: &Pm7Element) -> Result<f64> {
    static CACHE: OnceLock<Mutex<HashMap<ReachKey, f64>>> = OnceLock::new();
    if ea.n_orb == 0 || eb.n_orb == 0 {
        return Ok(FEATHER_RANGE_BOHR);
    }
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let key = reach_key(ea, eb);
    if let Some(&hit) = cache
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&key)
    {
        return Ok(hit);
    }
    // Outwards, until three consecutive samples are negligible: one could be a sign change.
    let mut reach = FEATHER_RANGE_BOHR;
    let mut r = FEATHER_RANGE_BOHR;
    let mut quiet = 0;
    while r <= FARTHEST && quiet < 3 {
        if resonance_at(ea, eb, r)? > NEGLIGIBLE_EV {
            reach = r + STEP;
            quiet = 0;
        } else {
            quiet += 1;
        }
        r += STEP;
    }
    cache
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(key, reach);
    Ok(reach)
}

/// The image pairs of the one-electron and two-electron terms of a periodic system.
///
/// Every pair within `short_range_cutoff`, plus the pairs beyond it whose orbitals still overlap.
/// The energy, the gradient, the stress and the force constants all enumerate this same list.
pub fn interaction_pairs(
    molecule: &Molecule,
    params: &Pm7Parameters,
    short_range_cutoff: f64,
) -> Result<Arc<PairList>> {
    if molecule.cell.is_none() {
        return Ok(PairList::cached(molecule, f64::INFINITY));
    }
    let mut kinds: Vec<u8> = molecule.atoms.iter().map(|a| a.z).collect();
    kinds.sort_unstable();
    kinds.dedup();
    let mut reach: HashMap<(u8, u8), f64> = HashMap::new();
    let mut widest = short_range_cutoff;
    for (i, &za) in kinds.iter().enumerate() {
        for &zb in &kinds[i..] {
            let r = resonance_reach(params.element(za)?, params.element(zb)?)?;
            widest = widest.max(r);
            reach.insert((za, zb), r);
        }
    }
    let list = PairList::cached(molecule, widest);
    if widest <= short_range_cutoff {
        return Ok(list);
    }
    let keep = |p: &super::ImagePair| {
        let (za, zb) = (molecule.atoms[p.a].z, molecule.atoms[p.b].z);
        p.r <= short_range_cutoff || p.r <= reach[&(za.min(zb), za.max(zb))]
    };
    Ok(Arc::new(PairList {
        pairs: list.pairs.iter().filter(|p| keep(p)).copied().collect(),
        cutoff: widest,
    }))
}

/// The overlap block of a pair past the feather range: evaluated out to the reach of the two
/// elements, zero beyond it.
pub(crate) fn far_overlap(ea: &Pm7Element, eb: &Pm7Element, d: Vec3) -> Result<[[f64; 9]; 9]> {
    if d.norm() > resonance_reach(ea, eb)? {
        return Ok([[0.0; 9]; 9]);
    }
    crate::overlap_d::pair_overlap::<f64>(ea, eb, [d.x, d.y, d.z])
}

/// [`far_overlap`] with first derivatives in the displacement.
pub(crate) fn far_overlap_dual(
    ea: &Pm7Element,
    eb: &Pm7Element,
    d: Vec3,
) -> Result<[[crate::dual::Dual; 9]; 9]> {
    use crate::dual::Dual;
    if d.norm() > resonance_reach(ea, eb)? {
        return Ok([[Dual::constant(0.0); 9]; 9]);
    }
    crate::rotfix::overlap_dual(ea, eb, d)
}

/// [`far_overlap`] with first and second derivatives in the displacement.
pub(crate) fn far_overlap_dual2(
    ea: &Pm7Element,
    eb: &Pm7Element,
    d: Vec3,
) -> Result<[[crate::dual2::Dual2; 9]; 9]> {
    use crate::dual2::Dual2;
    if d.norm() > resonance_reach(ea, eb)? {
        return Ok([[Dual2::constant(0.0); 9]; 9]);
    }
    crate::rotfix::overlap_dual2(ea, eb, d)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_diffuse_shell_reaches_far_past_the_feather_range() {
        let p = Pm7Parameters::standard().unwrap();
        let reach =
            |a: u8, b: u8| resonance_reach(p.element(a).unwrap(), p.element(b).unwrap()).unwrap();
        for z in [3u8, 19, 78, 79] {
            let r = reach(z, z);
            assert!(r > 1.5 * FEATHER_RANGE_BOHR, "z = {z}: reach {r}");
            assert!(r < FARTHEST, "z = {z}: reach {r} hit the search limit");
            let e = p.element(z).unwrap();
            assert!(resonance_at(e, e, FEATHER_RANGE_BOHR).unwrap() > 1.0e-3);
            assert!(resonance_at(e, e, r).unwrap() <= NEGLIGIBLE_EV);
        }
        assert_eq!(reach(3, 6), reach(6, 3));
    }
}
