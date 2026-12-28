// SPDX-License-Identifier: GPL-3.0-or-later

//! Brillouin-zone sampling: Γ point, Monkhorst–Pack meshes, and explicit k-point lists.
//!
//! The real-space Hamiltonian blocks `H(T)` are **real**, so `H(−k) = H(k)*` and the two k points
//! give identical eigenvalues and complex-conjugate eigenvectors. Folding `k` and `−k` onto one
//! representative with double weight therefore halves the diagonalization work with no
//! approximation whatsoever. A k point that is its own negative modulo a reciprocal-lattice
//! vector (Γ, and the zone-boundary points of an even mesh) is *not* doubled — getting that
//! wrong silently misweights exactly the points that matter most for a metal.
//!
//! k points are stored as **fractional** coordinates of the reciprocal lattice, so `k·T` for a
//! lattice translation `t = [t₀, t₁, t₂]` is just `2π Σ_i frac_i t_i` — no Cartesian round trip,
//! and the phase is exact for integer translations.

use crate::cell::Cell;
use crate::error::{Pm7Error, Result};
use crate::math::Vec3;
use std::array::from_fn;

/// One sampling point of the Brillouin zone.
#[derive(Clone, Copy, Debug)]
pub struct KPoint {
    /// Fractional coordinates along the reciprocal lattice, in `[-½, ½)`.
    pub frac: [f64; 3],
    /// Cartesian wavevector in Bohr⁻¹ (includes the `2π`).
    pub cart: Vec3,
    /// Integration weight; the weights of a set sum to 1.
    pub weight: f64,
    /// `true` when this point stands for both `k` and `−k` (time-reversal folded).
    pub time_reversal_pair: bool,
}

impl KPoint {
    /// Phase `k · T` (radians) for the integer lattice translation `t`.
    #[inline]
    pub fn phase(&self, t: [i32; 3]) -> f64 {
        std::f64::consts::TAU
            * (self.frac[0] * t[0] as f64 + self.frac[1] * t[1] as f64 + self.frac[2] * t[2] as f64)
    }

    /// `true` when every phase factor is `+1`, so the k-space problem is real and the Γ-point
    /// code path applies.
    #[inline]
    pub fn is_gamma(&self) -> bool {
        self.frac.iter().all(|f| f.abs() < 1.0e-12)
    }
}

/// How to sample the Brillouin zone.
#[derive(Clone, Debug, PartialEq, Default)]
pub enum KMesh {
    /// The Γ point only. Equivalent to a `1×1×1` mesh; the electronic problem stays real.
    #[default]
    Gamma,
    /// Monkhorst–Pack mesh. `gamma_centred` selects the Γ-centred convention (as in
    /// `ase.dft.kpoints.monkhorst_pack` with an added Γ shift, and VASP's `Gamma` mode) versus
    /// the original Monkhorst–Pack offset grid.
    MonkhorstPack {
        n: [usize; 3],
        shift: [f64; 3],
        gamma_centred: bool,
    },
    /// An explicit list of fractional k points with weights (renormalized on use).
    ///
    /// The list has to **be** a uniform mesh, written out: all of it, or with `k` and `−k` folded
    /// onto one point of twice the weight. The exchange of this method is not local in `k` — it is
    /// summed over the Born–von Kármán cell the mesh stands for — so a list that is no mesh has no
    /// energy to compute, and is refused. For bands along a path use
    /// [`crate::scf_pbc::band_structure`], which samples a mesh and diagonalizes on the path.
    Explicit(Vec<([f64; 3], f64)>),
}

/// The most points a mesh may have. No calculation gets near it: it keeps the products of the
/// divisions, and the indices made of them, far from the ends of their types.
pub(crate) const MAX_POINTS: usize = 1 << 24;

/// The points of a mesh with these divisions, or `None` beyond [`MAX_POINTS`].
pub(crate) fn mesh_size(n: [usize; 3]) -> Option<usize> {
    n[0].checked_mul(n[1])?
        .checked_mul(n[2])
        .filter(|&total| total <= MAX_POINTS)
}

impl KMesh {
    /// Γ-centred `n1 × n2 × n3` mesh.
    pub fn grid(n1: usize, n2: usize, n3: usize) -> Self {
        KMesh::MonkhorstPack {
            n: [n1, n2, n3],
            shift: [0.0; 3],
            gamma_centred: true,
        }
    }

    /// Mesh subdivisions along each direction: 1 for Γ, and those of the mesh an explicit list
    /// writes out (1 for a list that writes out none, which [`Self::validate`] refuses).
    pub fn divisions(&self) -> [usize; 3] {
        match self {
            KMesh::Gamma => [1, 1, 1],
            KMesh::MonkhorstPack { n, .. } => *n,
            KMesh::Explicit(list) => match uniform_mesh(list) {
                Some(KMesh::MonkhorstPack { n, .. }) => n,
                _ => [1, 1, 1],
            },
        }
    }

    /// Fractional coordinate of point `i` along `axis`, in the mesh's own order.
    pub(crate) fn point_along(&self, axis: usize, i: usize) -> f64 {
        match self {
            KMesh::Gamma => 0.0,
            KMesh::MonkhorstPack {
                n,
                shift,
                gamma_centred,
            } => mesh_point(i, n[axis], shift[axis], *gamma_centred),
            KMesh::Explicit(list) => {
                uniform_mesh(list).map_or(0.0, |mesh| mesh.point_along(axis, i))
            }
        }
    }

    pub fn validate(&self) -> Result<()> {
        match self {
            KMesh::Gamma => Ok(()),
            KMesh::MonkhorstPack { n, shift, .. } => {
                if n.contains(&0) {
                    return Err(Pm7Error::InvalidInput(
                        "Monkhorst-Pack divisions must be >= 1".into(),
                    ));
                }
                if mesh_size(*n).is_none() {
                    return Err(Pm7Error::InvalidInput(format!(
                        "a {}x{}x{} k mesh has more than the {MAX_POINTS} points a mesh can have",
                        n[0], n[1], n[2]
                    )));
                }
                if shift.iter().any(|s| !s.is_finite()) {
                    return Err(Pm7Error::InvalidInput(
                        "k-point shift must be finite".into(),
                    ));
                }
                // The mesh is `{(i + s)/n}`, whose negation is `{-(i + s)/n}`. Closure under
                // `k → −k` needs `-(i + s) ≡ j + s (mod n)` for some integer `j`, i.e. `j =
                // −i − 2s`, which is an integer exactly when **2s is**. So `s ∈ {0, ½}` per
                // direction, and nothing else.
                //
                // This is not a stylistic restriction. The k-point density is assembled as
                // `P(T) = Σ_k w_k Re[e^{−ik·T} P(k)]`, and the real part is only the correct
                // Brillouin-zone average when the sampled set contains `−k` alongside `k`. It is
                // also what the Born–von Kármán exchange construction assumes: `bvk_representatives`
                // builds the residue classes of an *untwisted* `n₁×n₂×n₃` supercell.
                //
                // Left unchecked, an unsupported shift does not produce a wrong number loudly —
                // it makes the SCF stall at a small, non-zero residual (measured: 5.8e-6 on a 1-D
                // HF chain at `shift = 0.25`, unchanged after 2000 iterations and unaffected by
                // smearing, in a system with a 19 eV gap). That reads like a convergence problem
                // and is really an unrepresentable request.
                if let Some(d) = shift.iter().position(|&s| !keeps_the_mesh_closed(s)) {
                    return Err(unsupported_shift(shift[d], d));
                }
                Ok(())
            }
            KMesh::Explicit(list) => {
                if list.is_empty() {
                    return Err(Pm7Error::InvalidInput(
                        "an explicit k-point list must not be empty".into(),
                    ));
                }
                if list
                    .iter()
                    .any(|(k, w)| k.iter().any(|c| !c.is_finite()) || !w.is_finite() || *w < 0.0)
                {
                    return Err(Pm7Error::InvalidInput(
                        "explicit k points need finite coordinates and non-negative weights".into(),
                    ));
                }
                if list.iter().map(|(_, w)| *w).sum::<f64>() <= 0.0 {
                    return Err(Pm7Error::InvalidInput(
                        "explicit k-point weights must not sum to zero".into(),
                    ));
                }
                if uniform_mesh(list).is_none() {
                    return Err(Pm7Error::InvalidInput(
                        "the explicit k points are not a uniform mesh with equal weights (counting \
                         k and -k together). The exchange is summed over the Born-von Karman cell \
                         of a mesh, so no other list defines an energy. Use a Monkhorst-Pack mesh, \
                         and `band_structure` for the bands along a path"
                            .into(),
                    ));
                }
                Ok(())
            }
        }
    }

    /// Expand into the irreducible (time-reversal folded) set for `cell`.
    ///
    /// Mesh divisions along a **non-periodic** direction are taken as 1: there is no reciprocal lattice to
    /// divide. A calculation asked for more there is refused before it gets here.
    pub fn expand(&self, cell: &Cell) -> Result<KPointSet> {
        self.expand_impl(cell, true)
    }

    /// The same set, **without** time-reversal folding.
    ///
    /// Perturbation theory needs this. Folding pairs `k` with `−k`, while a response at `q ≠ 0`
    /// relates `k` to `k + q` — a different pairing entirely, and one that cannot be built from
    /// the folded representatives.
    ///
    /// It exists as a sibling of [`Self::expand`] rather than as a separate construction because
    /// the two must agree. `dfpt` used to rebuild a Γ-centred grid from `divisions()` alone, which
    /// discards `shift` and `gamma_centred` and reports `[1, 1, 1]` for [`KMesh::Explicit`] — so a
    /// shifted, original-Monkhorst–Pack, or explicit mesh silently ran perturbation theory on a
    /// different k set from the one the density was converged on.
    pub fn expand_unfolded(&self, cell: &Cell) -> Result<KPointSet> {
        self.expand_impl(cell, false)
    }

    /// Refuse a mesh that divides or shifts a direction `cell` does not repeat along.
    pub(crate) fn fits(&self, cell: &Cell) -> Result<()> {
        let dim = cell.dim();
        if let KMesh::MonkhorstPack { n, shift, .. } = self {
            let odd = (0..dim).find(|&k| shift[k].is_finite() && !keeps_the_mesh_closed(shift[k]));
            if let Some(axis) = odd {
                return Err(unsupported_shift(shift[axis], cell.given_axis(axis)));
            }
            if let Some(axis) = (dim..3).find(|&k| n[k] != 1) {
                return Err(Pm7Error::InvalidInput(format!(
                    "{} k points along axis {} have no meaning: this cell has {dim} periodic \
                     direction(s) and is not periodic along that one. Use 1 there",
                    n[axis],
                    cell.given_axis(axis)
                )));
            }
            if let Some(axis) = (dim..3).find(|&k| shift[k] != 0.0) {
                return Err(Pm7Error::InvalidInput(format!(
                    "a k-point shift along axis {} has no meaning: this cell has {dim} periodic \
                     direction(s) and is not periodic along that one",
                    cell.given_axis(axis)
                )));
            }
        }
        Ok(())
    }

    fn expand_impl(&self, cell: &Cell, fold: bool) -> Result<KPointSet> {
        self.validate()?;
        let dim = cell.dim();
        if let KMesh::Explicit(list) = self {
            return uniform_mesh(list)
                .expect("validated above")
                .expand_impl(cell, fold);
        }
        // The shift is refused here too: unlike a division it cannot be read as "once".
        let fitting = match self {
            KMesh::MonkhorstPack {
                n,
                shift,
                gamma_centred,
            } => KMesh::MonkhorstPack {
                n: from_fn(|k| if k < dim { n[k] } else { 1 }),
                shift: *shift,
                gamma_centred: *gamma_centred,
            },
            other => other.clone(),
        };
        fitting.fits(cell)?;
        let raw: Vec<([f64; 3], f64)> = match &fitting {
            KMesh::Gamma => vec![([0.0; 3], 1.0)],
            KMesh::MonkhorstPack {
                n,
                shift,
                gamma_centred,
            } => {
                let total = (n[0] * n[1] * n[2]) as f64;
                let mut out = Vec::with_capacity(n[0] * n[1] * n[2]);
                for i in 0..n[0] {
                    for j in 0..n[1] {
                        for l in 0..n[2] {
                            let idx = [i, j, l];
                            let mut frac = [0.0f64; 3];
                            for (d, f) in frac.iter_mut().enumerate() {
                                *f = if d < dim {
                                    mesh_point(idx[d], n[d], shift[d], *gamma_centred)
                                } else {
                                    0.0
                                };
                            }
                            out.push((wrap_to_bz(frac), 1.0 / total));
                        }
                    }
                }
                out
            }
            KMesh::Explicit(_) => unreachable!("replaced by its mesh above"),
        };
        Ok(KPointSet::from_raw(raw, cell, fold))
    }
}

/// Fractional coordinate of point `i` of `n` along one direction of a Monkhorst–Pack mesh.
fn mesh_point(i: usize, n: usize, shift: f64, gamma_centred: bool) -> f64 {
    let (i, n) = (i as f64, n as f64);
    let point = if gamma_centred {
        i / n
    } else {
        // Original Monkhorst-Pack: (2r - n - 1) / 2n.
        (2.0 * i - n + 1.0) / (2.0 * n)
    };
    point + shift / n
}

/// The Monkhorst–Pack mesh a list of weighted points writes out, if it is one.
///
/// `k` and `−k` carry the same information here, so a point counts half for each: a list folded by
/// time reversal, with doubled weights, is the same mesh as the whole one.
fn uniform_mesh(list: &[([f64; 3], f64)]) -> Option<KMesh> {
    let mut points: Vec<([f64; 3], f64)> = Vec::with_capacity(2 * list.len());
    for (k, w) in list {
        if *w == 0.0 {
            continue;
        }
        for k in [*k, [-k[0], -k[1], -k[2]]] {
            let k = wrap_to_bz(k);
            match points.iter_mut().find(|(other, _)| same_k(*other, k)) {
                Some((_, weight)) => *weight += 0.5 * w,
                None => points.push((k, 0.5 * w)),
            }
        }
    }
    let total: f64 = points.iter().map(|(_, w)| w).sum();
    let share = total / points.len() as f64;
    if points
        .iter()
        .any(|(_, w)| (w - share).abs() > 1.0e-6 * share)
    {
        return None;
    }
    let mut n = [1usize; 3];
    let mut shift = [0.0; 3];
    for axis in 0..3 {
        let mut values: Vec<f64> = Vec::new();
        for (k, _) in &points {
            if !values.iter().any(|v| (v - k[axis]).abs() < 1.0e-9) {
                values.push(k[axis]);
            }
        }
        let count = values.len() as f64;
        // Every value is `(i + s)/n` with one `s`, and closure under `k → −k` leaves it 0 or ½.
        let s = (values[0] * count).rem_euclid(1.0);
        let s = if s > 0.75 { s - 1.0 } else { s };
        let snapped = if s.abs() < 1.0e-6 {
            0.0
        } else if (s - 0.5).abs() < 1.0e-6 {
            0.5
        } else {
            return None;
        };
        if values.iter().any(|v| {
            let i = v * count - snapped;
            (i - i.round()).abs() > 1.0e-6
        }) {
            return None;
        }
        n[axis] = values.len();
        shift[axis] = snapped;
    }
    // As many distinct points as the mesh has, all of them on it: the mesh, complete.
    (points.len() == n[0] * n[1] * n[2]).then_some(KMesh::MonkhorstPack {
        n,
        shift,
        gamma_centred: true,
    })
}

/// An expanded, weighted set of k points.
#[derive(Clone, Debug)]
pub struct KPointSet {
    pub points: Vec<KPoint>,
    /// Number of points before time-reversal folding — what the weights were normalized against.
    pub unfolded_count: usize,
}

/// Whether a mesh shifted by `s` of its spacing holds `−k` with every `k`; see [`KMesh::validate`].
fn keeps_the_mesh_closed(s: f64) -> bool {
    let doubled = 2.0 * s;
    (doubled - doubled.round()).abs() <= 1.0e-12
}

fn unsupported_shift(s: f64, axis: usize) -> Pm7Error {
    Pm7Error::InvalidInput(format!(
        "k-point shift {s} along axis {axis} is not supported: only 0 and 0.5 (in units of the mesh \
         spacing) give a set closed under k -> -k, which the real-part density assembly and the \
         Born-von Karman exchange both require. An unsupported shift stalls the SCF rather than \
         converging to a wrong answer."
    ))
}

impl KPointSet {
    /// The Γ-point-only set.
    pub fn gamma(cell: &Cell) -> Self {
        Self::from_raw(vec![([0.0; 3], 1.0)], cell, true)
    }

    fn from_raw(raw: Vec<([f64; 3], f64)>, cell: &Cell, fold: bool) -> Self {
        let unfolded_count = raw.len();
        let b = cell.reciprocal_2pi();
        let mut kept: Vec<KPoint> = Vec::with_capacity(raw.len());
        for (frac, weight) in raw {
            let frac = wrap_to_bz(frac);
            if fold {
                // Does `-frac` already have a representative? If so, merge into it. A point that
                // is its own negative (Γ and even-mesh zone-boundary points) must not merge with
                // itself, or it would be double counted.
                let neg = wrap_to_bz([-frac[0], -frac[1], -frac[2]]);
                if !same_k(neg, frac) {
                    if let Some(existing) = kept.iter_mut().find(|p| same_k(p.frac, neg)) {
                        existing.weight += weight;
                        existing.time_reversal_pair = true;
                        continue;
                    }
                }
            }
            let cart = b[0] * frac[0] + b[1] * frac[1] + b[2] * frac[2];
            kept.push(KPoint {
                frac,
                cart,
                weight,
                time_reversal_pair: false,
            });
        }
        Self {
            points: kept,
            unfolded_count,
        }
    }

    pub fn len(&self) -> usize {
        self.points.len()
    }

    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    /// `true` when the set is Γ only, so the whole SCF can stay in real arithmetic.
    pub fn is_gamma_only(&self) -> bool {
        self.points.len() == 1 && self.points[0].is_gamma()
    }

    /// Sum of the weights. Always 1 up to rounding; used as an internal consistency check.
    pub fn weight_sum(&self) -> f64 {
        self.points.iter().map(|p| p.weight).sum()
    }
}

/// Wrap fractional k coordinates into `[-½, ½)`.
fn wrap_to_bz(mut frac: [f64; 3]) -> [f64; 3] {
    for f in frac.iter_mut() {
        *f -= (*f + 0.5).floor();
        // `-0.5` and `+0.5` are the same point; normalize to `-0.5` so `same_k` is exact.
        if (*f - 0.5).abs() < 1.0e-12 {
            *f = -0.5;
        }
        if f.abs() < 1.0e-12 {
            *f = 0.0;
        }
    }
    frac
}

/// Are two wrapped fractional k points the same point?
fn same_k(a: [f64; 3], b: [f64; 3]) -> bool {
    a.iter().zip(&b).all(|(x, y)| (x - y).abs() < 1.0e-9)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cubic() -> Cell {
        Cell::cubic(7.0).unwrap()
    }

    #[test]
    fn gamma_is_a_single_real_point() {
        let set = KMesh::Gamma.expand(&cubic()).unwrap();
        assert_eq!(set.len(), 1);
        assert!(set.is_gamma_only());
        assert!((set.weight_sum() - 1.0).abs() < 1e-15);
        assert!(set.points[0].phase([3, -2, 5]).abs() < 1e-12);
    }

    #[test]
    fn weights_survive_time_reversal_folding() {
        for n in [1usize, 2, 3, 4, 5] {
            let set = KMesh::grid(n, n, n).expand(&cubic()).unwrap();
            assert!(
                (set.weight_sum() - 1.0).abs() < 1e-12,
                "n={n}: weights sum to {}",
                set.weight_sum()
            );
            assert_eq!(set.unfolded_count, n * n * n);
            // Folding never keeps more points than the full mesh. It strictly reduces the count
            // only once the mesh contains a k that is not its own negative — for n = 1 and
            // n = 2 every Γ-centred point sits at 0 or −½ in each direction, so nothing folds.
            assert!(set.len() <= n * n * n);
            if n >= 3 {
                assert!(set.len() < n * n * n, "n={n}: nothing folded");
            } else {
                assert_eq!(
                    set.len(),
                    n * n * n,
                    "n={n}: self-negative mesh must not fold"
                );
            }
        }
    }

    #[test]
    fn self_negative_points_are_not_double_weighted() {
        // A 2×2×2 Γ-centred mesh is entirely self-negative points (0 and -1/2 in each
        // direction), so nothing may fold and every weight must stay 1/8.
        let set = KMesh::grid(2, 2, 2).expand(&cubic()).unwrap();
        assert_eq!(set.len(), 8);
        for p in &set.points {
            assert!(
                (p.weight - 0.125).abs() < 1e-12,
                "weight {} at {:?}",
                p.weight,
                p.frac
            );
            assert!(!p.time_reversal_pair);
        }
    }

    #[test]
    fn folding_pairs_k_with_minus_k() {
        // A 3×1×1 mesh has Γ (weight 1/3) and ±1/3 which fold into one point of weight 2/3.
        let set = KMesh::grid(3, 1, 1).expand(&cubic()).unwrap();
        assert_eq!(set.len(), 2);
        let mut weights: Vec<f64> = set.points.iter().map(|p| p.weight).collect();
        weights.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert!((weights[0] - 1.0 / 3.0).abs() < 1e-12);
        assert!((weights[1] - 2.0 / 3.0).abs() < 1e-12);
        assert!(set.points.iter().any(|p| p.time_reversal_pair));
    }

    #[test]
    fn non_periodic_directions_are_never_sampled() {
        let slab = Cell::new(&[Vec3::new(5.0, 0.0, 0.0), Vec3::new(0.0, 6.0, 0.0)]).unwrap();
        let set = KMesh::grid(3, 3, 4).expand(&slab).unwrap();
        // The third direction collapses to 1 point, so the mesh is 3×3×1 = 9 before folding.
        assert_eq!(set.unfolded_count, 9);
        assert!(set.points.iter().all(|p| p.frac[2] == 0.0));

        let wire = Cell::new(&[Vec3::new(4.0, 0.0, 0.0)]).unwrap();
        let set = KMesh::grid(5, 7, 7).expand(&wire).unwrap();
        assert_eq!(set.unfolded_count, 5);
        assert!(set
            .points
            .iter()
            .all(|p| p.frac[1] == 0.0 && p.frac[2] == 0.0));
    }

    #[test]
    fn cartesian_wavevector_reproduces_the_fractional_phase() {
        let cell = Cell::new(&[
            Vec3::new(5.0, 0.0, 0.0),
            Vec3::new(1.2, 4.8, 0.0),
            Vec3::new(0.3, -0.7, 6.5),
        ])
        .unwrap();
        let set = KMesh::grid(4, 4, 4).expand(&cell).unwrap();
        for p in &set.points {
            for t in [[1, 0, 0], [0, 1, 0], [0, 0, 1], [2, -1, 3]] {
                let from_cart = p.cart.dot(cell.translation(t));
                assert!(
                    (from_cart - p.phase(t)).abs() < 1e-9,
                    "phase mismatch at {:?} t={t:?}: {from_cart} vs {}",
                    p.frac,
                    p.phase(t)
                );
            }
        }
    }

    #[test]
    fn an_explicit_list_is_the_mesh_it_writes_out() {
        let k = |x: f64, w: f64| ([x, 0.0, 0.0], w);
        let whole = vec![k(0.5, 1.0), k(0.25, 1.0), k(0.0, 1.0), k(0.75, 1.0)];
        let folded = vec![k(0.0, 2.0), k(0.25, 4.0), k(-0.5, 2.0)];
        let shifted = vec![k(0.125, 1.0), k(0.375, 1.0)];
        let reference = KMesh::grid(4, 1, 1).expand(&cubic()).unwrap();
        for list in [whole, folded] {
            let mesh = KMesh::Explicit(list);
            assert_eq!(mesh.divisions(), [4, 1, 1]);
            let set = mesh.expand(&cubic()).unwrap();
            assert_eq!(set.len(), reference.len());
            for (a, b) in set.points.iter().zip(&reference.points) {
                assert!(same_k(a.frac, b.frac) && (a.weight - b.weight).abs() < 1e-15);
            }
        }
        let set = KMesh::Explicit(shifted).expand_unfolded(&cubic()).unwrap();
        assert_eq!(set.len(), 4);
        assert!(set.points.iter().all(|p| (p.weight - 0.25).abs() < 1e-15));

        // Not meshes: a gap in the row, unequal weights, a path.
        for list in [
            vec![k(0.0, 1.0), k(0.25, 1.0)],
            vec![k(0.0, 1.0), k(0.5, 2.0)],
            vec![k(0.0, 1.0), k(0.1, 1.0), k(0.2, 1.0)],
        ] {
            assert!(KMesh::Explicit(list).validate().is_err());
        }
        assert!(KMesh::Explicit(vec![]).validate().is_err());
        assert!(KMesh::Explicit(vec![([0.0; 3], -1.0)]).validate().is_err());
        assert!(KMesh::MonkhorstPack {
            n: [0, 1, 1],
            shift: [0.0; 3],
            gamma_centred: true
        }
        .validate()
        .is_err());
    }
}

/// Checked by `cargo kani`.
#[cfg(kani)]
mod proofs {
    use super::*;

    /// No division whatever overflows, and none gives a mesh above the bound.
    #[kani::proof]
    fn no_mesh_is_above_the_bound() {
        let n: [usize; 3] = kani::any();
        if let Some(total) = mesh_size(n) {
            assert!(total <= MAX_POINTS);
        }
    }

    /// Up to 256 divisions along every axis, which is where the bound lies for equal ones.
    #[kani::proof]
    #[kani::solver(kissat)]
    fn a_mesh_has_the_product_of_its_divisions() {
        let n: [u16; 3] = kani::any();
        kani::assume(n.iter().all(|&k| k <= 256));
        let n = n.map(usize::from);
        assert!(mesh_size(n) == Some(n[0] * n[1] * n[2]));
    }
}
