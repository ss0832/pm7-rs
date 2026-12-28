// SPDX-License-Identifier: GPL-3.0-or-later

//! Vectors of three components and 3×3 matrices: what coordinates, lattice vectors, gradients and
//! the stress tensor are made of.
//!
//! Every operation is its definition written out. A linear combination is summed in the order
//! x, y, z, so a result does not depend on how the compiler chose to group it.

use std::array::from_fn;
use std::ops::{Add, AddAssign, Div, Mul, Neg, Sub, SubAssign};

/// The larger of two errors, and NaN if either is. [`f64::max`] drops a NaN, which turns a
/// calculation that broke down into one with no error at all.
pub(crate) fn worst(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else {
        a.max(b)
    }
}

/// A Cartesian vector.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vec3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl Vec3 {
    #[inline]
    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Vec3 { x, y, z }
    }

    #[inline]
    pub const fn zero() -> Self {
        Vec3::new(0.0, 0.0, 0.0)
    }

    /// The vector with components `f(x)`.
    #[inline]
    fn map(self, f: impl Fn(f64) -> f64) -> Self {
        Vec3::new(f(self.x), f(self.y), f(self.z))
    }

    /// The vector with components `f(x, x')`.
    #[inline]
    fn zip(self, other: Self, f: impl Fn(f64, f64) -> f64) -> Self {
        Vec3::new(f(self.x, other.x), f(self.y, other.y), f(self.z, other.z))
    }

    /// `Σ_i a_i b_i`.
    #[inline]
    pub fn dot(self, rhs: Self) -> f64 {
        let products = self.zip(rhs, |a, b| a * b);
        products.x + products.y + products.z
    }

    /// `(a × b)_i = ε_ijk a_j b_k`.
    #[inline]
    pub fn cross(self, rhs: Self) -> Self {
        let minor = |(a, b): (f64, f64), (c, d): (f64, f64)| a * d - b * c;
        Vec3::new(
            minor((self.y, self.z), (rhs.y, rhs.z)),
            minor((self.z, self.x), (rhs.z, rhs.x)),
            minor((self.x, self.y), (rhs.x, rhs.y)),
        )
    }

    /// `|a|²`.
    #[inline]
    pub fn norm2(self) -> f64 {
        self.dot(self)
    }

    /// `|a|`.
    #[inline]
    pub fn norm(self) -> f64 {
        f64::sqrt(self.norm2())
    }

    /// The unit vector along this one, or zero where rounding is all the length there is.
    #[inline]
    pub fn normalized(self) -> Self {
        match self.norm() {
            length if length > f64::EPSILON => self / length,
            _ => Vec3::zero(),
        }
    }

    #[inline]
    pub fn to_array(self) -> [f64; 3] {
        let Vec3 { x, y, z } = self;
        [x, y, z]
    }

    /// Component 0, 1 or 2; a larger index reads the last one.
    #[inline]
    pub fn get(self, i: usize) -> f64 {
        self.to_array()[i.min(2)]
    }

    /// The component [`Self::get`] reads, to write to.
    #[inline]
    fn slot(&mut self, i: usize) -> &mut f64 {
        match i {
            0 => &mut self.x,
            1 => &mut self.y,
            _ => &mut self.z,
        }
    }
}

impl Add for Vec3 {
    type Output = Vec3;
    #[inline]
    fn add(self, rhs: Vec3) -> Vec3 {
        self.zip(rhs, |a, b| a + b)
    }
}

impl Sub for Vec3 {
    type Output = Vec3;
    #[inline]
    fn sub(self, rhs: Vec3) -> Vec3 {
        self.zip(rhs, |a, b| a - b)
    }
}

impl AddAssign for Vec3 {
    #[inline]
    fn add_assign(&mut self, rhs: Vec3) {
        *self = *self + rhs;
    }
}

impl SubAssign for Vec3 {
    #[inline]
    fn sub_assign(&mut self, rhs: Vec3) {
        *self = *self - rhs;
    }
}

impl Neg for Vec3 {
    type Output = Vec3;
    #[inline]
    fn neg(self) -> Vec3 {
        self.map(|a| -a)
    }
}

impl Mul<f64> for Vec3 {
    type Output = Vec3;
    #[inline]
    fn mul(self, factor: f64) -> Vec3 {
        self.map(|a| a * factor)
    }
}

impl Mul<Vec3> for f64 {
    type Output = Vec3;
    #[inline]
    fn mul(self, vector: Vec3) -> Vec3 {
        vector * self
    }
}

impl Div<f64> for Vec3 {
    type Output = Vec3;
    #[inline]
    fn div(self, divisor: f64) -> Vec3 {
        self.map(|a| a / divisor)
    }
}

/// A 3×3 matrix, stored as its three columns: the images of the unit vectors.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mat3 {
    pub col: [Vec3; 3],
}

impl Mat3 {
    #[inline]
    pub const fn from_columns(a: Vec3, b: Vec3, c: Vec3) -> Self {
        Mat3 { col: [a, b, c] }
    }

    /// The matrix with elements `f(i, j)`.
    #[inline]
    fn from_elements(f: impl Fn(usize, usize) -> f64) -> Self {
        Mat3 {
            col: from_fn(|j| Vec3::new(f(0, j), f(1, j), f(2, j))),
        }
    }

    /// The matrix with columns `f(a_j)`.
    #[inline]
    fn map_columns(&self, f: impl Fn(Vec3) -> Vec3) -> Self {
        Mat3 {
            col: self.col.map(f),
        }
    }

    /// Build from three **row** vectors: element `(i, j)` is component `j` of the `i`th argument.
    #[inline]
    pub fn from_rows(a: Vec3, b: Vec3, c: Vec3) -> Self {
        let rows = [a, b, c];
        Mat3::from_elements(|i, j| rows[i].get(j))
    }

    #[inline]
    pub fn zero() -> Self {
        Mat3::from_elements(|_, _| 0.0)
    }

    #[inline]
    pub fn identity() -> Self {
        Mat3::from_elements(|i, j| if i == j { 1.0 } else { 0.0 })
    }

    /// The outer product `(a ⊗ b)_ij = a_i b_j`, of which a virial is a sum: `σ = (1/V) Σ ∂E/∂d ⊗ d`.
    #[inline]
    pub fn outer(a: Vec3, b: Vec3) -> Self {
        Mat3 {
            col: b.to_array().map(|component| a * component),
        }
    }

    /// The inverse, for a matrix known to have one; a singular matrix gives non-finite entries.
    ///
    /// Its rows are the reciprocal vectors of the columns: `b × c / (a · b × c)` and its cyclic
    /// permutations.
    pub fn inverse(&self) -> Self {
        let reciprocal: [Vec3; 3] = from_fn(|i| self.col[(i + 1) % 3].cross(self.col[(i + 2) % 3]));
        let scale = 1.0 / self.col[0].dot(reciprocal[0]);
        let [a, b, c] = reciprocal.map(|row| row * scale);
        Mat3::from_rows(a, b, c)
    }

    /// `M v`: the combination of the columns with the components of `v`.
    #[inline]
    pub fn mul_vec(self, v: Vec3) -> Vec3 {
        let [a, b, c] = self.col;
        a * v.x + b * v.y + c * v.z
    }

    /// `M N`: this matrix applied to each column of the other.
    #[inline]
    pub fn mul_mat(&self, other: &Self) -> Self {
        other.map_columns(|column| self.mul_vec(column))
    }

    #[inline]
    pub fn get(&self, i: usize, j: usize) -> f64 {
        self.col[j].get(i)
    }

    #[inline]
    pub fn set(&mut self, i: usize, j: usize, value: f64) {
        *self.col[j].slot(i) = value;
    }

    #[inline]
    pub fn add_assign_at(&mut self, i: usize, j: usize, value: f64) {
        *self.col[j].slot(i) += value;
    }

    #[inline]
    pub fn transpose(&self) -> Self {
        Mat3::from_elements(|i, j| self.get(j, i))
    }

    /// `½ (M + Mᵀ)`. A virial summed pair by pair is symmetric only once the sum is complete.
    #[inline]
    pub fn symmetrized(&self) -> Self {
        Mat3::from_elements(|i, j| (self.get(i, j) + self.get(j, i)) * 0.5)
    }

    #[inline]
    pub fn trace(&self) -> f64 {
        self.get(0, 0) + self.get(1, 1) + self.get(2, 2)
    }

    #[inline]
    pub fn scaled(&self, s: f64) -> Self {
        self.map_columns(|column| column * s)
    }

    #[inline]
    pub fn plus(&self, other: &Self) -> Self {
        Mat3 {
            col: from_fn(|j| self.col[j] + other.col[j]),
        }
    }

    /// The symmetric part in Voigt order `[xx, yy, zz, yz, xz, xy]`, which is ASE's.
    #[inline]
    pub fn to_voigt(&self) -> [f64; 6] {
        let symmetric = self.symmetrized();
        VOIGT.map(|(i, j)| symmetric.get(i, j))
    }

    /// The symmetric matrix whose [`Mat3::to_voigt`] this is.
    #[inline]
    pub fn from_voigt(v: [f64; 6]) -> Self {
        let mut out = Mat3::zero();
        for ((i, j), value) in VOIGT.into_iter().zip(v) {
            out.set(i, j, value);
            out.set(j, i, value);
        }
        out
    }

    /// Largest absolute element: a convergence measure for a stress tensor.
    #[inline]
    pub fn max_abs(&self) -> f64 {
        let elements = self.col.iter().flat_map(|column| column.to_array());
        elements.map(f64::abs).fold(0.0, f64::max)
    }
}

/// Where the six Voigt components stand in the matrix.
const VOIGT: [(usize, usize); 6] = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)];

#[cfg(test)]
mod tests {
    use super::*;

    const A: Vec3 = Vec3::new(1.25, -0.5, 2.0);
    const B: Vec3 = Vec3::new(0.75, 3.0, -1.5);
    const C: Vec3 = Vec3::new(-2.0, 0.25, 0.5);

    /// The operands are short binary fractions, so every value here is exact.
    #[test]
    fn vectors_follow_their_definitions() {
        assert_eq!(A + B, Vec3::new(2.0, 2.5, 0.5));
        assert_eq!(A - B, Vec3::new(0.5, -3.5, 3.5));
        assert_eq!(-A, Vec3::new(-1.25, 0.5, -2.0));
        assert_eq!(2.0 * A, A * 2.0);
        assert_eq!(A / 0.5, A * 2.0);
        assert_eq!(A.dot(B), 0.9375 - 1.5 - 3.0);
        assert_eq!(A.cross(B), Vec3::new(-5.25, 3.375, 4.125));
        assert_eq!(A.cross(B).dot(A), 0.0);
        assert_eq!(A.norm2(), 5.8125);
        assert_eq!(Vec3::new(3.0, 0.0, 4.0).norm(), 5.0);
        assert_eq!(
            Vec3::new(0.0, 0.0, 4.0).normalized(),
            Vec3::new(0.0, 0.0, 1.0)
        );
        assert_eq!(Vec3::zero().normalized(), Vec3::zero());
        let mut v = A;
        v += B;
        v -= A;
        assert_eq!(v, B);
        assert_eq!([0, 1, 2].map(|i| A.get(i)), A.to_array());
    }

    #[test]
    fn matrices_follow_their_definitions() {
        let m = Mat3::from_columns(A, B, C);
        let columns = [A, B, C];
        for i in 0..3 {
            for j in 0..3 {
                assert_eq!(m.get(i, j), columns[j].get(i));
                assert_eq!(m.transpose().get(i, j), m.get(j, i));
                assert_eq!(Mat3::outer(A, B).get(i, j), A.get(i) * B.get(j));
                assert_eq!(m.plus(&m.scaled(-0.5)).get(i, j), 0.5 * m.get(i, j));
                let product: f64 = (0..3).map(|k| m.get(i, k) * m.get(j, k)).sum();
                assert_eq!(m.mul_mat(&m.transpose()).get(i, j), product);
                let symmetric = 0.5 * (m.get(i, j) + m.get(j, i));
                assert_eq!(m.symmetrized().get(i, j), symmetric);
                assert_eq!(Mat3::from_voigt(m.to_voigt()).get(i, j), symmetric);
            }
        }
        assert_eq!(Mat3::from_rows(A, B, C), m.transpose());
        assert_eq!(m.mul_vec(Vec3::new(0.0, 1.0, 0.0)), B);
        assert_eq!(m.trace(), 1.25 + 3.0 + 0.5);
        assert_eq!(m.max_abs(), 3.0);
        let mut n = Mat3::zero();
        n.set(2, 1, 4.0);
        n.add_assign_at(2, 1, 1.0);
        assert_eq!(
            n,
            Mat3::outer(Vec3::new(0.0, 0.0, 5.0), Vec3::new(0.0, 1.0, 0.0))
        );
        let residual = m.mul_mat(&m.inverse()).plus(&Mat3::identity().scaled(-1.0));
        assert!(residual.max_abs() < 1.0e-15);
    }
}
