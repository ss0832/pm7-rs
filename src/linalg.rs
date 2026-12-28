// SPDX-License-Identifier: GPL-3.0-or-later

//! Dense real matrices, and the products, eigenvectors and linear solves the SCF asks of them.
//!
//! The `O(n³)` work is [faer](https://docs.rs/faer)'s, which is pure Rust: no LAPACK or BLAS is
//! linked. What is here is the container the rest of the crate indexes, and the guarantees it relies
//! on — products that do not depend on the number of threads, eigenvalues in ascending order, and an
//! error where a linear system has no usable solution.

use crate::error::{Pm7Error, Result};
use faer::linalg::solvers::Solve;
use rayon::prelude::*;
use std::ops::{Index, IndexMut};

/// A dense matrix whose rows lie one after another in memory.
#[derive(Clone, Debug, PartialEq)]
pub struct Matrix {
    pub rows: usize,
    pub cols: usize,
    data: Vec<f64>,
}

/// Multiplications in a product below which handing its rows to threads costs more than it saves.
const PARALLEL_WORK: usize = 32_768;

impl Matrix {
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self::from_row_major(rows, cols, vec![0.0; rows * cols])
    }

    pub fn identity(n: usize) -> Self {
        let mut out = Self::zeros(n, n);
        // The diagonal is every `n + 1`th element.
        for one in out.data.iter_mut().step_by(n + 1) {
            *one = 1.0;
        }
        out
    }

    /// Take over `data`, which holds the elements row by row.
    pub fn from_row_major(rows: usize, cols: usize, data: Vec<f64>) -> Self {
        assert!(
            data.len() == rows * cols,
            "{} elements do not make a {rows}x{cols} matrix",
            data.len()
        );
        Self { rows, cols, data }
    }

    /// The elements, row by row.
    #[inline]
    pub fn as_slice(&self) -> &[f64] {
        &self.data
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [f64] {
        &mut self.data
    }

    fn row(&self, i: usize) -> &[f64] {
        &self.data[i * self.cols..(i + 1) * self.cols]
    }

    pub fn transpose(&self) -> Matrix {
        let columns = (0..self.cols).flat_map(|j| (0..self.rows).map(move |i| self[(i, j)]));
        Self::from_row_major(self.cols, self.rows, columns.collect())
    }

    /// Row `i` of `self · other`, added to `out`: the rows of `other`, each weighted by one element of
    /// this matrix. Zero weights are common here (blocks of atoms that do not meet) and are skipped.
    fn accumulate_product_row(&self, i: usize, other: &Matrix, out: &mut [f64]) {
        for (k, &weight) in self.row(i).iter().enumerate() {
            if weight != 0.0 {
                for (total, element) in out.iter_mut().zip(other.row(k)) {
                    *total += weight * element;
                }
            }
        }
    }

    fn product(&self, other: &Matrix, parallel: bool) -> Matrix {
        assert!(
            self.cols == other.rows,
            "a {}x{} matrix cannot multiply a {}x{} one",
            self.rows,
            self.cols,
            other.rows,
            other.cols
        );
        let mut out = Matrix::zeros(self.rows, other.cols);
        // `chunks` has no meaning for rows of no length.
        let width = other.cols.max(1);
        let fill = |(i, row): (usize, &mut [f64])| self.accumulate_product_row(i, other, row);
        if parallel {
            out.data.par_chunks_mut(width).enumerate().for_each(fill);
        } else {
            out.data.chunks_mut(width).enumerate().for_each(fill);
        }
        out
    }

    /// `self · other`, on several threads where the product is large enough to be worth it.
    ///
    /// A row of the result is summed by one thread in a fixed order, so the number of threads does not
    /// change a bit of it.
    pub fn matmul(&self, other: &Matrix) -> Matrix {
        let work = self.rows.saturating_mul(self.cols);
        self.product(other, work.saturating_mul(other.cols) >= PARALLEL_WORK)
    }

    /// [`Matrix::matmul`] on the calling thread, for use inside a loop that is parallel already. The
    /// two agree to the last bit.
    pub fn matmul_seq(&self, other: &Matrix) -> Matrix {
        self.product(other, false)
    }

    /// The matrix times a number.
    pub(crate) fn scaled(mut self, factor: f64) -> Matrix {
        self.as_mut_slice().iter_mut().for_each(|v| *v *= factor);
        self
    }

    /// Overwrite the elements with those of a matrix of the same shape, keeping the allocation.
    pub fn copy_from(&mut self, other: &Matrix) {
        debug_assert_eq!((self.rows, self.cols), (other.rows, other.cols));
        self.data.copy_from_slice(&other.data);
    }

    /// `Σ_ij A_ij B_ij`, the trace of `Aᵀ B`: an energy, when one is a density and the other a Fock
    /// matrix.
    pub fn frobenius_dot(&self, other: &Matrix) -> f64 {
        debug_assert_eq!(self.data.len(), other.data.len());
        let products = self.data.iter().zip(&other.data).map(|(a, b)| a * b);
        products.sum()
    }

    fn view(&self) -> faer::MatRef<'_, f64> {
        faer::MatRef::from_row_major_slice(&self.data, self.rows, self.cols)
    }

    /// This matrix as a factor: itself, or its transpose without a copy.
    fn factor(&self, side: Side) -> faer::MatRef<'_, f64> {
        match side {
            Side::Normal => self.view(),
            Side::Transposed => self.view().transpose(),
        }
    }

    /// `op(a) · op(b)` by faer's blocked multiplication, which is much the fastest of the products here
    /// on matrices that do not fit a cache.
    ///
    /// It groups the sums differently from [`Matrix::matmul`], so the two differ in the last digits.
    /// The grouping follows from the shapes and not from the threads, so a run is still reproducible.
    pub fn gemm(&self, a_side: Side, b: &Matrix, b_side: Side, parallel: bool) -> Matrix {
        let (left, right) = (self.factor(a_side), b.factor(b_side));
        assert!(
            left.ncols() == right.nrows(),
            "a {}x{} factor cannot multiply a {}x{} one",
            left.nrows(),
            left.ncols(),
            right.nrows(),
            right.ncols()
        );
        let (rows, cols) = (left.nrows(), right.ncols());
        let mut out = Matrix::zeros(rows, cols);
        if out.data.is_empty() {
            return out;
        }
        let threads = if parallel {
            faer::Par::rayon(0)
        } else {
            faer::Par::Seq
        };
        faer::linalg::matmul::matmul(
            faer::MatMut::from_row_major_slice_mut(&mut out.data, rows, cols),
            faer::Accum::Replace,
            left,
            right,
            1.0,
            threads,
        );
        out
    }
}

/// Whether a factor of [`Matrix::gemm`] enters as it is or transposed.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Side {
    Normal,
    Transposed,
}

impl Index<(usize, usize)> for Matrix {
    type Output = f64;
    #[inline]
    fn index(&self, (row, col): (usize, usize)) -> &f64 {
        &self.data[row * self.cols + col]
    }
}

impl IndexMut<(usize, usize)> for Matrix {
    #[inline]
    fn index_mut(&mut self, (row, col): (usize, usize)) -> &mut f64 {
        &mut self.data[row * self.cols + col]
    }
}

/// The eigenvalues of a symmetric matrix, ascending, and its orthonormal eigenvectors as the columns
/// of a matrix in the same order. Only the lower triangle is read.
pub fn symmetric_eigen(a: &Matrix) -> Result<(Vec<f64>, Matrix)> {
    symmetric_eigen_with(a, faer::get_global_parallelism())
}

/// [`symmetric_eigen`] on the calling thread alone. The last bits of a parallel factorization depend on
/// how many threads shared it; this one's never do.
pub(crate) fn symmetric_eigen_sequential(a: &Matrix) -> Result<(Vec<f64>, Matrix)> {
    symmetric_eigen_with(a, faer::Par::Seq)
}

fn symmetric_eigen_with(a: &Matrix, threads: faer::Par) -> Result<(Vec<f64>, Matrix)> {
    use faer::linalg::evd;
    let n = a.rows;
    if n != a.cols {
        return Err(Pm7Error::LinearAlgebra(format!(
            "only a square matrix has eigenvectors, and this one is {n}x{}",
            a.cols
        )));
    }
    if n == 0 {
        return Ok((vec![], Matrix::zeros(0, 0)));
    }
    let mut values = faer::diag::Diag::<f64>::zeros(n);
    let mut vectors = faer::Mat::<f64>::zeros(n, n);
    let mut workspace = faer::dyn_stack::MemBuffer::new(evd::self_adjoint_evd_scratch::<f64>(
        n,
        evd::ComputeEigenvectors::Yes,
        threads,
        Default::default(),
    ));
    evd::self_adjoint_evd(
        a.view(),
        values.as_mut(),
        Some(vectors.as_mut()),
        threads,
        faer::dyn_stack::MemStack::new(&mut workspace),
        Default::default(),
    )
    .map_err(|reason| {
        Pm7Error::LinearAlgebra(format!("the eigenvalue iteration failed: {reason:?}"))
    })?;

    let (values, vectors) = (values.as_ref().column_vector(), vectors.as_ref());

    // The aufbau takes orbitals from the front, and faer does not promise an order.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&p, &q| values[p].total_cmp(&values[q]));

    let ascending = order.iter().map(|&k| values[k]).collect();
    let rows = (0..n).flat_map(|i| order.iter().map(move |&k| vectors[(i, k)]));
    Ok((ascending, Matrix::from_row_major(n, n, rows.collect())))
}

/// How many times the largest right-hand side a solution may reach before the system counts as
/// singular. The systems solved here have coefficients of order one.
const LARGEST_GROWTH: f64 = 1.0e8;

/// Solve `A x = b` by LU factorization with partial pivoting; a singular `A` is an error.
pub fn solve_linear(a: &Matrix, b: &[f64]) -> Result<Vec<f64>> {
    let n = b.len();
    if (a.rows, a.cols) != (n, n) {
        return Err(Pm7Error::LinearAlgebra(format!(
            "{n} right-hand sides need a {n}x{n} matrix, and this one is {}x{}",
            a.rows, a.cols
        )));
    }
    if n == 0 {
        return Ok(vec![]);
    }
    let right = faer::MatRef::from_column_major_slice(b, n, 1);
    let solution = a.view().partial_piv_lu().solve(right);
    let x: Vec<f64> = (0..n).map(|i| solution[(i, 0)]).collect();

    // The factorization goes through whatever the pivots, and shows a singular matrix only by the size
    // of what comes out.
    let limit = LARGEST_GROWTH * b.iter().fold(1.0, |m: f64, v| m.max(v.abs()));
    if x.iter().all(|v| v.abs() <= limit) {
        Ok(x)
    } else {
        Err(Pm7Error::LinearAlgebra(
            "the matrix of a linear system is singular to working precision".into(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A full, unsymmetric matrix of short binary fractions, with a zero here and there.
    fn sample(rows: usize, cols: usize) -> Matrix {
        let element = |k: usize| ((k * 37 + 11) % 23) as f64 / 8.0 - 1.375;
        Matrix::from_row_major(rows, cols, (0..rows * cols).map(element).collect())
    }

    fn largest_difference(a: &Matrix, b: &Matrix) -> f64 {
        assert_eq!((a.rows, a.cols), (b.rows, b.cols));
        let pairs = a.as_slice().iter().zip(b.as_slice());
        pairs.fold(0.0, |m, (x, y)| m.max((x - y).abs()))
    }

    #[test]
    fn every_product_is_the_sum_it_stands_for() {
        // Large enough that `matmul` takes the parallel path for the second.
        for (n, m, l) in [(3, 5, 4), (40, 30, 35), (3, 0, 2), (0, 3, 2), (2, 3, 0)] {
            let (a, b) = (sample(n, m), sample(m, l));
            let mut expected = Matrix::zeros(n, l);
            for i in 0..n {
                for j in 0..l {
                    expected[(i, j)] = (0..m).map(|k| a[(i, k)] * b[(k, j)]).sum();
                }
            }
            assert_eq!(a.matmul(&b), expected);
            assert_eq!(a.matmul_seq(&b), expected);
            let (at, bt) = (a.transpose(), b.transpose());
            use Side::{Normal, Transposed};
            for (x, s, y, t) in [
                (&a, Normal, &b, Normal),
                (&at, Transposed, &b, Normal),
                (&a, Normal, &bt, Transposed),
                (&at, Transposed, &bt, Transposed),
            ] {
                for parallel in [false, true] {
                    assert!(largest_difference(&x.gemm(s, y, t, parallel), &expected) < 1.0e-12);
                }
            }
            let trace: f64 = (0..n).map(|i| a.matmul(&at)[(i, i)]).sum();
            assert!((a.frobenius_dot(&a) - trace).abs() < 1.0e-10);
            assert_eq!(Matrix::identity(n).matmul(&a), a);
        }
    }

    #[test]
    fn the_eigenvectors_rebuild_the_matrix() {
        let n = 12;
        let half = sample(n, n);
        let mut a = half.transpose();
        for (x, y) in a.as_mut_slice().iter_mut().zip(half.as_slice()) {
            *x += y;
        }
        let (values, vectors) = symmetric_eigen(&a).unwrap();
        assert!(values.windows(2).all(|pair| pair[0] <= pair[1]));
        let mut scaled = vectors.clone();
        for i in 0..n {
            for (k, value) in values.iter().enumerate() {
                scaled[(i, k)] *= value;
            }
        }
        let rebuilt = scaled.matmul(&vectors.transpose());
        assert!(largest_difference(&rebuilt, &a) < 1.0e-12);
        let overlap = vectors.transpose().matmul(&vectors);
        assert!(largest_difference(&overlap, &Matrix::identity(n)) < 1.0e-13);
        assert!(symmetric_eigen(&sample(2, 3)).is_err());
    }

    #[test]
    fn a_linear_system_is_solved_or_refused() {
        let mut a = sample(6, 6);
        for i in 0..6 {
            a[(i, i)] += 5.0;
        }
        let expected = [1.0, -2.0, 0.5, 4.0, -0.25, 3.0];
        let b = a.matmul(&Matrix::from_row_major(6, 1, expected.to_vec()));
        for (x, y) in solve_linear(&a, b.as_slice()).unwrap().iter().zip(expected) {
            assert!((x - y).abs() < 1.0e-13);
        }
        // The bordered system of an extrapolation: zero on the diagonal, and still well posed.
        let bordered = [2.0, 0.0, -1.0, 0.0, 6.0, -1.0, -1.0, -1.0, 0.0];
        let bordered = Matrix::from_row_major(3, 3, bordered.to_vec());
        let x = solve_linear(&bordered, &[0.0, 0.0, -1.0]).unwrap();
        for (x, y) in x.iter().zip([0.75, 0.25, 1.5]) {
            assert!((x - y).abs() < 1.0e-14);
        }
        let singular = Matrix::from_row_major(2, 2, vec![1.0, 2.0, 2.0, 4.0]);
        assert!(solve_linear(&singular, &[1.0, 1.0]).is_err());
        assert!(solve_linear(&a, &[1.0]).is_err());
    }
}
