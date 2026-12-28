// SPDX-License-Identifier: GPL-3.0-or-later

//! The library's gradients, Hessians and stresses in eV and Bohr.
//!
//! The library returns them in atomic units. The tests that use these wrappers compare them with
//! differences of `total_ev`, and with thresholds chosen in eV; scaling the results rather than the
//! thresholds keeps both sides in one unit. `tests/atomic_units.rs` is what checks the units
//! themselves.

#![allow(dead_code)]

use pm7_rs::cmatrix::CMatrix;
use pm7_rs::constants::HARTREE_TO_EV;
use pm7_rs::{
    GradientResult, HessianRequest, HessianResult, Matrix, Molecule, Pm7Options, Pm7Parameters,
    Pm7Result, Result, StressResult,
};

fn gradient(mut out: GradientResult) -> GradientResult {
    for v in out.gradient.iter_mut().chain(out.forces.iter_mut()) {
        *v = *v * HARTREE_TO_EV;
    }
    out.max_gradient *= HARTREE_TO_EV;
    out
}

pub fn closed_form_gradient(
    molecule: &Molecule,
    params: &Pm7Parameters,
    options: &Pm7Options,
) -> Result<GradientResult> {
    pm7_rs::closed_form_gradient(molecule, params, options).map(gradient)
}

pub fn numerical_gradient(
    molecule: &Molecule,
    params: &Pm7Parameters,
    options: &Pm7Options,
    step: f64,
) -> Result<GradientResult> {
    pm7_rs::numerical_gradient(molecule, params, options, step).map(gradient)
}

pub fn analytic_gradient(
    molecule: &Molecule,
    params: &Pm7Parameters,
    options: &Pm7Options,
    step: f64,
) -> Result<GradientResult> {
    pm7_rs::analytic_gradient(molecule, params, options, step).map(gradient)
}

fn matrix(mut m: Matrix) -> Matrix {
    for v in m.as_mut_slice() {
        *v *= HARTREE_TO_EV;
    }
    m
}

pub fn analytic_hessian(
    molecule: &Molecule,
    params: &Pm7Parameters,
    options: &Pm7Options,
    step: f64,
) -> Result<Matrix> {
    pm7_rs::analytic_hessian(molecule, params, options, step).map(matrix)
}

pub fn analytic_hessian_with(
    molecule: &Molecule,
    params: &Pm7Parameters,
    options: &Pm7Options,
    step: f64,
    request: &HessianRequest,
) -> Result<HessianResult> {
    let mut out = pm7_rs::analytic_hessian_with(molecule, params, options, step, request)?;
    out.hessian = matrix(out.hessian);
    Ok(out)
}

pub fn numerical_hessian(
    molecule: &Molecule,
    params: &Pm7Parameters,
    options: &Pm7Options,
    step: f64,
) -> Result<Matrix> {
    pm7_rs::numerical_hessian(molecule, params, options, step).map(matrix)
}

pub fn analytic_stress(
    molecule: &Molecule,
    params: &Pm7Parameters,
    options: &Pm7Options,
    scf: &Pm7Result,
) -> Result<StressResult> {
    let mut out = pm7_rs::analytic_stress(molecule, params, options, scf)?;
    for part in [
        &mut out.stress,
        &mut out.electronic,
        &mut out.core,
        &mut out.ewald,
        &mut out.correction,
    ] {
        *part = part.scaled(HARTREE_TO_EV);
    }
    Ok(out)
}

/// Force constants from Hartree/Bohr² to eV/Bohr².
pub fn force_constants_ev(m: &CMatrix) -> CMatrix {
    scaled(m, HARTREE_TO_EV)
}

/// A dynamical matrix from atomic units to eV/(Å²·amu).
pub fn dynamical_matrix_ev(m: &CMatrix) -> CMatrix {
    scaled(
        m,
        pm7_rs::constants::MASS_WEIGHTED_AU_TO_EV_PER_ANGSTROM2_AMU,
    )
}

fn scaled(m: &CMatrix, factor: f64) -> CMatrix {
    let mut out = m.clone();
    for v in out.re.iter_mut().chain(out.im.iter_mut()) {
        *v *= factor;
    }
    out
}
