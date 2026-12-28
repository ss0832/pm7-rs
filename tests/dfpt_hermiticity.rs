// SPDX-License-Identifier: GPL-3.0-or-later
//! How Hermitian `D(q)` comes out, and why the threshold that guards it is where it is.
//!
//! `D(q)` is Hermitian by construction, so the departure measured before it is symmetrized is a
//! useful invariant: a phase error, a transposed index or a diverged response all break it badly.
//! What it is *not* is a fixed small number. The residual asymmetry is set by how well the
//! eigenvectors are determined, and inside a near-degenerate manifold that is not very well:
//! any unitary rotation of a degenerate block is an equally valid eigenbasis, so the response is
//! invariant under it algebraically and only to rounding numerically.
//!
//! A flat `1e-8` threshold therefore refused correct answers -- a cubic CsPbI3 cell went past it
//! outright, with a response converged to 1e-10 and a value reproducible to three significant figures
//! across four decades of SCF tolerance, which is what a conditioning limit looks like and is not what
//! a defect looks like.
//!
//! Relaxing the threshold alone would trade one blind spot for another, so the well-conditioned case
//! is held to 1e-12, far tighter than the global threshold: that is where a construction error would
//! show.

use pm7_rs::constants::ANGSTROM_TO_BOHR;
use pm7_rs::math::Vec3;
use pm7_rs::{
    dynamical_matrix_dfpt, Atom, Cell, DfptOptions, KMesh, Molecule, PbcOptions, Pm7Options,
    Pm7Parameters,
};

/// Two-atom rocksalt at a fixed lattice constant, so the only thing that varies is the elements.
fn rocksalt(z1: u8, z2: u8, a_ang: f64) -> Molecule {
    let a = a_ang * ANGSTROM_TO_BOHR;
    let cell = Cell::new(&[
        Vec3::new(0.0, a * 0.5, a * 0.5),
        Vec3::new(a * 0.5, 0.0, a * 0.5),
        Vec3::new(a * 0.5, a * 0.5, 0.0),
    ])
    .unwrap();
    Molecule::new(vec![
        Atom {
            z: z1,
            position: Vec3::zero(),
        },
        Atom {
            z: z2,
            position: Vec3::new(a * 0.5, 0.0, 0.0),
        },
    ])
    .with_cell(cell)
}

fn options(mesh: usize) -> Pm7Options {
    Pm7Options {
        e_tol: 3.7e-14,
        p_tol: 1.0e-9,
        max_scf: 800,
        pbc: Some(PbcOptions {
            kmesh: KMesh::grid(mesh, mesh, mesh),
            ..Default::default()
        }),
        ..Default::default()
    }
}

fn hermiticity_of(molecule: &Molecule, mesh: usize) -> f64 {
    let params = Pm7Parameters::standard().unwrap();
    // The narrow smearing leaves every level full or empty, and keeps the solution with the symmetry of the
    // lattice. CsI has one 0.1 eV lower without it, whose highest levels are almost degenerate.
    let mut options = options(mesh);
    options.pbc.as_mut().unwrap().smearing = pm7_rs::pbc::Smearing::FermiDirac { width_ev: 0.05 };
    dynamical_matrix_dfpt(
        molecule,
        &params,
        &options,
        [0.0, 0.0, 0.0],
        &DfptOptions::default(),
    )
    .expect("D(q) at the zone centre")
    .hermiticity
}

/// A well-separated spectrum gives a `D(q)` Hermitian to machine precision.
///
/// This is the tight end, and the one that matters: it is held to `1e-12`, six orders below the
/// threshold that guards the general case, because on a cell with no near-degeneracy there is
/// nothing to excuse a larger number. A construction error shows up here first.
#[test]
fn a_well_conditioned_cell_is_hermitian_to_machine_precision() {
    for (name, z1, z2) in [("NaCl", 11u8, 17u8), ("CsI", 55, 53), ("LiF", 3, 9)] {
        let value = hermiticity_of(&rocksalt(z1, z2, 5.0), 3);
        assert!(
            value < 1.0e-12,
            "{name}: D(q) departs from Hermiticity by {value:.3e}, and a cell whose levels are \
             separated has no conditioning excuse for it. This is where a phase error or a \
             transposed index surfaces."
        );
    }
}

/// The solution of MgO on this mesh that has the symmetry of the lattice is **gapless**: its last level is
/// partly filled. A smearing keeps that solution, and the response, which weights each pair of states by
/// `Δf/Δε`, is as Hermitian as an ordinary insulator's. That a gapless cell without smearing is refused is in
/// `python/tests/test_v1_crystals.py`.
#[test]
fn a_smeared_gapless_cell_is_hermitian() {
    let molecule = rocksalt(12, 8, 4.21);
    let params = Pm7Parameters::standard().unwrap();
    let solve = |options: &Pm7Options| {
        dynamical_matrix_dfpt(
            &molecule,
            &params,
            options,
            [0.0, 0.0, 0.0],
            &DfptOptions::default(),
        )
    };
    let mut options = options(3);
    options.pbc.as_mut().unwrap().smearing = pm7_rs::pbc::Smearing::FermiDirac { width_ev: 0.3 };
    options.p_tol = 1.0e-9;
    let out = solve(&options).unwrap();
    assert!(out.scf.entropy_ev.unwrap().abs() > 1.0e-2);
    let value = out.hermiticity;
    assert!(value < 1.0e-9, "{value:.3e}");
}
