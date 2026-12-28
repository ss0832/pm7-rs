// SPDX-License-Identifier: GPL-3.0-or-later

//! The units of the public API: everything is in Hartree atomic units unless its name says
//! otherwise, whichever system it is computed for.
//!
//! Each quantity is compared with a difference of an energy in Hartree, or with the same quantity
//! under a name that carries a unit, so a factor of 27.2 or 1.89 cannot hide.

use pm7_rs::constants::*;
use pm7_rs::{
    analytic_hessian, analytic_stress, band_structure, born_and_dielectric, closed_form_gradient,
    dynamical_matrix_dfpt, force_constants, ir_spectrum, optimize, run_dandc, run_finite_field,
    run_pm7, vibrational_analysis, Cell, DandcOptions, DfptOptions, ExternalField,
    FiniteFieldOptions, KMesh, Molecule, OptOptions, PbcOptions, Pm7Method, Pm7Options,
    Pm7Parameters, Vec3,
};

const WATER: &str = "3\n\nO 0 0 0\nH 1.02 0 0\nH -0.28 0.96 0\n";
const METHYL: &str = "4\n\nC 0 0 0.1\nH 1.12 0 0\nH -0.55 0.95 0\nH -0.55 -0.95 0\n";

fn molecule(xyz: &str) -> Molecule {
    Molecule::from_xyz_str(xyz, 0.0).unwrap()
}

fn close(found: f64, expected: f64, tolerance: f64, what: &str) {
    assert!(
        (found - expected).abs() <= tolerance,
        "{what}: {found} against {expected}"
    );
}

/// The Taylor expansion of the energy in Hartree, in displacements of Bohr, for every method and both
/// spin treatments.
#[test]
fn gradients_and_hessians_expand_the_energy_in_hartree() {
    for method in ["pm7", "pm7-ts", "pm7-minus", "pm7-hh", "sparkle"] {
        let method: Pm7Method = method.parse().unwrap();
        let params = Pm7Parameters::method(method).unwrap();
        for (xyz, multiplicity) in [(WATER, 1), (METHYL, 2)] {
            let options = Pm7Options {
                method,
                multiplicity,
                e_tol: 3.7e-14,
                p_tol: 1.0e-10,
                ..Pm7Options::default()
            };
            let here = molecule(xyz);
            let at = |step: f64| {
                let mut m = here.clone();
                m.atoms[1].position.x += step;
                run_pm7(&m, &params, &options).unwrap().total_hartree()
            };
            let h = 2.0e-3;
            let gradient = closed_form_gradient(&here, &params, &options).unwrap();
            let slope = (at(h) - at(-h)) / (2.0 * h);
            assert!(slope.abs() > 1.0e-3);
            close(gradient.gradient[1].x, slope, 1.0e-6, "gradient");
            close(gradient.forces[1].x, -slope, 1.0e-6, "force");
            let hessian = analytic_hessian(&here, &params, &options, 1.0e-3).unwrap();
            let bend = (at(h) - 2.0 * at(0.0) + at(-h)) / (h * h);
            close(hessian[(3, 3)], bend, 1.0e-4, "Hessian");
        }
    }
}

/// `ω²` of a mode in atomic units is the square of its energy in Hartree.
#[test]
fn eigenvalues_are_squared_mode_energies() {
    let params = Pm7Parameters::standard().unwrap();
    let options = Pm7Options::default();
    let relaxed = optimize(&molecule(WATER), &params, &options, &OptOptions::default()).unwrap();
    let modes = vibrational_analysis(&relaxed.molecule, &params, &options, 1.0e-3).unwrap();
    // 1 Hartree is 219 474.63 cm⁻¹.
    for (value, cm) in modes.eigenvalues.iter().zip(&modes.frequencies_cm) {
        close(value.sqrt() * 219_474.63, *cm, 1.0e-4 * cm, "frequency");
    }
    let spectrum = ir_spectrum(&relaxed.molecule, &params, &options, 1.0e-3).unwrap();
    for (n, intensity) in spectrum.intensities_km_per_mol.iter().enumerate() {
        let squared: f64 = (0..3)
            .map(|a| spectrum.mode_dipole_derivatives[(n, a)].powi(2))
            .sum();
        close(
            squared * IR_AU_TO_KM_PER_MOL,
            *intensity,
            1.0e-9,
            "intensity",
        );
    }
    let same = analytic_hessian(&relaxed.molecule, &params, &options, 1.0e-3).unwrap();
    assert_eq!(spectrum.hessian.as_slice(), same.as_slice());
}

/// The field is conjugate to the dipole, and the numbers under names with a unit are the same numbers.
#[test]
fn fields_dipoles_and_orbital_energies() {
    let params = Pm7Parameters::standard().unwrap();
    let water = molecule(WATER);
    let run = |field: Option<ExternalField>| {
        let options = Pm7Options {
            field,
            ..Pm7Options::default()
        };
        run_pm7(&water, &params, &options).unwrap()
    };
    let free = run(None);
    let f = 1.0e-3;
    let slope = (run(Some(ExternalField::new(f, 0.0, 0.0))).total_hartree()
        - run(Some(ExternalField::new(-f, 0.0, 0.0))).total_hartree())
        / (2.0 * f);
    close(slope, free.dipole_e_bohr().x, 1.0e-5, "dE/df");
    close(
        free.dipole_debye.x,
        free.dipole.total().x * AU_DIPOLE_TO_DEBYE,
        1.0e-12,
        "dipole",
    );
    close(
        ExternalField::from_volts_per_angstrom(51.422_067, 0.0, 0.0)
            .atomic_units()
            .x,
        1.0,
        1.0e-7,
        "one atomic unit of field",
    );
    let homo = free.mo_energies[free.n_occ - 1];
    close(homo * HARTREE_TO_EV, free.homo_ev.unwrap(), 1.0e-10, "HOMO");
    assert_eq!(homo, free.homo_hartree().unwrap());
    close(
        free.gap_hartree().unwrap(),
        free.mo_energies[free.n_occ] - homo,
        1.0e-14,
        "gap",
    );
}

fn crystal(xyz: &str, rows: &[[f64; 3]], mesh: [usize; 3]) -> (Molecule, Pm7Options) {
    let cell = Cell::from_angstrom_rows(rows).unwrap();
    let options = Pm7Options {
        pbc: Some(PbcOptions {
            kmesh: KMesh::grid(mesh[0], mesh[1], mesh[2]),
            ..PbcOptions::default()
        }),
        e_tol: 3.7e-14,
        p_tol: 1.0e-10,
        ..Pm7Options::default()
    };
    (molecule(xyz).with_cell(cell), options)
}

const FCC: [[f64; 3]; 3] = [[0.0, 2.05, 2.05], [2.05, 0.0, 2.05], [2.05, 2.05, 0.0]];

fn lithium_fluoride() -> (Molecule, Pm7Options) {
    crystal("2\n\nLi 0 0 0\nF 2.05 2.05 2.05\n", &FCC, [2, 2, 2])
}

fn chain() -> (Molecule, Pm7Options) {
    crystal(
        "2\n\nF 0 0 0\nH 0.95 0.1 0\n",
        &[[2.6, 0.0, 0.0]],
        [4, 1, 1],
    )
}

/// The stress is the derivative of the energy in Hartree with respect to a strain, per Bohr³ of a
/// crystal and per Bohr of a chain.
#[test]
fn stresses_are_strain_derivatives_in_hartree() {
    let params = Pm7Parameters::standard().unwrap();
    for (molecule, options) in [lithium_fluoride(), chain()] {
        let cell = molecule.cell.unwrap();
        let at = |strain: f64| {
            let mut e = pm7_rs::Mat3::zero();
            e.set(0, 0, strain);
            let mut m = molecule.clone();
            m.cell = Some(cell.strained(&e).unwrap());
            for atom in &mut m.atoms {
                atom.position.x *= 1.0 + strain;
            }
            run_pm7(&m, &params, &options).unwrap().total_hartree()
        };
        let h = 1.0e-4;
        let expected = (at(h) - at(-h)) / (2.0 * h * cell.measure());
        let scf = run_pm7(&molecule, &params, &options).unwrap();
        let stress = analytic_stress(&molecule, &params, &options, &scf).unwrap();
        assert!(expected.abs() > 1.0e-5);
        close(stress.stress.get(0, 0), expected, 1.0e-6, "stress");
        if let Some(gpa) = stress.pressure_gpa(&molecule) {
            // The atomic unit of pressure is 29 421.03 GPa.
            close(gpa / stress.pressure(), 29_421.03, 0.05, "GPa");
        }
    }
}

/// A run with divide and conquer gives the derivatives in the units of the exact one.
#[test]
fn divide_and_conquer_is_in_the_same_units() {
    let params = Pm7Parameters::standard().unwrap();
    let (molecule, mut options) = chain();
    options.pbc = None;
    let dandc = DandcOptions {
        buffer: 40.0,
        fermi_width_ev: 0.02,
        p_tol: 1.0e-9,
        ..DandcOptions::default()
    };
    let result = run_dandc(&molecule, &params, &options, &dandc).unwrap();
    let found = pm7_rs::dandc_derivatives(&molecule, &params, &options, &result).unwrap();
    let mesh = Pm7Options {
        pbc: Some(PbcOptions {
            kmesh: KMesh::grid(16, 1, 1),
            ..PbcOptions::default()
        }),
        ..options
    };
    let exact = closed_form_gradient(&molecule, &params, &mesh).unwrap();
    let stress = analytic_stress(&molecule, &params, &mesh, &exact.scf).unwrap();
    close(
        found.energy_hartree(),
        exact.energy_hartree(),
        1.0e-4,
        "energy",
    );
    close(found.gradient[1].x, exact.gradient[1].x, 1.0e-3, "gradient");
    close(
        found.stress.unwrap().get(0, 0),
        stress.stress.get(0, 0),
        1.0e-3,
        "stress",
    );
    assert!(exact.gradient[1].x.abs() > 5.0e-3);
}

/// Force constants of either route, their dynamical matrices and the Born term are in atomic units.
#[test]
fn force_constants_and_responses() {
    let params = Pm7Parameters::standard().unwrap();
    let (molecule, options) = lithium_fluoride();
    let supercell = force_constants(&molecule, &params, &options, [2, 2, 2]).unwrap();
    let zone_centre = analytic_hessian(&molecule, &params, &options, 1.0e-3).unwrap();
    let settings = DfptOptions::default();
    let response =
        dynamical_matrix_dfpt(&molecule, &params, &options, [0.0; 3], &settings).unwrap();
    let forward = |x: f64| {
        let mut m = molecule.clone();
        m.atoms[1].position.x += x;
        closed_form_gradient(&m, &params, &options)
            .unwrap()
            .gradient[1]
            .x
    };
    let expected = (forward(1.0e-3) - forward(-1.0e-3)) / 2.0e-3;
    assert!(expected > 1.0e-3, "{expected}");
    close(zone_centre[(3, 3)], expected, 2.0e-6, "k-mesh Hessian");
    close(
        response.force_constants.get(3, 3).0,
        expected,
        1.0e-5,
        "dfpt",
    );
    close(supercell.gamma()[(3, 3)], expected, 2.0e-6, "supercell");
    for matrix in [
        response.dynamical_matrix(),
        supercell.dynamical_matrix([0.0; 3]),
    ] {
        let highest = matrix.hermitian_eigen().unwrap().0[5].sqrt() * 219_474.63;
        close(highest, response.frequencies_cm().unwrap()[5], 0.5, "ω²");
    }

    // `ε = 1 − 4πα/Ω` with `α` a volume (and MOPAC's sign).
    let field = born_and_dielectric(&molecule, &params, &options, &settings).unwrap();
    close(
        field.dielectric.get(0, 0),
        1.0 - 4.0 * std::f64::consts::PI * field.polarizability.get(0, 0) / field.volume_bohr3,
        1.0e-12,
        "dielectric constant",
    );
}

/// A field along a periodic direction, in atomic units, gives the polarizability of the field response.
#[test]
fn a_periodic_field_is_in_atomic_units() {
    let params = Pm7Parameters::standard().unwrap();
    let cubic = [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]];
    let (molecule, options) = crystal("2\n\nF 0 0 0\nH 0.95 0 0\n", &cubic, [3, 3, 3]);
    let field = born_and_dielectric(&molecule, &params, &options, &DfptOptions::default()).unwrap();
    let along = |f: f64| {
        let options = Pm7Options {
            p_tol: 1.0e-9,
            ..options.clone()
        };
        let mesh = [3, 3, 3];
        let field = Vec3::new(f, 0.0, 0.0);
        let settings = FiniteFieldOptions::default();
        run_finite_field(&molecule, &params, &options, mesh, field, &settings).unwrap()
    };
    let (plus, minus) = (along(1.0e-4), along(-1.0e-4));
    assert_eq!(plus.field.x, 1.0e-4);
    let polarized = (plus.polarization.x - minus.polarization.x) / 2.0e-4 * field.volume_bohr3;
    let ratio = polarized / -field.polarizability.get(0, 0);
    close(ratio, 1.0, 0.03, "finite field against response");
}

#[test]
fn band_energies() {
    let params = Pm7Parameters::standard().unwrap();
    let (molecule, options) = chain();
    let scf = run_pm7(&molecule, &params, &options).unwrap();
    let bands = band_structure(&molecule, &params, &options, &[[0.0; 3]]).unwrap();
    let homo = bands.energies[0][scf.n_occ - 1];
    close(homo, scf.homo_hartree().unwrap(), 1.0e-9, "HOMO at Γ");
    let mesh = scf.band_energies.as_ref().unwrap();
    close(mesh[0][scf.n_occ - 1], homo, 1.0e-9, "mesh band at Γ");
    let top = mesh
        .iter()
        .map(|e| e[scf.n_occ - 1])
        .fold(f64::MIN, f64::max);
    close(top, bands.fermi_hartree(), 1.0e-9, "Fermi level");
}

/// The convergence thresholds are in the units of what they limit, and their defaults are the values of
/// v0.2.4.
#[test]
fn the_default_thresholds_are_those_of_v0_2_4() {
    let options = OptOptions::default();
    close(options.gtol * HARTREE_TO_EV, 1.0e-3, 1.0e-15, "gtol");
    close(
        options.stress_tol * HARTREE_TO_EV,
        5.0e-6,
        1.0e-18,
        "stress_tol",
    );
    let scf = Pm7Options::default();
    close(scf.e_tol * HARTREE_TO_EV, 1.0e-8, 1.0e-20, "e_tol");
    let params = Pm7Parameters::standard().unwrap();
    let loose = OptOptions {
        gtol: 1.0e-2,
        ..options.clone()
    };
    let stop = |o: &OptOptions| {
        let run = optimize(&molecule(WATER), &params, &scf, o).unwrap();
        let last = run.trajectory.last().unwrap().max_gradient;
        let again = closed_form_gradient(&run.molecule, &params, &scf).unwrap();
        close(last, again.max_gradient, 1.0e-6, "reported gradient");
        assert!(run.converged && last < o.gtol);
        run.iterations
    };
    assert!(stop(&loose) < stop(&options));
}
