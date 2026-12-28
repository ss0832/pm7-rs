// SPDX-License-Identifier: GPL-3.0-or-later
//! Functions of the library that no route from a structure to an energy passes: small public helpers, what
//! they do outside their domain, and the messages of the errors.

use pm7_rs::dandc::SparseDensity;
use pm7_rs::dual::Dual;
use pm7_rs::math::Vec3;
use pm7_rs::overlap::{diatom_overlap, diatom_overlap_dual, diatom_overlap_dual2};
use pm7_rs::pbc::Smearing;
use pm7_rs::special::{erf, erfc, erfcx, exp_integral_e1, exp_integral_e1_scaled};
use pm7_rs::{
    analytic_stress, fit_shell, run_pm7, to_molden, Cell, ExternalField, KMesh, MoldenOptions,
    Molecule, PbcOptions, Pm7Error, Pm7Options, Pm7Parameters,
};
use std::process::Command;

fn water() -> Molecule {
    Molecule::from_xyz_str("3\n\nO 0 0 0\nH 0.96 0 0\nH -0.24 0.93 0\n", 0.0).unwrap()
}

fn refused<T>(result: pm7_rs::Result<T>, reason: &str) {
    let Err(error) = result else {
        panic!("accepted, where the reason to refuse is: {reason}");
    };
    assert!(error.to_string().contains(reason), "{error}");
}

#[test]
fn an_error_says_what_is_wrong() {
    for (error, text) in [
        (Pm7Error::MissingElement(60), "Z=60: the lanthanides"),
        (Pm7Error::MissingElement(92), "Z=92"),
        (Pm7Error::MissingParameter("beta_s".into()), "`beta_s`"),
        (
            Pm7Error::UnsupportedFeature("this".into()),
            "unsupported PM7 feature: this",
        ),
        (
            Pm7Error::LinearAlgebra("singular".into()),
            "linear algebra error: singular",
        ),
        (
            Pm7Error::Parse {
                line: 7,
                message: "x".into(),
            },
            "line 7: x",
        ),
        (
            Pm7Error::from(std::io::Error::other("no such file")),
            "no such file",
        ),
    ] {
        assert!(error.to_string().contains(text), "{error}");
    }
}

#[test]
fn a_structure_that_cannot_be_read_is_refused() {
    let cell = |comment: &str| format!("1\n{comment}\nH 0 0 0\n");
    let cube = "Lattice=\"5 0 0 0 5 0 0 0 5\"";
    for (text, reason) in [
        (String::new(), "empty XYZ"),
        ("two\n\n".into(), "atom count: two"),
        ("2\n\nH 0 0 0\n".into(), "ended before atom 1"),
        ("1\n\nH 0 0\n".into(), "line 3 has fewer than 4 fields"),
        ("1\n\nQq 0 0 0\n".into(), "unknown element on line 3: Qq"),
        ("1\n\n0 0 0 0\n".into(), "unknown element on line 3: 0"),
        (
            "1\n\nH 0 zero 0\n".into(),
            "line 3: invalid floating point value: zero",
        ),
        (
            cell("Lattice=\"5 0 0 0 5 0 0 0\""),
            "needs 9 numbers, got 8",
        ),
        (
            cell("Lattice=\"5 0 0 0 5 0 0 0 five\""),
            "invalid Lattice entry `five`",
        ),
        (cell(&format!("{cube} pbc=\"T T\"")), "needs 3 flags, got 2"),
        (cell(&format!("{cube} pbc=\"T T 2\"")), "got `2`"),
        (cell("Properties=species:S"), "a list of name:type:count"),
        (cell("Properties=species:S:1:charge:R:1"), "`pos:R:3`"),
    ] {
        refused(Molecule::from_xyz_str(&text, 0.0), reason);
    }
}

#[test]
fn a_structure_is_read_whatever_stands_beside_it() {
    // The element as a number, a key that only ends or begins like one that is looked for, and a bare value.
    let text = "1\nmyLattice=\"1\" pbcs=\"F\" Lattice=\"5 0 0 0 5 0 0 0 5\" pbc=true\n8 1 2 3\n";
    let refusal = Molecule::from_xyz_str(text, 0.0);
    refused(refusal, "needs 3 flags, got 1");
    let read = Molecule::from_xyz_str(&text.replace(" pbc=true", ""), 0.0).unwrap();
    assert_eq!(
        (read.atoms[0].z, read.len(), read.periodicity().dim()),
        (8, 1, 3)
    );
    assert_eq!(
        (read.total_nuclear_charge(), water().periodicity().dim()),
        (8, 0)
    );
    // A direction without a period has a row of its own in the file, and is read back as open.
    let slab = Cell::new(&[Vec3::new(5.0, 0.0, 0.0), Vec3::new(0.0, 5.0, 0.0)]).unwrap();
    let written = water().with_cell(slab).to_xyz_string("slab");
    let back = Molecule::from_xyz_str(&written, 0.0).unwrap();
    assert_eq!(back.periodicity().dim(), 2);
    assert!((back.cell.unwrap().measure() - 25.0).abs() < 1e-9);
}

#[test]
fn periodic_settings_outside_their_domain_are_refused() {
    let with = |change: fn(&mut PbcOptions)| {
        let mut options = PbcOptions::gamma();
        change(&mut options);
        options.validate()
    };
    with(|_| {}).unwrap();
    refused(
        with(|o| o.short_range_cutoff = f64::NAN),
        "must be finite and positive",
    );
    refused(
        with(|o| o.correction_cutoff = 0.0),
        "must be finite and positive",
    );
    refused(with(|o| o.ewald_alpha = Some(0.0)), "ewald_alpha");
    refused(with(|o| o.ewald_alpha = Some(f64::INFINITY)), "ewald_alpha");
    refused(with(|o| o.ewald_accuracy = 0.0), "ewald_accuracy");
    refused(with(|o| o.ewald_accuracy = f64::NAN), "ewald_accuracy");
    refused(
        with(|o| {
            o.smearing = Smearing::MethfesselPaxton {
                width_ev: 0.1,
                order: 5,
            }
        }),
        "order above 4",
    );
    let options =
        PbcOptions::monkhorst_pack([2, 3, 4]).with_smearing(Smearing::FermiDirac { width_ev: 0.1 });
    assert_eq!(options.kmesh, KMesh::grid(2, 3, 4));
    assert_eq!(
        options.max_cutoff(),
        options.short_range_cutoff.max(options.correction_cutoff)
    );
}

#[test]
fn special_functions_at_the_end_of_their_range() {
    for f in [erf, erfc, erfcx, exp_integral_e1, exp_integral_e1_scaled] {
        assert!(f(f64::NAN).is_nan());
    }
    assert_eq!(exp_integral_e1_scaled(0.0), f64::INFINITY);
    // The Euler–Gompertz constant.
    assert!((exp_integral_e1_scaled(1.0) - 0.596_347_362_323_194_1).abs() < 1e-14);
    // The asymptotic series, where E₁ itself is zero in double precision.
    for x in [800.0_f64, 1.0e6] {
        let series = (1.0 - 1.0 / x + 2.0 / x.powi(2) - 6.0 / x.powi(3) + 24.0 / x.powi(4)) / x;
        assert!(
            (exp_integral_e1_scaled(x) / series - 1.0).abs() < 1e-12,
            "{x}"
        );
    }
}

/// The two dual-number overlaps against each other and against a difference of the plain one.
#[test]
fn the_overlap_and_its_derivatives_agree() {
    let params = Pm7Parameters::standard().unwrap();
    let (a, b) = (Vec3::new(0.1, -0.2, 0.3), Vec3::new(1.4, 1.1, -0.9));
    for (zi, zj) in [(6, 8), (1, 17), (17, 1), (35, 6)] {
        let (ei, ej) = (params.element(zi).unwrap(), params.element(zj).unwrap());
        let value = diatom_overlap(ei, a, ej, b).unwrap();
        let first = diatom_overlap_dual(ei, a, ej, b).unwrap();
        let second = diatom_overlap_dual2(ei, a, ej, b).unwrap();
        for axis in 0..3 {
            let h = 1.0e-4;
            let mut step = Vec3::zero();
            *[&mut step.x, &mut step.y, &mut step.z][axis] = h;
            let up = diatom_overlap(ei, a, ej, b + step).unwrap();
            let down = diatom_overlap(ei, a, ej, b - step).unwrap();
            let up1 = diatom_overlap_dual(ei, a, ej, b + step).unwrap();
            let down1 = diatom_overlap_dual(ei, a, ej, b - step).unwrap();
            for (i, j) in (0..16).map(|k| (k / 4, k % 4)) {
                let (d, d2): (Dual, _) = (first[i][j], second[i][j]);
                assert!((d.v - value[i][j]).abs() < 1e-12 && (d2.v - d.v).abs() < 1e-12);
                assert!((d.d[axis] - (up[i][j] - down[i][j]) / (2.0 * h)).abs() < 1e-6);
                assert!((d2.g[axis] - d.d[axis]).abs() < 1e-10);
                for other in 0..3 {
                    let slope = (up1[i][j].d[other] - down1[i][j].d[other]) / (2.0 * h);
                    assert!((d2.h[axis][other] - slope).abs() < 1e-6);
                }
            }
        }
    }
    let carbon = params.element(6).unwrap();
    let same = diatom_overlap(carbon, a, carbon, a).unwrap();
    assert!((0..16).all(|k| same[k / 4][k % 4] == f64::from(u8::from(k % 5 == 0))));
}

/// Two charge distributions far apart are two charges.
#[test]
fn distant_atoms_interact_as_point_charges() {
    use pm7_rs::integrals::{pair_two_electron, point_charge_pair};
    let params = Pm7Parameters::standard().unwrap();
    let r = 4.0e4;
    for (zi, zj) in [(1, 1), (6, 1), (8, 7)] {
        let (ei, ej) = (params.element(zi).unwrap(), params.element(zj).unwrap());
        let charges = point_charge_pair(ei, ej, r);
        let full = pair_two_electron(ei, ej, Vec3::new(1.0, 0.0, 0.0), r);
        let unit = pm7_rs::constants::PM7_EV / r;
        assert_eq!(full.w.len(), charges.w.len());
        for (x, y) in full.w.iter().zip(&charges.w) {
            assert!((x - y).abs() < 1e-3 * unit);
        }
        for (x, y) in full.e1b.iter().flatten().zip(charges.e1b.iter().flatten()) {
            assert!((x - y).abs() < 1e-3 * unit * ej.core_charge);
        }
        assert_eq!(charges.row(0).len(), charges.npair_j);
    }
}

/// The derivative of the field operator with the position of an atom.
#[test]
fn the_field_operator_moves_with_the_atom() {
    let params = Pm7Parameters::standard().unwrap();
    let molecule = water();
    let basis = pm7_rs::basis::Basis::build(&molecule, &params).unwrap();
    assert!(basis.aos.iter().filter(|ao| ao.is_s()).count() == 3);
    let field = ExternalField::new(0.01, 0.0, -0.02);
    let h = 1.0e-3;
    for (atom, axis) in [(0, 0), (1, 2), (2, 1)] {
        let at = |sign: f64| {
            let mut moved = molecule.clone();
            let p = &mut moved.atoms[atom].position;
            *[&mut p.x, &mut p.y, &mut p.z][axis] += sign * h;
            field.one_electron(&moved, &basis, &params).unwrap()
        };
        let (up, down) = (at(1.0), at(-1.0));
        let exact = field.derivative_h(&basis, atom, axis);
        for i in 0..basis.nao {
            for j in 0..basis.nao {
                let slope = (up[(i, j)] - down[(i, j)]) / (2.0 * h);
                assert!((exact[(i, j)] - slope).abs() < 1e-9);
            }
        }
    }
    let none = ExternalField::new(0.0, 0.0, 0.0);
    assert_eq!(none.core_energy(&molecule, &params).unwrap(), 0.0);
    let bad = ExternalField::new(f64::NAN, 0.0, 0.0);
    refused(
        pm7_rs::field::validate_for(&molecule, &bad),
        "must be finite",
    );
}

#[test]
fn the_sparse_density_of_a_full_pattern_is_the_dense_one() {
    let params = Pm7Parameters::standard().unwrap();
    let molecule = water();
    let basis = pm7_rs::basis::Basis::build(&molecule, &params).unwrap();
    let scf = run_pm7(&molecule, &params, &Pm7Options::default()).unwrap();
    let all = vec![vec![(0, [0; 3]), (1, [0; 3]), (2, [0; 3])]; 3];
    let mut sparse = SparseDensity::with_pattern(&basis.atom_norb, &all);
    sparse.fill_from_dense(&basis, &scf.density);
    assert_eq!(
        (sparse.n_atoms(), sparse.stored_elements()),
        (3, basis.nao * basis.nao)
    );
    assert_eq!(sparse.block(1, 0).cols(), 4);
    let dense = sparse.to_dense(&basis);
    for i in 0..basis.nao {
        for j in 0..basis.nao {
            assert_eq!(dense[(i, j)], scf.density[(i, j)]);
        }
    }
    assert!((sparse.trace() - 8.0).abs() < 1e-9);
    sparse.clear();
    assert_eq!(sparse.trace(), 0.0);
}

#[test]
fn a_molden_file_has_both_spins_and_the_comment() {
    let params = Pm7Parameters::standard().unwrap();
    let mut methyl = Molecule::from_xyz_str(
        "4\n\nC 0 0 0\nH 1.08 0 0\nH -0.54 0.935 0\nH -0.54 -0.935 0\n",
        0.0,
    )
    .unwrap();
    methyl.multiplicity = 2;
    let options = Pm7Options {
        multiplicity: 2,
        ..Pm7Options::default()
    };
    let scf = run_pm7(&methyl, &params, &options).unwrap();
    let molden = MoldenOptions {
        comment: Some("a note".into()),
        ..MoldenOptions::default()
    };
    let text = to_molden(&methyl, &params, &scf, &molden).unwrap();
    assert!(text.contains("a note"));
    let occupied = |spin: &str| -> f64 {
        let blocks = text
            .split("Sym=")
            .skip(1)
            .filter(|b| b.contains(&format!("Spin= {spin}")));
        blocks
            .map(|b| {
                b.split("Occup=")
                    .nth(1)
                    .unwrap()
                    .split_whitespace()
                    .next()
                    .unwrap()
                    .parse::<f64>()
                    .unwrap()
            })
            .sum()
    };
    assert_eq!((occupied("Alpha"), occupied("Beta")), (4.0, 3.0));
    refused(
        to_molden(&water(), &params, &scf, &molden),
        "does not belong to this molecule",
    );
    refused(fit_shell(1.0, 1, 0, 0), "at least one Gaussian");
    refused(fit_shell(-1.0, 1, 0, 6), "positive and finite");
    refused(fit_shell(f64::NAN, 1, 0, 6), "positive and finite");
    refused(fit_shell(1.0, 1, 1, 6), "no l = 1 subshell");
    refused(fit_shell(1.0, 0, 0, 6), "no l = 0 subshell");
}

/// The stress has no term for a field, so that a field is refused and not left out.
#[test]
fn a_stress_in_a_field_is_refused() {
    let params = Pm7Parameters::standard().unwrap();
    let chain = water().with_cell(Cell::new(&[Vec3::new(9.0, 0.0, 0.0)]).unwrap());
    let options = Pm7Options::default();
    let scf = run_pm7(&chain, &params, &options).unwrap();
    let stress = analytic_stress(&chain, &params, &options, &scf).unwrap();
    assert_eq!(stress.voigt()[0], stress.stress.to_voigt()[0]);
    let field = Some(ExternalField::new(0.0, 0.0, 0.01));
    let options = Pm7Options { field, ..options };
    refused(
        analytic_stress(&chain, &params, &options, &scf),
        "field-free stress",
    );
}

/// `PM7_MEM_BUDGET_MB` is read from the environment, and a budget that is no number is named.
#[test]
fn the_memory_budget_of_the_environment_is_kept() {
    let path = std::env::temp_dir().join(format!("pm7_budget_{}.xyz", std::process::id()));
    std::fs::write(&path, water().to_xyz_string("water")).unwrap();
    let run = |budget: &str| {
        let out = Command::new(env!("CARGO_BIN_EXE_pm7_rs_cli"))
            .arg("energy")
            .arg(&path)
            .env("PM7_MEM_BUDGET_MB", budget)
            .output()
            .unwrap();
        (out.status.success(), String::from_utf8(out.stderr).unwrap())
    };
    assert_eq!(run("1000"), (true, String::new()));
    let (ok, message) = run("0");
    assert!(
        !ok && message.contains("exceeds the 0 MB budget"),
        "{message}"
    );
    let (ok, message) = run("plenty");
    assert!(ok && message.contains("`plenty` is ignored"), "{message}");
    std::fs::remove_file(&path).unwrap();
}

/// At the density of the solution the first derivatives are those of the energy, since its own change enters in
/// second order only; at any density they are those of the energy at that density. Neither has the corrections.
#[test]
fn the_derivatives_at_a_fixed_density_are_those_of_the_energy_there() {
    use pm7_rs::gradient::{fixed_density_gradient, fixed_density_gradient_uhf};
    use pm7_rs::{energy_at_fixed_density, Pm7Calculator};
    let params = Pm7Parameters::standard().unwrap();
    let molecule = water();
    let options = Pm7Options::default();
    let calculator = Pm7Calculator::with_options(params.clone(), options.clone());
    let scf = calculator.calculate(&molecule).unwrap();
    let same = Pm7Calculator::new(params.clone())
        .calculate(&molecule)
        .unwrap();
    assert_eq!(scf.total_ev, same.total_ev);
    let mut density = scf.density.clone();
    density[(1, 1)] += 0.1;
    density[(2, 2)] -= 0.1;
    let slopes = fixed_density_gradient(&molecule, &params, &density).unwrap();
    let h = 1.0e-4;
    for (atom, slope) in slopes.iter().enumerate() {
        for axis in 0..3 {
            let at = |sign: f64| {
                let mut moved = molecule.clone();
                let p = &mut moved.atoms[atom].position;
                *[&mut p.x, &mut p.y, &mut p.z][axis] += sign * h;
                energy_at_fixed_density(&moved, &params, &density).unwrap()
            };
            let difference = (at(1.0) - at(-1.0)) / (2.0 * h);
            assert!(
                (slope.get(axis) - difference).abs() < 1e-6,
                "{atom} {axis}: {} {difference}",
                slope.get(axis)
            );
        }
    }
    let open = Pm7Options {
        reference: pm7_rs::ScfReference::Unrestricted,
        ..options.clone()
    };
    let scf = run_pm7(&molecule, &params, &open).unwrap();
    let two = fixed_density_gradient_uhf(&molecule, &params, &scf).unwrap();
    let one = fixed_density_gradient(&molecule, &params, &scf.density).unwrap();
    assert!(two.iter().zip(&one).all(|(a, b)| (*a - *b).norm() < 1e-6));
}

/// Numerical settings that would make every later comparison false.
#[test]
fn settings_that_are_no_number_are_refused() {
    let params = Pm7Parameters::standard().unwrap();
    let with = |change: fn(&mut Pm7Options)| {
        let mut options = Pm7Options::default();
        change(&mut options);
        run_pm7(&water(), &params, &options)
    };
    for (change, reason) in [
        ((|o| o.p_tol = f64::NAN) as fn(&mut Pm7Options), "p_tol"),
        (|o| o.e_tol = 0.0, "e_tol"),
        (|o| o.level_shift = f64::NAN, "level_shift"),
        (|o| o.level_shift = -1.0, "level_shift"),
        (|o| o.adiis_switch = f64::INFINITY, "adiis_switch"),
        (|o| o.adiis_switch = -1.0, "adiis_switch"),
        (
            |o| o.exchange_cutoff = Some((f64::NAN, 9.0)),
            "exchange_cutoff",
        ),
        (
            |o| o.exchange_cutoff = Some((5.0, f64::INFINITY)),
            "exchange_cutoff",
        ),
        (|o| o.exchange_cutoff = Some((-1.0, 9.0)), "exchange_cutoff"),
        (|o| o.exchange_cutoff = Some((9.0, 9.0)), "exchange_cutoff"),
        (|o| o.charge = f64::INFINITY, "charge"),
        (|o| o.charge = 0.5, "electron count"),
        (|o| o.charge = 9.0, "electron count"),
        (|o| o.charge = -5.0, "hold at most"),
        (|o| o.multiplicity = 0, "multiplicity"),
        (|o| o.multiplicity = 2, "parity"),
        (|o| o.multiplicity = 11, "10 unpaired electrons"),
        (|o| o.multiplicity = 9, "spin-up electrons"),
        (|o| o.method = pm7_rs::Pm7Method::Pm7Ts, "does not match"),
        (
            |o| o.initial_spin_density = Some(pm7_rs::Matrix::zeros(6, 6)),
            "starts an unrestricted run",
        ),
        (
            |o| {
                o.reference = pm7_rs::ScfReference::Unrestricted;
                o.initial_spin_density = Some(pm7_rs::Matrix::zeros(5, 6));
            },
            "is 5x6",
        ),
        (
            |o| o.initial_density = Some(pm7_rs::Matrix::zeros(6, 5)),
            "6x5",
        ),
    ] {
        refused(with(change), reason);
    }
    let empty = Molecule::new(Vec::new());
    refused(
        run_pm7(&empty, &params, &Pm7Options::default()),
        "at least one atom",
    );
    let boxed = water().with_cell(Cell::new(&[Vec3::new(20.0, 0.0, 0.0)]).unwrap());
    let options = Pm7Options {
        exchange_cutoff: Some((5.0, 9.0)),
        ..Pm7Options::default()
    };
    refused(run_pm7(&boxed, &params, &options), "exchange_cutoff");
}
