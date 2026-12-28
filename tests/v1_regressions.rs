// SPDX-License-Identifier: GPL-3.0-or-later

//! Regression tests for the defects removed before 1.0.0 that only the Rust API or the Rust
//! command line can show. The rest are in `python/tests/test_v1_*.py`. Each fails on 0.2.4.

mod ev_units;
use ev_units::{closed_form_gradient, dynamical_matrix_ev, force_constants_ev};
use pm7_rs::math::Vec3;
use pm7_rs::{
    dynamical_matrix_dfpt, force_constants, optimize, run_dandc, run_pm7, vibrational_analysis,
    BackgroundCharge, Cell, DandcOptions, DfptOptions, KMesh, Molecule, OptOptions, PbcOptions,
    Pm7Method, Pm7Options, Pm7Parameters,
};
use std::process::Command;

const WATER: &str = "3\nwater\nO 0 0 0\nH 0.96 0 0\nH -0.24 0.93 0\n";

/// Run the command line on `text`: `(succeeded, standard output, standard error)`.
fn cli(name: &str, text: &str, args: &str) -> (bool, String, String) {
    let path = std::env::temp_dir().join(format!("pm7_v1_{}_{name}.xyz", std::process::id()));
    std::fs::write(&path, text).unwrap();
    let mut words = args.split_whitespace();
    let out = Command::new(env!("CARGO_BIN_EXE_pm7_rs_cli"))
        .arg(words.next().unwrap())
        .arg(&path)
        .args(words)
        .output()
        .unwrap();
    std::fs::remove_file(&path).unwrap();
    (
        out.status.success(),
        String::from_utf8(out.stdout).unwrap(),
        String::from_utf8(out.stderr).unwrap(),
    )
}

/// `from_xyz_str(text, 1.0)` with default options computed the neutral molecule.
#[test]
fn a_charge_or_spin_the_options_contradict_is_refused() {
    let params = Pm7Parameters::standard().unwrap();
    let cation = Molecule::from_xyz_str(WATER, 1.0).unwrap();
    let triplet = Molecule::from_xyz_str(WATER, 0.0)
        .unwrap()
        .with_multiplicity(3);
    for molecule in [&cation, &triplet] {
        assert!(run_pm7(molecule, &params, &Pm7Options::default()).is_err());
        assert!(run_dandc(
            molecule,
            &params,
            &Pm7Options::default(),
            &DandcOptions::default()
        )
        .is_err());
    }
}

/// `run_pm7` refused parameters of another method and `run_dandc` computed with them.
#[test]
fn divide_and_conquer_refuses_the_parameters_of_another_method() {
    let molecule = Molecule::from_xyz_str(WATER, 0.0).unwrap();
    for method in [
        Pm7Method::Pm7Ts,
        Pm7Method::Pm7Minus,
        Pm7Method::Pm7Hh,
        Pm7Method::Pm7Sparkle,
    ] {
        let options = Pm7Options {
            method,
            ..Pm7Options::default()
        };
        let params = Pm7Parameters::standard().unwrap();
        assert!(run_dandc(&molecule, &params, &options, &DandcOptions::default()).is_err());
    }
}

/// The vibrational analysis needed a mass, and the table ended at radon.
#[test]
fn an_actinide_has_vibrations() {
    let text = "3\nThO2 2+\nTh 0 0 0\nO 1.8 0 0\nO -1.8 0 0\n";
    let molecule = Molecule::from_xyz_str(text, 2.0).unwrap();
    let options = Pm7Options {
        charge: 2.0,
        ..Pm7Options::default()
    };
    let params = Pm7Parameters::standard().unwrap();
    let modes = vibrational_analysis(&molecule, &params, &options, 1.0e-3).unwrap();
    assert!(modes.frequencies_cm.iter().all(|f| f.is_finite()));
}

/// The atom count is whatever the file says; 32 bytes for each of them was reserved up front.
#[test]
fn an_absurd_atom_count_is_an_error_and_not_an_abort() {
    let (ok, _, err) = cli("count", "99999999999\nx\nH 0 0 0\n", "energy");
    assert!(!ok && err.contains("ended before atom 1"), "{err}");
}

/// A sheet standing along y came back with its axes reordered and its vacuum 0.53 Å long.
#[test]
fn a_structure_is_written_in_the_axis_order_it_was_read_in() {
    let text = "2\nLattice=\"2.504 0 0 0 0 15 -1.252 2.1685 0\" pbc=\"T F T\"\n\
                B 0 0 0\nN 0 1.4457 0\n";
    let sheet = Molecule::from_xyz_str(text, 0.0).unwrap();
    let written = sheet.to_xyz_string("sheet");
    let header = written.lines().nth(1).unwrap();
    assert!(header.contains("pbc=\"T F T\""), "{header}");
    let again = Molecule::from_xyz_str(&written, 0.0).unwrap();
    let rows = again.cell.unwrap().given_rows_angstrom();
    let expected = [[2.504, 0.0, 0.0], [0.0, 0.0, 15.0], [-1.252, 2.1685, 0.0]];
    for (row, want) in rows.iter().zip(expected) {
        for (x, w) in row.iter().zip(want) {
            assert!((x - w).abs() < 1.0e-9, "{rows:?}");
        }
    }
}

#[test]
fn an_unreadable_pbc_flag_in_a_file_is_refused() {
    let text = "1\nLattice=\"4 0 0 0 4 0 0 0 4\" pbc=\"T T X\"\nNe 0 0 0\n";
    assert!(Molecule::from_xyz_str(text, 0.0).is_err());
}

#[test]
fn the_command_line_reads_every_flag_it_accepts() {
    // The flag read itself as its own number.
    let (ok, _, err) = cli("every", WATER, "optimize --stability-every 2");
    assert!(ok, "{err}");
    // Only the long spelling was refused where it does nothing.
    let (ok, _, err) = cli("output", WATER, "energy -o nowhere.txt");
    assert!(!ok && err.contains("--output"), "{err}");
    let (ok, _, err) = cli(
        "shift",
        "1\nLattice=\"4 0 0 0 4 0 0 0 4\"\nNe 0 0 0\n",
        "energy --kshift 0.5 0 0",
    );
    assert!(!ok && err.contains("--kpoints"), "{err}");
    let (ok, _, _) = cli(
        "lo_to",
        "1\nLattice=\"4 0 0 0 4 0 0 0 4\"\nNe 0 0 0\n",
        "dielectric --slab-thickness 3 --lo-to 1,0,0",
    );
    assert!(!ok);
}

#[test]
fn json_is_json_on_every_route() {
    let (ok, out, err) = cli("json", WATER, "frequencies --json");
    assert!(ok, "{err}");
    assert!(
        out.trim_start().starts_with("{\"frequencies_cm\":["),
        "{out}"
    );
    let (_, out, _) = cli("dandc", WATER, "charges --dandc --json");
    for key in ["energy_ev", "heat_of_formation_kcal", "charges"] {
        assert!(out.contains(key), "no {key} in {out}");
    }
}

#[test]
fn the_command_line_reports_what_the_stability_analysis_found() {
    let stretched = "2\nH2\nH 0 0 0\nH 3 0 0\n";
    let (_, plain, _) = cli("plain", stretched, "energy");
    let (_, checked, _) = cli("checked", stretched, "energy --stability check");
    assert!(!plain.contains("stability"));
    assert!(checked.contains("NOT a minimum"), "{checked}");
    let (_, json, _) = cli("stability", stretched, "energy --stability check --json");
    assert!(json.contains("\"unstable\":true"), "{json}");
}

/// Rocksalt LiF: the splitting was computed for `--json` alone, and a zero direction passed.
#[test]
fn born_prints_the_lo_to_term_it_was_asked_for() {
    let text = "2\nLattice=\"0 2.0 2.0 2.0 0 2.0 2.0 2.0 0\"\nLi 0 0 0\nF 2.0 2.0 2.0\n";
    let (ok, out, err) = cli("born", text, "born --kpoints 3 3 3 --lo-to 1,0,0");
    assert!(ok && out.contains("LO-TO"), "{out}{err}");
    assert!(!cli("zero", text, "born --kpoints 3 3 3 --lo-to 0,0,0").0);
}

fn hf_chain() -> Molecule {
    let a = pm7_rs::constants::ANGSTROM_TO_BOHR;
    let cell = Cell::new(&[Vec3::new(2.7 * a, 0.2 * a, 0.0)]).unwrap();
    Molecule::from_xyz_str("2\nHF\nF 0 0 0\nH 0.95 0.1 0\n", 0.0)
        .unwrap()
        .with_cell(cell)
}

fn sampled(kmesh: KMesh) -> Pm7Options {
    Pm7Options {
        pbc: Some(PbcOptions {
            kmesh,
            ..PbcOptions::default()
        }),
        p_tol: 1.0e-9,
        ..Pm7Options::default()
    }
}

/// A mesh written out as a list of points was summed with the exchange of the Γ point, 0.5 to 6 eV
/// away, and the response ignored its weights.
#[test]
fn an_explicit_list_of_k_points_is_its_mesh() {
    let params = Pm7Parameters::standard().unwrap();
    let k = |x: f64, w: f64| ([x, 0.0, 0.0], w);
    let grid = sampled(KMesh::grid(4, 1, 1));
    let list = sampled(KMesh::Explicit(vec![
        k(0.0, 1.0),
        k(0.25, 2.0),
        k(0.5, 1.0),
    ]));
    let energy = |o: &Pm7Options| run_pm7(&hf_chain(), &params, o).unwrap().total_ev;
    assert!((energy(&grid) - energy(&list)).abs() < 1.0e-9);
    let phonons = |o: &Pm7Options| {
        let q = [0.25, 0.0, 0.0];
        dynamical_matrix_dfpt(&hf_chain(), &params, o, q, &DfptOptions::default())
            .map(|r| force_constants_ev(&r.force_constants))
            .unwrap()
            .re
    };
    for (a, b) in phonons(&grid).iter().zip(&phonons(&list)) {
        assert!((a - b).abs() < 1.0e-8);
    }
    let path = sampled(KMesh::Explicit(vec![k(0.0, 1.0), k(0.1, 1.0), k(0.2, 1.0)]));
    assert!(run_pm7(&hf_chain(), &params, &path).is_err());
}

/// Only the gradient and the stress looked at it.
#[test]
fn a_charged_cell_is_refused_where_the_background_is_forbidden() {
    let params = Pm7Parameters::standard().unwrap();
    let mut options = Pm7Options {
        charge: 2.0,
        pbc: Some(PbcOptions {
            background: BackgroundCharge::Forbid,
            ..PbcOptions::default()
        }),
        ..Pm7Options::default()
    };
    let error = run_pm7(&hf_chain(), &params, &options).unwrap_err();
    assert!(error.to_string().contains("net charge"), "{error}");
    options.charge = 0.0;
    run_pm7(&hf_chain(), &params, &options).unwrap();
}

/// The smooth dispersion follows the coordination numbers, so it is not a pair term, and had force
/// constants at the zone centre only. Here a C–H bond sits on the threshold that defines them.
#[test]
fn the_smooth_dispersion_has_phonons_at_every_wavevector() {
    let params = Pm7Parameters::standard().unwrap();
    let a = pm7_rs::constants::ANGSTROM_TO_BOHR;
    let cell = Cell::new(&[Vec3::new(2.55 * a, 0.0, 0.0)]).unwrap();
    let text = "6\nchain\nC 0 0 0.42\nC 1.275 0 -0.42\nH 0 1.16 1.25\nH 0 -0.88 1.05\n\
                H 1.275 0.88 -1.05\nH 1.275 -0.88 -1.05\n";
    let molecule = Molecule::from_xyz_str(text, 0.0).unwrap().with_cell(cell);
    let mut answers = Vec::new();
    for smooth_dispersion in [true, false] {
        let q = [0.5, 0.0, 0.0];
        let settings = |kmesh| Pm7Options {
            smooth_dispersion,
            ..sampled(kmesh)
        };
        let supercell =
            force_constants(&molecule, &params, &settings(KMesh::Gamma), [2, 1, 1]).unwrap();
        let response = dynamical_matrix_dfpt(
            &molecule,
            &params,
            &settings(KMesh::grid(2, 1, 1)),
            q,
            &DfptOptions::default(),
        )
        .unwrap();
        let found = dynamical_matrix_ev(&response.dynamical_matrix()).re;
        let supercell = dynamical_matrix_ev(&supercell.dynamical_matrix(q)).re;
        for (x, y) in found.iter().zip(&supercell) {
            assert!((x - y).abs() < 1.0e-6, "{x} {y}");
        }
        answers.push(found);
    }
    let change = answers[0]
        .iter()
        .zip(&answers[1])
        .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
    assert!(
        change > 1.0e-4,
        "the bond is not on the threshold: {change:.1e}"
    );
}

/// Divide and conquer had to place 24 electrons in orbitals that hold exactly 24, to the last bit.
#[test]
fn divide_and_conquer_fills_every_orbital_of_a_sparkle_halide() {
    let params = Pm7Parameters::method(Pm7Method::Pm7Sparkle).unwrap();
    let options = Pm7Options {
        method: Pm7Method::Pm7Sparkle,
        ..Pm7Options::default()
    };
    let text = "4\nEuF3\nEu 0 0 0\nF 2.1 0 0.1\nF -1.05 1.818 0\nF -1.05 -1.818 0\n";
    let molecule = Molecule::from_xyz_str(text, 0.0).unwrap();
    let dandc = dandc_energy(&molecule, &params, &options);
    let exact = run_pm7(&molecule, &params, &options).unwrap().total_ev;
    assert!((dandc - exact).abs() < 1.0e-5, "{dandc} {exact}");
}

fn dandc_energy(molecule: &Molecule, params: &Pm7Parameters, options: &Pm7Options) -> f64 {
    let result = run_dandc(molecule, params, options, &DandcOptions::default()).unwrap();
    assert!(result.converged);
    pm7_rs::dandc::dandc_derivatives(molecule, params, options, &result)
        .unwrap()
        .energy_ev
}

/// The two spins started equal and stayed so, 3.6 eV above the broken-symmetry solution; and with no
/// empty orbitals a density inside the threshold left 0.02 kcal/mol on Ne₂.
#[test]
fn one_subsystem_gives_the_energy_of_the_exact_scf() {
    let params = Pm7Parameters::standard().unwrap();
    let unrestricted = Pm7Options {
        reference: pm7_rs::ScfReference::Unrestricted,
        ..Pm7Options::default()
    };
    for (text, options) in [
        ("2\nH2\nH 0 0 0\nH 2.5 0 0\n", &unrestricted),
        (WATER, &unrestricted),
        ("2\nNe2\nNe 0 0 0\nNe 3 0 0\n", &Pm7Options::default()),
    ] {
        let molecule = Molecule::from_xyz_str(text, 0.0).unwrap();
        let dandc = dandc_energy(&molecule, &params, options);
        let exact = run_pm7(&molecule, &params, options).unwrap().total_ev;
        assert!((dandc - exact).abs() < 1.0e-5, "{text}{dandc} {exact}");
    }
}

const ETHANOL: &str = "9\nethanol\nC 1.1879 -0.3829 0\nC 0 0.5526 0\nO -1.1867 -0.2472 0\n\
    H -1.9237 0.3850 0\nH 2.0985 0.2306 0\nH 1.1184 -1.0093 0.8869\nH 1.1184 -1.0093 -0.8869\n\
    H -0.0227 1.1812 0.8852\nH -0.0227 1.1812 -0.8852\n";

/// `--max-scf` was dropped, and `--no-diis` and `--exchange-cutoff` mean nothing there.
#[test]
fn divide_and_conquer_takes_the_scf_settings_or_refuses_them() {
    let (ok, _, error) = cli("dc_max", ETHANOL, "energy --dandc --max-scf 2");
    assert!(!ok && error.contains("after 2 iterations"), "{error}");
    let (ok, _, error) = cli("dc_diis", ETHANOL, "energy --dandc --no-diis");
    assert!(!ok && error.contains("DIIS"), "{error}");
    let (ok, _, error) = cli("dc_cut", ETHANOL, "energy --dandc --exchange-cutoff 5 9");
    assert!(!ok && error.contains("cutoff"), "{error}");
}

/// The Python command line took `--dandc` for these two modes and this one did not.
#[test]
fn divide_and_conquer_forces_reach_the_command_line() {
    let (ok, dandc, error) = cli("dc_forces", WATER, "forces --dandc");
    assert!(ok, "{error}");
    let (_, exact, _) = cli("exact_forces", WATER, "forces");
    for (a, b) in dandc.split_whitespace().zip(exact.split_whitespace()) {
        let (a, b): (f64, f64) = (a.parse().unwrap(), b.parse().unwrap());
        assert!((a - b).abs() < 1.0e-4, "{a} {b}");
    }
}

/// The analysis was paid for and its verdict dropped.
#[test]
fn every_route_reports_the_stability_it_was_asked_for() {
    for mode in ["gradient", "forces", "optimize"] {
        let (_, text, _) = cli(mode, WATER, &format!("{mode} --stability check"));
        assert!(text.contains("SCF stability: a minimum"), "{mode}: {text}");
        let (_, json, _) = cli(mode, WATER, &format!("{mode} --stability check --json"));
        assert!(json.contains("\"stability\":{"), "{mode}: {json}");
    }
}

/// `stability_every` never looked at a geometry that was already stationary, nor at the last one.
#[test]
fn an_optimization_does_not_stop_on_an_unstable_solution() {
    let params = Pm7Parameters::standard().unwrap();
    let text = "2\nO2\nO 0 0 0\nO 0 0 1.2\n";
    let start = Molecule::from_xyz_str(text, 0.0).unwrap();
    let scf = Pm7Options::default();
    let saddle = optimize(&start, &params, &scf, &OptOptions::default()).unwrap();
    assert!(saddle.converged);
    let checked = OptOptions {
        stability_every: 1,
        ..OptOptions::default()
    };
    let minimum = optimize(&saddle.molecule, &params, &scf, &checked).unwrap();
    assert!(minimum.converged);
    assert!(minimum.energy_ev < saddle.energy_ev - 0.1);
    assert!(!minimum.scf.unwrap().stability.unwrap().unstable);

    // It has no orbitals to look at under divide and conquer, and used to say nothing.
    let both = OptOptions {
        dandc: Some(DandcOptions::default()),
        ..checked
    };
    assert!(optimize(&start, &params, &scf, &both).is_err());
}

#[test]
fn an_optimization_counts_the_steps_it_took() {
    let params = Pm7Parameters::standard().unwrap();
    let (scf, opt) = (Pm7Options::default(), OptOptions::default());
    let water = Molecule::from_xyz_str(WATER, 0.0).unwrap();
    let first = optimize(&water, &params, &scf, &opt).unwrap();
    assert_eq!(first.iterations, first.trajectory.len() - 1);
    let again = optimize(&first.molecule, &params, &scf, &opt).unwrap();
    assert_eq!(again.iterations, 0);
}

/// Columns two to four were read as the coordinates whatever the file said they were.
#[test]
fn the_columns_of_an_extended_xyz_file_are_the_ones_it_names() {
    let shuffled = "3\nProperties=species:S:1:charge:R:1:pos:R:3:tags:I:1\n\
                    O -0.6 0 0 0 7\nH 0.3 0.96 0 0 7\nH 0.3 -0.24 0.93 0 7\n";
    let named = Molecule::from_xyz_str(shuffled, 0.0).unwrap();
    let plain = Molecule::from_xyz_str(WATER, 0.0).unwrap();
    for (a, b) in named.atoms.iter().zip(&plain.atoms) {
        assert!(a.z == b.z && (a.position - b.position).norm() < 1.0e-12);
    }
    for bad in ["species:S:1", "species:S:1:pos:R:2", "pos:R:3", "pos:R"] {
        let text = shuffled.replace("species:S:1:charge:R:1:pos:R:3:tags:I:1", bad);
        assert!(Molecule::from_xyz_str(&text, 0.0).is_err(), "{bad}");
    }
}

/// The energy extrapolation can answer with an old Fock matrix, which reproduces the density it gave
/// before. The density then stands still 13 eV away from self-consistency.
#[test]
fn a_density_that_stands_still_is_not_converged() {
    for (method, charge, multiplicity, xyz, heat) in [
        // MOPAC 23.2.5.
        (Pm7Method::Pm7, 1.0, 1, "Mg 0 0 0\nBr 0 0 2.4", 172.55545),
        (Pm7Method::Pm7, 1.0, 1, "Ba 0 0 0\nI 0 0 3.2", 107.11099),
        (
            Pm7Method::Pm7Sparkle,
            2.0,
            1,
            "Eu 0 0 0\nI 0 0 3.0",
            870.29595,
        ),
    ] {
        let molecule = Molecule::from_xyz_str(&format!("2\n\n{xyz}\n"), charge).unwrap();
        let options = Pm7Options {
            charge,
            multiplicity,
            method,
            ..Pm7Options::default()
        };
        let params = Pm7Parameters::method(method).unwrap();
        let result = run_pm7(&molecule, &params, &options).unwrap();
        assert!(
            (result.heat_of_formation_kcal - heat).abs() < 1.0e-4,
            "{xyz}: {} against {heat}",
            result.heat_of_formation_kcal
        );
    }
}

/// A divide-and-conquer run that did not converge came back as a result with a flag nobody was told to
/// read, and its forces were not the derivative of anything it returned once levels were shared.
#[test]
fn divide_and_conquer_reports_failure_and_its_free_energy() {
    let params = Pm7Parameters::standard().unwrap();
    let options = Pm7Options::default();
    let water = |dx: f64| {
        let mut m = Molecule::from_xyz_str(WATER, 0.0).unwrap();
        m.atoms[1].position.x += dx;
        m
    };
    let few = DandcOptions {
        max_scf: 3,
        ..DandcOptions::default()
    };
    assert!(run_dandc(&water(0.0), &params, &options, &few).is_err());
    let shifted = Pm7Options {
        level_shift: 0.2,
        ..options.clone()
    };
    assert!(run_dandc(&water(0.0), &params, &shifted, &DandcOptions::default()).is_err());

    let wide = DandcOptions {
        fermi_width_ev: 2.0,
        p_tol: 1.0e-10,
        max_scf: 1000,
        ..DandcOptions::default()
    };
    let at = |dx: f64| {
        let m = water(dx);
        let result = run_dandc(&m, &params, &options, &wide).unwrap();
        pm7_rs::dandc_derivatives(&m, &params, &options, &result).unwrap()
    };
    let (plus, here, minus) = (at(1.0e-3), at(0.0), at(-1.0e-3));
    assert!((here.free_energy_ev - here.energy_ev).abs() > 0.1);
    let slope = (plus.free_energy_ev - minus.free_energy_ev) / 2.0e-3;
    let gradient = here.gradient[1].x * pm7_rs::constants::HARTREE_TO_EV;
    assert!(
        (slope - gradient).abs() < 1.0e-5,
        "{slope} against {gradient}"
    );
}

/// The iterations an answer took include those of the direct minimization that found it, and that one has
/// a limit too.
#[test]
fn the_iteration_limit_covers_the_direct_minimization() {
    let params = Pm7Parameters::standard().unwrap();
    let water = Molecule::from_xyz_str(WATER, 0.0).unwrap();
    let run = |max_scf: usize| {
        let options = Pm7Options {
            max_scf,
            ..Pm7Options::default()
        };
        run_pm7(&water, &params, &options)
    };
    assert!(run(2).is_err());
    let few = run(8).unwrap();
    assert!(few.iterations > 8, "{} iterations", few.iterations);
    assert!((few.total_ev - run(200).unwrap().total_ev).abs() < 1.0e-6);
}

/// An electric field fixes a direction, so only the rotation about it is still free: in 0.5 V/Å a hydrogen
/// fluoride molecule librates at 241 cm⁻¹. The default projection took that for a rotation.
#[test]
fn a_molecule_in_a_field_keeps_its_librations() {
    let params = Pm7Parameters::standard().unwrap();
    let options = Pm7Options {
        field: Some(pm7_rs::ExternalField::from_volts_per_angstrom(
            0.5, 0.0, 0.0,
        )),
        ..Pm7Options::default()
    };
    let tight = OptOptions {
        gtol: 1.0e-6 * pm7_rs::constants::EV_TO_HARTREE,
        ..OptOptions::default()
    };
    let counts = [
        ("2\n\nH 0 0 0\nF 0.96 0 0\n", 3),
        ("3\n\nO 0 0 0\nH -0.6 0.76 0\nH -0.6 -0.76 0\n", 5),
    ];
    for (xyz, modes) in counts {
        let start = Molecule::from_xyz_str(xyz, 0.0).unwrap();
        let relaxed = optimize(&start, &params, &options, &tight)
            .unwrap()
            .molecule;
        let found = vibrational_analysis(&relaxed, &params, &options, 1.0e-3).unwrap();
        assert_eq!(
            found.frequencies_cm.len(),
            modes,
            "{:?}",
            found.frequencies_cm
        );
        // The raw spectrum has the same modes, and the removed ones at zero.
        let raw = pm7_rs::vibrational_analysis_projected(
            &relaxed,
            &params,
            &options,
            1.0e-3,
            pm7_rs::Projection::None,
        )
        .unwrap();
        for f in &found.frequencies_cm {
            assert!(f.abs() > 100.0, "{f}");
            assert!(
                raw.frequencies_cm.iter().any(|r| (r - f).abs() < 0.5),
                "{f}"
            );
        }
    }
}

/// The LO–TO term of supercell phonons came from Born charges at the zone centre alone, not on the mesh the
/// supercell stands for: 280 cm⁻¹ for lithium fluoride instead of 683.
#[test]
fn supercell_phonons_split_like_the_mesh_they_sample() {
    let xyz =
        "2\nLattice=\"0 2.015 2.015 2.015 0 2.015 2.015 2.015 0\"\nLi 0 0 0\nF 2.015 2.015 2.015\n";
    let last = |args: &str| {
        let (ok, out, err) = cli("lif", xyz, args);
        assert!(ok, "{err}");
        let v: Vec<f64> = out
            .lines()
            .filter(|l| l.contains("LO") || l.contains("lo_to"))
            .flat_map(|l| l.split(|c: char| !(c.is_ascii_digit() || c == '.' || c == '-')))
            .filter_map(|w| w.parse().ok())
            .collect();
        v.into_iter().fold(0.0_f64, f64::max)
    };
    let supercell = last("phonons --supercell 2 2 2 --lo-to 1,0,0");
    let response = last("dfpt --kpoints 2 2 2 --lo-to 1,0,0");
    assert!(
        (supercell - response).abs() < 1.0,
        "{supercell} against {response}"
    );
    assert!(!cli("lif", xyz, "phonons --kpoints 2 2 2").0);
}

/// Two layers of a slab may be any distance apart. The two-dimensional lattice sum multiplied an
/// overflowing factor by an underflowing one once they were some twenty Angstrom away.
#[test]
fn a_thick_slab_is_the_sum_of_its_layers() {
    let params = Pm7Parameters::standard().unwrap();
    let energy = |heights: &[f64]| {
        let mut xyz = format!("{}\n\n", 2 * heights.len());
        for z in heights {
            xyz += &format!("H 0 0 {z}\nF 0 0 {}\n", z + 0.93);
        }
        let cell = Cell::from_angstrom_rows(&[[2.6, 0.0, 0.0], [0.0, 6.0, 0.0]]).unwrap();
        let molecule = Molecule::from_xyz_str(&xyz, 0.0).unwrap().with_cell(cell);
        let options = Pm7Options::default();
        let result = run_pm7(&molecule, &params, &options).unwrap();
        let gradient = closed_form_gradient(&molecule, &params, &options)
            .unwrap()
            .gradient;
        (result.total_ev, gradient)
    };
    let (one, force) = energy(&[0.0]);
    for height in [35.0, 60.0, 90.0] {
        let (two, forces) = energy(&[0.0, height]);
        // A layer of dipoles has no field outside itself.
        assert!(
            (two - 2.0 * one).abs() < 1.0e-5,
            "{height}: {two} against {}",
            2.0 * one
        );
        for (k, f) in forces.iter().enumerate() {
            assert!((*f - force[k % 2]).norm() < 1.0e-5, "{height}: {f:?}");
        }
    }
}

/// A chain of HF and HCl cations. The density mixing chose weights for each spin on its own, and chose
/// them by a rule that favoured the oldest residuals; the default 200 iterations were not enough.
#[test]
fn an_open_shell_chain_converges() {
    let params = Pm7Parameters::standard().unwrap();
    let xyz = "4\n\nH 0 0 0\nF 0.95 0.1 0\nH 0.2 3 0.3\nCl 1.45 3.2 0.1\n";
    let molecule = Molecule::from_xyz_str(xyz, 1.0)
        .unwrap()
        .with_cell(Cell::from_angstrom_rows(&[[2.6, 0.0, 0.0]]).unwrap());
    let options = Pm7Options {
        charge: 1.0,
        multiplicity: 2,
        pbc: Some(PbcOptions {
            kmesh: KMesh::grid(2, 1, 1),
            ..PbcOptions::default()
        }),
        ..Pm7Options::default()
    };
    let result = run_pm7(&molecule, &params, &options).unwrap();
    assert!(result.iterations < 100, "{} iterations", result.iterations);
    assert!(
        (result.total_ev + 756.929659).abs() < 1.0e-5,
        "{}",
        result.total_ev
    );
}

/// A k mesh took any starting density, of any size, and read none of it.
#[test]
fn a_k_mesh_starts_from_the_density_it_is_given() {
    let params = Pm7Parameters::standard().unwrap();
    let hcl = "2\nLattice=\"4 0 0 0 4 0 0 0 4\"\nCl 0 0 0\nH 1.27 0.1 0\n";
    let hcl = Molecule::from_xyz_str(hcl, 0.0).unwrap();
    let options = Pm7Options {
        pbc: Some(PbcOptions {
            kmesh: KMesh::grid(1, 1, 1),
            ..PbcOptions::default()
        }),
        ..Pm7Options::default()
    };
    let first = run_pm7(&hcl, &params, &options).unwrap();
    let again = Pm7Options {
        initial_density: Some(first.density.clone()),
        ..options.clone()
    };
    let second = run_pm7(&hcl, &params, &again).unwrap();
    assert!(second.iterations <= 3 && first.iterations > 6);
    assert!((first.total_ev - second.total_ev).abs() < 1.0e-6);
    let wrong_size = Pm7Options {
        initial_density: Some(pm7_rs::linalg::Matrix::zeros(3, 3)),
        ..options
    };
    assert!(run_pm7(&hcl, &params, &wrong_size).is_err());
}
