# SPDX-License-Identifier: GPL-3.0-or-later
"""Regression tests for the defects removed from the public surfaces before 1.0.0: the `native`
functions, the ASE calculator and `python -m pm7_rs`. Each test fails on 0.2.4."""

from __future__ import annotations

import ast
import inspect
import json
import re
from pathlib import Path

import numpy as np
import pytest

from pm7_rs import __main__ as cli
import angstrom as native
from pm7_rs.constants import BOHR_TO_ANGSTROM, HARTREE_TO_EV

pytest.importorskip("ase")
from ase import Atoms  # noqa: E402

from pm7_rs.ase import PM7  # noqa: E402

WATER = np.array([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]])
WATER_XYZ = "3\nwater\nO 0 0 0\nH 0.96 0 0\nH -0.24 0.93 0\n"
FCC = 1.785 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]], float)
C2 = np.array([[0.0, 0.0, 0.0], [0.8925, 0.8925, 0.8925]])
DIAMOND_XYZ = (
    '2\nLattice="0 1.785 1.785 1.785 0 1.785 1.785 1.785 0" pbc="T T T"\n'
    "C 0 0 0\nC 0.8925 0.8925 0.8925\n"
)


def water(**settings):
    return Atoms("OH2", WATER, calculator=PM7(**settings))


def diamond(**settings):
    return Atoms("C2", C2, cell=FCC, pbc=True, calculator=PM7(**settings))


def slab(**settings):
    x = np.vstack([WATER, WATER + [2.3, 1.9, 0.8]])
    cell = np.diag([5.0, 5.2, 15.0])
    return Atoms("OH2OH2", x, cell=cell, pbc=(True, True, False), calculator=PM7(**settings))


def run(tmp_path, capsys, text, *args):
    """Run the command line in this process: ``(exit message or None, standard output)``."""
    path = tmp_path / "in.xyz"
    path.write_text(text, encoding="utf-8")
    try:
        cli.main([args[0], str(path), *args[1:]])
    except SystemExit as stop:
        return (None if stop.code in (0, None) else str(stop.code)), capsys.readouterr().out
    return None, capsys.readouterr().out


# --------------------------------------------------------------------------------------------------
# ASE
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["kpoints", "typo", "maxiter"])
def test_an_unknown_setting_is_an_error(name):
    with pytest.raises(TypeError, match=name):
        PM7(**{name: 3})
    with pytest.raises(TypeError, match=name):
        PM7().set(**{name: 3})


def test_a_fractional_charge_is_refused():
    with pytest.raises(ValueError, match="charge"):
        PM7(charge=0.5)


@pytest.mark.parametrize("how", ["set", "attribute"])
def test_changing_a_setting_discards_the_old_results(how):
    atoms = water()
    neutral = atoms.get_potential_energy()
    modes = atoms.calc.get_frequencies()
    if how == "set":
        assert atoms.calc.set(charge=1, multiplicity=2) == {"charge": 1, "multiplicity": 2}
        assert atoms.calc.set(charge=1) == {}
    else:
        atoms.calc.charge = 1
        atoms.calc.multiplicity = 2
    fresh = water(charge=1, multiplicity=2)
    assert atoms.get_potential_energy() == fresh.get_potential_energy() != neutral
    np.testing.assert_array_equal(atoms.calc.get_frequencies(), fresh.calc.get_frequencies())
    assert not np.allclose(atoms.calc.get_frequencies(), modes)


@pytest.mark.parametrize("method", ["pm7", "pm7-ts", "pm7-", "pm7-hh"])
def test_changing_the_method_changes_the_answer(method):
    atoms = water(method="pm7-sparkle" if method == "pm7" else "pm7")
    atoms.get_potential_energy()
    atoms.calc.get_orbitals()
    atoms.calc.set(method=method)
    fresh = water(method=method)
    assert atoms.get_potential_energy() == fresh.get_potential_energy()
    assert atoms.calc.get_orbitals()["homo_ev"] == fresh.calc.get_orbitals()["homo_ev"]


def test_the_stress_of_a_slab_is_per_volume():
    atoms = slab(method="pm7-")
    stress = atoms.get_stress()
    h = 1e-4
    energies = []
    for e in (h, -h):
        other = atoms.copy()
        other.calc = PM7(method="pm7-")
        other.set_cell(atoms.cell[:] * [1 + e, 1, 1], scale_atoms=True)
        energies.append(other.get_potential_energy())
    expected = (energies[0] - energies[1]) / (2 * h) / atoms.get_volume()
    assert stress[0] == pytest.approx(expected, abs=1e-6)
    assert np.abs(stress[[2, 3, 4]]).max() < 1e-12


def test_a_field_across_a_slab_gives_energy_and_forces():
    field = (0.0, 0.0, 0.1)
    atoms = slab(field=field)
    forces = native.forces(
        atoms.numbers, atoms.positions, cell=atoms.cell[:], pbc=atoms.pbc, field=field
    )
    assert atoms.get_potential_energy() == pytest.approx(forces["energy_ev"], abs=1e-9)
    np.testing.assert_allclose(atoms.get_forces(), forces["forces_ev_per_angstrom"], atol=1e-9)
    with pytest.raises(ValueError, match="field"):
        atoms.get_stress()


def test_the_field_response_methods_run_from_ase():
    hf = Atoms("FH", [[0, 0, 0], [0.93, 0, 0]], cell=np.diag([3.2, 3.6, 3.6]), pbc=True)
    hf.calc = PM7(kpts=(3, 1, 1))
    kw = dict(cell=hf.cell[:], kpoints=(3, 1, 1))
    alpha = hf.calc.get_polarizability(dfpt_tolerance=1e-9)["polarizability"]
    expected = native.polarizability(hf.numbers, hf.positions, dfpt_tolerance=1e-9, **kw)
    np.testing.assert_allclose(alpha, expected["polarizability"], atol=1e-9)
    assert hf.calc.get_static_dielectric()["skipped_modes"] == 3
    assert hf.calc.get_dielectric_origin_sensitivity((0.3, 0.0, 0.0)) < 1e-6
    assert len(hf.calc.get_berry_polarization(strings=8)["polarization"]) == 3
    out = hf.calc.get_finite_field((1e-4, 0.0, 0.0), (4, 1, 1))
    assert out["converged"]


def test_an_open_shell_band_structure_has_both_spins():
    x = [[0.0, 0.0, 0.1], [1.079, 0.0, 0.0], [-0.5395, 0.9345, 0.0], [-0.5395, -0.9345, 0.0]]
    atoms = Atoms("CH3", x, cell=np.diag([12.0, 12.0, 4.0]), pbc=(False, False, True))
    atoms.calc = PM7(method="pm7-", multiplicity=2, kpts=(1, 1, 3))
    path = atoms.cell.bandpath("GX", npoints=3, pbc=atoms.pbc)
    energies = atoms.calc.get_band_structure(path).energies
    assert energies.shape == (2, 3, 7)
    assert np.abs(energies[0] - energies[1]).max() > 1.0


def test_pbc_mode_reaches_the_vibrations():
    with pytest.raises(ValueError, match="not implemented"):
        diamond(pbc_mode="mopac").calc.get_frequencies()


def test_what_a_crystal_cannot_give_is_refused_by_name(tmp_path):
    with pytest.raises(NotImplementedError, match="Molden"):
        diamond().calc.write_molden()


def test_a_fluoride_sparkle_has_frequencies():
    x = [[0, 0, 0], [2.08, 0, 0], [-1.04, 1.8, 0], [-1.04, -1.8, 0]]
    atoms = Atoms("EuF3", x, calculator=PM7(method="pm7-sparkle"))
    assert len(atoms.calc.get_frequencies()) == 6
    assert len(atoms.calc.get_ir_intensities()) == 6


# --------------------------------------------------------------------------------------------------
# native
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs, message",
    [
        (dict(smearing=("fermi", 0.5)), "smearing"),
        (dict(kpoint_shift=(0.5, 0.5, 0.5)), "kpoint_shift"),
        (dict(pbc=True), "pbc"),
        (dict(cell=np.eye(3) * 6, kpoint_shift=(0.5, 0.5, 0.5)), "kpoint_shift"),
        (dict(cell=np.eye(3) * 6, kpoints=(-1, 1, 1)), "kpoints"),
        (dict(cell=np.eye(3) * 6, kpoints=(2.7, 1, 1)), "kpoints"),
        (dict(multiplicity=1.9), "multiplicity"),
    ],
)
def test_an_argument_that_would_do_nothing_is_refused(kwargs, message):
    with pytest.raises(ValueError, match=message):
        native.single_point([8, 1, 1], WATER, **kwargs)


def test_a_fractional_atomic_number_is_refused():
    with pytest.raises(ValueError, match="numbers"):
        native.single_point([8.9, 1, 1], WATER)


def test_the_cell_comes_back_the_way_it_was_given():
    cell = np.array([[12.0, 0.0, 0.0], [0.0, 2.6, 0.0], [0.0, 1.0, 14.0]])
    pbc = [False, True, False]
    z, x = [9, 1], [[0.0, 0.0, 0.0], [0.0, 0.93, 0.0]]
    point = native.single_point(z, x, cell=cell, pbc=pbc)
    np.testing.assert_allclose(point["cell_angstrom"], cell, atol=1e-12)
    out = native.optimize(z, x, cell=cell, pbc=pbc, max_iter=2)
    np.testing.assert_allclose(out["cell_angstrom"], cell, atol=1e-12)
    assert list(out["pbc"]) == pbc
    np.testing.assert_allclose(out["trajectory"][0]["cell_angstrom"], cell, atol=1e-12)


def test_the_first_order_density_is_returned_when_asked_for():
    kw = dict(kpoints=(2, 1, 1), method="pm7-")
    q = [[0.5, 0.0, 0.0]]
    cell = np.diag([3.2, 3.6, 3.6])
    out = native.dfpt([9, 1], [[0, 0, 0], [0.93, 0, 0]], cell, q, keep_response=True, **kw)
    assert np.shape(out["first_order_density"]) == (1, 6, 2, 2, 5, 5)
    with pytest.raises(ValueError, match="keep_response"):
        native.born_charges([9, 1], [[0, 0, 0], [0.93, 0, 0]], cell, keep_response=True, **kw)


def test_every_argument_is_used():
    """`born_charges(long_range=...)` was accepted by the wrapper and forwarded nowhere."""
    tree = ast.parse(inspect.getsource(native))
    for function in (n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)):
        spec = function.args
        names = {a.arg for a in spec.args + spec.kwonlyargs} - {"self"}
        used = {n.id for n in ast.walk(function) if isinstance(n, ast.Name)}
        assert names <= used, function.name


def test_divide_and_conquer_reports_charges_and_heat():
    dc = native.divide_and_conquer([8, 1, 1], WATER)
    exact = native.single_point([8, 1, 1], WATER)
    np.testing.assert_allclose(dc["charges"], exact["charges"], atol=1e-5)
    assert dc["heat_of_formation_kcal"] == pytest.approx(exact["heat_of_formation_kcal"], abs=1e-5)


# --------------------------------------------------------------------------------------------------
# The command line
# --------------------------------------------------------------------------------------------------


def test_a_truncated_structure_is_refused(tmp_path, capsys):
    error, _ = run(tmp_path, capsys, WATER_XYZ.replace("3\n", "5\n", 1), "energy")
    assert "5 atoms" in error


def test_a_byte_order_mark_is_not_part_of_the_count(tmp_path, capsys):
    assert run(tmp_path, capsys, "\ufeff" + WATER_XYZ, "energy")[0] is None


@pytest.mark.parametrize(
    "text, args, named",
    [
        (DIAMOND_XYZ, "phonons --kpoints 4 4 4", "supercell"),
        (DIAMOND_XYZ, "born --field 1,0,0", "unbounded"),
        (DIAMOND_XYZ, "molden", "lattice"),
        (DIAMOND_XYZ, "energy --dandc 8 --kpoints 4 4 4", "--kpoints"),
        (DIAMOND_XYZ, "energy --pbc TTX", "T or F"),
        (DIAMOND_XYZ.replace("T T T", "T T X"), "energy", "T or F"),
        (DIAMOND_XYZ, "energy --kshift 0.5 0.5 0.5", "--kshift"),
        (WATER_XYZ, "energy --smearing fermi 0.5", "--smearing"),
        (WATER_XYZ, "energy --supercell 2 2 2", "--supercell"),
        (WATER_XYZ, "energy -o out.txt", "--output"),
        (WATER_XYZ, "energy --opt-cell", "--opt-cell"),
        (WATER_XYZ, "energy --pbc TTT", "--pbc"),
        (WATER_XYZ, "molden --json", "--json"),
    ],
)
def test_a_flag_that_would_do_nothing_is_refused(tmp_path, capsys, text, args, named):
    error, _ = run(tmp_path, capsys, text, *args.split())
    assert error is not None and named in error


def test_smearing_reaches_the_phonons(tmp_path, capsys):
    text = DIAMOND_XYZ
    plain = json.loads(run(tmp_path, capsys, text, "phonons", "--json")[1])
    args = ("phonons", "--json", "--smearing", "fermi", "0.11")
    error, out = run(tmp_path, capsys, text, *args)
    assert error is not None or json.loads(out)["frequencies_cm"] != plain["frequencies_cm"]


def test_molden_takes_the_scf_settings(tmp_path, capsys):
    error, _ = run(tmp_path, capsys, WATER_XYZ, "molden", "--max-scf", "1")
    assert "converge" in error


def test_the_unit_of_a_layer_stress_is_named(tmp_path, capsys):
    text = (
        '3\nLattice="5 0 0 0 5.2 0 0 0 15" pbc="T T F"\n'
        "O 0 0 0\nH 0.96 0 0\nH -0.24 0.93 0\n"
    )
    assert "Hartree/Bohr^2" in run(tmp_path, capsys, text, "stress")[1]


def test_a_thorium_file_is_read(tmp_path, capsys):
    text = "1\nthorium\nTh 0 0 0\n"
    assert run(tmp_path, capsys, text, "energy", "--charge", "4")[0] is None


def test_a_bare_dandc_uses_the_default_buffer(tmp_path, capsys):
    text = json.loads(run(tmp_path, capsys, WATER_XYZ, "charges", "--dandc", "--json")[1])
    assert text["subsystems"] == 1 and len(text["charges"]) == 3


def test_the_stability_verdict_is_printed(tmp_path, capsys):
    text = "2\nH2\nH 0 0 0\nH 3 0 0\n"
    assert "NOT a minimum" in run(tmp_path, capsys, text, "energy", "--stability", "check")[1]


# --------------------------------------------------------------------------------------------------
# Second round
# --------------------------------------------------------------------------------------------------


def test_the_columns_of_an_extended_xyz_file_are_the_ones_it_names(tmp_path, capsys):
    text = (
        "3\nProperties=species:S:1:charge:R:1:pos:R:3\n"
        "O -0.6 0 0 0\nH 0.3 0.96 0 0\nH 0.3 -0.24 0.93 0\n"
    )
    named = run(tmp_path, capsys, text, "energy")[1]
    assert named and named == run(tmp_path, capsys, WATER_XYZ, "energy")[1]
    broken = text.replace("pos:R:3", "pos:R:2")
    assert "Properties" in run(tmp_path, capsys, broken, "energy")[0]


def test_a_cell_on_the_command_line_replaces_the_periodicity_of_the_file(tmp_path, capsys):
    layer = DIAMOND_XYZ.replace("T T T", "T T F")
    cell = ",".join(str(v) for v in FCC.ravel())
    crystal = run(tmp_path, capsys, DIAMOND_XYZ, "energy")[1]
    assert run(tmp_path, capsys, layer, "energy")[1] != crystal
    assert run(tmp_path, capsys, layer, "energy", "--cell", cell)[1] == crystal


def test_a_value_may_start_with_a_minus_sign(tmp_path, capsys):
    out = run(tmp_path, capsys, WATER_XYZ, "energy", "--field", "-0.01,0,0", "--json")[1]
    volts_per_angstrom = -0.01 * HARTREE_TO_EV / BOHR_TO_ANGSTROM
    expected = native.single_point([8, 1, 1], WATER, field=[volts_per_angstrom, 0, 0])["energy_ev"]
    assert json.loads(out)["energy_ev"] == pytest.approx(expected, abs=1e-9)
    points = ["--qpoints", "0,0,0", "-0.25,0,0", "-.25,-1e-1,0", "--kpoints", "2", "2", "2"]
    out = run(tmp_path, capsys, DIAMOND_XYZ, "bands", *points, "--json")[1]
    assert json.loads(out)["kpath"] == [[0, 0, 0], [-0.25, 0, 0], [-0.25, -0.1, 0]]
    cell = "-0,-1.785,-1.785,1.785,0,1.785,1.785,1.785,0"
    assert run(tmp_path, capsys, DIAMOND_XYZ, "energy", "--cell", cell)[0] is None


@pytest.mark.parametrize(
    "flag", ["--max-scf", "--multiplicity", "--opt-max-iter", "--stability-every"]
)
def test_a_negative_count_is_refused_in_one_line(tmp_path, capsys, flag):
    assert run(tmp_path, capsys, WATER_XYZ, "optimize", flag, "-1")[0] is not None


def test_json_stays_json_when_a_file_is_written(tmp_path, capsys):
    target = str(tmp_path / "out.xyz")
    out = json.loads(run(tmp_path, capsys, WATER_XYZ, "optimize", "--json", "-o", target)[1])
    assert out["energy_ev"] == pytest.approx(-322.679437, abs=1e-4)
    assert "total energy" in run(tmp_path, capsys, WATER_XYZ, "optimize")[1]


def test_an_optimization_can_run_on_divide_and_conquer(tmp_path, capsys):
    out = json.loads(run(tmp_path, capsys, WATER_XYZ, "optimize", "--dandc", "--json")[1])
    assert out["driver"] == "divide-and-conquer" and out["converged"]
    assert out["energy_ev"] == pytest.approx(native.optimize([8, 1, 1], WATER)["energy_ev"], abs=1e-4)
    stop, _ = run(tmp_path, capsys, WATER_XYZ, "optimize", "--dandc", "--stability-every", "1")
    assert "stability_every" in stop


def test_the_two_command_lines_take_the_same_flags_for_the_same_modes():
    source = (Path(__file__).resolve().parents[2] / "src/bin/pm7_rs.rs").read_text(encoding="utf-8")
    table = re.search(r"const MODE_FLAGS: .*? = &\[(.*?)\n\];", source, re.S)[1]
    rust = {
        mode: {"--output" if f == "--opt-output" else f for f in re.findall(r'"(--[\w-]+)"', flags)}
        for mode, flags in re.findall(r'\(\s*"(\w+)",\s*&\[(.*?)\]', table, re.S)
    }
    assert {m: f for m, f in rust.items() if f} == {m: set(f) for m, f in cli._MODE_FLAGS.items()}


@pytest.mark.parametrize(
    "method", ["get_hessian", "get_frequencies", "get_ir_intensities", "get_orbitals",
               "get_dipole_breakdown", "get_scf_stability", "get_charges", "write_molden"]
)
def test_a_divide_and_conquer_calculator_does_not_run_the_exact_scf(method):
    atoms = water(dandc=True)
    with pytest.raises(NotImplementedError, match="exact SCF"):
        getattr(atoms.calc, method)()


def test_the_gradient_of_a_divide_and_conquer_calculator_is_its_own():
    atoms = water(dandc={"buffer": 7.0, "core_size": 1})
    assert np.array_equal(atoms.calc.get_gradient(), -atoms.get_forces())


def test_the_calculator_takes_the_documented_settings():
    shifted = diamond(kpts=(2, 2, 2), kpoint_shift=(0.5, 0.5, 0.5))
    expected = native.single_point(
        [6, 6], C2, cell=FCC, kpoints=(2, 2, 2), kpoint_shift=(0.5, 0.5, 0.5)
    )["energy_ev"]
    assert shifted.get_potential_energy() == expected
    assert water(use_diis=False).get_potential_energy() == pytest.approx(
        water().get_potential_energy(), abs=1e-5
    )
    assert water(exchange_cutoff=(20.0, 30.0)).calc.get_frequencies().size == 3


def test_a_periodic_setting_without_a_cell_is_refused():
    with pytest.raises(ValueError, match="pbc_mode"):
        native.single_point([8, 1, 1], WATER, pbc_mode="ewald")


def test_transposed_coordinates_are_refused():
    x = np.vstack([WATER, [[3.0, 0.0, 0.0]]])
    with pytest.raises(ValueError, match="shape"):
        native.single_point([8, 1, 1, 2], x.T)


def test_an_optimization_reports_the_stability_it_was_asked_to_watch():
    out = native.optimize([8, 8], [[0, 0, 0], [0, 0, 1.2]], stability_every=5)
    assert out["converged"] and out["stability"]["unstable"] is False
    assert out["iterations"] >= len(out["trajectory"]) - 2
    with pytest.raises(ValueError, match="molecules only"):
        native.optimize([6, 6], C2, cell=FCC, stability_every=1)
