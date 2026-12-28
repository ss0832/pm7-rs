# SPDX-License-Identifier: GPL-3.0-or-later
"""Regressions fixed for 1.0.0: values that are not numbers, paths of slabs, and axes in messages."""

import os
import subprocess
import sys

import numpy as np
import pytest

from pm7_rs import native
from pm7_rs.constants import ANGSTROM_TO_BOHR as A

ase = pytest.importorskip("ase")
from ase.build import graphene  # noqa: E402

from pm7_rs.ase import PM7  # noqa: E402

NUMBERS = [9, 1]
X = np.array([[0, 0, 0], [0.95, 0.12, 0.05]]) * A
CELL = np.diag([2.6, 20, 20]) * A
LIF = np.array([[0, 2.01, 2.01], [2.01, 0, 2.01], [2.01, 2.01, 0]]) * A
LIF_X = [[0, 0, 0], [2.01 * A] * 3]


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), 0.0, -1.0])
def test_a_response_is_not_converged_by_a_setting_that_is_no_number(bad):
    chain = {"pbc": (True, False, False)}
    for name in ("dfpt_mixing", "dfpt_tolerance"):
        with pytest.raises(ValueError, match="finite and positive"):
            native.dfpt(NUMBERS, X, CELL, [[0, 0, 0]], **{name: bad}, **chain)
        with pytest.raises(ValueError, match="finite and positive"):
            native.born_charges(NUMBERS, X, CELL, **{name: bad}, **chain)


def test_a_finite_field_is_finite():
    with pytest.raises(ValueError, match="finite"):
        native.finite_field([3, 9], LIF_X, LIF, (3, 3, 3), (float("nan"), 0, 0))


def test_the_default_band_path_of_a_layer_and_a_chain_stays_in_the_periodic_directions():
    layer = graphene(vacuum=6.0)
    layer.pbc = (1, 1, 0)
    layer.calc = PM7(kpts=(3, 3, 1))
    bands = layer.calc.get_band_structure(npoints=8)
    assert np.all(bands.path.kpts[:, 2] == 0.0)
    assert np.isfinite(bands.energies).all()

    chain = ase.Atoms("HF", [[5, 0, 5], [5, 0.95, 5]], cell=[10, 2.6, 10], pbc=(0, 1, 0))
    chain.calc = PM7(kpts=(1, 4, 1))
    path = chain.calc.get_band_structure(npoints=5).path
    assert np.all(path.kpts[:, [0, 2]] == 0.0)
    assert np.ptp(path.kpts[:, 1]) > 0.1


def test_a_finite_field_refuses_the_calculators_own():
    lif = ase.Atoms("LiF", [[0, 0, 0], [2.01] * 3], cell=LIF / A, pbc=True)
    lif.calc = PM7(field=(0, 0, 0.1))
    with pytest.raises(ValueError, match="field"):
        lif.calc.get_finite_field((0, 0, 1e-3), (3, 3, 3))


# A chain along the caller's third axis, which the library works on as its first.
ALONG_Z = """2
Lattice="20 0 0 0 20 0 0 0 2.6" pbc="F F T"
H 0 0 0
F 0 0 0.95
"""


def _cli(*args):
    env = {k: v for k, v in os.environ.items() if k != "PM7_QUIET"}
    return subprocess.run(
        [sys.executable, "-m", "pm7_rs", *map(str, args)], capture_output=True, text=True, env=env
    )


def test_messages_count_axes_as_the_caller_does(tmp_path):
    path = tmp_path / "chain.xyz"
    path.write_text(ALONG_Z)
    advised = _cli("phonons", path, "--qpoints", "0,0,0.5")
    assert "q = (0.000000, 0.000000, 0.500000)" in advised.stderr
    assert "--supercell 1 1 2" in advised.stderr
    assert _cli("phonons", path, "--qpoints", "0,0,0.5", "--supercell", 1, 1, 2).returncode == 0
    assert "direction 0" in _cli("phonons", path, "--supercell", 2, 1, 1).stderr

    x = np.array([[0, 0, 0], [0, 0, 0.95]]) * A
    cell, pbc = np.diag([20, 20, 2.6]) * A, (False, False, True)
    with pytest.raises(ValueError, match=r"\[0.1, 0.0, 0.0\] has a component along axis 0"):
        native.dfpt([1, 9], x, cell, [[0.1, 0, 0]], pbc=pbc)
    with pytest.raises(ValueError, match="along axis 0"):
        native.single_point(
            [1, 9], x, cell=cell, pbc=pbc, kpoints=(1, 1, 2), kpoint_shift=(0.5, 0, 0)
        )


# --- the solution an SCF returns -------------------------------------------------------------

O3 = [[0, 1.10381, -0.228542], [0, 0, 0.457084], [0, -1.10381, -0.228542]]


@pytest.mark.parametrize("limit", [5, 10, 20, 30, 200])
def test_running_out_of_iterations_below_a_saddle_is_not_convergence(limit):
    """MOPAC v23.2.5 gives 286.5707 kcal/mol, with a saddle 24 above it and a solution 57 below."""
    try:
        out = native.single_point(
            [8, 8, 8], np.array(O3) * A, charge=1, multiplicity=2, method="pm7-ts", max_scf=limit
        )
    except ValueError as error:
        assert limit < 200 and "did not converge" in str(error)
    else:
        assert out["heat_of_formation_kcal"] < 286.5717


def test_two_spins_are_never_above_one():
    x = [[0, 0, 0], [0, 0, 2.260164 * A]]
    one = native.single_point([14, 14], x)["energy_ev"]
    two = native.single_point([14, 14], x, reference="uhf")["energy_ev"]
    assert two <= one + 1e-7


def zinc_blende(a):
    return [[0, 0, 0], [0.25 * a * A] * 3], np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]]) * a / 2 * A


def test_a_semiconductor_fills_every_k_point_alike():
    x, cell = zinc_blende(6.10)
    plain = native.single_point([31, 51], x, cell=cell, kpoints=(3, 3, 3))
    smeared = native.single_point(
        [31, 51], x, cell=cell, kpoints=(3, 3, 3), smearing={"kind": "fermi", "width_ev": 0.1}
    )
    assert plain["energy_ev"] == pytest.approx(smeared["energy_ev"], abs=1e-5)
    born = np.asarray(native.born_charges([31, 51], x, cell, kpoints=(3, 3, 3))["born_charges"])
    assert np.allclose(born[0], born[0][0, 0] * np.eye(3), atol=1e-3)

    x, cell = zinc_blende(5.66)
    narrow = native.single_point(
        [13, 33], x, cell=cell, kpoints=(3, 3, 3), smearing={"kind": "fermi", "width_ev": 0.05}
    )
    plain = native.single_point([13, 33], x, cell=cell, kpoints=(3, 3, 3))
    assert narrow["free_energy_ev"] <= plain["energy_ev"] + 1e-5


def test_a_semimetal_has_no_polarization():
    x, cell = zinc_blende(3.5)
    mesh = {"kpoints": (4, 4, 4)}
    for call in (native.berry_polarization, native.born_charges):
        with pytest.raises(ValueError, match="cross the Fermi level|no band gap"):
            call([5, 5], x, cell, **mesh)


def test_the_strings_of_a_shifted_mesh_are_shifted():
    x = [[0, 0, 0.1 * A], [0, 0, 1.0 * A]]
    cell = np.diag([3.0, 3.0, 3.0]) * A
    plain, shifted = (
        np.asarray(
            native.berry_polarization(
                [1, 9], x, cell, strings=8, kpoints=(2, 2, 2), kpoint_shift=shift
            )["electronic"]
        )
        for shift in (None, (0.5, 0.5, 0.5))
    )
    assert np.allclose(plain, shifted, atol=2e-2)
    assert not np.allclose(plain, shifted, atol=1e-10)


def test_k_points_along_a_direction_without_a_period_are_named(tmp_path):
    with pytest.raises(ValueError, match="2 k points along axis 2 have no meaning"):
        native.single_point(
            [3, 9], LIF_X, cell=LIF, pbc=(True, True, False), kpoints=(2, 2, 2)
        )


def test_a_field_along_a_period_is_refused_in_its_own_unit():
    with pytest.raises(ValueError, match=r"1.000e-2 atomic units.*born_and_dielectric"):
        native.single_point([1, 9], X, cell=CELL, pbc=(True, False, False), field=(0.01, 0, 0))


def test_a_cell_relaxes_past_half_its_size():
    """A chain of hydrogen molecules pushed together, whose cell more than doubles."""
    out = native.optimize(
        [1, 1], np.array([[0, 0, 0], [0.8, 0, 0]]) * A, cell=np.diag([1.5, 15.0, 15.0]) * A,
        pbc=(True, False, False), relax_cell=True, max_iter=60, kpoints=(5, 1, 1),
    )
    assert np.asarray(out["cell_bohr"])[0, 0] > 1.6 * 1.5 * A


@pytest.mark.parametrize("name", ["gtol", "stress_tol"])
@pytest.mark.parametrize("bad", [float("nan"), -1.0, 0.0])
def test_an_optimizer_tolerance_is_a_positive_number(name, bad):
    with pytest.raises(ValueError, match="finite and positive"):
        native.optimize(
            [1, 1], [[0, 0, 0], [1.4, 0, 0]], cell=np.diag([4.0, 30, 30]), pbc=(True, False, False),
            relax_cell=True, **{name: bad},
        )


# --- surfaces --------------------------------------------------------------------------------


def test_divide_and_conquer_in_ase_reports_the_energy_the_forces_belong_to():
    chain = ase.Atoms("H2", [[0, 0, 0], [0.8, 0, 0]], cell=[2.0, 20, 20], pbc=(1, 0, 0))
    chain.calc = PM7(dandc={"buffer": 6.0})
    chain.get_forces()
    direct = native.divide_and_conquer(
        [1, 1], chain.positions * A, cell=chain.cell[:] * A, pbc=chain.pbc, buffer=6.0 * A
    )
    assert direct["entropy_ev"] != 0.0
    assert chain.calc.results["free_energy"] == pytest.approx(direct["free_energy_ev"], abs=1e-9)
    assert chain.calc.results["entropy_ev"] == pytest.approx(direct["entropy_ev"], abs=1e-9)


@pytest.mark.parametrize("symbol", ["Al", "Au", "Pt", "Pb", "Ti", "Cu", "Na", "K", "Cs", "W", "Fe"])
def test_a_metal_in_angstrom_is_noticed(symbol):
    from ase.build import bulk

    metal = bulk(symbol)
    looks = native._looks_like_angstrom
    assert looks(metal.numbers, metal.positions, metal.cell[:])
    assert not looks(metal.numbers, metal.positions * A, metal.cell[:] * A)


def test_no_molecule_in_bohr_is_mistaken_for_one_in_angstrom():
    from ase.build import molecule
    from ase.collections import g2

    for name in g2.names:
        atoms = molecule(name)
        assert not native._looks_like_angstrom(atoms.numbers, atoms.positions * A), name
        if len(atoms) > 1:
            assert native._looks_like_angstrom(atoms.numbers, atoms.positions), name
    for z, distance in ((24, 1.68), (42, 1.93), (23, 1.77), (7, 1.09), (6, 1.24)):
        assert not native._looks_like_angstrom([z, z], np.array([[0, 0, 0], [0, 0, distance * A]]))


def test_a_field_of_the_old_unit_is_noticed_by_finite_field_too():
    with pytest.warns(UserWarning, match="V/Bohr"):
        try:
            native.finite_field([3, 9], LIF_X, LIF, (3, 3, 3), (0.08, 0, 0), max_scf=3)
        except ValueError:
            pass


def test_refusals_name_what_is_missing():
    for call in (native.polarizability, native.static_dielectric, native.berry_polarization):
        with pytest.raises(ValueError, match="needs a periodic system"):
            call([3, 9], LIF_X, None)
    with pytest.raises(ValueError, match="needs a periodic system"):
        native.dfpt([3, 9], LIF_X, None, [[0, 0, 0]])
    with pytest.raises(ValueError, match="pm7-sparkle"):
        native.single_point([64, 9], [[0, 0, 0], [0, 0, 4.0]])
    with pytest.raises(ValueError, match=r"three components \[x, y, z\]$"):
        PM7(field=[1, 2])
    with pytest.warns(UserWarning, match="eV"):
        native.single_point([3, 9], LIF_X, cell=LIF, kpoints=(2, 2, 2), smearing=("fermi", "0.1"))


WATER = "3\n\nO 0 0 0\nH 0.96 0 0\nH -0.24 0.93 0\n"


def test_the_command_line_reads_an_empty_value_as_a_mistake(tmp_path):
    path = tmp_path / "w.xyz"
    path.write_text(WATER)
    for flag in ("--field", "--cell", "--pbc"):
        assert _cli("energy", path, flag, "").returncode != 0, flag
    for flag, word in (("--stability", "FOLLOW"), ("--dipole-origin", "mass")):
        assert _cli("energy", path, flag, word).returncode == 0, flag


def test_the_command_line_shows_both_spins(tmp_path):
    path = tmp_path / "oh.xyz"
    path.write_text("2\n\nO 0 0 0\nH 0 0 0.97\n")
    out = _cli("orbitals", path, "--multiplicity", 2).stdout
    assert out.count("<-- HOMO") == 2 and out.count("<-- LUMO") == 2
