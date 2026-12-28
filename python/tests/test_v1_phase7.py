# SPDX-License-Identifier: GPL-3.0-or-later
"""Regressions fixed for 1.0.0: which solution of a k mesh is reported, open-shell responses, divide and conquer."""

import json
import os
import subprocess
import sys
import warnings

import numpy as np
import pytest

from pm7_rs import native
from pm7_rs.constants import ANGSTROM_TO_BOHR as A

FCC = np.array([[0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]])
FERMI = {"kind": "fermi", "width_ev": 0.1}
CRYSTALS = {
    "CaF2": ([20, 9, 9], [[0] * 3, [0.25] * 3, [0.75] * 3], FCC, 5.46, {}),
    "CsCl": ([55, 17], [[0] * 3, [0.5] * 3], np.eye(3), 4.12, {}),
    "MgS": ([12, 16], [[0] * 3, [0.5] * 3], FCC, 5.2, {}),
    "ZnSe": ([30, 34], [[0] * 3, [0.25] * 3], FCC, 5.67, {}),
    "Al": ([13], [[0] * 3], FCC, 4.05, dict(multiplicity=2, smearing=FERMI)),
    "Cu": ([29], [[0] * 3], FCC, 3.61, dict(multiplicity=2, smearing=FERMI)),
}


def crystal(name):
    z, x, vectors, a, settings = CRYSTALS[name]
    return z, np.array(x) * a * A, vectors * a * A, settings


def energy(z, x, cell, mesh, **settings):
    out = native.single_point(z, x, cell=cell, kpoints=(mesh,) * 3, **settings)
    return out["free_energy_ev"]


# --- one crystal, one energy --------------------------------------------------------------------


@pytest.mark.parametrize("name, mesh", [(n, 3) for n in CRYSTALS] + [("Al", 4), ("CsCl", 2)])
def test_the_energy_does_not_depend_on_how_a_crystal_is_placed(name, mesh):
    """Moved as a whole, listed backwards, and strained by a millionth."""
    z, x, cell, settings = crystal(name)
    found = [
        energy(z, x, cell, mesh, **settings),
        energy(z, x + 0.3, cell, mesh, **settings),
        energy(z[::-1], x[::-1] - 0.17, cell, mesh, **settings),
        energy(z, x * (1 + 1e-6), cell * (1 + 1e-6), mesh, **settings),
    ]
    assert np.ptp(found) < 2e-3


@pytest.mark.parametrize("name, mesh", [("CaF2", 3), ("CsCl", 2), ("CsCl", 3), ("MgS", 2)])
def test_a_slightly_distorted_crystal_converges_near_the_perfect_one(name, mesh):
    z, x, cell, settings = crystal(name)
    perfect = energy(z, x, cell, mesh, **settings)
    for seed in range(3):
        moved = x + np.random.default_rng(seed).normal(0, 0.003 * A, x.shape)
        assert energy(z, moved, cell, mesh, **settings) == pytest.approx(perfect, abs=5e-3)


def test_a_crystal_that_the_iteration_leaves_unfinished_converges():
    """ZnO in the zinc-blende structure, an oxygen 0.01 Bohr off its site."""
    cell = 2 * 2.29 * FCC * A
    x = np.array([[0, 0, 0], [1.146058354, 1.1456350124, 1.1446824938]]) * A
    out = native.single_point([30, 8], x, cell=cell, kpoints=(2, 2, 2))
    assert out["converged"] and out["free_energy_ev"] == pytest.approx(-327.6952, abs=1e-3)


POLYACETYLENE = np.array([[0, 0.35, 0], [1.2, -0.36, 0.03], [0.02, 1.44, 0.02], [1.22, -1.45, 0]])


@pytest.mark.parametrize("smearing", [None, {"kind": "fermi", "width_ev": 0.2}])
def test_an_open_shell_chain_moves_smoothly(smearing):
    """The energies of a hydrogen moved in five steps lie on a parabola, and a rigid shift changes nothing."""
    settings = dict(
        cell=np.diag([2.47, 15, 15]) * A, pbc=(True, False, False), kpoints=(3, 1, 1), charge=1,
        multiplicity=2, smearing=smearing,
    )
    along = []
    for step in range(5):
        x = POLYACETYLENE * A
        x[2, 1] -= 0.0015 * step
        along.append(native.single_point([6, 6, 1, 1], x, **settings)["free_energy_ev"])
    assert np.abs(np.diff(along, 3)).max() < 1e-4
    moved = native.single_point([6, 6, 1, 1], POLYACETYLENE * A + 0.3, **settings)
    assert moved["free_energy_ev"] == pytest.approx(along[0], abs=1e-4)


# --- the memory of a long mesh --------------------------------------------------------------------


def test_a_mesh_too_long_for_the_memory_is_refused():
    """The images of the exchange grow as the square of the length. In a process of its own: it used to end it."""
    code = (
        "import numpy as np; from pm7_rs import native\n"
        "a = 7.6; cell = a * np.array([[0, .5, .5], [.5, 0, .5], [.5, .5, 0]])\n"
        "try: native.single_point([3, 9], [[0, 0, 0], [a / 2] * 3], cell=cell, kpoints=(1, 1, 600))\n"
        "except MemoryError as e: print('refused', e)\n"
        "except ValueError as e: print('refused', e)\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=60,
        env=dict(os.environ, PM7_MEM_BUDGET_MB="2000"),
    )
    assert done.returncode == 0 and "refused" in done.stdout and "k mesh" in done.stdout


# --- open-shell response ----------------------------------------------------------------------------


def test_the_hessian_of_a_soft_radical_converges():
    """SiClO, a doublet with an orbital-Hessian eigenvalue of 3 meV."""
    x = np.array([[0, 0, 0], [0.96507, -0.74946, -1.59222], [1.64338, -0.86337, -3.20296]]) * A
    out = native.hessian([14, 17, 8], x, multiplicity=2, scf_tolerance=1e-10)
    hessian = np.array(out["hessian_hartree_per_bohr2"])
    step = 1e-3
    column = []
    for sign in (1, -1):
        moved = x.copy()
        moved[2, 2] += sign * step
        column.append(
            native.gradient([14, 17, 8], moved, multiplicity=2, scf_tolerance=1e-10)["gradient_hartree_per_bohr"]
        )
    numerical = np.ravel(np.subtract(*column)) / (2 * step)
    assert np.abs(hessian[8] - numerical).max() < 2e-3 * np.abs(hessian).max()


# --- divide and conquer ---------------------------------------------------------------------------------

WATER = ([8, 1, 1], np.array([[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]]) * A)
METHANE = (
    [6, 1, 1, 1, 1],
    np.array([[0, 0, 0], [1, 1, 1], [-1, -1, 1], [-1, 1, -1], [1, -1, -1]]) * 0.63 * A,
)


@pytest.mark.parametrize("numbers, positions", [WATER, METHANE])
@pytest.mark.parametrize("tolerance", [None, 1e-5, 1e-9])
def test_the_fermi_level_of_divide_and_conquer_is_in_the_middle_of_the_gap(numbers, positions, tolerance):
    exact = native.single_point(numbers, positions)
    middle = 0.5 * (exact["homo_ev"] + exact["lumo_ev"])
    out = native.divide_and_conquer(numbers, positions, scf_tolerance=tolerance)
    assert out["fermi_ev"] == pytest.approx(middle, abs=0.1)


@pytest.mark.parametrize("setting", [{"cphf_max_iterations": 7}, {"dipole_origin": "com"}])
def test_optimizing_by_divide_and_conquer_refuses_what_it_does_not_use(setting):
    with pytest.raises(ValueError, match="leave out"):
        native.optimize(*WATER, dandc=20.0, max_iter=2, **setting)
    with pytest.raises(ValueError, match="leave out"):
        native.divide_and_conquer(*WATER, **setting)


def test_the_advice_on_a_short_buffer_blames_no_unit_that_was_right():
    from ase import Atoms

    from pm7_rs.ase import PM7

    atoms = Atoms("OH2", WATER[1] / A)
    atoms.calc = PM7(dandc={"buffer": 3.0})
    with pytest.warns(UserWarning, match="3 Angstrom") as told:
        atoms.get_potential_energy()
    assert not any("0.2.4" in str(w.message) for w in told)
    with pytest.warns(UserWarning, match="is in Bohr"):
        native.divide_and_conquer(*WATER, buffer=3.0)


# --- arguments ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["Li", "Tl", "Na", "Al", "Pb", "Cu"])
def test_a_metal_given_in_angstrom_raises_the_warning(name):
    from ase.build import bulk

    metal = bulk(name)
    with pytest.warns(UserWarning, match="Bohr"):
        native._input(metal.numbers, metal.positions, metal.cell[:])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        native._input(metal.numbers, metal.positions * A, metal.cell[:] * A)


def test_a_multiplicity_is_one_whole_number_everywhere():
    z, x, cell, _ = crystal("MgS")
    calls = [
        lambda m: native.polarizability(z, x, cell, multiplicity=m, kpoints=(2, 2, 2)),
        lambda m: native.dielectric_origin_sensitivity(z, x, cell, 1.0, multiplicity=m),
        lambda m: native.berry_polarization(z, x, cell, strings=4, multiplicity=m),
        lambda m: native.static_dielectric(z, x, cell, multiplicity=m, kpoints=(2, 2, 2)),
        lambda m: native.finite_field(z, x, cell, divisions=(2, 2, 2), field=(1e-3, 0, 0), multiplicity=m),
    ]
    for call in calls:
        for wrong in ([1, 3], [], 1.5, 0):
            with pytest.raises(ValueError, match="multiplicity"):
                call(wrong)
    whole, real = (calls[0](m)["polarizability"] for m in (1, 1.0))
    assert np.array_equal(whole, real)


def test_too_high_a_multiplicity_is_told_from_the_wrong_parity():
    with pytest.raises(ValueError, match="needs 100 unpaired electrons, and this system has only 8"):
        native.single_point(*WATER, multiplicity=101)
    with pytest.raises(ValueError, match="same parity"):
        native.single_point(*WATER, multiplicity=2)


# --- stress ----------------------------------------------------------------------------------------------------


def test_the_largest_stress_is_that_of_the_stress_tensor():
    """Whatever the order of the lattice vectors: a sheared BN layer in the xy and in the xz plane."""
    x = np.array([[0, 0, 0.05], [0.02, 1.45, 0]]) * A
    cell = np.array([[2.52, 0, 0], [1.26, 2.18, 0], [0, 0, 15]]) * A
    swap = [0, 2, 1]
    layers = [
        (x, cell, (True, True, False), (3, 3, 1)),
        (x[:, swap], cell[swap][:, swap], (True, False, True), (3, 1, 3)),
    ]
    for positions, vectors, pbc, mesh in layers:
        settings = dict(cell=vectors, pbc=pbc, kpoints=mesh)
        stress = np.array(native.stress([5, 7], positions, **settings)["stress"])
        told = native.optimize([5, 7], positions, relax_cell=True, max_iter=1, **settings)
        first = told["trajectory"][0]["max_stress"]
        assert first == pytest.approx(np.abs(stress).max(), rel=1e-5)


@pytest.mark.skipif("PM7_RS_CLI" not in os.environ, reason="PM7_RS_CLI names the command-line program")
def test_the_command_line_names_the_stress_by_what_repeats(tmp_path):
    chain = tmp_path / "chain.xyz"
    chain.write_text(
        '3\nLattice="2.55 0 0 0 15 0 0 0 15" pbc="T F F"\nC 0 0 0\nH 0 .63 .89\nH 0 .63 -.89\n'
    )
    out = subprocess.run(
        [os.environ["PM7_RS_CLI"], "stress", str(chain), "--kpoints", "3", "1", "1", "--json"],
        capture_output=True, text=True, check=True,
    )
    told = json.loads(out.stdout)
    in_hartree = np.array(told["stress_hartree_per_bohr"])
    assert np.allclose(np.array(told["stress_ev_per_bohr"]), in_hartree * 27.211386245988, rtol=1e-9)
    assert told["stress_ev_per_bohr3"] == told["stress_ev_per_bohr"]
