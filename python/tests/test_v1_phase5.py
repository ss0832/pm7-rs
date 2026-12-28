# SPDX-License-Identifier: GPL-3.0-or-later
"""Regressions fixed for 1.0.0: the solution an SCF ends on, and settings that were dropped."""

import os
import subprocess
import sys

import numpy as np
import pytest

from pm7_rs import native
from pm7_rs.constants import ANGSTROM_TO_BOHR as A

BOX = np.diag([8.0, 8.4, 8.8]) * A
OH = np.array([[0, 0, 0], [0.9506, 0.1455, 0.097]]) * A
FCC = np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]]) * A / 2


def cli(*args):
    return subprocess.run(
        [sys.executable, "-m", "pm7_rs", *args], capture_output=True, text=True, env={**os.environ}
    )


@pytest.fixture
def slab(tmp_path):
    path = tmp_path / "slab.xyz"
    path.write_text('2\nLattice="2.6 0 0 0 20 0 0 0 2.9" pbc="T F T"\nF 0 0 0\nH 0.95 0.12 0.05\n')
    return str(path)


# --- the solution -----------------------------------------------------------------------------


@pytest.mark.parametrize("start", [1.15, 1.20, 1.25, 1.30])
def test_an_optimization_stays_on_one_solution(start):
    out = native.optimize([5, 8], [[0, 0, 0], [0, 0, start * A]], multiplicity=2)
    assert out["converged"]
    here = native.single_point([5, 8], out["positions_bohr"], multiplicity=2)
    assert out["energy_ev"] <= here["energy_ev"] + 1e-5


@pytest.mark.parametrize(
    "numbers, x, multiplicity",
    [([9], [[0, 0, 0]], 2), ([8], [[0, 0, 0]], 3), ([6], [[0, 0, 0]], 3), ([8, 1], OH, 2)],
)
@pytest.mark.parametrize(
    "sampling",
    [
        {"kpoints": (2, 1, 1)},
        {"kpoints": (2, 2, 2)},
        {"smearing": {"kind": "fermi", "width_ev": 0.02}},
        {"smearing": {"kind": "fermi", "width_ev": 0.1}},
    ],
)
def test_a_radical_in_a_box_is_the_free_one(numbers, x, multiplicity, sampling):
    free = native.single_point(numbers, x, multiplicity=multiplicity)["energy_ev"]
    boxed = native.single_point(numbers, x, multiplicity=multiplicity, cell=BOX, **sampling)
    assert boxed["energy_ev"] == pytest.approx(free, abs=0.05)


def test_a_mesh_and_its_supercell_have_one_solution():
    a = 6.1
    x = np.array([[0, 0, 0], [a / 4 * A] * 3])
    mesh = native.single_point([31, 51], x, cell=FCC * a, kpoints=(2, 2, 2))
    shifts = [i * FCC[0] * a + j * FCC[1] * a + k * FCC[2] * a for i in (0, 1) for j in (0, 1) for k in (0, 1)]
    big = native.single_point([31, 51] * 8, np.vstack([x + s for s in shifts]), cell=2 * a * FCC)
    assert mesh["energy_ev"] == pytest.approx(big["energy_ev"] / 8, abs=1e-4)


@pytest.mark.parametrize(
    "numbers, a, shift, n",
    [((12, 8), 4.21, 2, 2), ((20, 8), 4.81, 2, 2), ((13, 13), 5.4, 2, 2), ((30, 16), 5.41, 4, 5)],
)
def test_a_smeared_crystal_keeps_the_symmetry_of_its_lattice(numbers, a, shift, n):
    x = [[0, 0, 0], [a / shift * A] * 3]
    at = {"cell": FCC * a, "kpoints": (n, n, n), "smearing": {"kind": "fermi", "width_ev": 0.1}}
    sigma = native.stress(numbers, x, **at)["stress"]
    assert np.allclose(sigma, sigma[0, 0] * np.eye(3), atol=1e-8)


def test_a_smeared_semiconductor_has_the_filling_of_the_unsmeared_one():
    x = [[0, 0, 0], [6.1 / 4 * A] * 3]
    at = {"cell": FCC * 6.1, "kpoints": (2, 2, 2)}
    plain = native.single_point([31, 51], x, **at)["energy_ev"]
    smeared = native.single_point([31, 51], x, smearing={"kind": "fermi", "width_ev": 0.1}, **at)
    assert smeared["energy_ev"] == pytest.approx(plain, abs=1e-4)


@pytest.mark.parametrize("numbers, scale", [([28, 1], 1.516), ([8, 1], 1.0)])
def test_the_hessian_of_an_open_shell_chain_belongs_to_its_forces(numbers, scale):
    x = OH * scale
    cell = np.diag([6.0, 6.3, 6.6]) * A * (1.0 if scale > 1 else 0.55)
    at = {"cell": cell, "pbc": (True, False, False), "multiplicity": 2, "scf_tolerance": 1e-9}
    hessian = native.hessian(numbers, x, **at)["hessian_hartree_per_bohr2"]
    h = 1e-3
    for i in range(6):
        d = np.zeros(6)
        d[i] = h
        d = d.reshape(2, 3)
        plus = native.gradient(numbers, x + d, **at)["gradient_hartree_per_bohr"]
        minus = native.gradient(numbers, x - d, **at)["gradient_hartree_per_bohr"]
        assert np.allclose((plus - minus).ravel() / (2 * h), hessian[i], atol=2e-5)


# --- what was dropped -------------------------------------------------------------------------


def test_the_acoustic_residual_is_the_one_before_the_projection():
    cell = np.diag([2.6, 20, 20]) * A
    at = {"cell": cell, "supercell": (2, 1, 1), "qpoints": [[0, 0, 0]], "pbc": (True, False, False)}
    raw, kept = (
        native.phonons([9, 1], OH[::1], acoustic_sum_rule=flag, **at)[
            "acoustic_residual_hartree_per_bohr2"
        ]
        for flag in (False, True)
    )
    assert kept == pytest.approx(raw, rel=1e-3) and raw > 1e-15


@pytest.mark.parametrize("kind", ["mp", "fermi"])
def test_a_smearing_of_order_zero_is_accepted(kind):
    x = [[0, 0, 0], [2.01 * A] * 3]
    at = {"cell": FCC * 4.02, "kpoints": (2, 2, 2)}
    out = native.single_point([3, 9], x, smearing=(kind, 0.3 / 27.211386245988, 0), **at)
    if kind == "mp":
        same = native.single_point([3, 9], x, smearing={"kind": "gauss", "width_ev": 0.3}, **at)
        assert out["energy_ev"] == pytest.approx(same["energy_ev"], abs=1e-9)


def test_no_atoms_is_what_the_error_says():
    with pytest.raises(ValueError, match="at least one atom"):
        native.single_point([], np.zeros((0, 3)))


def test_settings_that_nothing_reads_are_refused():
    x = [[0, 0, 0], [0.95 * A, 0, 0]]
    with pytest.raises(ValueError, match="relax_cell"):
        native.optimize([9, 1], x, stress_tol=1e-5)
    with pytest.raises(ValueError, match="orbital_response"):
        native.vibrations([9, 1], x, cell=BOX, orbital_response=True)


def test_a_shift_is_refused_by_the_callers_axis():
    x = np.array([[0, 0, 0], [0.95, 0.12, 0.05]]) * A
    with pytest.raises(ValueError, match="0.25 along axis 2"):
        native.single_point(
            [9, 1], x, cell=np.diag([2.6, 20, 2.9]) * A, pbc=(True, False, True),
            kpoints=(3, 1, 2), kpoint_shift=(0.5, 0, 0.25),
        )


def test_the_command_line_takes_the_words_of_the_other_one(slab, tmp_path):
    water = tmp_path / "w.xyz"
    water.write_text("3\n\nO 0 0 0\nH 0.96 0 0\nH -0.24 0.93 0\n")
    for words in (["--projection", "RIGID"], ["--projection", "raw"]):
        assert cli("frequencies", str(water), *words).returncode == 0
    assert cli("energy", str(water), "--stability", "None").returncode == 0
    assert cli("energy", slab, "--pbc-mode", "EWALD").returncode == 0
    out = cli("optimize", str(water), "--stress-tol", "1e-6")
    assert out.returncode != 0 and "relax" in out.stderr
