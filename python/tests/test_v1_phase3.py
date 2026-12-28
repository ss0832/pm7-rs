# SPDX-License-Identifier: GPL-3.0-or-later
"""Regressions fixed for 1.0.0 in the SCF's own answer, the zone centre and the command lines."""

import json
import os
import subprocess
import sys

import numpy as np
import pytest

from pm7_rs import native
from pm7_rs.constants import ANGSTROM_TO_BOHR as A

ase = pytest.importorskip("ase")
from pm7_rs.ase import PM7  # noqa: E402

EV = 27.211386245988


def pair(a, b, distance, **options):
    return native.single_point([a, b], np.array([[0, 0, 0], [0, 0, distance * A]]), **options)


# MOPAC v23.2.5, `PM7 1SCF`: eV.
@pytest.mark.parametrize(
    "z, homo, lumo", [(17, -3.853, 85.044), (35, -3.670, 289.820), (53, -3.670, 138.947)]
)
def test_a_halide_ion_has_the_orbital_energies_of_its_own_density(z, homo, lumo):
    out = native.single_point([z], [[0.0, 0.0, 0.0]], charge=-1)
    assert out["homo_ev"] == pytest.approx(homo, abs=2e-3)
    assert out["lumo_ev"] == pytest.approx(lumo, abs=2e-3)


def test_an_atom_and_a_distant_ion_pair_do_too():
    assert pair(19, 9, 9.0)["homo_ev"] == pytest.approx(-4.962, abs=2e-3)
    for z in (15, 51):
        loose, bare = (
            native.single_point([z], [[0.0, 0.0, 0.0]], multiplicity=4, use_diis=diis)
            for diis in (True, False)
        )
        assert loose["homo_ev"] == pytest.approx(bare["homo_ev"], abs=1e-6)


# MOPAC v23.2.5, kcal/mol.
@pytest.mark.parametrize(
    "a, b, distance, heat",
    [
        (6, 14, 10.0, 317.067),
        (5, 7, 8.0, 418.871),
        (4, 8, 10.0, 202.367),
        (12, 8, 10.0, 160.407),
        (7, 15, 10.0, 453.723),
        (9, 9, 10.0, 127.127),
        (3, 1, 10.0, 192.271),
        (1, 3, 10.0, 192.271),
    ],
)
def test_distant_atoms_reach_the_solution_mopac_finds(a, b, distance, heat):
    assert pair(a, b, distance)["heat_of_formation_kcal"] == pytest.approx(heat, abs=2e-3)


@pytest.mark.parametrize("distance, heat", [(15, 75.7581), (20, 80.6555), (30, 85.4531)])
def test_potassium_hydroxide_converges_after_it_has_come_apart(distance, heat):
    x = np.array([[0, 0, 0], [0, 0, distance], [0, 0, distance + 0.95]]) * A
    out = native.single_point([19, 8, 1], x)
    assert out["heat_of_formation_kcal"] == pytest.approx(heat, abs=1e-3)


def test_the_orbitals_and_the_density_are_the_same_solution():
    """Rb⁻ came back with the density of p² and the orbitals of s²."""
    out = native.orbitals([37], [[0.0, 0.0, 0.0]], charge=-1)
    c = np.asarray(out["mo_coefficients"])
    occupied = c[:, : out["n_occ"]]
    density = 2.0 * occupied @ occupied.T
    single = native.single_point([37], [[0.0, 0.0, 0.0]], charge=-1)
    assert np.trace(density) == pytest.approx(2.0)
    # No higher than MOPAC's.
    assert single["heat_of_formation_kcal"] < 198.82
    assert single["charges"][0] == pytest.approx(-1.0)


def test_the_exchange_cutoff_of_the_hessian_does_not_move_the_energy():
    x = [[0, 0, 0], [0, 0, 2.260164 * A]]
    exact = native.single_point([14, 14], x, stability="check")
    cut = native.single_point([14, 14], x, stability="check", exchange_cutoff=(2.0, 4.0))
    assert cut["energy_ev"] == pytest.approx(exact["energy_ev"], abs=1e-7)
    assert cut["stability"]["lowest_ev"] == pytest.approx(exact["stability"]["lowest_ev"], abs=1e-4)


LIF = np.array([[0, 2.01, 2.01], [2.01, 0, 2.01], [2.01, 2.01, 0]]) * A
LIF_X = [[0, 0, 0], [2.01 * A, 2.01 * A, 2.01 * A]]


@pytest.mark.parametrize(
    "numbers, x, cell",
    [
        ([3, 9], [[0, 0, 0], [2.01 * A, 0, 0]], LIF),
        ([5, 7], [[0, 0, 0], [0.9 * A] * 3], LIF * 3.6 / 4.02),
    ],
)
def test_the_static_dielectric_tensor_of_a_cubic_crystal_is_isotropic(numbers, x, cell):
    out = native.static_dielectric(numbers, x, cell, kpoints=(3, 3, 3))
    ionic = np.asarray(out["ionic"])
    assert np.allclose(ionic, ionic[0, 0] * np.eye(3), atol=1e-4 * ionic[0, 0])
    # 4π/Ω Z* Φ⁺ Z*ᵀ, from the pseudo-inverse rather than from modes.
    born = np.asarray(native.born_charges(numbers, x, cell, kpoints=(3, 3, 3))["born_charges"])
    phi = np.asarray(
        native.hessian(numbers, x, cell=cell, kpoints=(3, 3, 3))["hessian_hartree_per_bohr2"]
    )
    z = np.hstack([born[0], born[1]])
    direct = 4 * np.pi / abs(np.linalg.det(cell)) * z @ np.linalg.pinv(phi, rcond=1e-5) @ z.T
    assert np.allclose(ionic, direct, atol=1e-3 * ionic[0, 0])


def test_zone_centre_modes_are_real():
    out = native.dfpt([3, 9], LIF_X, LIF, [[0.0, 0.0, 0.0]], kpoints=(3, 3, 3))
    assert np.abs(np.asarray(out["modes"][0][1])).max() == 0.0


def test_a_converged_response_is_not_refused_for_its_rounding():
    cell = [
        [4.20526072, 0.1343088, -0.33080008],
        [0.05433175, 4.60703654, 0.00656852],
        [-0.15799423, 0.46241803, 5.07131782],
    ]
    x = [[0.7780021904829212, 1.4671009679219829, 2.725973231123616]]
    x += [[3.442444456163322, 2.085405275291246, 4.308169982729768]]
    out = native.hessian(
        [22, 8],
        np.array(x) * A,
        cell=np.array(cell) * A,
        method="pm7-",
        kpoints=(1, 2, 1),
        charge=-1,
        multiplicity=2,
        smearing={"kind": "gauss", "width_ev": 0.8},
    )
    h = np.asarray(out["hessian_hartree_per_bohr2"])
    assert np.allclose(h, h.T, atol=1e-9)


def test_the_lo_to_term_is_also_added_at_a_reciprocal_lattice_vector():
    q = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
    for out in (
        native.dfpt([3, 9], LIF_X, LIF, q, kpoints=(2, 2, 2), lo_to_direction=(1, 0, 0)),
        native.phonons([3, 9], LIF_X, LIF, q, supercell=(2, 2, 2), lo_to_direction=(1, 0, 0)),
    ):
        at_zero, at_g = out["frequencies_cm_lo_to"]
        assert np.allclose(at_zero, at_g, atol=1e-3)


CHAIN = ([1, 9], np.array([[0, 0, 0], [0.95, 0, 0]]) * A, np.diag([2.6, 20, 20]) * A)


def test_a_wavevector_is_checked_by_every_route():
    numbers, x, cell = CHAIN
    common = {"pbc": (True, False, False)}
    for q in ([0.5, 0.3, 0.0], [float("nan"), 0.0, 0.0]):
        with pytest.raises(ValueError, match="wavevector"):
            native.band_structure(numbers, x, cell, [q], kpoints=(3, 1, 1), **common)
        with pytest.raises(ValueError, match="wavevector"):
            native.phonons(numbers, x, cell, [q], supercell=(2, 1, 1), **common)


def _boxed_water(**settings):
    atoms = ase.Atoms(
        "OH2", [[2, 2, 2], [2.96, 2, 2], [1.76, 2.93, 2]], cell=[4, 4, 4], pbc=False
    )
    atoms.calc = PM7(**settings)
    return atoms


@pytest.mark.parametrize(
    "call",
    [
        lambda c: c.get_phonons([[0, 0, 0]]),
        lambda c: c.get_dfpt([[0, 0, 0]]),
        lambda c: c.get_born_charges(),
        lambda c: c.get_polarizability(),
        lambda c: c.get_static_dielectric(),
        lambda c: c.get_finite_field((1e-4, 0, 0), (2, 2, 2)),
        lambda c: c.get_band_structure([[0, 0, 0]]),
    ],
)
def test_a_molecule_in_a_box_is_not_taken_for_a_crystal(call):
    with pytest.raises(ValueError, match="periodic cell"):
        call(_boxed_water().calc)


def test_a_response_does_not_drop_the_calculators_field():
    atoms = ase.Atoms("BN", [[0, 0, 0], [0, 1.45, 0]], cell=[2.5, 15, 2.5], pbc=(1, 0, 1))
    atoms.calc = PM7(field=(0, 0.5, 0), kpts=(3, 1, 3))
    with pytest.raises(ValueError, match="field"):
        atoms.calc.get_polarizability()
    inside = atoms.calc.get_born_charges()["born_charges"]
    atoms.calc = PM7(kpts=(3, 1, 3))
    assert np.abs(inside - atoms.calc.get_born_charges()["born_charges"]).max() > 1e-3


BOX = """3
Lattice="9 0 0 0 9 0 0 0 9" Properties=species:S:1:pos:R:3 pbc="F F F"
O 0.0 0.0 0.0
H 0.96 0.0 0.0
H -0.24 0.93 0.0
"""


def _cli(*args):
    env = {k: v for k, v in os.environ.items() if k != "PM7_QUIET"}
    return subprocess.run(
        [sys.executable, "-m", "pm7_rs", *map(str, args)], capture_output=True, text=True, env=env
    )


def test_molden_takes_a_molecule_that_ase_wrote_with_its_box(tmp_path):
    path = tmp_path / "box.xyz"
    path.write_text(BOX)
    out = _cli("molden", path)
    assert out.returncode == 0, out.stderr
    assert "[Molden Format]" in out.stdout
    path.write_text(BOX.replace('"F F F"', '"T T T"'))
    assert _cli("molden", path).returncode != 0


def test_the_advice_on_smearing_names_a_width_in_the_unit_of_the_option(tmp_path):
    path = tmp_path / "zn.xyz"
    path.write_text(
        '1\nLattice="0 1.965 1.965 1.965 0 1.965 1.965 1.965 0" pbc="T T T"\nZn 0 0 0\n'
    )
    out = _cli("energy", path, "--kpoints", 2, 2, 2)
    assert "--smearing fermi 0.0037" in out.stderr
    assert '"width_ev": 0.1' in out.stderr


def test_the_two_spellings_of_the_energy_agree(tmp_path):
    path = tmp_path / "box.xyz"
    path.write_text(BOX)
    found = json.loads(_cli("energy", path, "--json").stdout)
    assert found["energy_ev"] == pytest.approx(found["energy_hartree"] * EV, rel=1e-12)
