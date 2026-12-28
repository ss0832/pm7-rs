# SPDX-License-Identifier: GPL-3.0-or-later
"""Regression tests for the defects removed before 1.0.0.

Each test fails on 0.2.4. The reference values marked MOPAC come from MOPAC v23.2.5 (``1SCF PRECISE
RELSCF=0.0001``, heats of formation in kcal/mol); everything else is a statement that has to hold
whatever the numbers are: translation invariance, a finite difference, two routes to one quantity.
"""

from __future__ import annotations

import numpy as np
import pytest

import angstrom as native

METHODS = ["pm7", "pm7-ts", "pm7-", "pm7-hh"]


def heat(z, x, charge=0.0, multiplicity=1, method="pm7", **kw):
    return native.single_point(z, x, charge, multiplicity, method, **kw)["heat_of_formation_kcal"]


def diatomic(r):
    return [[0.0, 0.0, 0.0], [float(r), 0.0, 0.0]]


WATER_Z = [8, 1, 1]
WATER = np.array([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]])
# Off its symmetry plane, where the hydrogen-bond term has no kink to differentiate across.
BENT_WATER = np.array([[0.0, 0.0, 0.0], [0.95, 0.05, 0.07], [-0.24, 0.90, -0.11]])
CH3_Z = [6, 1, 1, 1]
CH3 = np.array([[0.0, 0.0, 0.1], [1.079, 0.0, 0.0], [-0.5395, 0.9345, 0.0], [-0.5395, -0.9345, 0.0]])


# --------------------------------------------------------------------------------------------------
# The Hamiltonian, in every PM7 variant
# --------------------------------------------------------------------------------------------------

MOPAC_HEATS = [
    ('XeF2', 'pm7', [54, 9, 9], [[0.0, 0.0, 0.0], [1.98, 0.0, 0.0], [-1.98, 0.0, 0.0]], 0, 1, -146.79094),
    ('XeF2', 'pm7-ts', [54, 9, 9], [[0.0, 0.0, 0.0], [1.98, 0.0, 0.0], [-1.98, 0.0, 0.0]], 0, 1, -149.81078),
    ('XeF2', 'pm7-', [54, 9, 9], [[0.0, 0.0, 0.0], [1.98, 0.0, 0.0], [-1.98, 0.0, 0.0]], 0, 1, -146.71835),
    ('XeF2', 'pm7-hh', [54, 9, 9], [[0.0, 0.0, 0.0], [1.98, 0.0, 0.0], [-1.98, 0.0, 0.0]], 0, 1, -146.79094),
    ('TiCl4', 'pm7', [22, 17, 17, 17, 17], [[0.0, 0.0, 0.0], [1.2529, 1.2529, 1.2529], [1.2529, -1.2529, -1.2529], [-1.2529, 1.2529, -1.2529], [-1.2529, -1.2529, 1.2529]], 0, 1, -162.60996),
    ('TiCl4', 'pm7-ts', [22, 17, 17, 17, 17], [[0.0, 0.0, 0.0], [1.2529, 1.2529, 1.2529], [1.2529, -1.2529, -1.2529], [-1.2529, 1.2529, -1.2529], [-1.2529, -1.2529, 1.2529]], 0, 1, -80.60204),
    ('TiCl4', 'pm7-', [22, 17, 17, 17, 17], [[0.0, 0.0, 0.0], [1.2529, 1.2529, 1.2529], [1.2529, -1.2529, -1.2529], [-1.2529, 1.2529, -1.2529], [-1.2529, -1.2529, 1.2529]], 0, 1, -161.98565),
    ('TiCl4', 'pm7-hh', [22, 17, 17, 17, 17], [[0.0, 0.0, 0.0], [1.2529, 1.2529, 1.2529], [1.2529, -1.2529, -1.2529], [-1.2529, 1.2529, -1.2529], [-1.2529, -1.2529, 1.2529]], 0, 1, -162.60996),
    ('CuCl', 'pm7', [29, 17], [[0.0, 0.0, 0.0], [2.05, 0.0, 0.0]], 0, 1, 8.21456),
    ('CuCl', 'pm7-ts', [29, 17], [[0.0, 0.0, 0.0], [2.05, 0.0, 0.0]], 0, 1, 22.14525),
    ('CuCl', 'pm7-', [29, 17], [[0.0, 0.0, 0.0], [2.05, 0.0, 0.0]], 0, 1, 8.21456),
    ('CuCl', 'pm7-hh', [29, 17], [[0.0, 0.0, 0.0], [2.05, 0.0, 0.0]], 0, 1, 8.21456),
    ('AgCl', 'pm7', [47, 17], [[0.0, 0.0, 0.0], [2.28, 0.0, 0.0]], 0, 1, 18.93322),
    ('AgCl', 'pm7-ts', [47, 17], [[0.0, 0.0, 0.0], [2.28, 0.0, 0.0]], 0, 1, 34.40526),
    ('AgCl', 'pm7-', [47, 17], [[0.0, 0.0, 0.0], [2.28, 0.0, 0.0]], 0, 1, 18.93322),
    ('AgCl', 'pm7-hh', [47, 17], [[0.0, 0.0, 0.0], [2.28, 0.0, 0.0]], 0, 1, 18.93322),
    ('CoCO', 'pm7', [27, 6, 8, 17], [[0.0, 0.0, 0.0], [1.75, 0.0, 0.0], [2.9, 0.0, 0.0], [-2.2, 0.3, 0.0]], 0, 1, 11.84418),
    ('CoCO', 'pm7-ts', [27, 6, 8, 17], [[0.0, 0.0, 0.0], [1.75, 0.0, 0.0], [2.9, 0.0, 0.0], [-2.2, 0.3, 0.0]], 0, 1, -8.584),
    ('CoCO', 'pm7-', [27, 6, 8, 17], [[0.0, 0.0, 0.0], [1.75, 0.0, 0.0], [2.9, 0.0, 0.0], [-2.2, 0.3, 0.0]], 0, 1, 12.03853),
    ('CoCO', 'pm7-hh', [27, 6, 8, 17], [[0.0, 0.0, 0.0], [1.75, 0.0, 0.0], [2.9, 0.0, 0.0], [-2.2, 0.3, 0.0]], 0, 1, 11.84418),
    ('silanol', 'pm7', [14, 8, 1, 1, 1, 1], [[0.0, 0.0, 0.0], [1.65, 0.0, 0.0], [2.0, 0.9, 0.0], [-0.5, 1.4, 0.0], [-0.5, -0.7, 1.21], [-0.5, -0.7, -1.21]], 0, 1, -66.79826),
    ('silanol', 'pm7-ts', [14, 8, 1, 1, 1, 1], [[0.0, 0.0, 0.0], [1.65, 0.0, 0.0], [2.0, 0.9, 0.0], [-0.5, 1.4, 0.0], [-0.5, -0.7, 1.21], [-0.5, -0.7, -1.21]], 0, 1, -2.72662),
    ('silanol', 'pm7-', [14, 8, 1, 1, 1, 1], [[0.0, 0.0, 0.0], [1.65, 0.0, 0.0], [2.0, 0.9, 0.0], [-0.5, 1.4, 0.0], [-0.5, -0.7, 1.21], [-0.5, -0.7, -1.21]], 0, 1, -66.76456),
    ('silanol', 'pm7-hh', [14, 8, 1, 1, 1, 1], [[0.0, 0.0, 0.0], [1.65, 0.0, 0.0], [2.0, 0.9, 0.0], [-0.5, 1.4, 0.0], [-0.5, -0.7, 1.21], [-0.5, -0.7, -1.21]], 0, 1, -66.45437),
    ('MnCl2_sextet', 'pm7', [25, 17, 17], [[0.0, 0.0, 0.0], [2.2, 0.0, 0.0], [-2.2, 0.1, 0.0]], 0, 6, 46.72506),
    ('MnCl2_sextet', 'pm7-ts', [25, 17, 17], [[0.0, 0.0, 0.0], [2.2, 0.0, 0.0], [-2.2, 0.1, 0.0]], 0, 6, 122.66753),
    ('MnCl2_sextet', 'pm7-', [25, 17, 17], [[0.0, 0.0, 0.0], [2.2, 0.0, 0.0], [-2.2, 0.1, 0.0]], 0, 6, 46.99261),
    ('MnCl2_sextet', 'pm7-hh', [25, 17, 17], [[0.0, 0.0, 0.0], [2.2, 0.0, 0.0], [-2.2, 0.1, 0.0]], 0, 6, 46.72506),
    ('CO_Ar', 'pm7', [6, 8, 18], [[0.0, 0.0, 0.0], [1.13, 0.0, 0.0], [0.5, 3.2, 0.0]], 0, 1, -14.57798),
    ('CO_Ar', 'pm7-ts', [6, 8, 18], [[0.0, 0.0, 0.0], [1.13, 0.0, 0.0], [0.5, 3.2, 0.0]], 0, 1, -28.79136),
    ('CO_Ar', 'pm7-', [6, 8, 18], [[0.0, 0.0, 0.0], [1.13, 0.0, 0.0], [0.5, 3.2, 0.0]], 0, 1, -14.53608),
    ('CO_Ar', 'pm7-hh', [6, 8, 18], [[0.0, 0.0, 0.0], [1.13, 0.0, 0.0], [0.5, 3.2, 0.0]], 0, 1, -14.57798),
    ('LaCl3', 'pm7-sparkle', [57, 17, 17, 17], [[0.0, 0.0, 0.0], [2.6, 0.0, 0.1], [-1.3, 2.2517, 0.0], [-1.3, -2.2517, 0.0]], 0, 1, 108.2195),
    ('EuCl3', 'pm7-sparkle', [63, 17, 17, 17], [[0.0, 0.0, 0.0], [2.55, 0.0, 0.1], [-1.275, 2.2084, 0.0], [-1.275, -2.2084, 0.0]], 0, 1, 214.78274),
    ('LuBr3', 'pm7-sparkle', [71, 35, 35, 35], [[0.0, 0.0, 0.0], [2.6, 0.0, 0.1], [-1.3, 2.2517, 0.0], [-1.3, -2.2517, 0.0]], 0, 1, 765.56028),
    ('EuS_H2S', 'pm7-sparkle', [63, 16, 1, 1], [[0.0, 0.0, 0.0], [2.7, 0.0, 0.0], [3.1, 1.2, 0.0], [3.1, -1.2, 0.1]], 3, 1, 1030.27942),
]


@pytest.mark.parametrize("case", MOPAC_HEATS, ids=lambda c: f"{c[0]}-{c[1]}")
def test_heat_of_formation_matches_mopac(case):
    """Noble gases, transition metals, sparkles beside d orbitals, Co dispersion, Si-O-H."""
    _, method, z, x, charge, multiplicity, reference = case
    assert heat(z, x, charge, multiplicity, method) == pytest.approx(reference, abs=5e-4)


@pytest.mark.parametrize("method", ["pm7", "pm7-", "pm7-hh", "pm7-sparkle"])
def test_elements_past_radon_have_a_mass(method):
    """A charged molecule's dipole needs the centre of mass; the table used to stop at 86."""
    out = native.single_point([90, 8, 8], [[0, 0, 0], [1.8, 0, 0], [-1.8, 0, 0]], 2.0, 1, method)
    assert np.isfinite(out["heat_of_formation_kcal"])


# --------------------------------------------------------------------------------------------------
# The SCF
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_a_distorted_radical_converges(method, seed):
    """CH3S near its equilibrium: the unrestricted SCF had no accelerator and ran out of steps."""
    z = [6, 16, 1, 1, 1]
    x = np.array(
        [
            [-0.003856, 1.106222, 0.0],
            [-0.003856, -0.692579, 0.0],
            [1.043269, 1.427057, 0.0],
            [-0.479217, 1.508437, 0.895197],
            [-0.479217, 1.508437, -0.895197],
        ]
    )
    x = x + np.random.RandomState(seed).uniform(-0.05, 0.05, x.shape)
    assert np.isfinite(heat(z, x, 0.0, 2, method))


def test_the_scf_does_not_stop_on_a_saddle():
    """Triplet Si2 stopped 33 kcal/mol above the solution MOPAC (UHF TRIPLET) finds, 160.70 kcal/mol.

    There is a lower one, and it is what the search for a minimum ends in."""
    assert heat([14, 14], diatomic(2.2), 0.0, 3) == pytest.approx(155.63142, abs=1e-3)


def test_stability_check_is_reported(capfd):
    """`stability="check"` found the instability and told nobody."""
    out = native.single_point([1, 1], diatomic(3.0), stability="check")
    assert out["stability"]["unstable"] is True
    assert out["stability"]["lowest_triplet_ev"] < -1.0
    assert "NOT a minimum" in capfd.readouterr().err
    assert "stability" not in native.single_point([1, 1], diatomic(0.74))


@pytest.mark.parametrize("charge, multiplicity", [(-2, 2), (-4, 1), (1e300, 1), (-1e300, 1)])
def test_more_electrons_than_orbitals_is_refused(charge, multiplicity):
    with pytest.raises(ValueError):
        native.single_point([1], [[0.0, 0.0, 0.0]], charge, multiplicity)


def test_atoms_on_top_of_each_other_are_refused():
    with pytest.raises(ValueError, match="same position"):
        native.single_point([6, 6], diatomic(1e-3))
    cell = np.diag([3.5, 3.6, 3.7])
    with pytest.raises(ValueError, match="same position"):
        native.single_point([6, 6], [[0, 0, 0], [3.5, 0, 0]], cell=cell)
    with pytest.raises(ValueError, match="same position"):
        native.single_point([6, 6], [[0.001, 1.0, 1.0], [3.499, 1.0, 1.0]], cell=cell)


# --------------------------------------------------------------------------------------------------
# Periodic cells
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("z, r", [(3, 7.2), (19, 7.2), (78, 7.2)])
def test_a_long_overlap_survives_the_seven_angstrom_line(z, r):
    """In a large box a stretched dimer of diffuse atoms is the molecule; the resonance integrals
    past 7 A were dropped, which moved it by electron-volts."""
    free = native.single_point([z, z], diatomic(r), method="pm7-")["energy_ev"]
    boxed = native.single_point([z, z], diatomic(r), method="pm7-", cell=np.diag([45.0] * 3))
    assert boxed["energy_ev"] == pytest.approx(free, abs=0.02)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("pbc", [(True, False, False), (True, True, True)])
def test_moving_an_atom_by_lattice_vectors_changes_nothing(method, pbc):
    cell = np.diag([5.6, 5.0, 4.6])
    kw = dict(method=method, cell=cell, pbc=pbc)
    x = WATER.copy()
    here = native.forces(WATER_Z, x, **kw)
    x[1, 0] += 5 * 5.6
    there = native.forces(WATER_Z, x, **kw)
    assert there["energy_ev"] == pytest.approx(here["energy_ev"], abs=1e-7)
    np.testing.assert_allclose(
        there["forces_ev_per_angstrom"], here["forces_ev_per_angstrom"], atol=1e-6
    )


@pytest.mark.parametrize("method", METHODS)
def test_the_triple_bond_and_silanol_terms_see_lattice_images(method):
    cell = np.diag([8.0] * 3)
    z = [6, 6, 1, 1]
    x = np.array([[0, 0, 0], [1.2, 0, 0], [-1.06, 0, 0], [2.26, 0, 0]], float)
    moved = x + np.array([[8, 0, 0], [0, 0, 0], [8, 0, 0], [0, 0, 0]])
    a, b = (heat(z, g, method=method, cell=cell) for g in (x, moved))
    assert a == pytest.approx(b, abs=1e-6)
    z = [14, 8, 1, 1, 1, 1]
    x = np.array(
        [
            [0, 0, 0],
            [1.65, 0, 0],
            [2.0, 0.9, 0],
            [-0.5, 1.4, 0],
            [-0.5, -0.7, 1.21],
            [-0.5, -0.7, -1.21],
        ],
        float,
    )
    moved = x.copy()
    moved[0] += [8, 0, 0]
    a, b = (heat(z, g, method=method, cell=cell) for g in (x, moved))
    assert a == pytest.approx(b, abs=1e-6)


@pytest.mark.parametrize("k", [None, (2, 2, 2)])
def test_a_skewed_basis_of_the_same_lattice_is_the_same_crystal(k):
    """The reciprocal sum was too short for a skewed cell."""
    cell = np.diag([5.6, 5.0, 4.6])
    skewed = cell.copy()
    skewed[1] += 3 * cell[0]
    a = native.forces(WATER_Z, WATER, cell=cell, kpoints=k)
    b = native.forces(WATER_Z, WATER, cell=skewed, kpoints=k)
    if k is None:
        assert b["energy_ev"] == pytest.approx(a["energy_ev"], abs=1e-6)
    else:
        # The meshes differ, so only the mesh dependence may show; it was 0.07 eV and more.
        assert b["energy_ev"] == pytest.approx(a["energy_ev"], abs=1e-2)


def test_stress_has_no_component_along_an_open_direction():
    z = WATER_Z * 2
    x = np.vstack([WATER, WATER + [2.3, 1.9, 0.8]])
    cell = np.diag([5.0, 5.2, 15.0])
    slab = native.stress(z, x, method="pm7-", cell=cell, pbc=(True, True, False))
    s = np.array(slab["stress"])
    assert np.abs(s[2]).max() < 1e-12 and np.abs(s[:, 2]).max() < 1e-12
    h = 1e-4
    up, down = (
        native.single_point(
            z,
            x * [1 + e, 1, 1],
            method="pm7-",
            cell=cell * [1 + e, 1, 1],
            pbc=(True, True, False),
        )["energy_ev"]
        for e in (h, -h)
    )
    assert s[0, 0] == pytest.approx((up - down) / (2 * h) / 26.0, abs=1e-6)


DISTORTED_C2 = np.array([[0.0, 0.0, 0.0], [0.95, 0.85, 0.9]])
FCC = 1.785 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]], float)


def test_smearing_is_used_at_the_gamma_point():
    """Asked for without a mesh, the smearing was dropped without a word."""
    kw = dict(method="pm7-", cell=FCC, smearing=("fermi", 1.5))
    plain = native.single_point([6, 6], DISTORTED_C2, method="pm7-", cell=FCC)
    gamma = native.single_point([6, 6], DISTORTED_C2, **kw)
    mesh = native.single_point([6, 6], DISTORTED_C2, kpoints=(1, 1, 1), **kw)
    assert gamma["energy_ev"] == pytest.approx(mesh["energy_ev"], abs=1e-9)
    assert abs(gamma["energy_ev"] - plain["energy_ev"]) > 1e-3
    assert gamma["entropy_ev"] < 0


@pytest.mark.parametrize("smearing", [("fermi", 0.8), ("gauss", 1.5), ("mp", 1.0, 1)])
def test_the_forces_are_the_derivative_of_the_free_energy(smearing):
    """A closed shell reported half its electronic entropy."""
    kw = dict(method="pm7-", cell=FCC, kpoints=(2, 1, 1), smearing=smearing, scf_tolerance=1e-10)
    force = np.array(native.forces([6, 6], DISTORTED_C2, **kw)["forces_ev_per_angstrom"])[1, 0]
    h = 1e-3
    free = []
    for s in (h, -h):
        x = DISTORTED_C2.copy()
        x[1, 0] += s
        free.append(native.single_point([6, 6], x, **kw)["free_energy_ev"])
    assert force == pytest.approx(-(free[0] - free[1]) / (2 * h), abs=2e-4)
    restricted = native.single_point([6, 6], DISTORTED_C2, **kw)
    unrestricted = native.single_point([6, 6], DISTORTED_C2, reference="uhf", **kw)
    assert restricted["entropy_ev"] == pytest.approx(unrestricted["entropy_ev"], abs=1e-7)


def test_methfessel_paxton_leaves_an_insulator_alone():
    x = np.array([[0.0, 0.0, 0.0], [0.8925, 0.8925, 0.8925]])
    kw = dict(method="pm7-", cell=FCC, kpoints=(2, 2, 2))
    plain = native.single_point([6, 6], x, **kw)["energy_ev"]
    broadened = native.single_point([6, 6], x, smearing=("mp", 0.5, 1), **kw)
    assert broadened["energy_ev"] == pytest.approx(plain, abs=1e-6)
    assert broadened["entropy_ev"] == pytest.approx(0.0, abs=1e-6)


def test_the_optimizer_follows_the_free_energy():
    out = native.optimize(
        [6, 6],
        DISTORTED_C2,
        method="pm7-",
        cell=FCC,
        kpoints=(3, 1, 1),
        smearing=("fermi", 0.8),
        max_iter=80,
    )
    assert out["converged"]


def test_supercell_phonons_of_a_charged_cell():
    """The supercell kept the charge of one cell."""
    z, x, cell = [8, 1, 1, 1], np.vstack([WATER, [-0.3, -0.45, 0.8]]), np.diag([4.0, 9.0, 9.0])
    kw = dict(charge=1.0, method="pm7-", pbc=(True, False, False))
    q = [[1.0 / 3.0, 0.0, 0.0]]
    supercell = native.phonons(z, x, cell, q, supercell=(3, 1, 1), **kw)
    response = native.dfpt(z, x, cell, q, kpoints=(3, 1, 1), **kw)
    np.testing.assert_allclose(
        np.array(supercell["frequencies_cm"])[0], np.array(response["frequencies_cm"])[0], atol=1.0
    )


@pytest.mark.parametrize("method", ["pm7-", "pm7"])
@pytest.mark.parametrize(
    "case",
    ["ch3-chain", "ch2-triplet-box", "slab-field", "shifted-point", "smeared-insulator"],
)
def test_the_periodic_hessian_is_the_derivative_of_the_gradient(case, method):
    z, x, kw = {
        "ch3-chain": (
            CH3_Z,
            CH3,
            dict(multiplicity=2, cell=np.diag([4.0, 12.0, 12.0]), pbc=(True, False, False)),
        ),
        "ch2-triplet-box": (
            [6, 1, 1],
            np.array([[0, 0, 0], [0.99, 0.42, 0], [-0.99, 0.42, 0]], float),
            dict(multiplicity=3, cell=np.diag([6.0, 6.1, 6.2])),
        ),
        "slab-field": (
            WATER_Z,
            BENT_WATER,
            dict(cell=np.diag([4.0, 4.2, 14.0]), pbc=(True, True, False), field=(0, 0, 0.3)),
        ),
        "shifted-point": (
            WATER_Z,
            BENT_WATER,
            dict(cell=np.diag([4.0, 4.2, 4.4]), kpoints=(1, 1, 1), kpoint_shift=(0.5, 0.5, 0.5)),
        ),
        "smeared-insulator": (
            WATER_Z,
            BENT_WATER,
            dict(cell=np.diag([4.0, 4.2, 4.4]), smearing=("fermi", 0.05)),
        ),
    }[case]
    kw = dict(kw, method=method, scf_tolerance=1e-10)
    out = native.hessian(z, x, **kw)
    analytic = np.array(out["hessian_ev_per_angstrom2"])
    h = 1e-3
    n = 3 * len(z)
    for dof in (0, 4, n - 1):
        g = []
        for s in (h, -h):
            y = np.array(x, float)
            y[dof // 3, dof % 3] += s
            g.append(-np.array(native.forces(z, y, **kw)["forces_ev_per_angstrom"]).ravel())
        np.testing.assert_allclose(analytic[dof], (g[0] - g[1]) / (2 * h), atol=1e-3)


def test_the_finite_field_runs_and_matches_the_polarization_at_zero_field():
    x = [[0.0, 0.0, 0.0], [0.93, 0.0, 0.0]]
    cell = np.diag([3.2, 3.6, 3.6])
    out = native.finite_field([9, 1], x, cell, (6, 1, 1), (0.0, 0.0, 0.0))
    plain = native.single_point([9, 1], x, cell=cell, kpoints=(6, 1, 1))
    assert out["converged"]
    assert out["energy_ev"] == pytest.approx(plain["energy_ev"], abs=1e-6)
    pushed = native.finite_field([9, 1], x, cell, (6, 1, 1), (1e-3, 0.0, 0.0))
    assert pushed["enthalpy_ev"] != out["enthalpy_ev"]


def test_a_field_across_a_slab_gives_energy_and_forces():
    kw = dict(cell=np.diag([4.0, 4.2, 14.0]), pbc=(True, True, False), field=(0, 0, 0.1))
    out = native.single_point(WATER_Z, WATER, **kw)
    assert np.isfinite(out["energy_ev"])
    assert "stress" not in out


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_bands_follow_the_callers_axes(axis):
    k, x = np.zeros(3), np.zeros((2, 3))
    k[axis], x[1, axis] = 0.5, 0.93
    along = [i == axis for i in range(3)]
    cell = np.diag([2.6 if a else 12.0 for a in along])
    mesh = tuple(4 if a else 1 for a in along)
    bands = native.band_structure([9, 1], x, cell, [k], pbc=along, kpoints=mesh)
    np.testing.assert_allclose(bands["energies_ev"][0], BANDS_AT_X, atol=1e-3)


BANDS_AT_X = [-40.0118, -19.2386, -16.0660, -16.0660, 6.0391]


# --------------------------------------------------------------------------------------------------
# Divide and conquer
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("method", METHODS)
def test_open_shell_divide_and_conquer_is_the_exact_uhf(method):
    dc = native.divide_and_conquer(CH3_Z, CH3, 0.0, 2, method)
    exact = native.forces(CH3_Z, CH3, 0.0, 2, method)
    assert dc["energy_ev"] == pytest.approx(exact["energy_ev"], abs=1e-5)
    np.testing.assert_allclose(
        dc["forces_ev_per_angstrom"], exact["forces_ev_per_angstrom"], atol=2e-3
    )


@pytest.mark.parametrize("pbc", [(True, False, False), (True, True, False), (True, True, True)])
def test_periodic_divide_and_conquer_is_the_exact_scf(pbc):
    cell = np.diag([5.0, 9.0, 9.0])
    kw = dict(cell=cell, pbc=pbc)
    dc = native.divide_and_conquer(WATER_Z, WATER, buffer=9.0, **kw)
    mesh = tuple(3 if p else 1 for p in pbc)
    exact = native.stress(WATER_Z, WATER, kpoints=mesh, **kw)
    assert dc["energy_ev"] == pytest.approx(exact["energy_ev"], abs=0.02)
    np.testing.assert_allclose(
        dc["forces_ev_per_angstrom"], exact["forces_ev_per_angstrom"], atol=0.03
    )
    np.testing.assert_allclose(dc["stress_voigt"], exact["stress_voigt"], atol=2e-2)


def test_divide_and_conquer_refuses_what_it_cannot_do():
    with pytest.raises(ValueError, match="multiplicity"):
        native.divide_and_conquer(WATER_Z, WATER, 0.0, 2)
    with pytest.raises(ValueError, match="stability"):
        native.divide_and_conquer(WATER_Z, WATER, stability="follow")


# --------------------------------------------------------------------------------------------------
# Vibrations and geometry
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("method", METHODS)
def test_a_linear_molecule_from_a_file_keeps_both_bends(method):
    """Four decimals of a tilted HCN put it 1e-5 A off a line, and one bend vanished."""
    axis = np.array([0.3, 0.5, 0.81])
    axis /= np.linalg.norm(axis)
    x = np.round(np.outer([-1.064, 0.0, 1.156], axis), 4)
    out = native.frequencies([1, 6, 7], x, method=method)
    assert len(out["frequencies_cm"]) == 4


def test_a_bent_molecule_is_not_called_linear():
    x = [[-1.06, 0.12, 0.0], [0.0, 0.0, 0.0], [1.16, 0.0, 0.0]]
    assert len(native.frequencies([1, 6, 7], x)["frequencies_cm"]) == 3


def test_a_molecule_with_no_empty_orbitals_has_an_infrared_spectrum():
    x = [[0, 0, 0], [2.08, 0, 0], [-1.04, 1.8, 0], [-1.04, -1.8, 0]]
    out = native.vibrations([63, 9, 9, 9], x, 0.0, 1, "pm7-sparkle", ir=True)
    assert len(out["ir_intensities_km_per_mol"]) == 6
    assert len(native.vibrations([1], [[0, 0, 0]], 0.0, 2, ir=True)["frequencies_cm"]) == 0


@pytest.mark.parametrize("r", [1.5, 2.0, 2.5, 3.0])
def test_a_stretched_bond_optimizes_back(r):
    """From 2.5 A the optimizer put one hydrogen on top of the other and returned -8e56 kcal/mol."""
    out = native.optimize([1, 1], diatomic(r))
    x = np.array(out["positions_angstrom"])
    assert out["converged"]
    assert np.linalg.norm(x[1] - x[0]) == pytest.approx(0.7595, abs=2e-3)
