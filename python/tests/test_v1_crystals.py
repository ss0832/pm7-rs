# SPDX-License-Identifier: GPL-3.0-or-later
"""Regression tests for the periodic and response defects removed before 1.0.0.

The first half fails on 0.2.4. The second half covers what the response calculations could not do
there. Every reference is something the tested route does not share: the same crystal written another
way, a finite difference of the analytic forces, a supercell, or a molecule in a large box.
"""

import numpy as np
import pytest

import angstrom as native

BOHR = 0.529177210903
CHAIN = (True, False, False)
SLAB = (True, True, False)
FCC = np.array([[0.0, 1, 1], [1, 0, 1], [1, 1, 0]]) / 2
OFF_MESH = [[0.1, 0.1, 0.0], [0.13, 0.21, -0.17]]


@pytest.fixture(autouse=True)
def quiet(monkeypatch):
    monkeypatch.setenv("PM7_QUIET", "1")


def bands(z, x, cell, n, k=OFF_MESH, **kw):
    out = native.band_structure(z, x, cell, k, kpoints=n, scf_tolerance=1e-9, **kw)
    return np.array(out["energies_ev"])


def forces(z, x, **kw):
    return np.array(native.forces(z, x, **kw)["forces_ev_per_angstrom"])


def difference_hessian(z, x, h=1e-3, **kw):
    """∂²E/∂R∂R in eV/Å² from the analytic forces, Richardson-extrapolated."""
    x = np.asarray(x, float)
    columns = []
    for dof in range(x.size):
        u = np.zeros(x.size)
        u[dof] = h
        u = u.reshape(x.shape)

        def slope(s):
            return -(forces(z, x + s * u, **kw) - forces(z, x - s * u, **kw)).ravel() / (2 * s * h)

        columns.append((4 * slope(1) - slope(2)) / 3)
    return np.array(columns).T


# ---------------------------------------------------------------------------------------------------
# One crystal, one answer
# ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("n", [3, 4])
def test_bands_do_not_depend_on_how_the_crystal_is_written(n):
    """Off the mesh they moved by up to 0.6 eV with the order of two atoms, and by eV with the cell
    an atom was listed in."""
    a = 5.65
    x = np.array([[0.0] * 3, [a / 4] * 3])
    z = [31, 33]
    reference = bands(z, x, a * FCC, (n, n, n))
    elsewhere = np.array([x[0], x[1] - a * FCC[0] + 2 * a * FCC[2]])
    for other in (
        bands(z[::-1], x[::-1], a * FCC, (n, n, n)),
        bands(z, elsewhere, a * FCC, (n, n, n)),
        bands(z, x + [0.3, -0.7, 0.2], a * FCC, (n, n, n)),
        bands(z, x, a * FCC, (n, n, n), k=-np.array(OFF_MESH)),
        bands(z, x, a * FCC, (n, n, n), k=np.array(OFF_MESH) + [1, 0, -2]),
    ):
        assert np.abs(other - reference).max() < 1e-4


def test_bands_keep_the_symmetry_of_the_crystal():
    a = 5.43
    x = np.array([[0.0] * 3, [a / 4] * 3])
    cubic = np.array([[0.2, 0.1, 0.05], [0.1, 0.05, 0.2], [-0.2, 0.1, -0.05]])
    k = cubic @ (a * FCC).T / a
    e = bands([14, 14], x, a * FCC, (3, 3, 3), k=k)
    assert np.abs(e - e[0]).max() < 1e-4


def test_phonons_between_mesh_points_do_not_depend_on_how_the_crystal_is_written():
    z = [6, 6, 1, 1, 1, 1]
    x = np.array(
        [[0, 0, 0.42], [1.3, 0, -0.42], [0, 0.88, 1.05], [0, -0.88, 1.05], [1.275, 0.88, -1.05],
         [1.275, -0.88, -1.05]]
    )
    cell = np.diag([2.55, 20.0, 20.0])
    kw = dict(pbc=CHAIN, kpoints=(3, 1, 1), scf_tolerance=1e-10)
    reference = np.array(native.dfpt(z, x, cell, [[0.2, 0, 0]], **kw)["frequencies_cm"][0])
    moved = x.copy()
    moved[[1, 4, 5], 0] -= 2.55
    other = np.array(native.dfpt(z, moved, cell, [[0.2, 0, 0]], **kw)["frequencies_cm"][0])
    assert np.abs(other - reference).max() < 1e-2


def test_interpolated_phonons_do_not_depend_on_how_the_crystal_is_written():
    a = 3.567
    x = np.array([[0.0] * 3, [a / 4] * 3])
    q = [[0.25, 0.0, 0.0]]
    f = [
        np.array(native.phonons([6, 6], y, a * FCC, q, supercell=(2, 2, 2))["frequencies_cm"][0])
        for y in (x, 3 * x)
    ]
    assert np.abs(f[0] - f[1]).max() < 1e-2
    # The transverse branches of a cubic crystal along this direction come in pairs.
    assert abs(f[0][0] - f[0][1]) < 1e-2 and abs(f[0][3] - f[0][4]) < 1e-2


def test_a_berry_phase_moves_with_the_crystal():
    """A neutral crystal keeps its polarization when it is translated, modulo the quantum. Averaging
    string phases across the branch cut left a third of one."""
    a = np.diag([3.2, 3.4, 3.6])
    x = np.array([[0.0, 0.0, 0.0], [1.6, 1.7, 1.8]])
    start = None
    for shift in (0.0, 0.077, 0.078, 0.0782, 0.079):
        out = native.berry_polarization([3, 9], x + [shift * 3.2, 0, 0], a, strings=8, kpoints=(3, 3, 3))
        p = np.array(out["polarization"]) @ np.linalg.inv(np.array(out["quantum"]))
        start = p if start is None else start
        turns = p - start
        assert np.abs(turns - np.round(turns)).max() < 1e-6


# ---------------------------------------------------------------------------------------------------
# Units and operators, against a molecule in a box
# ---------------------------------------------------------------------------------------------------

HF = [9, 1]
HF_X = np.array([[0.0, 0.0, 0.0], [0.95, 0.0, 0.0]])


def test_the_dielectric_constant_of_a_dilute_gas_is_that_of_its_molecules():
    """`eps - 1 = 4 pi alpha / V`, with alpha from the molecular dipole in a field. The factor
    `e^2 = 27.2 eV Bohr` was missing."""
    side = 10.0
    mu = [np.array(native.single_point(HF, HF_X, field=[f, 0, 0])["dipole_debye"])[0] for f in (0.02, -0.02)]
    alpha = abs(mu[0] - mu[1]) / 2.541746 / 0.04 / BOHR * 27.211386
    expected = 4 * np.pi * alpha / (side / BOHR) ** 3
    eps = np.array(native.born_charges(HF, HF_X, np.eye(3) * side)["dielectric"])
    assert eps[0, 0] - 1 == pytest.approx(expected, rel=5e-3)


def test_the_longitudinal_mode_is_the_limit_of_the_phonons_that_approach_it():
    """The non-analytic term against frequencies the lattice sum gives without it."""
    a = 4.02
    x = [[0.0] * 3, [a / 2] * 3]
    kw = dict(kpoints=(4, 4, 4))
    split = native.dfpt([3, 9], x, a * FCC, [[0, 0, 0]], lo_to_direction=[1.0, 0, 0], **kw)
    longitudinal = split["frequencies_cm_lo_to"][0][-1]
    transverse = split["frequencies_cm"][0][-1]
    near = native.dfpt([3, 9], x, a * FCC, [[0, 0.25, 0.25]], **kw)["frequencies_cm"][0][-1]
    assert transverse < 300 < near < longitudinal < 800


def test_the_berry_phase_carries_the_hybrid_dipoles():
    """dP/dR against the Born charge, for a hydrogen whose neighbour is hybridized: 0.206 and 0.233."""
    z = [8, 1, 1]
    x = np.array([[0, 0, 0], [0.96, 0.05, 0], [-0.25, 0.93, 0.1]])
    cell = np.eye(3) * 9.0
    born = np.array(native.born_charges(z, x, cell)["born_charges"])[1][:, 1]
    p = []
    for s in (1, -1):
        y = x.copy()
        y[1, 1] += s * 2e-3
        p.append(np.array(native.berry_polarization(z, y, cell, strings=8, kpoints=(1, 1, 3))["polarization"]))
    volume = (9.0 / BOHR) ** 3
    assert (p[0] - p[1]) * volume / (4e-3 / BOHR) == pytest.approx(born, abs=1e-3)


def test_a_finite_field_across_a_bond_polarizes_the_atom():
    """Entirely the hybrid moment: it was zero."""
    cell = np.eye(3) * 8.0
    h = 5e-3
    p = [
        np.array(native.finite_field(HF, HF_X, cell, (1, 3, 1), [0, s * h, 0])["polarization"])[1]
        for s in (1, -1)
    ]
    alpha = (p[0] - p[1]) * (8.0 / BOHR) ** 3 / (2 * h)
    linear = -np.array(native.polarizability(HF, HF_X, cell)["polarizability"])[1, 1]
    assert linear > 4e-4
    assert alpha == pytest.approx(linear, rel=1e-2)


def test_a_finite_field_refuses_what_it_did_not_solve():
    with pytest.raises(ValueError, match="multiplicity"):
        native.finite_field([3], [[0.0] * 3], np.eye(3) * 3.0, (3, 3, 3), [0, 0, 0])
    with pytest.raises(ValueError, match="did not converge"):
        native.finite_field(HF, HF_X, np.eye(3) * 4.0, (3, 1, 1), [1e-3, 0, 0], max_scf=2)


# ---------------------------------------------------------------------------------------------------
# Metals
# ---------------------------------------------------------------------------------------------------

C2 = ([6, 6], np.array([[0.0, 0.0, 0.0], [1.25, 0.0, 0.1]]))
C2_CELL = np.diag([2.6, 15.0, 15.0])


def test_a_metal_phonon_counts_the_degenerate_pairs():
    """A carbon chain at the zone boundary, where `k` and `k + q` are degenerate at the Fermi level:
    4555 cm⁻¹ against 4810 from displaced atoms."""
    n, a = 4, 1.30
    kw = dict(pbc=CHAIN, smearing=("fermi", 0.5), method="pm7-", scf_tolerance=1e-11)
    out = native.dfpt([6], [[0.0] * 3], np.diag([a, 14, 14]), [[0.5, 0, 0]], kpoints=(n, 1, 1), **kw)
    chain = np.array([[i * a, 0, 0] for i in range(n)])
    wave = np.array([[(-1) ** i, 0, 0] for i in range(n)])
    cell = np.diag([n * a, 14, 14])

    def slope(h):
        f = [forces([6] * n, chain + s * h * wave, cell=cell, **kw)[0, 0] for s in (1, -1)]
        return -(f[0] - f[1]) / (2 * h)

    k = (4 * slope(1e-3) - slope(2e-3)) / 3
    assert max(out["frequencies_cm"][0]) == pytest.approx(521.47090 * np.sqrt(k / 12.011), abs=0.5)


@pytest.mark.parametrize(
    "kw",
    [
        dict(smearing=("fermi", 1.5)),
        dict(smearing=("gauss", 3.0), method="pm7-ts"),
        dict(smearing=("mp", 3.0), method="pm7-hh"),
        dict(smearing=("fermi", 0.7), multiplicity=3, method="pm7-"),
        dict(smearing=("fermi", 0.5), charge=1.0, multiplicity=2),
    ],
    ids=["fermi", "gauss-ts", "mp-hh", "triplet-minus", "cation"],
)
def test_the_zone_centre_hessian_of_a_metal(kw):
    """It was refused for want of the shift of the Fermi level."""
    z, x = C2
    kw = dict(cell=C2_CELL, pbc=CHAIN, kpoints=(4, 1, 1), scf_tolerance=1e-11, max_scf=1000, **kw)
    assert abs(native.single_point(z, x, **kw)["entropy_ev"]) > 0.01
    analytic = np.array(native.hessian(z, x, **kw)["hessian_ev_per_angstrom2"])
    assert np.abs(analytic - difference_hessian(z, x, **kw)).max() < 1e-3


def test_a_three_dimensional_metal():
    z = [3, 3]
    x = np.array([[0.0, 0, 0], [1.7, 1.755, 1.8]])
    kw = dict(cell=np.eye(3) * 3.51, kpoints=(3, 3, 3), smearing=("fermi", 0.3), scf_tolerance=1e-11, max_scf=1000)
    analytic = np.array(native.hessian(z, x, **kw)["hessian_ev_per_angstrom2"])
    assert np.abs(analytic - difference_hessian(z, x, **kw)).max() < 1e-4


def test_a_reciprocal_lattice_vector_is_the_zone_centre():
    """It slipped past the zone-centre treatment of a metal, and past the LO-TO question."""
    z, x = C2
    kw = dict(pbc=CHAIN, kpoints=(4, 1, 1), smearing=("fermi", 0.5))
    out = native.dfpt(z, x, C2_CELL, [[0, 0, 0], [1, 0, 0], [-2, 0, 0]], **kw)
    f = np.array(out["frequencies_cm"])
    assert np.abs(f - f[0]).max() < 1e-6
    with pytest.raises(ValueError, match="periodic direction"):
        native.dfpt(z, x, C2_CELL, [[0, 0.5, 0]], **kw)


def test_a_field_on_a_metal_is_refused_for_what_it_is():
    z, x = C2
    with pytest.raises(ValueError, match="metal"):
        native.born_charges(z, x, C2_CELL, pbc=CHAIN, kpoints=(4, 1, 1), smearing=("fermi", 1.5))


def test_a_gapless_response_without_smearing_is_refused():
    """The top filled and the lowest empty level of a half-filled degenerate pair differ by 1e-14 eV,
    which passed for a gap."""
    cell = np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]]) * 1.75
    with pytest.raises(ValueError, match="no band gap"):
        native.dfpt([5, 5], [[0, 0, 0], [0.875] * 3], cell, [[0, 0, 0]], kpoints=(4, 4, 4))


# ---------------------------------------------------------------------------------------------------
# Supercell phonons take the ground state they are given
# ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "z, q, kw",
    [
        ([6, 6], 0.5, dict(smearing=("fermi", 1.0))),
        ([5, 7], 0.5, dict(multiplicity=3)),
        ([6, 6], 0.0, dict(smearing=("gauss", 0.5), charge=1.0, multiplicity=2, method="pm7-hh")),
    ],
    ids=["metal", "triplet", "metallic-cation"],
)
def test_supercell_phonons_agree_with_perturbation_theory(z, q, kw):
    """Partial occupations were ignored, and an open shell was refused."""
    x = C2[1]
    kw = dict(pbc=CHAIN, scf_tolerance=1e-10, max_scf=1000, **kw)
    supercell = native.phonons(z, x, C2_CELL, [[q, 0, 0]], supercell=(2, 1, 1), **kw)
    response = native.dfpt(z, x, C2_CELL, [[q, 0, 0]], kpoints=(2, 1, 1), **kw)
    assert supercell["frequencies_cm"][0] == pytest.approx(response["frequencies_cm"][0], abs=0.05)


# ---------------------------------------------------------------------------------------------------
# What the zone centre gained
# ---------------------------------------------------------------------------------------------------


def test_a_layer_has_no_splitting_at_the_zone_centre():
    z, x = [5, 7], [[0.0, 0, 0], [0, 1.4434, 0]]
    cell = [[2.5, 0, 0], [1.25, 2.165, 0], [0, 0, 15]]
    kw = dict(pbc=SLAB, kpoints=(3, 3, 1))
    out = native.dfpt(z, x, cell, [[0, 0, 0]], lo_to_direction=[1.0, 0, 0], **kw)
    assert out["frequencies_cm_lo_to"][0] == pytest.approx(out["frequencies_cm"][0])
    with pytest.raises(ValueError, match="periodic directions"):
        native.dfpt(z, x, cell, [[0, 0, 0]], lo_to_direction=[0, 0, 1.0], **kw)


def test_the_infrared_intensity_of_a_crystal_of_isolated_molecules():
    molecule = native.vibrations(HF, HF_X, ir=True)["ir_intensities_km_per_mol"][-1]
    crystal = native.vibrations(HF, HF_X, cell=np.eye(3) * 14.0, ir=True)
    assert crystal["ir_intensities_km_per_mol"][-1] == pytest.approx(molecule, rel=1e-2)
    assert np.abs(crystal["ir_intensities_km_per_mol"][:3]).max() < 1e-6


# ---------------------------------------------------------------------------------------------------
# Settings that were dropped without a word
# ---------------------------------------------------------------------------------------------------


def test_settings_a_crystal_has_no_use_for_are_refused():
    cell = np.diag([4.0, 12, 12])
    with pytest.raises(ValueError, match="shift"):
        native.single_point(HF, HF_X, cell=cell, pbc=CHAIN, kpoints=(2, 1, 1), kpoint_shift=(0, 0.5, 0))
    with pytest.raises(ValueError, match="exchange_cutoff"):
        native.hessian(HF, HF_X, cell=cell, pbc=CHAIN, exchange_cutoff=(5.0, 6.0))
