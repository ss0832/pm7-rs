# SPDX-License-Identifier: GPL-3.0-or-later
"""Regressions fixed for 1.0.0: saddles of the SCF of a molecule in a box."""

import numpy as np
import pytest

from pm7_rs import native
from pm7_rs.constants import ANGSTROM_TO_BOHR as A


@pytest.mark.parametrize(
    "numbers, distance, multiplicity",
    [([46], 0, 1), ([74], 0, 5), ([27], 0, 4), ([23, 23], 2.9, 3), ([14, 14], 2.1, 3), ([6, 6], 1.39, 1)],
)
@pytest.mark.parametrize("sampling", [{}, {"kpoints": (1, 1, 1)}])
def test_a_large_box_holds_the_free_molecule(numbers, distance, multiplicity, sampling):
    x = np.array([[0, 0, 0], [0.3, 0.4, 0.75**0.5]])[: len(numbers)] * distance * A
    free = native.single_point(numbers, x, multiplicity=multiplicity)["energy_ev"]
    boxed = native.single_point(
        numbers, x, multiplicity=multiplicity, cell=np.eye(3) * 24 * A, **sampling
    )
    assert boxed["energy_ev"] == pytest.approx(free, abs=0.02)


@pytest.mark.parametrize("element, scale", [(23, 1.0), (14, 0.8)])
def test_the_box_may_cut_the_molecule(element, scale):
    x = np.array([[0.2, 0, 0], [-0.67, 1.16, 2.175]]) * scale * A
    cell = np.eye(3) * 24 * A
    whole = native.single_point([element] * 2, x, multiplicity=3, cell=cell)["energy_ev"]
    cut = native.single_point([element] * 2, x % (24 * A), multiplicity=3, cell=cell)["energy_ev"]
    assert cut == pytest.approx(whole, abs=1e-6)
    if element == 14:  # V2 has several minima, and a box leads to another of them than no box.
        free = native.single_point([element] * 2, x, multiplicity=3)["energy_ev"]
        assert whole == pytest.approx(free, abs=0.02)


# --- hydrogen bonds of planar groups -------------------------------------------------------------

FORMAMIDE = np.array(
    [[0, 0, 0], [1.22, 0, 0], [-0.68, 1.18, 0], [-0.6, -0.93, 0], [-0.17, 2.06, 0], [-1.69, 1.18, 0]]
)
DIMER = np.vstack([FORMAMIDE, 2 * np.array([1.35, 2.05, 0]) - FORMAMIDE]) * A
FORMAMIDE_Z = [6, 8, 7, 1, 1, 1]


def _turned(points, seed):
    q = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))[0]
    return points @ (q * np.sign(np.linalg.det(q))).T


@pytest.mark.parametrize("method", ["pm7", "pm7-ts", "pm7-hh"])
def test_a_planar_hydrogen_bonded_dimer_has_the_same_modes_in_every_orientation(method):
    """The dihedral of a planar >N- is exactly 180 degrees, where `acos` has no second derivative."""
    spectra = [
        native.frequencies(FORMAMIDE_Z * 2, _turned(DIMER, seed), method=method)["frequencies_cm"]
        for seed in range(4)
    ]
    assert np.abs(spectra).max() < 5000
    assert np.ptp(spectra, axis=0).max() < 0.01


def test_a_flat_dimer_feels_no_force_out_of_its_plane():
    """The two sides of the plane have different slopes: the force is their mean, like a central difference."""
    z = FORMAMIDE_Z * 2
    gradient = native.gradient(z, DIMER)["gradient_hartree_per_bohr"]
    assert np.abs(gradient[:, 2]).max() < 1e-9
    for atom, axis in ((2, 2), (4, 0), (4, 2), (7, 1)):
        d = np.zeros_like(DIMER)
        d[atom, axis] = 5e-4
        up, down = (native.single_point(z, DIMER + s * d)["energy_hartree"] for s in (1, -1))
        assert gradient[atom, axis] == pytest.approx((up - down) / 1e-3, abs=2e-6)


def test_the_hessian_of_a_cis_planar_hydrogen_bond_is_the_derivative_of_the_force():
    z = [6, 8, 1, 1, 8, 1, 1]
    x = np.array([[0, 0, 0], [1.21, 0, 0], [-0.55, 0.94, 0], [-0.55, -0.94, 0], [2.6, 1.9, 0], [1.95, 1.2, 0], [3.45, 1.45, 0]]) * A
    hessian = native.hessian(z, x)["hessian_hartree_per_bohr2"]
    h = 1e-3
    for k in (2, 5, 14, 17):
        d = np.zeros(21)
        d[k] = h
        d = d.reshape(-1, 3)
        up, down = (native.gradient(z, x + s * d)["gradient_hartree_per_bohr"].ravel() for s in (1, -1))
        assert np.abs((up - down) / (2 * h) - hessian[k]).max() < 2e-5


# --- lower solutions on a k mesh -----------------------------------------------------------------


def _rutile():
    a, c, u = 4.59, 2.96, 0.305
    cell = np.diag([a, a, c]) * A
    frac = [[0, 0, 0], [0.5, 0.5, 0.5], [u, u, 0], [-u, -u, 0], [0.5 + u, 0.5 - u, 0.5], [0.5 - u, 0.5 + u, 0.5]]
    return [22, 22, 8, 8, 8, 8], np.array(frac) @ cell, cell


def _cell_of(name):
    if name == "rutile":
        return (*_rutile(), (2, 2, 2))
    if name == "strontium titanate":
        cell = np.eye(3) * 3.905 * A
        frac = [[0, 0, 0], [0.5, 0.5, 0.5], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]]
        return [38, 22, 8, 8, 8], np.array(frac) @ cell, cell, (3, 3, 3)
    a, c, u, z = {
        "gallium nitride": (3.19, 5.19, 0.375, [31, 31, 7, 7]),
        "magnesium": (3.21, 5.21, 0, [12, 12]),
    }[name]
    cell = np.array([[a, 0, 0], [-a / 2, a * 3**0.5 / 2, 0], [0, 0, c]]) * A
    frac = [[1 / 3, 2 / 3, 0], [2 / 3, 1 / 3, 0.5]]
    if len(z) == 4:
        frac += [[1 / 3, 2 / 3, u], [2 / 3, 1 / 3, 0.5 + u]]
    return z, np.array(frac) @ cell, cell, (4, 4, 2) if name == "magnesium" else (3, 3, 3)


@pytest.mark.parametrize("name", ["rutile", "strontium titanate", "gallium nitride", "magnesium"])
def test_a_closed_shell_without_smearing_is_not_above_a_smeared_run_of_whole_occupations(name):
    """The filling can go wrong on the way with the same number of electrons at every k point."""
    z, x, cell, mesh = _cell_of(name)
    plain = native.single_point(z, x, cell=cell, kpoints=mesh)
    narrow = native.single_point(z, x, cell=cell, kpoints=mesh, smearing={"kind": "fermi", "width_ev": 0.1})
    assert abs(narrow["entropy_ev"]) < 1e-6
    assert plain["energy_ev"] < narrow["energy_ev"] + 1e-5


@pytest.mark.parametrize("z, r", [(14, 2.2), (24, 1.9)])
def test_a_closed_shell_dimer_in_a_box_has_the_energy_of_the_molecule_on_a_mesh(z, r):
    x = np.array([[0, 0, 0], [r, 0, 0]]) * A
    alone = native.single_point([z, z], x)["energy_ev"]
    boxed = native.single_point([z, z], x, cell=np.eye(3) * 22 * A, kpoints=(2, 1, 1))["energy_ev"]
    assert boxed < alone + 0.05


def test_a_smeared_solution_above_an_insulator_is_announced(capfd, monkeypatch):
    monkeypatch.delenv("PM7_QUIET", raising=False)
    cell = np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]]) * 3.567 / 2 * A
    x = np.array([[0.08121727, -0.03058782, -0.02640859], [0.83810157, 0.93502038, 0.77667307]]) * A
    native.single_point([6, 6], x, cell=cell, kpoints=(2, 2, 2), smearing={"kind": "fermi", "width_ev": 0.4})
    assert "eV lower" in capfd.readouterr().err


# --- a field on an insulator that has a smearing -------------------------------------------------


def test_a_smearing_does_not_change_the_polarizability_of_an_insulator():
    cell = np.array([[0, 2.02, 2.02], [2.02, 0, 2.02], [2.02, 2.02, 0]]) * A
    x = np.array([[0, 0, 0], [2.02, 0.03, 0]]) * A
    plain, smeared = (
        native.polarizability([3, 9], x, cell=cell, kpoints=(2, 2, 2), smearing=s)["polarizability"]
        for s in (None, {"kind": "fermi", "width_ev": 0.3})
    )
    assert np.abs(plain - smeared).max() < 1e-3


def test_an_insulator_with_a_wide_smearing_is_not_called_a_metal():
    cell = np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]]) * 3.567 / 2 * A
    x = np.array([[0, 0, 0], [3.567 / 4] * 3]) * A
    out = native.born_charges([6, 6], x, cell, kpoints=(3, 3, 3), smearing=("fermi", 0.4 / 27.2114))
    assert out["dielectric"][0][0] > 1


# --- molecules -----------------------------------------------------------------------------------


@pytest.mark.parametrize("oh, reference", [((0.97, 0.971), 141.0406), ((0.971, 0.97), 141.05287)])
def test_a_protonated_silanol_has_the_heat_of_formation_of_mopac(oh, reference):
    """MOPAC corrects the angle to the hydrogen that comes last, whichever is nearer."""
    d = np.array([1.0, 0, 0])
    si = 1.7 * d
    h = [
        si + 1.48 * (0.33 * d + 0.943 * (np.cos(t) * np.array([0, -1.0, 0]) + np.sin(t) * np.array([0, 0, -1.0])))
        for t in (0, 2.0944, 4.18879)
    ]
    x = np.array([[0, 0, 0], oh[0] * np.array([-0.5, 0.8660254, 0]), oh[1] * np.array([-0.2, -0.85, 0.487]), si, *h])
    out = native.single_point([8, 1, 1, 14, 1, 1, 1], x * A, charge=1.0)
    assert out["heat_of_formation_kcal"] == pytest.approx(reference, abs=2e-3)


def test_a_shallow_saddle_is_left():
    """F2, triplet, 3.09 A: 0.005 kcal/mol above the minimum, which is MOPAC's 37.70352."""
    x = np.array([[0.01311898, -0.13598614, 1.49487222], [0.00242334, -0.08513132, -1.59213915]]) * A
    out = native.scf_stability([9, 9], x, multiplicity=3)
    assert out["heat_of_formation_kcal"] == pytest.approx(37.70352, abs=2e-4)
    assert not out["unstable"]


def test_frequencies_away_from_a_stationary_point_say_so(capfd, monkeypatch):
    monkeypatch.delenv("PM7_QUIET", raising=False)
    z, x = [8, 1, 1], np.array([[0, 0, 0], [0.99, 0, 0], [-0.25, 0.95, 0]]) * A
    native.frequencies(z, x)
    assert "not a stationary point" in capfd.readouterr().err
    native.frequencies(z, native.optimize(z, x)["positions_bohr"])
    assert capfd.readouterr().err == ""


ALUMINIUM_CHLORIDE = [
    [-0.004357089, 0.053944645, 0.027731762],
    [-0.104027694, 2.190521950, 0.079185896],
    [1.814056472, -1.070407148, 0.076957299],
    [-1.858048291, -0.991747435, 0.098270895],
]


def test_optimize_says_when_a_new_calculation_ends_higher(capfd, monkeypatch):
    monkeypatch.delenv("PM7_QUIET", raising=False)
    x = np.array(ALUMINIUM_CHLORIDE) * A
    out = native.optimize([13, 17, 17, 17], x, multiplicity=3)
    fresh = native.single_point([13, 17, 17, 17], out["positions_bohr"], multiplicity=3)
    higher = fresh["heat_of_formation_kcal"] > out["heat_of_formation_kcal"] + 0.1
    assert higher == ("ends" in capfd.readouterr().err)
    assert higher, "the case no longer shows it: find another"


# --- sizes that do not fit -----------------------------------------------------------------------


@pytest.mark.parametrize("mesh", [(10**6,) * 3, (2**22,) * 3, (250, 250, 250)])
def test_a_k_mesh_that_fits_nowhere_is_an_error(mesh):
    cell = np.array([[0, 1.8, 1.8], [1.8, 0, 1.8], [1.8, 1.8, 0]]) * A
    with pytest.raises(ValueError, match="k mesh"):
        native.single_point([5, 7], np.array([[0, 0, 0], [0.9] * 3]) * A, cell=cell, kpoints=mesh)


@pytest.mark.filterwarnings("ignore")
def test_a_cell_with_too_many_images_is_an_error():
    with pytest.raises(ValueError, match="too many images"):
        native.single_point([6], [[0, 0, 0]], cell=np.eye(3) * 0.01, pbc=True)


# --- the Python surface --------------------------------------------------------------------------


def test_vibrations_names_the_flag_of_what_was_not_asked_for():
    z, x = [8, 1, 1], np.array([[0, 0, 0], [0.96, 0, 0], [-0.25, 0.93, 0]]) * A
    with pytest.raises(AttributeError, match="hessian=True"):
        native.Vibrations(z, x, hessian=False).hessian_hartree_per_bohr2
    with pytest.raises(AttributeError, match="frequencies=True"):
        native.Vibrations(z, x, frequencies=False).frequencies_cm
    with pytest.raises(ValueError, match="step"):
        native.vibrations(z, x, step=float("nan"))


def test_the_effective_charges_of_a_layer_in_a_field_are_the_derivatives_of_its_dipole():
    from ase import Atoms

    from pm7_rs.ase import PM7

    z = [5, 7]
    x = np.array([[0, 0, 0], [1.252, 0.7229, 0.05]]) * A
    cell = np.array([[2.504, 0, 0], [1.252, 2.1685, 0], [0, 0, 20]]) * A
    kw = dict(pbc=(True, True, False), kpoints=(2, 2, 1))
    field = (0, 0, 0.01)
    born = native.born_charges(z, x, cell, field=field, **kw)["born_charges"]
    assert abs(born[0][2][2] - native.born_charges(z, x, cell, **kw)["born_charges"][0][2][2]) > 0.01
    h = 1e-3
    force = [
        native.gradient(z, x, cell=cell, field=(0, 0, 0.01 + s * h), **kw)["gradient_hartree_per_bohr"][0][2]
        for s in (1, -1)
    ]
    assert born[0][2][2] == pytest.approx((force[0] - force[1]) / (2 * h), abs=1e-4)
    atoms = Atoms(z, x / A, cell=cell / A, pbc=(True, True, False))
    atoms.calc = PM7(kpts=(2, 2, 1), field=np.array(field) * 51.42206747632590)
    assert np.allclose(atoms.calc.get_born_charges(atoms)["born_charges"], born, atol=1e-6)


def test_a_flat_chain_of_formamide_has_the_same_modes_in_every_orientation():
    cell = np.array([[4.75, -0.1, 0], [0, 20, 0], [0, 0, 20]]) * A
    spectra = []
    for seed in range(4):
        both = _turned(np.vstack([FORMAMIDE * A, cell]), seed)
        spectra.append(
            native.frequencies(FORMAMIDE_Z, both[:6], cell=both[6:], pbc=(True, False, False))["frequencies_cm"]
        )
    assert np.abs(spectra).max() < 5000
    assert np.ptp(spectra, axis=0).max() < 0.05


def test_a_response_with_an_almost_flat_direction_is_solved():
    from ase.build import molecule

    atoms = molecule("CS2")
    atoms.rattle(0.05, seed=3)
    x = atoms.positions * A
    with pytest.raises(Exception, match="CPHF"):
        native.hessian(atoms.numbers, x, charge=1, multiplicity=2, cphf_max_iterations=5)
    hessian = native.hessian(atoms.numbers, x, charge=1, multiplicity=2)["hessian_hartree_per_bohr2"]
    h = 1e-4
    x[0, 1] += h
    forward = native.gradient(atoms.numbers, x, 1, 2)["gradient_hartree_per_bohr"]
    x[0, 1] -= 2 * h
    backward = native.gradient(atoms.numbers, x, 1, 2)["gradient_hartree_per_bohr"]
    assert np.allclose(hessian[1], (forward - backward).ravel() / (2 * h), atol=2e-4)


@pytest.mark.parametrize("width", [0.0, 9e-7, -0.1, float("nan"), float("inf")])
def test_a_smearing_has_a_width(width):
    cell = np.eye(3) * 12.0
    with pytest.raises(ValueError, match="smearing"):
        native.single_point([9, 9], [[0, 0, 0], [2.7, 0, 0]], cell=cell, smearing={"kind": "fermi", "width_ev": width})
    native.single_point([9, 9], [[0, 0, 0], [2.7, 0, 0]], cell=cell, smearing={"kind": "fermi", "width_ev": 1e-6})


def test_a_negative_count_is_a_bad_value():
    with pytest.raises(ValueError):
        native.single_point([1, 1], [[0, 0, 0], [1.4, 0, 0]], max_scf=-1)


def test_a_buffer_that_reads_like_angstrom_is_noticed():
    x = [[0, 0, 0], [1.4, 0, 0], [8, 0, 0], [9.4, 0, 0]]
    with pytest.warns(UserWarning, match="buffer"):
        native.divide_and_conquer([1] * 4, x, buffer=8.0)


@pytest.mark.parametrize("setting", [{"cphf_max_iterations": 50}, {"dipole_origin": "mass"}])
def test_divide_and_conquer_refuses_a_setting_it_does_not_read(setting):
    with pytest.raises((ValueError, TypeError)):
        native.divide_and_conquer([1, 1], [[0, 0, 0], [1.4, 0, 0]], buffer=20.0, **setting)


def test_a_second_structure_in_a_file_is_named_and_not_read(tmp_path):
    import subprocess
    import sys

    path = tmp_path / "two.xyz"
    one = "2\n\nH 0 0 0\nH 0 0 0.74\n"
    path.write_text(one)
    call = [sys.executable, "-m", "pm7_rs", "energy", str(path)]
    first = subprocess.run(call, capture_output=True, text=True)
    path.write_text(one + "2\n\nH 0 0 0\nH 0 0 0.90\n")
    both = subprocess.run(call, capture_output=True, text=True)
    assert "first structure" not in first.stderr
    assert "first structure" in both.stderr
    assert first.stdout == both.stdout and first.returncode == both.returncode == 0
