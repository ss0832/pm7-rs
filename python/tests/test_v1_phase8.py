# SPDX-License-Identifier: GPL-3.0-or-later
"""Regressions fixed for 1.0.0: orientation, wavevectors between the points of the mesh, saddles, metals, fields."""

import os
import subprocess
import sys

import numpy as np
import pytest

from pm7_rs import native
from pm7_rs.constants import ANGSTROM_TO_BOHR as A

FCC = np.array([[0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]])


def turn(axis, angle):
    """The matrix that turns by `angle` about a Cartesian axis, or a general one about all three."""
    if axis == "any":
        return turn("x", 0.4) @ turn("y", 0.5) @ turn("z", 0.6)
    i, j = {"x": (1, 2), "y": (2, 0), "z": (0, 1)}[axis]
    out = np.eye(3)
    out[i, i] = out[j, j] = np.cos(angle)
    out[i, j], out[j, i] = -np.sin(angle), np.sin(angle)
    return out


# --- a molecule is the same whichever way it is turned ------------------------------------------

# The first two atoms are 1.21 Å apart along z: the axis of the hydrogen bond's dihedral.
FORMALDEHYDE_WATER = (
    [8, 6, 1, 1, 8, 1, 1],
    [[0, 0, 0], [0, 0, -1.21], [0, 0.94, -1.79], [0, -0.94, -1.79], [2.35, 1.45, 0.75], [1.55, 0.95, 0.50], [2.9, 1.35, -0.02]],
)
SULFUR_DIOXIDE = ([16, 8, 8], [[0, 0, 0], [0, 0, 1.45], [1.25, 0, -0.75]])
MOLECULES = {"formaldehyde-water": FORMALDEHYDE_WATER, "sulfur dioxide": SULFUR_DIOXIDE}
TO_AXES = {"z": np.eye(3), "-z": turn("x", np.pi), "x": turn("y", np.pi / 2), "-x": turn("y", -np.pi / 2), "y": turn("x", -np.pi / 2)}
TILTS = [0.0, 1e-9, 1e-7, 1e-6, 1e-5, 1e-3]


@pytest.mark.parametrize("method", ["pm7", "pm7-ts", "pm7-hh", "pm7-minus"])
@pytest.mark.parametrize("molecule", MOLECULES)
def test_forces_and_curvature_turn_with_the_molecule(molecule, method):
    z, x = MOLECULES[molecule]
    x = np.array(x) * A

    def solve(r):
        y = x @ r.T
        gradient = native.gradient(z, y, method=method, scf_tolerance=1e-10)["gradient_hartree_per_bohr"]
        hessian = native.hessian(z, y, method=method, scf_tolerance=1e-10)["hessian_hartree_per_bohr2"]
        return gradient @ r, np.linalg.eigvalsh(hessian)

    gradient, curvature = solve(turn("any", 0))
    for axis in TO_AXES.values():
        for tilt in TILTS:
            g, h = solve(turn("x", tilt) @ turn("y", tilt) @ axis)
            assert np.abs(g - gradient).max() < 2e-8
            assert np.abs(h - curvature).max() < 1e-6


def test_the_force_on_a_hydrogen_bond_along_an_axis_is_the_slope_of_the_energy():
    z, x = FORMALDEHYDE_WATER
    x = np.array(x) * A
    gradient = native.gradient(z, x, scf_tolerance=1e-10)["gradient_hartree_per_bohr"]
    h = 2e-4
    for atom in (0, 1):
        ends = []
        for sign in (1, -1):
            moved = x.copy()
            moved[atom, 0] += sign * h
            ends.append(native.single_point(z, moved, scf_tolerance=1e-10)["energy_hartree"])
        assert gradient[atom, 0] == pytest.approx((ends[0] - ends[1]) / (2 * h), abs=1e-6)


def test_the_curvature_of_a_straight_hydrogen_bond_is_that_of_the_model_and_not_of_rounding():
    """A layer of water whose O–H···O are straight, H on the axis of the dihedral."""
    z, x, cell = [8, 1, 1], np.array([[0, 0, 0], [0.95, 0, 0], [-0.2, 0.9, 0.2]]) * A, np.diag([2.9, 4.5, 0]) * A
    found = []
    for r in (np.eye(3), turn("any", 0), turn("x", 1e-7), turn("y", 1e-6)):
        out = native.dfpt(z, x @ r.T, cell @ r.T, [[0, 0, 0]], pbc=(True, True, False), kpoints=(2, 2, 1), scf_tolerance=1e-10)
        found.append(out["frequencies_cm"][0])
    assert np.abs(found).max() < 6000
    assert np.ptp(found, axis=0).max() < 0.5


# --- neighbours equally far from the hydrogen ---------------------------------------------------


def ammonia_dimer():
    """An NH3 whose first hydrogen gives a bent hydrogen bond, in the mirror plane between the other two, which are equally far."""
    donor = np.array([[0, 0, 0], [0.94, 0, -0.37], [-0.47, 0.81, -0.37], [-0.47, -0.81, -0.37]])
    acceptor = donor @ turn("any", 0).T + np.array([2.95, 0, -0.75])
    return [7, 1, 1, 1] * 2, np.vstack([donor, acceptor]) * A


def test_the_force_does_not_depend_on_the_order_of_two_equally_far_neighbours():
    z, x = ammonia_dimer()
    first = native.forces(z, x, scf_tolerance=1e-10)["forces_hartree_per_bohr"]
    order = [0, 1, 3, 2, 4, 5, 6, 7]
    second = native.forces(z, x[order], scf_tolerance=1e-10)["forces_hartree_per_bohr"]
    assert np.abs(second - first[order]).max() < 1e-8


def test_solid_ammonia_has_the_forces_of_its_symmetry():
    a, n, h = 5.1305, np.array([0.2107] * 3), np.array([0.3689, 0.2671, 0.1159])
    images = [
        lambda v: v,
        lambda v: np.array([0.5 - v[0], -v[1], 0.5 + v[2]]),
        lambda v: np.array([-v[0], 0.5 + v[1], 0.5 - v[2]]),
        lambda v: np.array([0.5 + v[0], 0.5 - v[1], -v[2]]),
    ]
    x = np.array([f(p) for f in images for p in (n, h, np.roll(h, 1), np.roll(h, 2))]) * a * A
    settings = dict(cell=np.eye(3) * a * A, scf_tolerance=1e-10)
    force = native.forces([7, 1, 1, 1] * 4, x, **settings)["forces_hartree_per_bohr"][0]
    stress = np.array(native.stress([7, 1, 1, 1] * 4, x, **settings)["stress"])
    assert np.ptp(force) < 1e-7
    assert np.abs(stress - np.eye(3) * stress[0, 0]).max() < 1e-9


# --- layers and chains in any orientation -------------------------------------------------------


@pytest.mark.parametrize("vectors, pbc, mesh", [
    ([[4, 0, 0], [0, 4, 0], [0, 0, 0]], (True, True, False), (2, 2, 1)),
    ([[4, 0, 0], [0, 0, 0], [0, 0, 0]], (True, False, False), (2, 1, 1)),
])
def test_the_dipole_across_a_layer_or_chain_turns_with_it(vectors, pbc, mesh):
    z, x, cell = [9, 1], np.array([[0, 0, 0], [0, 0.2, 0.93]]) * A, np.array(vectors) * A
    upright = native.single_point(z, x, cell=cell, pbc=pbc, kpoints=mesh)["dipole_e_bohr"]
    assert abs(upright[2]) > 0.3
    for r in (turn("y", 1e-9), turn("y", 0.35), turn("any", 0), turn("y", np.pi / 2)):
        turned = native.single_point(z, x @ r.T, cell=cell @ r.T, pbc=pbc, kpoints=mesh)["dipole_e_bohr"]
        assert np.abs(turned @ r - upright).max() < 1e-6


# --- phonons at any wavevector ------------------------------------------------------------------

DIAMOND = ([6, 6], np.array([[0, 0, 0], [0.25] * 3]) * 3.567 * A, FCC * 3.567 * A, (3, 3, 3), None)
LITHIUM_FLUORIDE = ([3, 9], np.array([[0, 0, 0], [0.5] * 3]) * 4.03 * A, FCC * 4.03 * A, (3, 3, 3), None)
BORON_NITRIDE = (
    [5, 7], np.array([[0, 0, 0], [0, 1.45, 0]]) * A, np.array([[2.51, 0, 0], [1.255, 2.174, 0], [0, 0, 0]]) * A, (3, 3, 1), None,
)
SODIUM = ([11], np.zeros((1, 3)), np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1]]) * 0.5 * 4.2 * A, (3, 3, 3), dict(multiplicity=2, smearing=("fermi", 0.01)))


def frequencies(crystal, q, mesh=None):
    z, x, cell, own, settings = crystal
    dim = 3 if np.linalg.norm(cell[2]) > 0 else 2
    out = native.dfpt(z, x, cell, [q], pbc=tuple(k < dim for k in range(3)), kpoints=mesh or own, scf_tolerance=1e-9, **(settings or {}))
    return np.array(out["frequencies_cm"][0])


@pytest.mark.parametrize("crystal", [DIAMOND, LITHIUM_FLUORIDE, BORON_NITRIDE, SODIUM], ids=["C", "LiF", "BN", "Na"])
def test_a_third_typed_with_three_digits_is_nearly_a_third(crystal):
    exact = frequencies(crystal, [1 / 3, 0, 0])
    for digits, tolerance in ((10, 1e-4), (8, 1e-3), (6, 0.01), (4, 0.3), (3, 2.5)):
        assert np.abs(frequencies(crystal, [round(1 / 3, digits), 0, 0]) - exact).max() < tolerance


def test_a_wavevector_between_the_points_of_a_coarse_mesh_agrees_with_a_finer_one():
    fine = frequencies(DIAMOND, [0.3, 0, 0], (6, 6, 6))
    assert np.abs(frequencies(DIAMOND, [0.3, 0, 0], (3, 3, 3)) - fine).max() < 15


def test_a_long_wave_is_answered_on_a_coarse_mesh():
    """Diamond at q = 1/160 on 3x3x3: three sound waves, whose frequencies are proportional to q."""
    long, longer = frequencies(DIAMOND, [1 / 160, 0, 0])[:3], frequencies(DIAMOND, [1 / 320, 0, 0])[:3]
    assert (longer > 0).all() and long[2] < 30
    assert long / longer == pytest.approx(2, abs=0.01)


def test_a_third_typed_with_six_digits_is_in_the_supercell(capfd):
    z, x, cell, _, _ = DIAMOND
    native.phonons(z, x, cell, [[0.333333, 0, 0]], supercell=(3, 1, 1))
    assert "not commensurate" not in capfd.readouterr().err


# --- which solution -----------------------------------------------------------------------------


@pytest.mark.parametrize("method, charge, multiplicity, z, x", [
    ("pm7-hh", -2, 3, [1, 43, 76], [[0, 0, 0], [-1.670549, -1.084465, -0.136428], [1.390826, 0.391272, -1.324962]]),
    ("pm7-ts", 1, 4, [47, 24, 25, 40], [[0, 0, 0], [0.529774, 3.453849, 0.739325], [-2.432612, 1.234139, 1.609984], [1.136835, -0.214812, -2.801118]]),
    ("pm7-hh", -2, 2, [16, 39, 48], [[0, 0, 0], [1.560663, -0.371742, 1.378548], [2.36608, 1.36195, 0.235652]]),
])
def test_a_saddle_next_to_other_soft_directions_is_left(method, charge, multiplicity, z, x):
    out = native.single_point(z, np.array(x) * A, method=method, charge=charge, multiplicity=multiplicity, stability="check")
    assert not out["stability"]["unstable"] if "stability" in out else out["scf_stable"]


@pytest.mark.parametrize("a", [3.69, 3.69009])
def test_a_metal_that_converges_slowly_keeps_the_symmetry_of_its_lattice(a):
    settings = dict(cell=FCC * a * A, kpoints=(4, 4, 4), multiplicity=2, smearing={"kind": "fermi", "width_ev": 0.2})
    out = native.stress([13], np.zeros((1, 3)), **settings)
    stress = np.array(out["stress"])
    assert np.abs(stress - np.eye(3) * stress[0, 0]).max() < 1e-7
    assert out["free_energy_ev"] == pytest.approx(-65.5639, abs=2e-3)


@pytest.mark.parametrize("z, x, a", [
    ([20, 9, 9], [[0] * 3, [0.25] * 3, [0.75] * 3], 5.46),
    ([30, 34], [[0] * 3, [0.25] * 3], 5.67),
])
def test_a_finite_field_starts_from_the_crystal_that_a_single_point_finds(z, x, a):
    x, cell = np.array(x) * a * A, FCC * a * A
    plain = native.single_point(z, x, cell=cell, kpoints=(3, 3, 3))["energy_ev"]
    assert native.finite_field(z, x, cell, (3, 3, 3), (0.0, 0.0, 0.0))["energy_ev"] == pytest.approx(plain, abs=1e-5)


# --- memory -------------------------------------------------------------------------------------


def test_an_insulator_with_a_smearing_has_the_hessian_of_one_without_and_needs_no_more_memory():
    """The perturbation solver takes 5.3 GB for this cell and the Γ-point response 0.5."""
    code = """
import resource
import numpy as np
from pm7_rs import native
a = 4.03 * 1.8897261246
fcc = np.array([[0, .5, .5], [.5, 0, .5], [.5, .5, 0]]) * a
for smearing in (None, ("gauss", 0.011, 1)):
    print(*native.phonons([3, 9], [[0] * 3, [a / 2] * 3], fcc, [[.5, 0, 0]], supercell=(2, 2, 2), smearing=smearing)["frequencies_cm"][0])
print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
"""
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    plain, smeared, peak = (np.array(line.split(), float) for line in done.stdout.splitlines())
    assert np.abs(plain - smeared).max() < 1e-2
    if sys.platform == "linux":  # in KiB there
        assert peak[0] < 1.5 * 2**20


def test_the_perturbation_solver_says_when_it_needs_more_memory_than_there_is():
    x = np.array([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])
    code = f"""
from pm7_rs import native
x = {(np.vstack([x, x + 0.5]) * 4.03 * A).tolist()}
native.dfpt([3] * 4 + [9] * 4, x, {(np.eye(3) * 4.03 * A).tolist()}, [[0, 0, 0]])
"""
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=dict(os.environ, PM7_MEM_BUDGET_MB="250"))
    assert done.returncode == 1
    assert "estimated perturbation solver memory" in done.stderr


NICKEL = dict(numbers=[28], positions=[[0, 0, 0]])


@pytest.mark.parametrize("a, mesh, width", [(3.412, 4, 0.1), (3.414, 4, 0.1), (3.52, 3, 0.03)])
def test_a_metal_whose_last_step_has_no_level_partly_filled_keeps_the_symmetry(a, mesh, width):
    """What the run did last, or a coarse mesh without a level at the Fermi energy, does not make it an insulator."""
    out = native.stress(**NICKEL, cell=FCC * a * A, kpoints=(mesh,) * 3, smearing={"kind": "fermi", "width_ev": width})
    stress = np.array(out["stress"])
    assert np.abs(stress - np.eye(3) * stress[0, 0]).max() < 1e-7


def test_the_energy_of_nickel_is_smooth_where_it_jumped_by_four_electronvolts():
    energy = [
        native.single_point(**NICKEL, cell=FCC * a * A, kpoints=(4, 4, 4), smearing={"kind": "fermi", "width_ev": 0.1})["energy_ev"]
        for a in (3.410, 3.412, 3.414, 3.416)
    ]
    assert np.abs(np.diff(energy, 2)).max() < 1e-3


@pytest.mark.parametrize("z, a", [([12, 8], 4.21), ([20, 8], 4.81)])
def test_a_polarization_whose_strings_are_half_a_turn_apart_is_an_error(z, a):
    x = np.array([[0] * 3, [a / 2] * 3]) * A
    for field in ((0, 0, 0), (0, 0, 1e-5)):
        with pytest.raises(ValueError, match="of a turn apart"):
            native.finite_field(z, x, FCC * a * A, (3, 3, 3), field, scf_tolerance=1e-9)
    with pytest.raises(ValueError, match="of a turn apart"):
        native.berry_polarization(z, x, FCC * a * A, strings=3, kpoints=(3, 3, 3))


@pytest.mark.parametrize("z, a, u", [([31, 15], 5.45, 0.25), ([3, 9], 4.03, 0.5), ([5, 7], 3.61, 0.25), ([3, 1], 4.08, 0.5)])
def test_a_polarization_that_is_defined_is_not_refused(z, a, u):
    x = np.array([[0] * 3, [a * u] * 3]) * A
    assert native.finite_field(z, x, FCC * a * A, (3, 3, 3), (0, 0, 2e-4))["converged"]


# --- the command line ---------------------------------------------------------------------------


@pytest.mark.skipif("PM7_RS_CLI" not in os.environ, reason="PM7_RS_CLI names the command-line program")
def test_both_command_lines_choose_among_the_lattice_vectors_of_the_file(tmp_path):
    path = tmp_path / "w.xyz"
    path.write_text('3\nLattice="6 0 0 0 6 0 0 0 6" pbc="F F F"\nO 0 0 0\nH 0.96 0 0\nH -0.24 0.93 0\n')

    def run(*program):
        def of(*flags):
            done = subprocess.run([*program, "energy", str(path), *flags], capture_output=True, text=True)
            energy = [line for line in done.stdout.splitlines() if "total energy" in line]
            return done.returncode, energy and float(energy[0].split()[2])
        return of("--pbc", "TTT"), of("--pbc", "FFF"), of("--dandc", "8", "--dipole-origin", "com")

    rust = run(os.environ["PM7_RS_CLI"])
    assert rust == run(sys.executable, "-m", "pm7_rs")
    assert [code for code, _ in rust] == [0, 0, 1]
    assert rust[0][1] != rust[1][1]


@pytest.mark.skipif("PM7_RS_CLI" not in os.environ, reason="PM7_RS_CLI names the command-line program")
def test_a_direction_without_a_period_may_have_a_row_of_zeros(tmp_path):
    """ASE writes a layer that way. Another key that ends in `Lattice` is not the lattice."""
    atoms = "Li 0 0 0\nH 2 2 0\n"
    path = tmp_path / "layer.xyz"
    zeros = "4 0 0 0 4 0 0 0 0"

    def energy(comment, *flags):
        path.write_text(f"2\n{comment}\n{atoms}")
        found = []
        for program in ([os.environ["PM7_RS_CLI"]], [sys.executable, "-m", "pm7_rs"]):
            done = subprocess.run([*program, "energy", str(path), *flags], capture_output=True, text=True)
            assert done.returncode == 0, done.stderr
            found += [float(line.split()[2]) for line in done.stdout.splitlines() if "total energy" in line]
        assert found[0] == pytest.approx(found[1], abs=1e-9)
        return found[0]

    whole = energy(f'Lattice="{zeros}" pbc="T T F"')
    assert energy(f'Lattice="{zeros}" pbc="T T F"', "--pbc", "TTF") == pytest.approx(whole, abs=1e-9)
    assert energy(f'Lattice="{zeros}"', "--pbc", "TTF") == pytest.approx(whole, abs=1e-9)
    assert energy("no lattice", "--cell", zeros.replace(" ", ","), "--pbc", "TTF") == pytest.approx(whole, abs=1e-9)
    named = 'Primitive_Lattice="3 0 0 0 3 0 0 0 9" Lattice="4 0 0 0 4 0 0 0 10" pbc="T T F"'
    assert energy(named, "--pbc", "TTF") == pytest.approx(whole, abs=1e-9)
