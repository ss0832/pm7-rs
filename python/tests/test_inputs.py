# SPDX-License-Identifier: GPL-3.0-or-later
"""Every entry point of ``pm7_rs.native`` at the edge of its domain and outside it.

A bad argument has to be a ``ValueError`` or ``TypeError``: not a number, not a crash of the extension, not a
wait without end. The expected outcomes come from the documentation of each argument, not from a run.
"""

import inspect
import math
import warnings

import numpy as np
import pytest

from pm7_rs import native
from pm7_rs.constants import ANGSTROM_TO_BOHR as A

WATER = ([8, 1, 1], np.array([[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]]) * A)
CHAIN = ([3, 1], np.array([[0, 0, 0], [1.7, 0, 0]]) * A)
LINE = np.diag([3.6, 15.0, 15.0]) * A
ALONG = dict(cell=LINE, pbc=(True, False, False))
SALT = ([3, 1], np.array([[0, 0, 0], [2.04, 0, 0]]) * A)
CUBE = np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]]) * 2.04 * A

#: How each entry point is called when nothing is wrong: (atoms, further arguments).
CALLS = {
    "single_point": (WATER, {}),
    "gradient": (WATER, {}),
    "forces": (WATER, {}),
    "stress": (CHAIN, ALONG),
    "optimize": (WATER, dict(max_iter=2)),
    "frequencies": (WATER, {}),
    "hessian": (WATER, {}),
    "phonons": (CHAIN, dict(ALONG, qpoints=[[0, 0, 0]], supercell=(2, 1, 1))),
    "band_structure": (CHAIN, dict(ALONG, kpath=[[0, 0, 0]], kpoints=(2, 1, 1))),
    "divide_and_conquer": (WATER, {}),
    "orbitals": (WATER, {}),
    "scf_stability": (WATER, {}),
    "vibrations": (WATER, {}),
    "dfpt": (CHAIN, dict(ALONG, qpoints=[[0, 0, 0]], kpoints=(2, 1, 1))),
    "born_charges": (CHAIN, dict(ALONG, kpoints=(2, 1, 1))),
    "dielectric_with_extent": (CHAIN, dict(ALONG, wire_cross_section=30.0)),
    "finite_field": (SALT, dict(cell=CUBE, field=(1e-4, 0, 0), divisions=(3, 3, 3))),
    "berry_polarization": (SALT, dict(cell=CUBE, kpoints=(2, 2, 2), strings=4)),
    "static_dielectric": (SALT, dict(cell=CUBE, kpoints=(2, 2, 2))),
    "dielectric_origin_sensitivity": (CHAIN, dict(ALONG, offset=(0.1, 0, 0))),
    "polarizability": (CHAIN, dict(ALONG, kpoints=(2, 1, 1))),
    "molden": (WATER, {}),
}


def _call(name, numbers=None, positions=None, **changes):
    (z, x), extra = CALLS[name]
    numbers, positions = z if numbers is None else numbers, x if positions is None else positions
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return getattr(native, name)(numbers, positions, **{**extra, **changes})


def _takes(name, argument):
    return argument in inspect.signature(getattr(native, name)).parameters


def test_every_entry_point_is_here():
    assert set(CALLS) == set(native.__all__) - {"Vibrations"}


@pytest.mark.parametrize("name", CALLS)
def test_the_ordinary_call_works(name):
    assert _call(name) is not None


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize("name", CALLS)
def test_a_coordinate_that_is_no_number(name, bad):
    x = CALLS[name][0][1].copy()
    x[1, 2] = bad
    with pytest.raises((ValueError, TypeError)):
        _call(name, positions=x)


@pytest.mark.parametrize("bad", [math.nan, math.inf, 0.0])
@pytest.mark.parametrize("name", [n for n in CALLS if "cell" in CALLS[n][1]])
def test_a_lattice_vector_that_is_none(name, bad):
    cell = np.array(CALLS[name][1]["cell"], dtype=float)
    cell[0] = bad
    with pytest.raises((ValueError, TypeError)):
        _call(name, cell=cell)


ATOMS = {
    "none": ([], np.zeros((0, 3))),
    "one coordinate short": ([8, 1, 1], np.zeros((2, 3))),
    "two coordinates each": ([8, 1], np.array([[0, 0], [1.8, 0]])),
    "on top of each other": ([8, 1, 1], np.array([[0, 0, 0], [1.8, 0, 0], [1.8, 0, 0]])),
    "atomic number zero": ([0, 1], np.array([[0, 0, 0], [1.8, 0, 0]])),
    "atomic number 200": ([200, 1], np.array([[0, 0, 0], [3.8, 0, 0]])),
    "an element without parameters": ([84, 1], np.array([[0, 0, 0], [3.8, 0, 0]])),
    "half an element": ([8.5, 1], np.array([[0, 0, 0], [1.8, 0, 0]])),
}


@pytest.mark.parametrize("which", ATOMS)
@pytest.mark.parametrize("name", CALLS)
def test_atoms_that_are_none(name, which):
    numbers, positions = ATOMS[which]
    with pytest.raises((ValueError, TypeError)):
        _call(name, numbers=numbers, positions=positions)


SETTINGS = [
    ("charge", math.nan),
    ("charge", math.inf),
    ("charge", 0.5),
    ("charge", 100.0),
    ("charge", -100.0),
    ("multiplicity", 0),
    ("multiplicity", -1),
    ("multiplicity", 2),
    ("multiplicity", 99),
    ("multiplicity", 1.5),
    ("method", "pm3"),
    ("method", ""),
    ("reference", "rohf"),
    ("scf_tolerance", math.nan),
    ("scf_tolerance", 0.0),
    ("scf_tolerance", -1e-6),
    ("max_scf", 0),
    ("max_scf", -1),
    ("cphf_max_iterations", 0),
    ("cphf_max_iterations", -5),
    ("stability", "maybe"),
    ("pbc_mode", "minimum image"),
    ("exchange_cutoff", (5.0, 4.0)),
    ("exchange_cutoff", (math.nan, 9.0)),
    ("kpoints", (0, 1, 1)),
    ("kpoints", (-2, 1, 1)),
    ("kpoints", (2, 2)),
    ("kpoints", (1.5, 1, 1)),
    ("kpoint_shift", (0.25, 0, 0)),
    ("kpoint_shift", (math.nan, 0, 0)),
    ("smearing", ("fermi", 0.0)),
    ("smearing", ("fermi", -0.01)),
    ("smearing", ("fermi", math.nan)),
    ("smearing", ("fermi", 1e-12)),
    ("smearing", ("bose", 0.01)),
    ("smearing", {"kind": "mp", "width_ev": 0.1, "order": -1}),
    ("field", (math.nan, 0, 0)),
    ("field", (0.01, 0)),
    ("field", (math.inf, 0, 0)),
    ("dipole_origin", "nowhere"),
    ("projection", "half"),
    ("gtol", 0.0),
    ("gtol", math.nan),
    ("max_iter", -1),
    ("stability_every", -1),
    ("buffer", 0.0),
    ("buffer", -1.0),
    ("buffer", math.nan),
    ("core_size", 0),
    ("qpoints", [[math.nan, 0, 0]]),
    ("qpoints", [[0, 0]]),
    ("kpath", [[math.inf, 0, 0]]),
    ("supercell", (0, 1, 1)),
    ("supercell", (2, 1)),
    ("supercell", (100_000, 1, 1)),
    ("supercell", (5_000_000_000, 1, 1)),
    ("dfpt_tolerance", 0.0),
    ("dfpt_tolerance", math.nan),
    ("dfpt_max_iterations", 0),
    ("dfpt_mixing", 0.0),
    ("dfpt_mixing", math.nan),
    ("long_range", "sometimes"),
    ("lo_to_direction", (0, 0, 0)),
    ("lo_to_direction", (1, 0)),
    ("lo_to_direction", (math.nan, 0, 1)),
    ("wire_cross_section", 0.0),
    ("wire_cross_section", -3.0),
    ("wire_cross_section", math.nan),
    ("strings", 0),
    ("strings", -4),
    ("divisions", (0, 2, 2)),
    ("divisions", (100_000, 100_000, 100_000)),
    ("strings", 10**10),
    ("field_tolerance", 0.0),
    ("field_tolerance", math.nan),
    ("field_max_iterations", 0),
    ("field_mixing", 0.0),
    ("field_mixing", math.nan),
    ("offset", (math.nan, 0, 0)),
    ("offset", (0.1, 0)),
    ("step", math.nan),
    ("basis", "gaussian"),
]


@pytest.mark.parametrize(
    "name, argument, value",
    [
        pytest.param(name, argument, value, id=f"{name}-{argument}-{value}")
        for argument, value in SETTINGS
        for name in CALLS
        if _takes(name, argument)
    ],
)
def test_a_setting_outside_its_domain(name, argument, value):
    with pytest.raises((ValueError, TypeError)):
        _call(name, **{argument: value})


# --- on the edge, and still inside --------------------------------------------------------------


def test_no_wavevector_is_no_answer_and_no_error():
    for name, argument, key in (
        ("phonons", "qpoints", "frequencies_cm"),
        ("dfpt", "qpoints", "frequencies_cm"),
        ("band_structure", "kpath", "energies_ev"),
    ):
        assert len(_call(name, **{argument: []})[key]) == 0


def test_the_smallest_systems():
    """H+ and He2+ have a core and no electron, He a full shell, H one electron in one orbital."""
    bare = native.single_point([1], [[0, 0, 0]], charge=1.0)
    # The heat of formation of H+ is an input of PM7: 367.171 kcal/mol, from the experimental value.
    assert bare["energy_ev"] == 0.0
    atom = native.single_point([1], [[0, 0, 0]], multiplicity=2)
    assert atom["heat_of_formation_kcal"] == pytest.approx(52.102, abs=1e-9)  # EHEAT of hydrogen
    assert np.abs(native.gradient([2], [[0, 0, 0]])["gradient_hartree_per_bohr"]).max() == 0.0
    assert native.frequencies([1], [[0, 0, 0]], multiplicity=2)["frequencies_cm"].size == 0
    assert native.optimize([1], [[0, 0, 0]], multiplicity=2)["converged"]


@pytest.mark.parametrize("copies", [1, 7, 1000])
def test_an_atom_written_in_another_cell_is_the_same_atom(copies):
    (z, x), extra = SALT, dict(cell=CUBE, kpoints=(2, 2, 2))
    moved = x.copy()
    moved[1] += copies * CUBE[0] - copies * CUBE[2]
    here, there = (native.gradient(z, p, **extra) for p in (x, moved))
    assert there["energy_ev"] == pytest.approx(here["energy_ev"], abs=1e-8)
    assert np.abs(there["gradient_hartree_per_bohr"] - here["gradient_hartree_per_bohr"]).max() < 1e-8


def test_the_closest_two_atoms_can_be():
    """0.05 A is where a geometry stops being one."""
    for r, accepted in ((0.0499, False), (0.0501, True)):
        x = np.array([[0, 0, 0], [0, 0, r]]) * A
        if accepted:
            assert math.isfinite(_call("single_point", [1, 1], x)["energy_ev"])
        else:
            with pytest.raises(ValueError):
                _call("single_point", [1, 1], x)


def test_atoms_far_apart_are_atoms():
    x = np.array([[0, 0, 0], [0, 0, 1e5]])
    pair = native.gradient([1, 1], x, multiplicity=3)
    alone = native.single_point([1], [[0, 0, 0]], multiplicity=2)["energy_ev"]
    assert pair["energy_ev"] == pytest.approx(2 * alone, abs=1e-6)
    assert np.abs(pair["gradient_hartree_per_bohr"]).max() < 1e-9


def test_the_smallest_smearing_and_the_whole_shell():
    """1e-6 eV is accepted and changes nothing in a cell with a gap; 5 eV empties no orbital that is alone."""
    extra = dict(cell=CUBE, kpoints=(2, 2, 2))
    plain = native.single_point(*SALT, **extra)["energy_ev"]
    narrow = native.single_point(*SALT, smearing={"kind": "fermi", "width_ev": 1e-6}, **extra)
    assert narrow["energy_ev"] == pytest.approx(plain, abs=1e-7)
    assert abs(narrow["entropy_ev"]) < 1e-12
    atom = dict(cell=np.eye(3) * 15 * A, multiplicity=2, kpoints=(1, 1, 1))
    wide = native.single_point([1], [[0, 0, 0]], smearing={"kind": "fermi", "width_ev": 5.0}, **atom)
    assert wide["entropy_ev"] == 0.0


@pytest.mark.parametrize("scale", [1e-6, 1e6])
def test_a_direction_has_no_length(scale):
    kw = dict(kpoints=(2, 2, 2))
    one, other = (
        native.born_charges(*SALT, CUBE, lo_to_direction=(0, 0, s), **kw)["lo_to_force_constants_hartree_per_bohr2"]
        for s in (1.0, scale)
    )
    assert np.allclose(one, other, rtol=1e-10, atol=1e-14)


def test_the_arguments_are_left_alone():
    z, x = np.array(SALT[0]), SALT[1].copy()
    cell, field = CUBE.copy(), np.array([0.0, 0, 0])
    before = [v.copy() for v in (z, x, cell, field)]
    native.gradient(z, x, cell=cell, kpoints=(2, 2, 2))
    native.single_point(z, x, field=field)
    assert all(np.array_equal(a, b) for a, b in zip(before, (z, x, cell, field)))
