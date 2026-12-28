# SPDX-License-Identifier: GPL-3.0-or-later
"""Atomic units in and out of ``pm7_rs.native`` and the command line, Ångström and eV in ASE.

The numbers are 0.2.4's, which took Ångström and eV.
"""

import ast
import json
import warnings
from pathlib import Path

import numpy as np
import pytest

import pm7_rs
from pm7_rs import __main__ as cli
from pm7_rs import native
from pm7_rs.constants import (
    ANGSTROM_TO_BOHR,
    AU_DIPOLE_TO_DEBYE,
    BOHR_TO_ANGSTROM,
    EV_TO_HARTREE,
    HARTREE_TO_EV,
)

WATER = np.array([[0.0, 0.0, 0.1173], [0.0, 0.7572, -0.4692], [0.0, -0.7572, -0.4692]])
FCC = np.array([[0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]])
DIAMOND = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]) * 3.567
LIF = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]]) * 4.02


def water():
    return [8, 1, 1], WATER * ANGSTROM_TO_BOHR


def diamond():
    return dict(
        numbers=[6, 6],
        positions=DIAMOND * ANGSTROM_TO_BOHR,
        cell=FCC * 3.567 * ANGSTROM_TO_BOHR,
    )


def lif():
    return dict(
        numbers=[3, 9],
        positions=LIF * ANGSTROM_TO_BOHR,
        cell=FCC * 4.02 * ANGSTROM_TO_BOHR,
        kpoints=(2, 2, 2),
    )


# What 0.2.4 gives for the same structure ----------------------------------------------------------


def test_a_molecule_in_bohr_is_the_one_that_was_in_angstrom():
    out = native.gradient(*water())
    assert out["energy_ev"] == pytest.approx(-322.679013138, abs=1e-6)
    assert out["energy_hartree"] == pytest.approx(-11.858235013137, abs=1e-8)
    assert out["heat_of_formation_kcal"] == pytest.approx(-57.79007497, abs=1e-5)


def test_a_crystal_in_bohr_is_the_one_that_was_in_angstrom():
    out = native.stress(**diamond(), kpoints=(3, 3, 3))
    assert out["energy_ev"] == pytest.approx(-246.384823, abs=1e-4)
    assert out["pressure_gpa"] == pytest.approx(6.088, abs=0.02)
    assert out["volume_angstrom3"] == pytest.approx(3.567**3 / 4)
    assert out["volume_bohr3"] == pytest.approx(3.567**3 / 4 * ANGSTROM_TO_BOHR**3)


# The derivatives are those of the energies, in the unit both are given in ----------------------------


def test_a_gradient_and_a_hessian_are_derivatives_in_atomic_units():
    numbers, x = water()
    h = 1e-3
    step = np.zeros_like(x)
    step[1, 1] = h
    energies = [
        native.single_point(numbers, x + s * step, scf_tolerance=1e-10)["energy_hartree"]
        for s in (1, -1)
    ]
    gradients = [native.gradient(numbers, x + s * step, scf_tolerance=1e-10) for s in (1, -1)]
    here = native.gradient(numbers, x)
    assert here["gradient_hartree_per_bohr"][1, 1] == pytest.approx(
        (energies[0] - energies[1]) / (2 * h), abs=1e-6
    )
    forces = native.forces(numbers, x)
    assert np.array_equal(
        forces["forces_hartree_per_bohr"], -here["gradient_hartree_per_bohr"]
    )
    column = (
        gradients[0]["gradient_hartree_per_bohr"] - gradients[1]["gradient_hartree_per_bohr"]
    ).ravel() / (2 * h)
    hessian = native.hessian(numbers, x)
    assert np.allclose(hessian["hessian_hartree_per_bohr2"][:, 4], column, atol=1e-5)


def test_a_stress_is_the_strain_derivative_over_the_volume():
    system = diamond()
    h = 1e-3
    energies = []
    for s in (1, -1):
        strain = np.diag([1 + s * h, 1.0, 1.0])
        out = native.single_point(
            system["numbers"],
            system["positions"] @ strain,
            cell=system["cell"] @ strain,
            kpoints=(2, 2, 2),
            scf_tolerance=1e-10,
        )
        energies.append(out["energy_hartree"])
    here = native.stress(**system, kpoints=(2, 2, 2))
    expected = (energies[0] - energies[1]) / (2 * h * here["volume_bohr3"])
    assert here["stress"][0, 0] == pytest.approx(expected, rel=1e-4)
    assert np.allclose(
        here["stress_ev_per_angstrom3"], here["stress"] * HARTREE_TO_EV * ANGSTROM_TO_BOHR**3
    )
    assert here["pressure_gpa"] == pytest.approx(
        here["pressure_hartree_per_bohr3"] * 29421.02648438959, rel=1e-6
    )


def test_the_frequencies_are_the_square_roots_of_the_eigenvalues():
    out = native.frequencies(*water())
    # One atomic unit of frequency is 219474.63 cm^-1.
    assert np.allclose(np.sqrt(out["eigenvalues"]) * 219474.6313632, out["frequencies_cm"], rtol=1e-6)


def test_a_polarizability_is_the_derivative_of_the_dipole():
    """In the sign of ``field=``. A slab, and a field across it, which is no periodic direction."""
    system = dict(
        numbers=[5, 7],
        positions=np.array([[0, 0, 5], [1.25, 0.7217, 5.2]]) * ANGSTROM_TO_BOHR,
        cell=np.array([[2.5, 0, 0], [-1.25, 2.165, 0], [0, 0, 10]]) * ANGSTROM_TO_BOHR,
        pbc=(True, True, False),
        kpoints=(2, 2, 1),
        scf_tolerance=1e-10,
    )
    alpha = native.polarizability(**system)["polarizability"]
    h = 1e-3
    out = [native.single_point(**system, field=[0, 0, s * h]) for s in (1, -1)]
    dipole = [o["dipole_e_bohr"][2] for o in out]
    assert alpha[2, 2] == pytest.approx((dipole[0] - dipole[1]) / (2 * h), rel=1e-4)


def test_a_finite_field_is_in_atomic_units():
    system = lif()
    del system["kpoints"]
    f = 2e-4
    out = native.finite_field(**system, divisions=(3, 3, 3), field=[f, 0, 0])
    none = native.finite_field(**system, divisions=(3, 3, 3), field=[0, 0, 0])
    assert out["field"].tolist() == [f, 0, 0]
    volume = abs(np.linalg.det(system["cell"]))
    mean = 0.5 * (out["polarization"] + none["polarization"]) @ [f, 0, 0]
    change = out["enthalpy_hartree"] - none["enthalpy_hartree"]
    assert change == pytest.approx(-volume * mean, rel=1e-4)


# Arguments ------------------------------------------------------------------------------------------


def test_an_optimized_structure_goes_back_in_as_it_came_out():
    numbers, x = water()
    relaxed = native.optimize(numbers, x)
    again = native.single_point(numbers, relaxed["positions_bohr"])
    assert again["energy_hartree"] == pytest.approx(relaxed["energy_hartree"], abs=1e-9)
    assert np.allclose(relaxed["positions_angstrom"], relaxed["positions_bohr"] * BOHR_TO_ANGSTROM)
    second = native.optimize(numbers, relaxed["positions_bohr"])
    assert np.allclose(second["positions_bohr"], relaxed["positions_bohr"], atol=1e-3)


def test_a_relaxed_cell_goes_back_in_as_it_came_out():
    system = lif()
    system["cell"] = system["cell"] * 1.02
    system["positions"] = system["positions"] * 1.02
    relaxed = native.optimize(**system, relax_cell=True)
    again = native.stress(
        system["numbers"],
        relaxed["positions_bohr"],
        cell=relaxed["cell_bohr"],
        pbc=relaxed["pbc"],
        kpoints=(2, 2, 2),
    )
    assert again["energy_hartree"] == pytest.approx(relaxed["energy_hartree"], abs=1e-8)
    assert abs(again["stress"]).max() < 2e-7
    last = relaxed["trajectory"][-1]
    assert np.array_equal(last["cell_bohr"], relaxed["cell_bohr"])


def test_the_tolerances_are_in_atomic_units():
    numbers, x = water()
    x[1, 1] += 0.2
    default = native.optimize(numbers, x)
    named = native.optimize(numbers, x, gtol=1e-3 * EV_TO_HARTREE)
    assert named["iterations"] == default["iterations"]
    assert named["energy_ev"] == default["energy_ev"]
    assert default["trajectory"][-1]["max_gradient_hartree_per_bohr"] < 1e-3 * EV_TO_HARTREE
    loose = native.optimize(numbers, x, gtol=1e-2)
    assert loose["iterations"] < default["iterations"]


def test_the_default_buffer_is_still_eight_angstrom():
    numbers, x = water()
    chain = np.concatenate([x + [6.0 * k, 0, 0] for k in range(8)])
    default = native.divide_and_conquer(numbers * 8, chain)
    named = native.divide_and_conquer(numbers * 8, chain, buffer=8.0 * ANGSTROM_TO_BOHR)
    assert default["energy_ev"] == named["energy_ev"]
    assert default["largest_subsystem"] < 24


def test_a_buffer_of_true_is_the_default_one():
    """``True`` was taken for a buffer of 1 Å, and the energy was 23 eV too low."""
    numbers, x = water()
    chain = np.concatenate([x + [6.0 * k, 0, 0] for k in range(8)])
    exact = native.single_point(numbers * 8, chain)["energy_ev"]
    for given in (True, native.DEFAULT_BUFFER):
        out = native.optimize(numbers * 8, chain, dandc=given, max_iter=0)
        assert out["energy_ev"] == pytest.approx(exact, abs=1e-2)
    assert native.optimize(numbers, x, dandc=False, max_iter=0)["driver"] == "exact"
    with pytest.raises(TypeError):
        native.divide_and_conquer(numbers, x, buffer=False)


def test_a_field_of_one_atomic_unit_is_51_volts_per_angstrom():
    from ase import Atoms

    from pm7_rs.ase import PM7

    atoms = Atoms("OH2", WATER, calculator=PM7(field=(0.0, 0.1, 0.3)))
    here = native.single_point(*water(), field=np.array([0.0, 0.1, 0.3]) / 51.42206747)
    assert atoms.get_potential_energy() == pytest.approx(here["energy_ev"], abs=1e-8)
    assert here["field_hartree"] == pytest.approx(here["field_ev"] * EV_TO_HARTREE)


def test_a_smearing_width_says_or_is_in_hartree():
    system = dict(
        numbers=[12], positions=[[0, 0, 0]], cell=FCC * 4.4 * ANGSTROM_TO_BOHR, kpoints=(3, 3, 3)
    )
    energies = [
        native.single_point(**system, smearing=s)["free_energy_ev"]
        for s in (
            {"kind": "fermi", "width_ev": 0.2},
            {"kind": "fermi", "width_hartree": 0.2 * EV_TO_HARTREE},
            ("fermi", 0.2 * EV_TO_HARTREE),
        )
    ]
    assert np.ptp(energies) < 1e-9
    assert native.single_point(**system, smearing="fermi")["free_energy_ev"] == pytest.approx(
        native.single_point(**system, smearing=("fermi", 0.1 * EV_TO_HARTREE))["free_energy_ev"]
    )


@pytest.mark.parametrize(
    "smearing",
    [
        {"kind": "fermi", "width": 0.5},
        {"kind": "fermi", "width_ev": 0.1, "width_hartree": 0.1},
        ("mp", 0.004, 1.7),
        (),
        ("fermi", 0.01, 1, 2),
    ],
)
def test_a_smearing_that_would_be_misread_is_refused(smearing):
    """An unknown key was dropped and the default width used; an order of 1.7 became 1."""
    system = diamond()
    with pytest.raises((TypeError, ValueError)):
        native.single_point(**system, smearing=smearing)


def test_a_core_size_is_a_whole_number():
    for given in (1.9, -1, 0):
        with pytest.raises(ValueError, match="core_size"):
            native.divide_and_conquer(*water(), core_size=given)


# What reads like the old units ------------------------------------------------------------------------


def test_coordinates_in_angstrom_are_noticed():
    with pytest.warns(UserWarning, match="ANGSTROM_TO_BOHR"):
        native.single_point([8, 1, 1], WATER)
    with pytest.warns(UserWarning, match="ANGSTROM_TO_BOHR"):
        native.single_point([6, 6], DIAMOND, cell=FCC * 20)
    with pytest.warns(UserWarning, match="ANGSTROM_TO_BOHR"):
        native.single_point([3, 9], LIF, cell=FCC * 20)
    with pytest.warns(UserWarning, match="V/Angstrom"):
        native.single_point(*water(), field=[0, 0, 0.1])
    with pytest.warns(UserWarning, match="eV"):
        native.single_point(**diamond(), smearing=("fermi", 0.1))


BONDS = [
    (1, 1, 0.741), (1, 9, 0.917), (6, 8, 1.128), (7, 7, 1.098), (9, 9, 1.412), (6, 6, 1.203),
    (3, 1, 1.595), (3, 9, 1.564), (4, 8, 1.331), (5, 8, 1.205), (11, 9, 1.926), (11, 17, 2.361),
    (12, 8, 1.749), (13, 8, 1.618), (14, 8, 1.510), (15, 15, 1.893), (16, 8, 1.431), (17, 8, 1.570),
    (20, 8, 1.822), (22, 8, 1.620), (24, 24, 1.679), (26, 8, 1.616), (29, 1, 1.463), (30, 1, 1.595),
    (35, 1, 1.414), (53, 53, 2.666), (55, 9, 2.345), (56, 8, 1.940), (42, 42, 1.938), (80, 1, 1.740),
]


@pytest.mark.parametrize("a, b, angstrom", BONDS)
def test_the_shortest_bonds_there_are_raise_no_question(a, b, angstrom):
    """Bond lengths of gas-phase diatomics, stretched and compressed by a tenth."""
    for factor in (0.9, 1.0, 1.1):
        x = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, angstrom * factor * ANGSTROM_TO_BOHR]])
        assert not native._looks_like_angstrom([a, b], x)


def test_ase_raises_no_question():
    from ase import Atoms

    from pm7_rs.ase import PM7

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # Compressed to where coordinates in Bohr would look like ones in Angstrom.
        Atoms("H2", [[0, 0, 0], [0, 0, 0.4]], calculator=PM7(field=(0, 0, 5.0))).get_forces()


# Results ----------------------------------------------------------------------------------------------

N, NAO = 3, 6

#: Shape and type of every array of a molecule's results, by entry point.
MOLECULE = {
    "single_point": {
        "charges": (N,), "mo_energies_ev": (NAO,), "mo_energies_hartree": (NAO,),
        "dipole_debye": (3,), "dipole_e_bohr": (3,), "dipole_point_charge_debye": (3,),
        "dipole_point_charge_e_bohr": (3,), "dipole_sp_hybrid_debye": (3,),
        "dipole_sp_hybrid_e_bohr": (3,), "dipole_pd_hybrid_debye": (3,),
        "dipole_pd_hybrid_e_bohr": (3,), "dipole_origin_bohr": (3,),
    },
    "gradient": {"gradient_hartree_per_bohr": (N, 3), "gradient_ev_per_angstrom": (N, 3)},
    "forces": {"forces_hartree_per_bohr": (N, 3), "forces_ev_per_angstrom": (N, 3)},
    "hessian": {"hessian_hartree_per_bohr2": (9, 9), "hessian_ev_per_angstrom2": (9, 9)},
    "frequencies": {"frequencies_cm": (3,), "eigenvalues": (3,)},
    "optimize": {"positions_angstrom": (N, 3), "positions_bohr": (N, 3)},
    "orbitals": {
        "mo_energies_ev": (NAO,), "mo_energies_hartree": (NAO,), "mo_coefficients": (NAO, NAO),
        "occupations": (NAO,), "ao_atom_index": (NAO,),
    },
    "divide_and_conquer": {
        "charges": (N,), "forces_ev_per_angstrom": (N, 3), "forces_hartree_per_bohr": (N, 3),
    },
    "scf_stability": {},
    "vibrations": {
        "hessian_hartree_per_bohr2": (9, 9), "hessian_ev_per_angstrom2": (9, 9),
        "frequencies_cm": (3,), "modes": (9, 3), "cartesian_modes": (9, 3),
        "ir_intensities_km_per_mol": (3,), "dipole_derivatives_e": (3, 9),
        "dipole_derivatives_debye_per_angstrom": (3, 9), "mode_dipole_derivatives": (3, 3),
        "mopac_dipt": (3,), "mopac_trdip": (3, 3), "orbital_response": (9 * 2 * 4,),
    },
}


def arrays(out):
    return {k: v.shape for k, v in out.items() if isinstance(v, np.ndarray)}


@pytest.mark.parametrize("name", MOLECULE)
def test_the_arrays_of_a_molecule(name):
    options = dict(modes=True, ir=True, orbital_response=True) if name == "vibrations" else {}
    out = getattr(native, name)(*water(), **options)
    assert arrays(out) == MOLECULE[name]
    for key, value in out.items():
        if isinstance(value, np.ndarray):
            assert value.dtype == (int if key == "ao_atom_index" else float), key
        else:
            # Numbers, words, flags and None are what they were; and no matrix is left as a list.
            plain = value is None or type(value) in (float, int, str, bool)
            assert plain or key in ("trajectory", "ao_labels", "ao_shell", "orbital_response_shape"), key


@pytest.mark.parametrize("name", MOLECULE)
def test_everything_in_electronvolt_angstrom_or_debye_is_in_atomic_units_too(name):
    out = getattr(native, name)(*water())
    check_units(out)


def check_units(out):
    found = 0
    for key, value in out.items():
        for old, new, factor in (
            ("_ev_per_angstrom2", "_hartree_per_bohr2", EV_TO_HARTREE * BOHR_TO_ANGSTROM**2),
            ("_ev_per_angstrom", "_hartree_per_bohr", EV_TO_HARTREE * BOHR_TO_ANGSTROM),
            ("_ev_per_bohr2", "_hartree_per_bohr2", EV_TO_HARTREE),
            ("_ev_per_bohr", "_hartree_per_bohr", EV_TO_HARTREE),
            ("_ev", "_hartree", EV_TO_HARTREE),
            ("_angstrom", "_bohr", ANGSTROM_TO_BOHR),
            ("_angstrom3", "_bohr3", ANGSTROM_TO_BOHR**3),
            ("_debye", "_e_bohr", 1 / AU_DIPOLE_TO_DEBYE),
        ):
            stem = key.removesuffix("_beta")
            if not stem.endswith(old) or key.startswith("stress_"):
                continue
            twin = stem[: -len(old)] + new + key[len(stem) :]
            assert twin in out, f"{key} has no {twin}"
            if value is None:
                assert out[twin] is None
            else:
                assert np.allclose(np.asarray(out[twin]), np.asarray(value) * factor, rtol=1e-12)
            found += 1
            break
    return found


def test_an_open_shell_has_both_channels_as_arrays():
    methyl = np.array([[0, 0, 0], [1.08, 0, 0], [-0.54, 0.935, 0], [-0.54, -0.935, 0]])
    out = native.orbitals([6, 1, 1, 1], methyl * ANGSTROM_TO_BOHR, multiplicity=2)
    assert out["mo_coefficients_beta"].shape == (7, 7)
    assert out["occupations_beta"].tolist() == [1, 1, 1, 0, 0, 0, 0]
    assert out["mo_energies_beta_hartree"].shape == (7,)
    assert check_units(out) >= 6
    beta = native.vibrations(
        [6, 1, 1, 1], methyl * ANGSTROM_TO_BOHR, multiplicity=2, orbital_response=True
    )
    assert beta["orbital_response_beta"].size == np.prod(beta["orbital_response_beta_shape"])


Q = [[0, 0, 0], [0.5, 0, 0]]


def test_the_arrays_of_a_crystal():
    six = (6, 6)
    out = native.single_point(**lif())
    shapes = arrays(out)
    assert shapes["stress"] == shapes["cell_bohr"] == shapes["cell_angstrom"] == (3, 3)
    assert shapes["stress"] == shapes["stress_ev_per_angstrom3"]
    assert shapes["stress_voigt"] == shapes["stress_voigt_ev_per_angstrom3"] == (6,)
    assert shapes["band_energies_ev"] == shapes["band_energies_hartree"] == (out["n_kpoints"], 8)
    assert check_units(out) >= 15

    out = native.dfpt(**lif(), qpoints=Q, lo_to_direction=[0, 0, 1], keep_response=True)
    assert arrays(out) == {"qpoints": (2, 3), "frequencies_cm": (2, 6), "lo_to_direction": (3,)}
    for key in (
        "modes", "cartesian_modes", "force_constants_ev_per_bohr2",
        "force_constants_hartree_per_bohr2",
    ):
        assert type(out[key]) is list and len(out[key]) == 2
        for real, imag in out[key]:
            assert real.shape == imag.shape == six
    split = out["frequencies_cm_lo_to"]
    assert type(split) is list and split[0].shape == (6,) and split[1] is None
    real, imag = out["first_order_density"][0][0][0]
    assert real.shape == imag.shape == (8, 8)

    out = native.dfpt(**lif(), qpoints=Q[:1], lo_to_direction=[0, 0, 1])
    assert type(out["frequencies_cm_lo_to"]) is list

    system = lif()
    del system["kpoints"]
    out = native.phonons(**system, qpoints=Q, supercell=(2, 1, 1))
    assert out["frequencies_cm"].shape == (2, 6) and out["supercell"].tolist() == [2, 1, 1]
    assert out["translations"].dtype == int and out["translations"].shape[1] == 3
    assert out["modes"][1][0].shape == six
    assert out["acoustic_residual_hartree_per_bohr2"] == pytest.approx(
        out["acoustic_residual_ev_per_bohr2"] * EV_TO_HARTREE
    )

    out = native.born_charges(**lif(), lo_to_direction=[0, 0, 1])
    assert arrays(out) == {
        "born_charges": (2, 3, 3), "dielectric": (3, 3), "polarizability": (3, 3),
        "lo_to_direction": (3,),
    }
    ev, hartree = (out[f"lo_to_force_constants_{u}_per_bohr2"] for u in ("ev", "hartree"))
    assert ev[0].shape == six and np.allclose(ev[0] * EV_TO_HARTREE, hartree[0])

    out = native.band_structure(**lif(), kpath=Q)
    assert out["energies_hartree"].shape == out["energies_ev"].shape == (2, 8)
    assert np.allclose(out["energies_hartree"], out["energies_ev"] * EV_TO_HARTREE)

    out = native.static_dielectric(**lif())
    assert arrays(out) == {"dielectric": (3, 3), "electronic": (3, 3), "ionic": (3, 3)}

    out = native.berry_polarization(**lif())
    assert arrays(out) == {
        "electronic": (3,), "ionic": (3,), "polarization": (3,), "phase": (3,), "quantum": (3, 3),
    }


def test_a_chain_and_a_layer_name_the_unit_of_their_stress():
    big = 16.0
    for pbc, unit in (((True, False, False), "angstrom"), ((True, True, False), "angstrom2")):
        out = native.stress(*water(), cell=np.eye(3) * big, pbc=pbc)
        dim = sum(pbc)
        factor = HARTREE_TO_EV * ANGSTROM_TO_BOHR**dim
        assert np.allclose(out[f"stress_ev_per_{unit}"], out["stress"] * factor)
        assert np.allclose(out[f"stress_voigt_ev_per_{unit}"], out["stress_voigt"] * factor)
        assert not [k for k in out if k.startswith("stress") and k.endswith("angstrom3")]


def test_the_stub_names_every_key_a_single_point_returns():
    tree = ast.parse(Path(native.__file__).with_name("_native.pyi").read_text(encoding="utf-8"))
    body = next(n for n in tree.body if getattr(n, "name", "") == "SinglePointResult").body
    typed = {n.target.id: ast.unparse(n.annotation) for n in body if isinstance(n, ast.AnnAssign)}
    big = np.eye(3) * 16.0
    returned = [
        native.single_point(*water(), stability="check"),
        native.single_point(*water(), charge=1, multiplicity=2, field=[0, 0, 0.001]),
        native.single_point(**lif(), smearing="fermi"),
        native.single_point(*water(), cell=big, pbc=(True, True, False)),
        native.single_point(*water(), charge=1, multiplicity=2, cell=big, pbc=(True, False, False)),
    ]
    assert set().union(*returned) == set(typed)
    kinds = {"float": float, "int": int, "str": str, "bool": bool, "FloatArray": np.ndarray}
    for out in returned:
        for key, value in out.items():
            allowed = typed[key].split(" | ")
            if value is None:
                assert "None" in allowed, key
            elif allowed[0] != "StabilityResult":
                assert type(value) is kinds[allowed[0]], key


def test_the_trajectory_is_a_list_of_steps():
    numbers, x = water()
    x[1, 1] += 0.2
    out = native.optimize(numbers, x)
    steps = out["trajectory"]
    assert type(steps) is list and len(steps) == out["iterations"] + 1
    for step in steps:
        assert step["positions_bohr"].shape == (3, 3)
        assert check_units(step) == 3


def test_the_lazy_wrapper_has_the_hessian_in_atomic_units():
    v = pm7_rs.Vibrations(*water())
    factor = HARTREE_TO_EV * ANGSTROM_TO_BOHR**2
    assert np.allclose(v.hessian_hartree_per_bohr2 * factor, v.hessian_ev_per_angstrom2)


# The command line ----------------------------------------------------------------------------------------


@pytest.fixture
def structure(tmp_path):
    path = tmp_path / "water.xyz"
    lines = [f"{s} {x!r} {y!r} {z!r}" for s, (x, y, z) in zip("OHH", WATER.tolist())]
    path.write_text("3\nwater\n" + "\n".join(lines) + "\n", encoding="utf-8")
    return str(path)


def test_a_file_is_in_angstrom_and_the_screen_in_atomic_units(structure, capsys):
    cli.main(["energy", structure])
    assert "-11.858235013" in (text := capsys.readouterr().out) and "Hartree" in text
    assert "eV" not in text
    cli.main(["forces", structure, "--json"])
    out = json.loads(capsys.readouterr().out)
    here = native.forces(*water())
    assert out["forces_hartree_per_bohr"] == here["forces_hartree_per_bohr"].tolist()
    assert out["forces_ev_per_angstrom"] == here["forces_ev_per_angstrom"].tolist()


@pytest.mark.parametrize("mode", ["gradient", "optimize", "hessian", "orbitals", "frequencies"])
def test_no_screen_shows_electronvolts(mode, structure, capsys):
    cli.main([mode, structure])
    assert "eV" not in capsys.readouterr().out


def test_a_cell_and_a_buffer_on_the_command_line_are_in_angstrom(structure, capsys):
    cli.main(["energy", structure, "--cell", "12,0,0,0,12,0,0,0,12", "--json"])
    out = json.loads(capsys.readouterr().out)
    assert np.allclose(out["cell_angstrom"], np.eye(3) * 12.0)
    assert np.allclose(out["cell_bohr"], np.eye(3) * 12.0 * ANGSTROM_TO_BOHR)
    cli.main(["energy", structure, "--dandc", "9", "--json"])
    out = json.loads(capsys.readouterr().out)
    here = native.divide_and_conquer(*water(), buffer=9 * ANGSTROM_TO_BOHR)
    assert out["energy_ev"] == here["energy_ev"]


def test_an_optimized_file_is_in_angstrom(structure, tmp_path, capsys):
    target = tmp_path / "out.xyz"
    cli.main(["optimize", structure, "--output", str(target), "--gtol", "1e-5"])
    capsys.readouterr()
    here = native.optimize(*water(), gtol=1e-5)
    _, written, _ = cli._read_xyz(target)
    assert np.allclose(written, here["positions_angstrom"], atol=2e-9)


# ASE -------------------------------------------------------------------------------------------------------


def test_ase_is_in_angstrom_and_electronvolt():
    """The numbers of 0.2.4 for the same calls, to the last places its SCF converged."""
    from ase import Atoms

    from pm7_rs.ase import PM7

    atoms = Atoms("OH2", WATER, calculator=PM7())
    here = native.gradient(*water())
    assert atoms.get_potential_energy() == pytest.approx(-322.679013138, abs=1e-6)
    assert np.allclose(atoms.get_forces(), -here["gradient_ev_per_angstrom"], atol=1e-10)
    assert np.allclose(atoms.get_dipole_moment(), [0, 0, -0.445682], atol=1e-5)
    hessian = native.hessian(*water())
    assert np.allclose(atoms.calc.get_hessian(), hessian["hessian_ev_per_angstrom2"], atol=1e-9)

    crystal = Atoms("LiF", LIF, cell=FCC * 4.02, pbc=True, calculator=PM7(kpts=(2, 2, 2)))
    there = native.stress(**lif())
    assert np.allclose(crystal.get_stress(), there["stress_voigt_ev_per_angstrom3"], atol=1e-10)
    # Keys that name no unit keep 0.2.4's where they come through ASE.
    alpha = crystal.calc.get_polarizability()["polarizability"]
    assert np.allclose(alpha * HARTREE_TO_EV, native.polarizability(**lif())["polarizability"])
    field = crystal.calc.get_finite_field([0.002, 0, 0], (3, 3, 3))["field"]
    assert np.allclose(field, [0.002, 0, 0])
    soft = crystal.calc.get_static_dielectric()["softest_kept"]
    factor = 1822.888486209 * HARTREE_TO_EV * ANGSTROM_TO_BOHR**2
    assert soft == pytest.approx(native.static_dielectric(**lif())["softest_kept"] * factor, rel=1e-6)
    offset = [0.1, 0.2, 0.3]
    assert crystal.calc.get_dielectric_origin_sensitivity(offset) < 1e-6


def test_the_buffer_of_the_calculator_is_in_angstrom():
    from ase import Atoms

    from pm7_rs.ase import PM7

    x = np.concatenate([WATER + [3.2 * k, 0, 0] for k in range(8)])
    atoms = Atoms("OH2" * 8, x, calculator=PM7(dandc={"buffer": 5.0}))
    here = native.divide_and_conquer(
        [8, 1, 1] * 8, x * ANGSTROM_TO_BOHR, buffer=5.0 * ANGSTROM_TO_BOHR
    )
    assert atoms.get_potential_energy() == here["energy_ev"]
    assert atoms.calc.results["largest_subsystem"] < 24


def test_a_molecule_has_no_stress():
    from ase import Atoms
    from ase.calculators.calculator import PropertyNotImplementedError

    from pm7_rs.ase import PM7

    with pytest.raises(PropertyNotImplementedError):
        Atoms("OH2", WATER, calculator=PM7()).get_stress()


def test_writing_into_a_result_does_not_change_the_next_one():
    from ase import Atoms

    from pm7_rs.ase import PM7

    atoms = Atoms("OH2", WATER, calculator=PM7())
    for read in (
        lambda: atoms.calc.get_orbitals()["mo_energies_ev"],
        lambda: atoms.calc.get_dipole_breakdown()["dipole_debye"],
        atoms.calc.get_frequencies,
        atoms.calc.get_normal_modes,
        atoms.calc.get_hessian,
        lambda: atoms.calc.get_ir_spectrum()["ir_intensities_km_per_mol"],
    ):
        first = read()
        kept = first.copy()
        first += 999.0
        assert np.array_equal(read(), kept)


def test_the_methods_follow_the_atoms_they_are_attached_to():
    """Without an argument they answered for the last structure an energy was asked of."""
    from ase import Atoms

    from pm7_rs.ase import PM7

    calc = PM7()
    first = Atoms("OH2", WATER, calculator=calc)
    first.get_potential_energy()
    second = Atoms("CO2", [[0, 0, 0], [0, 0, 1.18], [0, 0, -1.18]], calculator=calc)
    assert len(second.calc.get_frequencies()) == 4
    assert len(second.calc.get_orbitals()["mo_energies_ev"]) == 12
    second.get_potential_energy()
    before = second.calc.get_frequencies()
    second.positions[1, 2] += 0.1
    moved = second.calc.get_frequencies()
    assert np.allclose(moved, PM7().get_frequencies(second)) and not np.allclose(moved, before)
    assert np.allclose(second.calc.get_hessian(), PM7().get_hessian(second))


def test_the_stability_report_says_what_following_gained():
    x = np.array([[0, 0, 0], [0, 0, 3.0]]) * ANGSTROM_TO_BOHR
    plain = native.scf_stability([1, 1], x)
    assert plain["unstable"] and plain["lowered_ev"] is None and plain["lowered_hartree"] is None
    followed = native.scf_stability([1, 1], x, stability="follow")
    assert not followed["unstable"] and followed["lowered_ev"] > 1.0
    assert followed["lowered_hartree"] == pytest.approx(followed["lowered_ev"] * EV_TO_HARTREE)
