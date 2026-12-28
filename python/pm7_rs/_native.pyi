# SPDX-License-Identifier: GPL-3.0-or-later
"""Type stubs for the compiled `pm7_rs._native` extension (PEP 561).

A native extension carries no signatures a type checker can read, so without this file every call
into it is `Any` and nothing downstream is checked either. The shapes here mirror the `#[pyo3(
signature = ...)]` attributes in `src/python.rs`; `python/tests/test_native.py` exercises the same
keywords, and compares every signature below with the compiled one.

Arguments are in atomic units, but for the width in a `Smearing`, which is in eV here. The compiled
functions return nested lists; `pm7_rs.native` is what to call, and turns those into NumPy arrays and
adds the atomic-unit twin of every key in eV or Debye. `SinglePointResult` is what its `single_point`
returns.
"""

from typing import Any, Literal, Sequence, TypedDict

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]

Vector = Sequence[float]
Matrix3 = Sequence[Sequence[float]]
#: The kind, the width in eV, and the order.
Smearing = tuple[str, float, int]
# The accepted values, exported for callers who want to constrain their own code. The function
# signatures below take a plain `str` rather than these: the extension validates at run time and
# raises `ValueError` naming the accepted set, and typing the parameters as `Literal` made every
# call that passes a `str` variable — which is what `native.py` does, and what a caller reading a
# method name from a config file does — a type error for no benefit.
Method = Literal["pm7", "pm7-ts", "pm7-", "pm7-minus", "pm7-hh", "pm7-sparkle"]
Reference = Literal["auto", "rhf", "r", "uhf", "u"]
PbcMode = Literal["ewald"]

class StabilityResult(TypedDict):
    lowest_ev: float
    lowest_hartree: float
    #: `None` when the solution is already unrestricted.
    lowest_triplet_ev: float | None
    lowest_triplet_hartree: float | None
    unstable: bool
    #: What `stability="follow"` gained, or `None`.
    lowered_ev: float | None
    lowered_hartree: float | None

class SinglePointResult(TypedDict, total=False):
    """A key that names no unit is in atomic units. Those marked *periodic* need a `cell`."""

    energy_ev: float
    energy_hartree: float
    #: Mermin **electronic** free energy `E - TS` at the smearing width; equals the energy
    #: exactly when there is no smearing. Not a thermochemical Gibbs free energy.
    free_energy_ev: float
    free_energy_hartree: float
    heat_of_formation_kcal: float
    electronic_ev: float
    electronic_hartree: float
    core_ev: float
    core_hartree: float
    field_ev: float | None
    field_hartree: float | None
    #: (N,)
    charges: FloatArray
    #: (3,) each.
    dipole_debye: FloatArray
    dipole_e_bohr: FloatArray
    dipole_point_charge_debye: FloatArray
    dipole_point_charge_e_bohr: FloatArray
    dipole_sp_hybrid_debye: FloatArray
    dipole_sp_hybrid_e_bohr: FloatArray
    dipole_pd_hybrid_debye: FloatArray
    dipole_pd_hybrid_e_bohr: FloatArray
    dipole_origin_bohr: FloatArray
    homo_ev: float | None
    homo_hartree: float | None
    lumo_ev: float | None
    lumo_hartree: float | None
    homo_ev_beta: float | None
    homo_hartree_beta: float | None
    lumo_ev_beta: float | None
    lumo_hartree_beta: float | None
    gap_ev: float | None
    gap_hartree: float | None
    orbital_source: str
    #: (nao,)
    mo_energies_ev: FloatArray
    mo_energies_hartree: FloatArray
    n_occ: int
    unrestricted: bool
    #: `<S^2>`, MOPAC's `(S**2)`. `None` for a restricted run — where it is `S(S+1)` by
    #: construction — and for a k-mesh run. The gap between this and `S(S+1)` is the spin
    #: contamination, which `stability="follow"` introduces on purpose.
    spin_squared: float | None
    iterations: int
    converged: bool
    method: str
    charge: float
    multiplicity: int
    reference: str
    #: Present when `stability` was `"check"` or `"follow"`; `None` where nothing could be analysed.
    stability: StabilityResult | None
    # Periodic only.
    periodicity: int
    #: (3, 3), a lattice vector per row, in the order they were given.
    cell_bohr: FloatArray
    cell_angstrom: FloatArray
    #: (3, 3), Hartree/Bohr^d with d the number of periodic directions. Absent under a field.
    stress: FloatArray
    #: (6,), xx yy zz yz xz xy.
    stress_voigt: FloatArray
    #: The same two per volume of a crystal, per area of a layer, per length of a chain.
    stress_ev_per_angstrom3: FloatArray
    stress_voigt_ev_per_angstrom3: FloatArray
    stress_ev_per_angstrom2: FloatArray
    stress_voigt_ev_per_angstrom2: FloatArray
    stress_ev_per_angstrom: FloatArray
    stress_voigt_ev_per_angstrom: FloatArray
    pressure_hartree_per_bohr3: float
    pressure_gpa: float
    volume_bohr3: float
    volume_angstrom3: float
    n_kpoints: int
    #: (n_kpoints, nao)
    band_energies_ev: FloatArray
    band_energies_hartree: FloatArray
    fermi_ev: float | None
    fermi_hartree: float | None
    entropy_ev: float | None
    entropy_hartree: float | None
    ewald_ev: float | None
    ewald_hartree: float | None
    background_ev: float | None
    background_hartree: float | None
    makov_payne_ev: float | None
    makov_payne_hartree: float | None

def single_point(
    numbers: Sequence[int],
    positions: Sequence[Vector],
    charge: float = ...,
    multiplicity: int = ...,
    method: str = ...,
    reference: str = ...,
    cell: Matrix3 | None = ...,
    pbc: Sequence[bool] | None = ...,
    kpoints: Sequence[int] | None = ...,
    kpoint_shift: Vector | None = ...,
    smearing: Smearing | None = ...,
    pbc_mode: str | None = ...,
    scf_tolerance: float | None = ...,
    max_scf: int | None = ...,
    cphf_max_iterations: int | None = ...,
    stability: str | None = ...,
    exchange_cutoff: tuple[float, float] | None = ...,
    use_diis: bool | None = ...,
    field: Vector | None = ...,
    dipole_origin: str | None = ...,
) -> dict[str, Any]: ...
def gradient(
    numbers: Sequence[int],
    positions: Sequence[Vector],
    charge: float = ...,
    multiplicity: int = ...,
    method: str = ...,
    reference: str = ...,
    cell: Matrix3 | None = ...,
    pbc: Sequence[bool] | None = ...,
    kpoints: Sequence[int] | None = ...,
    kpoint_shift: Vector | None = ...,
    smearing: Smearing | None = ...,
    pbc_mode: str | None = ...,
    scf_tolerance: float | None = ...,
    max_scf: int | None = ...,
    cphf_max_iterations: int | None = ...,
    stability: str | None = ...,
    exchange_cutoff: tuple[float, float] | None = ...,
    use_diis: bool | None = ...,
    field: Vector | None = ...,
    dipole_origin: str | None = ...,
) -> dict[str, Any]: ...
def forces(
    numbers: Sequence[int],
    positions: Sequence[Vector],
    charge: float = ...,
    multiplicity: int = ...,
    method: str = ...,
    reference: str = ...,
    cell: Matrix3 | None = ...,
    pbc: Sequence[bool] | None = ...,
    kpoints: Sequence[int] | None = ...,
    kpoint_shift: Vector | None = ...,
    smearing: Smearing | None = ...,
    pbc_mode: str | None = ...,
    scf_tolerance: float | None = ...,
    max_scf: int | None = ...,
    cphf_max_iterations: int | None = ...,
    stability: str | None = ...,
    exchange_cutoff: tuple[float, float] | None = ...,
    use_diis: bool | None = ...,
    field: Vector | None = ...,
    dipole_origin: str | None = ...,
) -> dict[str, Any]: ...
def stress(
    numbers: Sequence[int],
    positions: Sequence[Vector],
    charge: float = ...,
    multiplicity: int = ...,
    method: str = ...,
    reference: str = ...,
    cell: Matrix3 | None = ...,
    pbc: Sequence[bool] | None = ...,
    kpoints: Sequence[int] | None = ...,
    kpoint_shift: Vector | None = ...,
    smearing: Smearing | None = ...,
    pbc_mode: str | None = ...,
    scf_tolerance: float | None = ...,
    max_scf: int | None = ...,
    cphf_max_iterations: int | None = ...,
    stability: str | None = ...,
    exchange_cutoff: tuple[float, float] | None = ...,
    use_diis: bool | None = ...,
    field: Vector | None = ...,
    dipole_origin: str | None = ...,
) -> dict[str, Any]: ...
def optimize(
    numbers: Sequence[int],
    positions: Sequence[Vector],
    charge: float = ...,
    multiplicity: int = ...,
    method: str = ...,
    reference: str = ...,
    cell: Matrix3 | None = ...,
    pbc: Sequence[bool] | None = ...,
    kpoints: Sequence[int] | None = ...,
    kpoint_shift: Vector | None = ...,
    smearing: Smearing | None = ...,
    pbc_mode: str | None = ...,
    scf_tolerance: float | None = ...,
    max_scf: int | None = ...,
    cphf_max_iterations: int | None = ...,
    stability: str | None = ...,
    exchange_cutoff: tuple[float, float] | None = ...,
    use_diis: bool | None = ...,
    field: Vector | None = ...,
    dipole_origin: str | None = ...,
    relax_cell: bool = ...,
    gtol: float | None = ...,
    stress_tol: float | None = ...,
    max_iter: int | None = ...,
    stability_every: int | None = ...,
    dandc: float | None = ...,
) -> dict[str, Any]: ...
def frequencies(
    numbers: Sequence[int],
    positions: Sequence[Vector],
    charge: float = ...,
    multiplicity: int = ...,
    method: str = ...,
    reference: str = ...,
    cell: Matrix3 | None = ...,
    pbc: Sequence[bool] | None = ...,
    kpoints: Sequence[int] | None = ...,
    kpoint_shift: Vector | None = ...,
    smearing: Smearing | None = ...,
    pbc_mode: str | None = ...,
    scf_tolerance: float | None = ...,
    max_scf: int | None = ...,
    cphf_max_iterations: int | None = ...,
    stability: str | None = ...,
    exchange_cutoff: tuple[float, float] | None = ...,
    use_diis: bool | None = ...,
    field: Vector | None = ...,
    dipole_origin: str | None = ...,
    projection: str | None = ...,
) -> dict[str, Any]: ...
def hessian(
    numbers: Sequence[int],
    positions: Sequence[Vector],
    charge: float = ...,
    multiplicity: int = ...,
    method: str = ...,
    reference: str = ...,
    cell: Matrix3 | None = ...,
    pbc: Sequence[bool] | None = ...,
    kpoints: Sequence[int] | None = ...,
    kpoint_shift: Vector | None = ...,
    smearing: Smearing | None = ...,
    pbc_mode: str | None = ...,
    scf_tolerance: float | None = ...,
    max_scf: int | None = ...,
    cphf_max_iterations: int | None = ...,
    stability: str | None = ...,
    exchange_cutoff: tuple[float, float] | None = ...,
    use_diis: bool | None = ...,
    field: Vector | None = ...,
    dipole_origin: str | None = ...,
) -> dict[str, Any]: ...
def phonons(
    numbers: Sequence[int],
    positions: Sequence[Vector],
    cell: Matrix3,
    qpoints: Sequence[Vector],
    lo_to_direction: Vector | None = ...,
    charge: float = ...,
    multiplicity: int = ...,
    method: str = ...,
    reference: str = ...,
    supercell: Sequence[int] | None = ...,
    pbc: Sequence[bool] | None = ...,
    acoustic_sum_rule: bool = ...,
    scf_tolerance: float | None = ...,
    max_scf: int | None = ...,
    cphf_max_iterations: int | None = ...,
    stability: str | None = ...,
    exchange_cutoff: tuple[float, float] | None = ...,
    use_diis: bool | None = ...,
    field: Vector | None = ...,
    dipole_origin: str | None = ...,
    kpoints: Sequence[int] | None = ...,
    kpoint_shift: Vector | None = ...,
    smearing: Smearing | None = ...,
    pbc_mode: str | None = ...,
) -> dict[str, Any]: ...
def dfpt(
    numbers: Sequence[int],
    positions: Sequence[Vector],
    cell: Matrix3,
    qpoints: Sequence[Vector],
    lo_to_direction: Vector | None = ...,
    charge: float = ...,
    multiplicity: int = ...,
    method: str = ...,
    reference: str = ...,
    pbc: Sequence[bool] | None = ...,
    kpoints: Sequence[int] | None = ...,
    kpoint_shift: Vector | None = ...,
    smearing: Smearing | None = ...,
    pbc_mode: str | None = ...,
    scf_tolerance: float | None = ...,
    max_scf: int | None = ...,
    cphf_max_iterations: int | None = ...,
    stability: str | None = ...,
    exchange_cutoff: tuple[float, float] | None = ...,
    use_diis: bool | None = ...,
    field: Vector | None = ...,
    dipole_origin: str | None = ...,
    dfpt_tolerance: float | None = ...,
    dfpt_max_iterations: int | None = ...,
    dfpt_mixing: float | None = ...,
    long_range: str | None = ...,
    keep_response: bool = ...,
) -> dict[str, Any]: ...
def dielectric_with_extent(
    numbers: Sequence[int],
    positions: Sequence[Vector],
    cell: Matrix3,
    slab_thickness: float | None = ...,
    wire_cross_section: float | None = ...,
    charge: float = ...,
    multiplicity: int = ...,
    method: str = ...,
    reference: str = ...,
    pbc: Sequence[bool] | None = ...,
    kpoints: Sequence[int] | None = ...,
    kpoint_shift: Vector | None = ...,
    smearing: Smearing | None = ...,
    pbc_mode: str | None = ...,
    scf_tolerance: float | None = ...,
    max_scf: int | None = ...,
    cphf_max_iterations: int | None = ...,
    stability: str | None = ...,
    exchange_cutoff: tuple[float, float] | None = ...,
    use_diis: bool | None = ...,
    dfpt_tolerance: float | None = ...,
    dfpt_max_iterations: int | None = ...,
    dfpt_mixing: float | None = ...,
    field: Vector | None = ...,
) -> dict[str, Any]: ...
def born_charges(
    numbers: Sequence[int],
    positions: Sequence[Vector],
    cell: Matrix3,
    charge: float = ...,
    multiplicity: int = ...,
    method: str = ...,
    reference: str = ...,
    pbc: Sequence[bool] | None = ...,
    kpoints: Sequence[int] | None = ...,
    kpoint_shift: Vector | None = ...,
    smearing: Smearing | None = ...,
    pbc_mode: str | None = ...,
    scf_tolerance: float | None = ...,
    max_scf: int | None = ...,
    cphf_max_iterations: int | None = ...,
    stability: str | None = ...,
    exchange_cutoff: tuple[float, float] | None = ...,
    use_diis: bool | None = ...,
    dfpt_tolerance: float | None = ...,
    dfpt_max_iterations: int | None = ...,
    dfpt_mixing: float | None = ...,
    lo_to_direction: Vector | None = ...,
    long_range: str | None = ...,
    keep_response: bool = ...,
    field: Vector | None = ...,
) -> dict[str, Any]: ...
def molden(
    numbers: Sequence[int],
    positions: Sequence[Vector],
    charge: float = ...,
    multiplicity: int = ...,
    method: str = ...,
    reference: str = ...,
    basis: str = ...,
    comment: str | None = ...,
    field: Vector | None = ...,
    dipole_origin: str | None = ...,
    scf_tolerance: float | None = ...,
    max_scf: int | None = ...,
    cphf_max_iterations: int | None = ...,
    stability: str | None = ...,
    exchange_cutoff: tuple[float, float] | None = ...,
    use_diis: bool | None = ...,
) -> str: ...
def band_structure(
    numbers: Sequence[int],
    positions: Sequence[Vector],
    cell: Matrix3,
    kpath: Sequence[Vector],
    charge: float = ...,
    multiplicity: int = ...,
    method: str = ...,
    reference: str = ...,
    pbc: Sequence[bool] | None = ...,
    kpoints: Sequence[int] | None = ...,
    kpoint_shift: Vector | None = ...,
    smearing: Smearing | None = ...,
    pbc_mode: str | None = ...,
    scf_tolerance: float | None = ...,
    max_scf: int | None = ...,
    cphf_max_iterations: int | None = ...,
    stability: str | None = ...,
    exchange_cutoff: tuple[float, float] | None = ...,
    use_diis: bool | None = ...,
    field: Vector | None = ...,
    dipole_origin: str | None = ...,
) -> dict[str, Any]: ...
def divide_and_conquer(
    numbers: Sequence[int],
    positions: Sequence[Vector],
    charge: float = ...,
    multiplicity: int = ...,
    method: str = ...,
    reference: str = ...,
    buffer: float = ...,
    core_size: int = ...,
    cell: Matrix3 | None = ...,
    pbc: Sequence[bool] | None = ...,
    pbc_mode: str | None = ...,
    scf_tolerance: float | None = ...,
    max_scf: int | None = ...,
    cphf_max_iterations: int | None = ...,
    stability: str | None = ...,
    exchange_cutoff: tuple[float, float] | None = ...,
    use_diis: bool | None = ...,
    field: Vector | None = ...,
    dipole_origin: str | None = ...,
) -> dict[str, Any]: ...

def orbitals(
    numbers: Sequence[int],
    positions: Sequence[Vector],
    charge: float = ...,
    multiplicity: int = ...,
    method: str = ...,
    reference: str = ...,
    cell: Matrix3 | None = ...,
    pbc: Sequence[bool] | None = ...,
    kpoints: Sequence[int] | None = ...,
    kpoint_shift: Vector | None = ...,
    smearing: Smearing | None = ...,
    pbc_mode: str | None = ...,
    scf_tolerance: float | None = ...,
    max_scf: int | None = ...,
    cphf_max_iterations: int | None = ...,
    stability: str | None = ...,
    exchange_cutoff: tuple[float, float] | None = ...,
    use_diis: bool | None = ...,
    field: Vector | None = ...,
    dipole_origin: str | None = ...,
) -> dict[str, Any]: ...
def scf_stability(
    numbers: Sequence[int],
    positions: Sequence[Vector],
    charge: float = ...,
    multiplicity: int = ...,
    method: str = ...,
    reference: str = ...,
    cell: Matrix3 | None = ...,
    pbc: Sequence[bool] | None = ...,
    kpoints: Sequence[int] | None = ...,
    kpoint_shift: Vector | None = ...,
    smearing: Smearing | None = ...,
    pbc_mode: str | None = ...,
    scf_tolerance: float | None = ...,
    max_scf: int | None = ...,
    cphf_max_iterations: int | None = ...,
    stability: str | None = ...,
    exchange_cutoff: tuple[float, float] | None = ...,
    use_diis: bool | None = ...,
    field: Vector | None = ...,
    dipole_origin: str | None = ...,
) -> dict[str, Any]: ...
def vibrations(
    numbers: Sequence[int],
    positions: Sequence[Vector],
    charge: float = ...,
    multiplicity: int = ...,
    method: str = ...,
    reference: str = ...,
    cell: Matrix3 | None = ...,
    pbc: Sequence[bool] | None = ...,
    kpoints: Sequence[int] | None = ...,
    kpoint_shift: Vector | None = ...,
    smearing: Smearing | None = ...,
    pbc_mode: str | None = ...,
    field: Vector | None = ...,
    dipole_origin: str | None = ...,
    hessian: bool = ...,
    frequencies: bool = ...,
    modes: bool = ...,
    ir: bool = ...,
    orbital_response: bool = ...,
    step: float = ...,
    scf_tolerance: float | None = ...,
    max_scf: int | None = ...,
    cphf_max_iterations: int | None = ...,
    stability: str | None = ...,
    exchange_cutoff: tuple[float, float] | None = ...,
    use_diis: bool | None = ...,
    projection: str | None = ...,
) -> dict[str, Any]: ...

def polarizability(
    numbers: Sequence[int],
    positions: Sequence[Vector],
    cell: Matrix3,
    charge: float = ...,
    multiplicity: int = ...,
    method: str = ...,
    reference: str = ...,
    pbc: Sequence[bool] | None = ...,
    kpoints: Sequence[int] | None = ...,
    kpoint_shift: Sequence[float] | None = ...,
    smearing: Smearing | None = ...,
    pbc_mode: str | None = ...,
    scf_tolerance: float | None = ...,
    max_scf: int | None = ...,
    cphf_max_iterations: int | None = ...,
    stability: str | None = ...,
    exchange_cutoff: tuple[float, float] | None = ...,
    use_diis: bool | None = ...,
    dfpt_tolerance: float | None = ...,
    dfpt_max_iterations: int | None = ...,
    dfpt_mixing: float | None = ...,
    long_range: str | None = ...,
) -> dict[str, Any]: ...
def dielectric_origin_sensitivity(
    numbers: Sequence[int],
    positions: Sequence[Vector],
    cell: Matrix3,
    offset: Vector,
    charge: float = ...,
    multiplicity: int = ...,
    method: str = ...,
    reference: str = ...,
    pbc: Sequence[bool] | None = ...,
    kpoints: Sequence[int] | None = ...,
    kpoint_shift: Sequence[float] | None = ...,
    smearing: Smearing | None = ...,
    pbc_mode: str | None = ...,
    scf_tolerance: float | None = ...,
    max_scf: int | None = ...,
    cphf_max_iterations: int | None = ...,
    stability: str | None = ...,
    exchange_cutoff: tuple[float, float] | None = ...,
    use_diis: bool | None = ...,
    dfpt_tolerance: float | None = ...,
    dfpt_max_iterations: int | None = ...,
    dfpt_mixing: float | None = ...,
) -> float: ...
def static_dielectric(
    numbers: Sequence[int],
    positions: Sequence[Vector],
    cell: Matrix3,
    charge: float = ...,
    multiplicity: int = ...,
    method: str = ...,
    reference: str = ...,
    pbc: Sequence[bool] | None = ...,
    kpoints: Sequence[int] | None = ...,
    kpoint_shift: Sequence[float] | None = ...,
    smearing: Smearing | None = ...,
    pbc_mode: str | None = ...,
    scf_tolerance: float | None = ...,
    max_scf: int | None = ...,
    cphf_max_iterations: int | None = ...,
    stability: str | None = ...,
    exchange_cutoff: tuple[float, float] | None = ...,
    use_diis: bool | None = ...,
    dfpt_tolerance: float | None = ...,
    dfpt_max_iterations: int | None = ...,
    dfpt_mixing: float | None = ...,
) -> dict[str, Any]: ...
def berry_polarization(
    numbers: Sequence[int],
    positions: Sequence[Vector],
    cell: Matrix3,
    strings: int = ...,
    charge: float = ...,
    multiplicity: int = ...,
    method: str = ...,
    reference: str = ...,
    pbc: Sequence[bool] | None = ...,
    kpoints: Sequence[int] | None = ...,
    kpoint_shift: Sequence[float] | None = ...,
    smearing: Smearing | None = ...,
    pbc_mode: str | None = ...,
    scf_tolerance: float | None = ...,
    max_scf: int | None = ...,
    cphf_max_iterations: int | None = ...,
    stability: str | None = ...,
    exchange_cutoff: tuple[float, float] | None = ...,
    use_diis: bool | None = ...,
) -> dict[str, Any]: ...
def finite_field(
    numbers: Sequence[int],
    positions: Sequence[Vector],
    cell: Matrix3,
    divisions: Sequence[int],
    field: Vector,
    charge: float = ...,
    multiplicity: int = ...,
    method: str = ...,
    reference: str = ...,
    pbc: Sequence[bool] | None = ...,
    pbc_mode: str | None = ...,
    scf_tolerance: float | None = ...,
    max_scf: int | None = ...,
    cphf_max_iterations: int | None = ...,
    stability: str | None = ...,
    exchange_cutoff: tuple[float, float] | None = ...,
    use_diis: bool | None = ...,
    field_tolerance: float | None = ...,
    field_max_iterations: int | None = ...,
    field_mixing: float | None = ...,
) -> dict[str, Any]: ...
