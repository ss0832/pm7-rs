# SPDX-License-Identifier: GPL-3.0-or-later
"""ASE calculator for PM7-family methods (eV / Angstrom conventions).

Handles molecules and periodic systems through the same class: the calculator reads
``atoms.get_cell()`` and ``atoms.get_pbc()`` and switches automatically, so a
``FrechetCellFilter`` relaxation or an ``NPT`` run works with no extra setup beyond giving the
``Atoms`` a cell.
"""

from __future__ import annotations

import copy

import numpy as np

try:
    from ase.calculators.calculator import (
        Calculator,
        PropertyNotImplementedError,
        all_changes,
    )
except ImportError as exc:  # pragma: no cover
    raise ImportError("Install `pm7-rs-python[ase]` to use pm7_rs.ase.PM7.") from exc

from . import native
from .constants import (
    ANGSTROM_TO_BOHR,
    BOHR_TO_ANGSTROM,
    DEBYE_TO_E_ANGSTROM,
    EV_TO_HARTREE,
)

#: What makes this class' eV and Ångström out of :mod:`pm7_rs.native`'s atomic units, for the
#: results whose names carry no unit.
_FROM_ATOMIC_UNITS = {
    # e·Bohr per V/Bohr.
    "polarizability": EV_TO_HARTREE,
    # V/Bohr.
    "field": 1.0 / EV_TO_HARTREE,
    # eV/(Å²·amu), from Hartree/(Bohr²·mₑ).
    "softest_kept": 1822.888486209 * ANGSTROM_TO_BOHR**2 / EV_TO_HARTREE,
}


def _bohr(atoms):
    return native._converted(atoms.get_positions(), ANGSTROM_TO_BOHR)


def _in_our_units(out):
    """A result of :mod:`pm7_rs.native` with the keys that name no unit in the ones of this class."""
    for key, factor in _FROM_ATOMIC_UNITS.items():
        if key in out:
            out[key] = out[key] * factor
    if "stress_voigt" in out:
        unit = ("_ev_per_angstrom", "_ev_per_angstrom2", "_ev_per_angstrom3")[out["periodicity"] - 1]
        for key in ("stress", "stress_voigt"):
            out[key] = out[key + unit]
    return out


def _hashable(value):
    """A cache-key form of an argument that may be a list, an array, or ``None``.

    Floats go in by **bit pattern**, so a q path that differs in the last bit misses rather than
    silently reusing a neighbour's answer. `None` stays `None` so "no LO–TO direction" is its own
    key rather than colliding with the zero vector.
    """
    if value is None:
        return None
    array = np.ascontiguousarray(value, dtype=float)
    return (array.shape, array.tobytes())


def _whole(value, name):
    """``value`` as an int, refusing one that is not a whole number instead of truncating it."""
    if float(value) != int(value):
        raise ValueError(f"{name} must be a whole number, got {value!r}")
    return int(value)


def _dandc_options(dandc):
    """``dandc=True`` for the defaults, or a dict of the solver's own knobs."""
    if dandc is None or dandc is False:
        return None
    if dandc is True:
        return {}
    if not isinstance(dandc, dict):
        raise TypeError(
            "PM7(dandc=...) takes True for the defaults or a dict of solver options "
            f"(buffer, core_size), not {type(dandc).__name__}."
        )
    unknown = set(dandc) - {"buffer", "core_size"}
    if unknown:
        raise TypeError(
            f"PM7(dandc=...) got unknown options {sorted(unknown)}; it takes "
            "'buffer' (Angstrom) and 'core_size' (atoms)."
        )
    return dict(dandc)


def _unchanged(value):
    return value


class PM7(Calculator):
    """PM7-family calculator.

    Parameters
    ----------
    charge : int
        Formal charge (e) of the molecule, or **of the unit cell** for a periodic system.
        Charged periodic cells are supported; a neutralizing background is part of the
        energy (``calc.results["background_ev"]`` is one term of its Ewald sum), which makes the absolute energy
        convention-dependent.
    multiplicity : int
        Spin multiplicity 2S+1 (1 = singlet, 2 = doublet, …).
    method : str
        ``"pm7"``, ``"pm7-ts"``, ``"pm7-hh"``, ``"pm7-"`` (PM7-minus), …
    reference : str
        Spin treatment independent of ``multiplicity``: ``"auto"`` (RHF/UHF by shell),
        ``"rhf"`` (force RHF), or ``"uhf"`` (force UHF). Unrestricted is supported periodically
        on the same terms as restricted.
    kpts : tuple[int, int, int] | None
        Monkhorst–Pack divisions for a periodic system. ``None`` (default) is the Γ point.
        For a small primitive cell a k mesh matters: Γ-only sampling cannot represent the
        exchange properly (see ``docs/pbc.md``).
    kpoint_shift : tuple[float, float, float] | None
        Fractional offset of the ``kpts`` mesh.
    smearing : str | tuple | dict | None
        Occupation broadening for metals: ``"fermi"``, ``("gauss", 0.1)``, or
        ``{"kind": "mp", "width_ev": 0.2, "order": 1}``. The width is in eV.
    pbc_mode : str | None
        ``"ewald"``, the only mode there is. ``"mopac"`` is recognized and refused.
    scf_tolerance : float | None
        SCF density-convergence threshold. Molecular dynamics needs the SCF to converge at
        *every* step, and a trajectory usually tolerates a looser threshold than a single point
        wants — 1e-6 is normally plenty for forces.
    max_scf : int | None
        Maximum SCF iterations.
    cphf_max_iterations : int | None
        Operator applications one CPHF orbital-response solve may spend (default 400).
        Every analytic Hessian goes through one, and how many it takes is set by the
        frontier gap: a small-gap cell can need several times the default and refuses
        rather than returning an unconverged response.
    stability : str | None
        ``"off"`` (default), ``"check"`` or ``"follow"``. An SCF converges on a **stationary**
        point, not necessarily a minimum, and a saddle reports the same ``converged`` in the same
        words. ``"check"`` fills in :meth:`get_scf_stability`; ``"follow"`` rotates along the
        unstable direction, re-converges, and keeps whichever solution is lower — so it can never
        make an answer worse. Escaping through the triplet channel returns an **unrestricted**
        solution where you asked for a restricted one; it warns on stderr when it does, and
        ``results["spin_squared"]`` reports the spin contamination that came with it.

    Any other keyword is a ``TypeError``. Settings can be changed later, with ``calc.set(...)`` or
    by assigning the attribute; either one discards the results of the old settings.

    Energies are eV, forces eV/Å, stress eV/Å³ in Voigt order, the Hessian eV/Å², charges e,
    dipole e·Å. The stress of a slab or a chain is divided by the volume of the ``Atoms`` cell,
    vacuum included, which is ASE's definition; :func:`pm7_rs.native.stress` gives it per area or
    per length.

    ``results`` also carries ``heat_of_formation_kcal``, ``unrestricted`` and ``spin_squared``
    (``⟨S²⟩``, MOPAC's ``(S**2)``; ``None`` for a restricted or a k-mesh run) after any calculation
    that runs a single point.

    ``energy`` and ``free_energy``
    ------------------------------
    ``energy`` is the internal electronic energy at the occupations the SCF converged to.
    ``free_energy`` — what ASE hands back for ``get_potential_energy(force_consistent=True)`` — is
    the **Mermin electronic** free energy ``E − TS``, with ``T`` the smearing width and ``S`` the
    occupation entropy reported separately as ``results["entropy_ev"]``. The distinction only bites
    with ``smearing`` set: there the forces are ``∂F/∂R``, not ``∂E/∂R``, so an optimizer or an MD
    run using the force-consistent energy needs the free one. Without smearing the entropy is
    exactly zero and the two are the same number, bit for bit.

    Neither is a **thermochemical** free energy. No vibrational partition function enters either,
    so neither is the Gibbs free energy a normal-mode analysis would give: ``get_frequencies``
    returns harmonic frequencies and nothing is derived from them (see ``docs/scope.md``, "No
    thermochemistry"). ``free_energy`` here is electronic, at the smearing width, and is about the
    Brillouin-zone occupation of a metal rather than about molecular vibrations.
    """

    #: Properties that all come out of one Hessian, and are therefore computed together.
    #:
    #: Only ``hessian`` is an ASE-standard name, so the rest are **not** in
    #: ``implemented_properties``: code that iterates that list — and ASE itself does — must keep
    #: seeing only names it understands.
    #:
    #: That exclusion is also why they cannot be reached through ``get_property``, which raises
    #: ``PropertyNotImplementedError`` for any name outside the list. An earlier version routed
    #: them through it anyway, so every one of ``get_frequencies``, ``get_normal_modes``,
    #: ``get_ir_intensities`` and ``get_dipole_derivatives`` raised on the first call — and no test
    #: called them, so the docstrings went on describing a cache that never ran. They use
    #: :meth:`_vibrational` now, which is the same one-solve-per-geometry cache reached directly;
    #: ``hessian`` additionally lands in ``results`` so ASE's own machinery keeps working.
    _VIBRATIONAL = frozenset(
        {"hessian", "frequencies", "normal_modes", "ir_intensities", "dipole_derivatives"}
    )

    implemented_properties = [
        "energy",
        "free_energy",
        "forces",
        "stress",
        "charges",
        "dipole",
        "hessian",
    ]

    #: Every setting, with what brings its value into the one form that is stored.
    _SETTINGS = {
        "charge": lambda value: _whole(value, "charge"),
        "multiplicity": lambda value: _whole(value, "multiplicity"),
        "method": _unchanged,
        "reference": _unchanged,
        "kpts": lambda value: None if value is None else tuple(_whole(k, "kpts") for k in value),
        "kpoint_shift": lambda value: (
            None if value is None else tuple(float(s) for s in value)
        ),
        "smearing": lambda value: None if value is None else native._smearing_tuple(value, "ev"),
        "pbc_mode": _unchanged,
        "scf_tolerance": _unchanged,
        "max_scf": _unchanged,
        "cphf_max_iterations": _unchanged,
        "stability": _unchanged,
        "field": lambda value: None if value is None else tuple(native._field(value)),
        "dipole_origin": _unchanged,
        "exchange_cutoff": lambda value: None if value is None else tuple(value),
        "use_diis": _unchanged,
        "dandc": _dandc_options,
    }
    #: What ASE's own ``Calculator`` takes.
    _ASE_KEYWORDS = frozenset({"restart", "ignore_bad_restart_file", "label", "atoms", "directory"})

    def __init__(
        self,
        charge: int = 0,
        multiplicity: int = 1,
        method: str = "pm7",
        reference: str = "auto",
        kpts=None,
        smearing=None,
        pbc_mode: str | None = None,
        scf_tolerance: float | None = None,
        max_scf: int | None = None,
        cphf_max_iterations: int | None = None,
        stability: str | None = None,
        field=None,
        dipole_origin: str | None = None,
        dandc=None,
        kpoint_shift=None,
        exchange_cutoff: tuple[float, float] | None = None,
        use_diis: bool | None = None,
        **kwargs,
    ):
        # Caches for the results ASE's own `results` dict cannot hold: the vibrational group,
        # whose names are deliberately outside `implemented_properties`, and the periodic methods,
        # which take arguments `get_property` has no way to key on.
        self._vib_cache: tuple | None = None
        self._extra_cache: dict = {}
        # Set by `set_atoms`, which ASE calls on `atoms.calc = calc`.
        self._bound_atoms = None
        ase_keywords = {k: kwargs.pop(k) for k in self._ASE_KEYWORDS & set(kwargs)}
        super().__init__(
            **ase_keywords,
            charge=charge,
            multiplicity=multiplicity,
            method=method,
            reference=reference,
            kpts=kpts,
            smearing=smearing,
            pbc_mode=pbc_mode,
            scf_tolerance=scf_tolerance,
            max_scf=max_scf,
            cphf_max_iterations=cphf_max_iterations,
            stability=stability,
            field=field,
            dipole_origin=dipole_origin,
            dandc=dandc,
            kpoint_shift=kpoint_shift,
            exchange_cutoff=exchange_cutoff,
            use_diis=use_diis,
            # Unknown ones too: `set` names them.
            **kwargs,
        )

    def set(self, **kwargs):
        """Change settings. Returns the ones that changed, and discards results if any did.

        An unknown name is an error: ASE's base class would file it under ``parameters`` and
        compute with the old settings, which is how ``PM7(kpoints=(4, 4, 4))`` used to return the
        Gamma point.
        """
        for name in kwargs:
            if name == "variant":
                raise TypeError(
                    "PM7(variant=...) was renamed to PM7(method=...) in pm7-rs 0.1.2; "
                    f"use PM7(method={kwargs['variant']!r}) instead."
                )
            if name not in self._SETTINGS:
                hint = "; the mesh is `kpts` here" if name == "kpoints" else ""
                raise TypeError(
                    f"PM7 has no setting {name!r}{hint}. It takes {', '.join(self._SETTINGS)}."
                )
        changed = {}
        for name, value in kwargs.items():
            before = self.parameters.get(name)
            setattr(self, name, value)
            if self.parameters[name] != before:
                changed[name] = self.parameters[name]
        return changed

    def __setattr__(self, name, value):
        """Keep a setting, ``parameters`` and the cached results in step, however it is changed."""
        normalize = self._SETTINGS.get(name)
        if normalize is None:
            return super().__setattr__(name, value)
        value = normalize(value)
        if name in self.parameters and self.parameters[name] == value:
            return None
        super().__setattr__(name, value)
        self.parameters[name] = value
        self.reset()
        self._vib_cache = None
        self._extra_cache = {}
        return None

    # -- internals ---------------------------------------------------------------------

    def set_atoms(self, atoms):
        """ASE calls this from ``atoms.calc = calc``; that is the only reason it exists.

        Kept in its **own** attribute rather than assigned to ``self.atoms``. ASE's
        ``Calculator.calculate`` deliberately stores a *copy* there, because ``check_state``
        compares it against the live object to decide whether the geometry moved — parking a live
        reference in ``self.atoms`` would make every comparison a comparison of an object with
        itself, and the standard properties would never invalidate. The methods below key on the
        geometry's bytes each time they are called, so a live reference is exactly right for them.
        """
        self._bound_atoms = atoms

    def _resolve(self, atoms):
        """The `Atoms` to work on, with a message worth reading when there is none.

        The one the calculator is attached to comes first, as it is now. `self.atoms` is ASE's **copy**
        of whatever was last calculated: that one has not followed a later move, and belongs to
        another molecule when the calculator has been attached to a second since.
        """
        if atoms is None:
            atoms = self._bound_atoms if self._bound_atoms is not None else self.atoms
        if atoms is None:
            raise ValueError(
                "this PM7 calculator has no Atoms yet: pass one explicitly, e.g. "
                "calc.get_orbitals(atoms), or evaluate a property first "
                "(atoms.get_potential_energy()) so the calculator learns its system."
            )
        return atoms

    @staticmethod
    def _geometry_key(atoms):
        """An exact key for one geometry: species, positions, cell and periodicity, as bytes.

        Bytes rather than values so the comparison is bit-for-bit — a geometry that differs in the
        last bit misses, which is the conservative direction for a cache.
        """
        return (
            atoms.get_atomic_numbers().tobytes(),
            np.ascontiguousarray(atoms.get_positions(), dtype=float).tobytes(),
            np.ascontiguousarray(atoms.cell[:], dtype=float).tobytes(),
            tuple(bool(p) for p in atoms.pbc),
        )

    def _cached(self, tag, atoms, build):
        """Memoize `build()` under `tag` for this exact geometry, in the units of this class.

        Every caller gets a copy: writing into one must not change what the next one reads.

        One slot per tag, cleared whenever the geometry changes — the same invalidation rule ASE
        applies to `results`, applied to the things `results` cannot hold.
        """
        key = self._geometry_key(atoms)
        hit = self._extra_cache.get(tag)
        if hit is None or hit[0] != key:
            value = build()
            hit = (key, _in_our_units(value) if isinstance(value, dict) else value)
            self._extra_cache[tag] = hit
        return copy.deepcopy(hit[1])

    def _vibrational(self, atoms=None):
        """The whole vibrational group from **one** SCF and CPHF solve, cached per geometry.

        Frequencies, normal modes, IR intensities, dipole derivatives and the Hessian all fall out
        of the same solve, so asking for several must not pay for several.

        For a **periodic** system this is the zone centre, without the infrared part: there the
        intensities need a field response as well, which costs more than the frequencies and which a
        metal does not have. :meth:`_infrared` asks for it separately.
        """
        atoms = self._resolve(atoms)
        key = self._geometry_key(atoms)
        if self._vib_cache is not None and self._vib_cache[0] == key:
            return self._vib_cache[1]
        out = native.vibrations(
            atoms.get_atomic_numbers(),
            _bohr(atoms),
            hessian=True,
            frequencies=True,
            modes=True,
            ir=not np.asarray(atoms.get_pbc()).any(),
            **self._common(atoms),
        )
        self._vib_cache = (key, out)
        return out

    def _infrared(self, atoms):
        """The vibrational solve, with the infrared half present."""
        atoms = self._resolve(atoms)
        if not np.asarray(atoms.get_pbc()).any():
            return self._vibrational(atoms)
        return self._cached(
            "infrared",
            atoms,
            lambda: native.vibrations(
                atoms.get_atomic_numbers(),
                _bohr(atoms),
                hessian=True,
                frequencies=True,
                modes=True,
                ir=True,
                **self._common(atoms),
            ),
        )

    def _periodic_kwargs(self, atoms):
        """The periodic keywords for this ``Atoms``, or an empty dict for a molecule.

        Any combination of periodic directions works. Through 0.2.2 this raised for anything but
        a leading pattern -- ``pbc=(True, False, True)``, which is what an ``Atoms`` built as a
        slab along *y* has, was rejected rather than run, and reordering the cell was left to the
        user. The native layer now rotates the lattice vectors itself; ``pbc`` is passed straight
        through and any per-lattice-vector keyword (``kpoints``) rotates with it.
        """
        pbc = np.asarray(atoms.get_pbc(), dtype=bool)
        if not pbc.any():
            return {}
        cell = np.asarray(atoms.get_cell(), dtype=float)
        if not np.isfinite(cell).all() or np.allclose(cell[pbc], 0.0):
            raise ValueError("periodic Atoms need a non-degenerate cell")
        kwargs = {"cell": cell * ANGSTROM_TO_BOHR, "pbc": pbc}
        if self.kpts is not None:
            kwargs["kpoints"] = self.kpts
        if self.kpoint_shift is not None:
            kwargs["kpoint_shift"] = self.kpoint_shift
        if self.smearing is not None:
            kwargs["smearing"] = dict(zip(("kind", "width_ev", "order"), self.smearing))
        if self.pbc_mode is not None:
            kwargs["pbc_mode"] = self.pbc_mode
        return kwargs

    def _common(self, atoms):
        """The keywords of an exact calculation; refused for a calculator built with ``dandc=``."""
        if self.dandc is not None:
            raise PropertyNotImplementedError(
                "divide and conquer supplies energy and forces, and this would need the exact SCF. "
                "Drop `dandc=` for it."
            )
        return self._settings(atoms)

    def _settings(self, atoms):
        return dict(
            charge=self.charge,
            multiplicity=self.multiplicity,
            method=self.method,
            reference=self.reference,
            scf_tolerance=self.scf_tolerance,
            max_scf=self.max_scf,
            cphf_max_iterations=self.cphf_max_iterations,
            stability=self.stability,
            field=self._native_field(),
            dipole_origin=self.dipole_origin,
            exchange_cutoff=self.exchange_cutoff,
            use_diis=self.use_diis,
            **self._periodic_kwargs(atoms),
        )

    def _native_field(self):
        """The field, V/Å here and in atomic units there."""
        if self.field is None:
            return None
        return native._converted(self.field, EV_TO_HARTREE * BOHR_TO_ANGSTROM)

    def _common_without_cell(self, atoms):
        """[`_common`] minus `cell`, for the entry points that take it positionally.

        `_common` already folds in `_periodic_kwargs`, so spreading that a second time alongside
        it passes `pbc` and `kpoints` twice and Python rejects the call outright. Every periodic
        method here did exactly that when it was written, which made `get_phonons`, `get_dfpt` and
        `get_born_charges` raise `TypeError` on any `Atoms` with `pbc` set — the tests exercised
        `native.*` directly and never went through the calculator.
        """
        return {k: v for k, v in self._common(atoms).items() if k != "cell"}

    def _with_field(self, atoms):
        """[`_common_without_cell`] for the responses that can be asked for in the calculator's field."""
        common = self._common_without_cell(atoms)
        return {k: v for k, v in common.items() if k != "dipole_origin"}

    def _field_free(self, atoms):
        """[`_common_without_cell`] for the entry points that solve for a field of their own.

        They start from the ground state without a field, so a calculator that has one is refused.
        """
        if self.field is not None:
            raise ValueError(
                "this response is that of the crystal without a field, and the calculator was built "
                "with `field=`. Use a calculator without it"
            )
        common = self._common_without_cell(atoms)
        return {k: v for k, v in common.items() if k not in ("field", "dipole_origin")}

    def _stress_per_volume(self, out):
        """``dE/dε`` over the volume of the ``Atoms`` cell, or ``None`` where it has none.

        The library divides by what repeats: a volume, an area or a length. ASE multiplies by
        ``atoms.get_volume()`` wherever it uses a stress, so a slab's has to be divided by the
        vacuum along with the rest.
        """
        if "stress_voigt" not in out:
            return None
        stress = out["stress_voigt"]
        pbc = np.asarray(self.atoms.get_pbc(), dtype=bool)
        if pbc.all():
            return stress
        volume = abs(np.linalg.det(self.atoms.cell[:]))
        if volume < 1.0e-12:
            return None
        rows = self.atoms.cell[:][pbc]
        measure = np.linalg.norm(rows[0] if len(rows) == 1 else np.cross(rows[0], rows[1]))
        return stress * measure / volume

    def _store_periodic(self, out):
        for key in (
            "fermi_ev",
            "entropy_ev",
            "n_kpoints",
            "ewald_ev",
            "background_ev",
            "makov_payne_ev",
            "pressure_gpa",
            "volume_angstrom3",
        ):
            if key in out:
                self.results[key] = out[key]
        stress = self._stress_per_volume(out)
        if stress is not None:
            # ASE wants the Voigt 6-vector [xx, yy, zz, yz, xz, xy] in eV/A^3, positive under
            # tension. Getting the order or the sign wrong here does not fail loudly — it makes
            # a cell relaxation walk the wrong way — so it is pinned by a round-trip test.
            self.results["stress"] = stress

    def _calculate_dandc(self, numbers, positions, properties):
        """The linear-scaling route, for a calculator built with ``dandc=``.

        Divide and conquer supplies the energy and the forces and nothing else. The properties it
        cannot supply are **refused by name** rather than served from a quietly-substituted exact
        SCF: a caller who asked for the approximate solver and silently received the exact one
        would have no way to tell, and the whole point of choosing this solver is that the exact
        one is unaffordable at that size.
        """
        wanted = set(properties)
        unsupported = wanted - {"energy", "free_energy", "forces"}
        if unsupported:
            raise PropertyNotImplementedError(
                f"divide and conquer supplies energy and forces; {sorted(unsupported)} "
                "would need the exact SCF. Drop `dandc=` for those, or ask for energy and "
                "forces only."
            )
        options = self._settings(self.atoms)
        for name, setting in (
            ("kpoints", "kpts"), ("kpoint_shift", "kpoint_shift"), ("smearing", "smearing")
        ):
            if name in options:
                raise ValueError(
                    f"divide and conquer samples the crystal by its buffer, so `{setting}` does "
                    "not apply to it"
                )
        dandc = dict(self.dandc)
        if "buffer" in dandc and dandc["buffer"] is not True:
            dandc["buffer"] = native._converted(native._length(dandc["buffer"]), ANGSTROM_TO_BOHR)
        out = native.divide_and_conquer(numbers, positions, **options, **dandc)
        self.results["energy"] = out["energy_ev"]
        # The orbitals of all subsystems are filled from one Fermi level with a small width, and the forces
        # are the derivatives of this energy.
        self.results["free_energy"] = out["free_energy_ev"]
        self.results["forces"] = np.array(out["forces_ev_per_angstrom"], dtype=float)
        for key in (
            "heat_of_formation_kcal",
            "fermi_ev",
            "entropy_ev",
            "subsystems",
            "largest_subsystem",
            "stored_density_elements",
        ):
            if key in out:
                self.results[key] = out[key]

    # -- ASE interface -----------------------------------------------------------------

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        # ASE's `get_property` passes `atoms=None` when it already believes the calculator knows
        # its system, and `Calculator.calculate` only stores a copy when it is given one — so on a
        # calculator that has never run, `self.atoms` stayed `None` and the next line died on it.
        atoms = self._resolve(atoms)
        super().calculate(atoms, properties, system_changes)
        numbers = self.atoms.get_atomic_numbers()
        positions = _bohr(self.atoms)
        periodic = bool(np.asarray(self.atoms.get_pbc()).any())

        if self.dandc is not None:
            self._calculate_dandc(numbers, positions, properties)
            return

        # Stress, forces, and energy all come from one SCF, so a request for any of them that
        # includes stress is served by the single periodic call.
        # A field has no stress here, so under one the forces are asked for alone.
        fielded = self.field is not None and any(self.field)
        if "stress" in properties and not periodic:
            raise PropertyNotImplementedError("a molecule has no stress: none of `pbc` is set")
        if "stress" in properties or (periodic and "forces" in properties and not fielded):
            out = _in_our_units(native.stress(numbers, positions, **self._common(self.atoms)))
            self.results["forces"] = np.array(out["forces_ev_per_angstrom"], dtype=float)
            self.results["energy"] = out["energy_ev"]
            self.results["free_energy"] = out["free_energy_ev"]
            self.results["heat_of_formation_kcal"] = out["heat_of_formation_kcal"]
            self._store_periodic(out)
            if "stress" in properties and "stress" not in self.results:
                raise ValueError(
                    "ASE's stress is per unit volume, and this cell has no volume: give the open "
                    "directions a vector, or use pm7_rs.native.stress for eV per area or length"
                )
        elif "forces" in properties:
            # A gradient call already performs the SCF and returns its energy. Reuse it for
            # normal ASE force/optimization steps instead of an extra single-point SCF first.
            force = native.forces(numbers, positions, **self._common(self.atoms))
            self.results["forces"] = np.asarray(force["forces_ev_per_angstrom"], dtype=float)
            self.results["energy"] = force["energy_ev"]
            self.results["free_energy"] = force["free_energy_ev"]
            self.results["heat_of_formation_kcal"] = force["heat_of_formation_kcal"]

        need_point = (
            "charges" in properties
            or "dipole" in properties
            or (
                ("energy" in properties or "free_energy" in properties)
                and "forces" not in properties
                and "stress" not in properties
            )
        )
        if need_point:
            point = _in_our_units(
                native.single_point(numbers, positions, **self._common(self.atoms))
            )
            self.results["energy"] = point["energy_ev"]
            self.results["free_energy"] = point["free_energy_ev"]
            self.results["charges"] = np.asarray(point["charges"], dtype=float)
            self.results["dipole"] = np.asarray(point["dipole_debye"], dtype=float) * DEBYE_TO_E_ANGSTROM
            self.results["heat_of_formation_kcal"] = point["heat_of_formation_kcal"]
            self.results["unrestricted"] = point["unrestricted"]
            # ``<S²>``, MOPAC's ``(S**2)``, or ``None`` for a restricted run. A UHF determinant is
            # not a spin eigenfunction, and how far this sits above ``S(S+1)`` is the only thing in
            # the output that says so — which matters most for ``stability="follow"``, where the
            # answer is a broken-symmetry solution on purpose.
            self.results["spin_squared"] = point["spin_squared"]
            self._store_periodic(point)

        # Everything that comes out of one Hessian is computed together, and only when one of
        # them is explicitly requested.
        #
        # This is the project's single lazy mechanism, not a second one: ASE's own
        # `get_property` / `results` / `check_state` machinery already caches per geometry and
        # invalidates on a move, so grouping here means a caller can ask for frequencies and then
        # IR intensities and pay for exactly one CPHF solve. A normal energy or forces cycle never
        # touches any of it.
        if self._VIBRATIONAL.intersection(properties):
            # Only `hessian` can live in `results` — the other four are not in
            # `implemented_properties` and ASE would refuse to hand them back. They are reached
            # through `_vibrational`, which is the same cache this call fills, so requesting the
            # Hessian here and the frequencies afterwards is still one solve.
            out = self._vibrational(atoms)
            self.results["hessian"] = np.array(out["hessian_ev_per_angstrom2"], dtype=float)

    def get_gradient(self, atoms=None) -> np.ndarray:
        """Energy **gradient** ∂E/∂x in eV/Å (= −forces), shape (N, 3). Forces themselves
        come from the standard ASE ``get_forces(atoms)`` on the base ``Calculator``."""
        return -np.asarray(self.get_property("forces", self._resolve(atoms)), dtype=float)

    def get_hessian(self, atoms=None) -> np.ndarray:
        """Analytic Cartesian **Hessian** in eV/Å², shape (3N, 3N). Declared in
        ``implemented_properties`` but computed **lazily** — only this call (or
        ``get_property("hessian")``) triggers it, never a normal energy/forces cycle. Routed
        through ASE's property machinery so the result is cached per geometry.

        Molecules **and** periodic cells: a periodic system gives the zone-centre force
        constants, from the periodic analytic Hessian at Γ and from the perturbation solver at
        ``q = 0`` on a k mesh. For other wavevectors use :meth:`get_dfpt` or :meth:`get_phonons`,
        which is also what ``ase.phonons.Phonons`` would be reaching for."""
        return self.get_property("hessian", self._resolve(atoms))

    def get_stress(self, atoms=None) -> np.ndarray:
        """Analytic **stress** in ASE's Voigt order ``[xx, yy, zz, yz, xz, xy]``, eV/Å³.

        Positive under tension. Periodic systems only."""
        return self.get_property("stress", self._resolve(atoms))

    def get_frequencies(self, atoms=None) -> np.ndarray:
        """Harmonic frequencies in cm⁻¹, ascending; negative means imaginary.

        Part of the vibrational group — see :meth:`get_ir_intensities`."""
        return np.array(self._vibrational(atoms)["frequencies_cm"], dtype=float)

    def get_normal_modes(self, atoms=None) -> np.ndarray:
        """Cartesian normal modes as the **columns** of a ``(3N, n)`` array, unit-normalized.

        ``n`` is ``3N − 6`` for a non-linear molecule and ``3N − 5`` for a linear one: the
        rigid-body subspace is projected out of the mass-weighted Hessian rather than filtered out
        of the spectrum, so there are no columns for it to occupy. A periodic cell keeps all ``3N``,
        because a branch index has to mean the same thing at every wavevector.
        """
        return np.array(self._vibrational(atoms)["cartesian_modes"], dtype=float)

    def get_ir_intensities(self, atoms=None) -> np.ndarray:
        """Double-harmonic IR intensities per mode, km/mol.

        One of the **vibrational group** — ``hessian``, ``frequencies``, ``normal_modes``,
        ``ir_intensities`` and ``dipole_derivatives``. Requesting any one of them computes the
        whole group from a single SCF and CPHF solve and caches it against the geometry, so
        asking for frequencies and then intensities costs one calculation, not two. None of them
        is touched by an ordinary energy or forces cycle.

        Physically meaningful only at a stationary point. For a crystal these are per unit cell,
        for the zone-centre modes at their transverse frequencies, and come from the Born effective
        charges in a solve of their own; a metal has none.

        ASE has no standard ``ir`` property, so these names are deliberately *not* in
        ``implemented_properties``; ``ase.vibrations.Infrared`` also works against this
        calculator's ``dipole``, by finite differences, if you would rather use ASE's own driver.
        """
        return np.array(self._infrared(atoms)["ir_intensities_km_per_mol"], dtype=float)

    def get_ir_spectrum(self, atoms=None) -> dict:
        """Frequencies, IR intensities and normal modes together, from one solve.

        The same numbers :meth:`get_frequencies`, :meth:`get_ir_intensities` and
        :meth:`get_normal_modes` return, handed back in one dictionary for callers who want the
        whole spectrum — plotting it, say — without three attribute lookups. Costs nothing extra:
        they all come out of the same cached solve.
        """
        out = self._infrared(atoms)
        return {
            "frequencies_cm": np.array(out["frequencies_cm"], dtype=float),
            "ir_intensities_km_per_mol": np.array(
                out["ir_intensities_km_per_mol"], dtype=float
            ),
            "cartesian_modes": np.array(out["cartesian_modes"], dtype=float),
            "dipole_derivatives_debye_per_angstrom": np.array(
                out["dipole_derivatives_debye_per_angstrom"], dtype=float
            ),
        }

    def get_dipole_breakdown(self, atoms=None) -> dict:
        """The dipole split into its terms, in Debye, rather than as one vector.

        ASE's standard ``dipole`` property is the total in e·Å. This is the same quantity with its
        **point-charge**, **s–p hybrid** and **p–d hybrid** parts separate, mirroring MOPAC's
        ``POINT-CHG./HYBRID/SUM`` print. The p–d term is what a d-bearing atom contributes and
        what `pm7-rs` ≤ 0.2.0 omitted entirely; seeing it separately is how you tell.
        """
        atoms = self._resolve(atoms)
        point = self._cached(
            "single_point",
            atoms,
            lambda: native.single_point(
                atoms.get_atomic_numbers(), _bohr(atoms), **self._common(atoms)
            ),
        )
        return {
            key: np.array(point[key], dtype=float)
            for key in (
                "dipole_debye",
                "dipole_point_charge_debye",
                "dipole_sp_hybrid_debye",
                "dipole_pd_hybrid_debye",
            )
            if key in point
        }

    def get_dipole_derivatives(self, atoms=None) -> np.ndarray:
        """The dense (3, 3N) dipole-derivative tensor ∂μ/∂x, in Debye/Å.

        Taken about the **input coordinate origin** regardless of ``dipole_origin``: a moving
        origin would make the tensor convention-dependent for an ion. See ``docs/theory.md``
        convention C-8."""
        return np.array(
            self._infrared(atoms)["dipole_derivatives_debye_per_angstrom"], dtype=float
        )

    def get_orbitals(self, atoms=None) -> dict:
        """Orbital energies, coefficients and occupations for both spin channels.

        Its own group: nothing in the vibrational set needs it and it needs nothing from them, so
        it is one plain SCF. Returns the dictionary :func:`pm7_rs.native.orbitals` produces,
        including ``ao_labels`` so the coefficient matrix can be read directly."""
        atoms = self._resolve(atoms)
        return self._cached(
            "orbitals",
            atoms,
            lambda: native.orbitals(
                atoms.get_atomic_numbers(), _bohr(atoms), **self._common(atoms)
            ),
        )

    # -- periodic properties -----------------------------------------------------------
    #
    # These take an explicit argument (a q path, a supercell, a LO–TO direction), so they are not
    # ASE "properties": there is nothing for `get_property` to key on. They cache on **the
    # geometry and the argument together**, which is the part `results` could not express —
    # asking for the same q path twice must not solve it twice, and asking for a different one
    # must not be handed the first one's answer.

    def _require_cell(self, atoms, what):
        if not atoms.cell.rank or not np.any(atoms.pbc):
            raise ValueError(f"{what} need a periodic cell; this Atoms object has none")
        return atoms.cell[:] * ANGSTROM_TO_BOHR

    def get_phonons(
        self,
        qpoints,
        atoms=None,
        *,
        supercell=(1, 1, 1),
        acoustic_sum_rule=True,
        lo_to_direction=None,
    ):
        """Phonon frequencies in cm⁻¹ at each **fractional** q, via a force-constant supercell.

        Exact at every q commensurate with ``supercell`` and Fourier-interpolated between, so a
        dispersion needs at least ``(2, 2, 2)`` and the force constants must have decayed inside
        whatever you pick. For arbitrary q with no supercell at all, use :meth:`get_dfpt`.

        **The calculator's ``kpts`` does not apply here**, and is not forwarded. Force constants
        come from the supercell's Γ point, and Γ of an ``n₁×n₂×n₃`` supercell *is* the
        ``n₁×n₂×n₃`` mesh of the cell — so ``supercell`` is the Brillouin-zone sampling knob for
        this route and ``kpts`` would be a second, contradictory one. It still governs the
        energies and forces this same calculator produces, and it does apply to :meth:`get_dfpt`,
        which samples k and solves the response at each q directly.

        ``lo_to_direction`` (Cartesian, not normalized) adds ``frequencies_cm_lo_to`` — the
        zone-centre frequencies with the non-analytic LO–TO term along that direction. It is
        opt-in and the direction is required, because the ``q → 0`` limit is direction dependent.
        It costs a field response on top of the force constants, and is zero in a chain or a slab.

        The result also carries ``modes`` and ``cartesian_modes`` from 0.2.3 — the polarization
        vectors, which this route computed and discarded through 0.2.2. See
        :meth:`get_phonon_modes` for them as complex arrays rather than ``(real, imag)`` pairs.
        """
        atoms = self._resolve(atoms)
        cell = self._require_cell(atoms, "phonons")
        tag = (
            "phonons",
            _hashable(qpoints),
            tuple(int(n) for n in supercell),
            acoustic_sum_rule,
            _hashable(lo_to_direction),
        )
        common = {
            k: v
            for k, v in self._common_without_cell(atoms).items()
            if k not in ("kpoints", "kpoint_shift")
        }
        return self._cached(
            tag,
            atoms,
            lambda: native.phonons(
                atoms.get_atomic_numbers(),
                _bohr(atoms),
                cell,
                qpoints,
                supercell=supercell,
                acoustic_sum_rule=acoustic_sum_rule,
                lo_to_direction=lo_to_direction,
                **common,
            ),
        )

    def get_scf_stability(self, atoms=None):
        """Is the converged SCF solution a minimum, or only a stationary point?

        Returns the dict :func:`pm7_rs.native.scf_stability` produces: ``lowest_ev`` for the
        spin-preserving channel, ``lowest_triplet_ev`` for the spin-breaking one (``None`` when the
        solution is already unrestricted), and ``unstable``. Negative curvature means a saddle.

        Worth asking whenever a bond is being stretched — a dissociation curve, a transition state,
        a scan. A closed-shell solution that is perfectly good at equilibrium can be 100 kcal/mol
        above the right answer once pulled apart, with every step converged, and only the triplet
        channel sees it. Pass ``stability="follow"`` to ``PM7(...)`` to act on it rather than only
        measure it.
        """
        atoms = self._resolve(atoms)
        return native.scf_stability(
            atoms.get_atomic_numbers(),
            _bohr(atoms),
            **self._common(atoms),
        )

    def get_phonon_modes(self, qpoints, atoms=None, *, route="supercell", **kwargs):
        """Phonon frequencies **and polarization vectors**, as complex arrays.

        ``(frequencies, modes, cartesian_modes)``: ``frequencies[i]`` is ascending cm⁻¹ at q point
        ``i`` (negative means imaginary), and ``modes[i]`` is a complex ``(3N, 3N)`` array with
        **one mode per column**, in that same order. ``modes`` are eigenvectors of the mass-weighted
        dynamical matrix, unit norm per column; ``cartesian_modes`` are the Cartesian displacements
        ``m⁻¹ᐟ² e``, renormalized — the ones to move atoms along.

        This is :meth:`get_phonons` (or :meth:`get_dfpt`, with ``route="dfpt"``) with the
        ``(real, imag)`` pairs assembled into complex arrays, which is what a caller wants nine
        times out of ten. Everything else goes through as keywords, so ``supercell=``,
        ``acoustic_sum_rule=`` and the DFPT solver controls all apply as usual::

            freqs, modes, cart = calc.get_phonon_modes([(0, 0, 0)], supercell=(2, 2, 2))
            softest = cart[0][:, 0].real.reshape(-1, 3)     # displacement pattern, one row per atom
            atoms.positions += 0.1 * softest                # push the structure along it

        A note about the phase: away from the zone centre these are genuinely complex, because a
        phonon at ``q`` is ``u_A ∝ e_A e^{iq·R_A}``. Taking ``.real`` is only meaningful at ``q``
        where every Bloch phase is ``±1`` — the zone centre, and the zone-boundary points.
        """
        if route not in ("supercell", "dfpt"):
            raise ValueError(f"route must be 'supercell' or 'dfpt', not {route!r}")
        out = (
            self.get_dfpt(qpoints, atoms, **kwargs)
            if route == "dfpt"
            else self.get_phonons(qpoints, atoms, **kwargs)
        )
        complex_of = lambda pair: np.asarray(pair[0]) + 1j * np.asarray(pair[1])  # noqa: E731
        return (
            [np.asarray(f) for f in out["frequencies_cm"]],
            [complex_of(m) for m in out["modes"]],
            [complex_of(m) for m in out["cartesian_modes"]],
        )

    def get_band_structure(self, path=None, atoms=None, *, npoints=50):
        """Band energies along a k path.

        ``path`` may be an ASE :class:`~ase.dft.kpoints.BandPath` (from
        ``atoms.cell.bandpath(...)``), a path string such as ``"GXWL"``, or an explicit sequence of
        **fractional** k points. Given a ``BandPath`` or a string this returns an ASE
        :class:`~ase.spectrum.band_structure.BandStructure`, so ``.plot()`` works; given bare k
        points it returns the underlying dict, because a ``BandStructure`` cannot be built without
        a path to label the axis with.

        **Not** ASE's inherited ``Calculator.band_structure()``. That one reconstructs a band
        structure from a completed SCF through ``get_eigenvalues`` / ``get_ibz_k_points``, so it
        can only ever return the mesh the SCF ran on. This runs a fresh non-self-consistent
        diagonalization at whatever k points you ask for, which is what a dispersion needs — the
        two have the same name in the namespace and are not the same calculation.
        """
        atoms = self._resolve(atoms)
        cell = self._require_cell(atoms, "band structures")

        band_path = None
        if path is None or isinstance(path, str):
            band_path = atoms.cell.bandpath(path, npoints=npoints, pbc=atoms.pbc)
        elif hasattr(path, "kpts") and hasattr(path, "cell"):
            band_path = path
        kpath = band_path.kpts if band_path is not None else path

        tag = ("bands", _hashable(np.asarray(kpath, dtype=float)))
        out = self._cached(
            tag,
            atoms,
            lambda: native.band_structure(
                atoms.get_atomic_numbers(),
                _bohr(atoms),
                cell,
                kpath,
                **self._common_without_cell(atoms),
            ),
        )
        if band_path is None:
            return out

        from ase.spectrum.band_structure import BandStructure

        # `(spins, kpoints, bands)`: an unrestricted cell has two spin channels.
        channels = [out["energies_ev"]]
        if "energies_beta_ev" in out:
            channels.append(out["energies_beta_ev"])
        return BandStructure(
            band_path, np.asarray(channels, dtype=float), reference=out["fermi_ev"]
        )

    def get_dfpt(
        self,
        qpoints,
        atoms=None,
        *,
        lo_to_direction=None,
        dfpt_tolerance=None,
        dfpt_max_iterations=None,
        dfpt_mixing=None,
    ):
        """Phonons at arbitrary **fractional** q by perturbation theory — no supercell.

        Raises if the linear response fails to converge, rather than returning a number: the
        response is a linear fixed point, so a failure is a divergence, not a near miss. The three
        solver controls are the ones to reach for when it does: a looser ``dfpt_tolerance``, a
        larger ``dfpt_max_iterations``, or a smaller ``dfpt_mixing``. They stopped at this boundary
        until v0.2.2 — ``native.dfpt`` took them and the calculator did not, so the only way to
        touch them from ASE was to leave ASE.

        The cache key carries them, so changing one re-solves rather than handing back the previous
        settings' answer.
        """
        atoms = self._resolve(atoms)
        cell = self._require_cell(atoms, "DFPT phonons")
        settings = {
            "lo_to_direction": lo_to_direction,
            "dfpt_tolerance": dfpt_tolerance,
            "dfpt_max_iterations": dfpt_max_iterations,
            "dfpt_mixing": dfpt_mixing,
        }
        return self._cached(
            (
                "dfpt",
                _hashable(qpoints),
                _hashable(lo_to_direction),
                tuple(sorted((k, v) for k, v in settings.items() if k != "lo_to_direction")),
            ),
            atoms,
            lambda: native.dfpt(
                atoms.get_atomic_numbers(),
                _bohr(atoms),
                cell,
                qpoints,
                **settings,
                **self._common_without_cell(atoms),
            ),
        )

    def get_born_charges(
        self,
        atoms=None,
        *,
        lo_to_direction=None,
        dfpt_tolerance=None,
        dfpt_max_iterations=None,
        dfpt_mixing=None,
    ):
        """Born effective charges, ``eps_inf``, and optionally the LO–TO term.

        ``born_charges[A][a][b]`` is ``d²E/df_a dR_{A,b}`` in units of the elementary charge, with
        **a the field index and b the displacement index**. See :func:`pm7_rs.native.born_charges`
        for what PM7 does and does not get right here — ``born_charges`` is quantitative,
        ``dielectric`` is a quarter to a third low. A metal has neither.
        """
        atoms = self._resolve(atoms)
        cell = self._require_cell(atoms, "Born charges")
        common = self._with_field(atoms)
        settings = {
            "dfpt_tolerance": dfpt_tolerance,
            "dfpt_max_iterations": dfpt_max_iterations,
            "dfpt_mixing": dfpt_mixing,
        }
        return self._cached(
            ("born", _hashable(lo_to_direction), tuple(sorted(settings.items()))),
            atoms,
            lambda: native.born_charges(
                atoms.get_atomic_numbers(),
                _bohr(atoms),
                cell,
                lo_to_direction=lo_to_direction,
                **settings,
                **common,
            ),
        )

    def get_polarizability(self, atoms=None, *, long_range=None, **solver):
        """The cell's electronic polarizability ``∂μ/∂f``, in e·Bohr per V/Bohr; multiplied by
        −27.211 it is the physical one in Bohr³.

        Defined in every dimensionality, where ``eps_inf`` is not: use this for a chain or a slab
        and :meth:`get_dielectric_with_extent` when you are ready to say where the material stops.
        """
        atoms = self._resolve(atoms)
        cell = self._require_cell(atoms, "a polarizability")
        tag = ("polarizability", long_range, tuple(sorted(solver.items())))
        return self._cached(
            tag,
            atoms,
            lambda: native.polarizability(
                atoms.get_atomic_numbers(),
                _bohr(atoms),
                cell,
                long_range=long_range,
                **self._field_free(atoms),
                **solver,
            ),
        )

    def get_static_dielectric(self, atoms=None, **solver):
        """``eps^0``: the clamped-ion tensor plus the ionic term, for a 3-D cell.

        **Read ``soft_optical_modes``.** Non-zero means the geometry is not a minimum and the
        ionic term is missing what those modes would have contributed. ``skipped_modes`` is the
        acoustic branch and is always three.
        """
        atoms = self._resolve(atoms)
        cell = self._require_cell(atoms, "a static dielectric tensor")
        return self._cached(
            ("static_dielectric", tuple(sorted(solver.items()))),
            atoms,
            lambda: native.static_dielectric(
                atoms.get_atomic_numbers(),
                _bohr(atoms),
                cell,
                **self._field_free(atoms),
                **solver,
            ),
        )

    def get_dielectric_origin_sensitivity(self, offset, atoms=None, **solver):
        """How much ``alpha`` (e·Bohr per V/Bohr) moves when the cell is translated by ``offset`` (**Bohr**).

        Near machine precision means the position operator's periodicity argument holds for this
        system. A large value means the polarizability is a statement about the origin.
        """
        atoms = self._resolve(atoms)
        cell = self._require_cell(atoms, "an origin sensitivity")
        return EV_TO_HARTREE * self._cached(
            ("origin_sensitivity", _hashable(offset), tuple(sorted(solver.items()))),
            atoms,
            lambda: native.dielectric_origin_sensitivity(
                atoms.get_atomic_numbers(),
                _bohr(atoms),
                cell,
                offset,
                **self._field_free(atoms),
                **solver,
            ),
        )

    def get_berry_polarization(self, atoms=None, *, strings=16, **solver):
        """Berry-phase electronic polarization, defined modulo the returned ``quantum``.

        Compare two of these with their difference reduced onto the nearest branch, never by
        subtracting ``polarization`` — a displacement that crosses a branch makes the raw
        difference wrong by exactly one quantum.
        """
        atoms = self._resolve(atoms)
        cell = self._require_cell(atoms, "a Berry phase")
        return self._cached(
            ("berry", strings, tuple(sorted(solver.items()))),
            atoms,
            lambda: native.berry_polarization(
                atoms.get_atomic_numbers(),
                _bohr(atoms),
                cell,
                strings=strings,
                **self._field_free(atoms),
                **solver,
            ),
        )

    def get_finite_field(self, field, divisions, atoms=None, **solver):
        """Converge the cell in a finite field applied **along** a periodic direction.

        For a field orthogonal to every lattice vector, use ``PM7(field=...)`` instead — that is an
        ordinary calculation and this machinery is not needed. Along a periodic direction the
        ``E·R`` potential is unbounded, so this minimizes the electric enthalpy instead.

        ``field`` is a physical field in volts/Bohr (and ``field_tolerance`` is in eV), where ``PM7(field=...)`` is in volts/Angstrom with
        MOPAC's opposite sign. ``divisions`` is the k mesh and the string length at once; an axis the
        field touches needs at least three points.
        """
        atoms = self._resolve(atoms)
        cell = self._require_cell(atoms, "a finite field")
        common = {
            k: v
            for k, v in self._field_free(atoms).items()
            if k not in ("kpoints", "kpoint_shift", "smearing")
        }
        if solver.get("field_tolerance") is not None:
            solver["field_tolerance"] *= EV_TO_HARTREE
        return self._cached(
            ("finite_field", _hashable(field), _hashable(divisions),
             tuple(sorted(solver.items()))),
            atoms,
            lambda: native.finite_field(
                atoms.get_atomic_numbers(),
                _bohr(atoms),
                cell,
                divisions,
                native._converted(field, EV_TO_HARTREE),
                **common,
                **solver,
            ),
        )

    def get_dielectric_with_extent(
        self,
        atoms=None,
        *,
        slab_thickness=None,
        wire_cross_section=None,
        dfpt_tolerance=None,
        dfpt_max_iterations=None,
        dfpt_mixing=None,
    ):
        """``eps_inf`` for a chain or a slab, which needs an assigned extent.

        ``get_born_charges`` leaves ``dielectric`` as the identity below three dimensions, because
        ``eps`` needs a volume and a slab's cell has an area. Give a ``slab_thickness`` (Bohr) or a
        ``wire_cross_section`` (Bohr²) — exactly one, and required, because a supercell says where
        the atoms are and not where the material stops.

        The result also carries ``sheet_parallel_bohr`` and ``sheet_perpendicular_bohr``, which are
        **free of the extent** and are what a slab can quote without choosing one, and
        ``axis_mixing``, which says how much the per-principal-axis depolarization assumed.
        """
        atoms = self._resolve(atoms)
        cell = self._require_cell(atoms, "a dielectric tensor with an assigned extent")
        common = self._with_field(atoms)
        settings = {
            "slab_thickness": slab_thickness,
            "wire_cross_section": wire_cross_section,
            "dfpt_tolerance": dfpt_tolerance,
            "dfpt_max_iterations": dfpt_max_iterations,
            "dfpt_mixing": dfpt_mixing,
        }
        return self._cached(
            ("extent", tuple(sorted(settings.items(), key=lambda kv: kv[0]))),
            atoms,
            lambda: native.dielectric_with_extent(
                atoms.get_atomic_numbers(),
                _bohr(atoms),
                cell,
                **settings,
                **common,
            ),
        )

    def write_molden(self, path=None, atoms=None, *, basis="sto-6g", comment=None):
        """The converged wavefunction in Molden format.

        Writes to ``path`` if given and returns the text either way. Molecules only — Molden's
        ``[MO]`` section is a list of molecular orbitals, not Bloch states.
        """
        atoms = self._resolve(atoms)
        if self._periodic_kwargs(atoms):
            raise NotImplementedError(
                "a Molden file lists molecular orbitals, not the Bloch states of a cell; turn "
                "the periodicity off to write the isolated molecule"
            )
        text = native.molden(
            atoms.get_atomic_numbers(),
            _bohr(atoms),
            basis=basis,
            comment=comment,
            **self._common(atoms),
        )
        if path is not None:
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(text)
        return text


__all__ = ["PM7"]
