# SPDX-License-Identifier: GPL-3.0-or-later
"""``pm7_rs.native`` with its arguments and unnamed results in Ångström and eV.

What the package compares with, the reference programs and the published numbers, is in Ångström and
eV, and so is every number these tests were written with before the package went to atomic units. Tests
of the units themselves are in ``test_units.py``.
"""

import inspect

import numpy as np

import pm7_rs.native as _native
from pm7_rs.constants import ANGSTROM_TO_BOHR, BOHR_TO_ANGSTROM, EV_TO_HARTREE, HARTREE_TO_EV

#: What an argument in Ångström or eV is multiplied by.
ARGUMENTS = {
    "positions": ANGSTROM_TO_BOHR,
    "cell": ANGSTROM_TO_BOHR,
    "buffer": ANGSTROM_TO_BOHR,
    "dandc": ANGSTROM_TO_BOHR,
    "gtol": EV_TO_HARTREE,
    "stress_tol": EV_TO_HARTREE,
    "field_tolerance": EV_TO_HARTREE,
}
#: What a result in atomic units is multiplied by.
RESULTS = {
    "eigenvalues": 1822.888486209 * HARTREE_TO_EV * ANGSTROM_TO_BOHR**2,
    "softest_kept": 1822.888486209 * HARTREE_TO_EV * ANGSTROM_TO_BOHR**2,
    "polarizability": EV_TO_HARTREE,
    "max_stress": HARTREE_TO_EV,
    "field": HARTREE_TO_EV,
}


def _scaled(value, factor):
    if value is None or isinstance(value, bool):
        return value
    try:
        scaled = np.asarray(value, dtype=float) * factor
    except (TypeError, ValueError):
        return value  # for the package to refuse
    return float(scaled) if scaled.ndim == 0 else scaled


def _back(out):
    if not isinstance(out, dict):
        return out
    for key, factor in RESULTS.items():
        if out.get(key) is not None:
            out[key] = out[key] * factor
    for key in ("stress", "stress_voigt"):
        if key in out:
            (named,) = [k for k in out if k.startswith(f"{key}_ev_per_angstrom")]
            out[key] = out[named]
    for step in out.get("trajectory", ()):
        _back(step)
    return out


def _wrap(name, function):
    signature = inspect.signature(function)

    def call(*args, **kwargs):
        try:
            given = signature.bind(*args, **kwargs)
        except TypeError:
            return function(*args, **kwargs)
        rest = given.arguments
        for key, factor in ARGUMENTS.items():
            if key in rest:
                rest[key] = _scaled(rest[key], factor)
        if rest.get("field") is not None:
            # `finite_field` takes volts/Bohr, everything else volts/Angstrom.
            unit = 1.0 if name == "finite_field" else BOHR_TO_ANGSTROM
            rest["field"] = _scaled(rest["field"], unit * EV_TO_HARTREE)
        smearing = rest.get("smearing")
        if isinstance(smearing, (tuple, list)) and len(smearing) > 1:
            rest["smearing"] = dict(zip(("kind", "width_ev", "order"), smearing))
        out = function(*given.args, **given.kwargs)
        return out * EV_TO_HARTREE if name == "dielectric_origin_sensitivity" else _back(out)

    call.__name__ = name
    return call


for _name in _native.__all__:
    if _name != "Vibrations":
        globals()[_name] = _wrap(_name, getattr(_native, _name))


class Vibrations(_native.Vibrations):
    def __init__(self, numbers, positions, *args, **kwargs):
        positions = _scaled(positions, ANGSTROM_TO_BOHR)
        if "cell" in kwargs:
            kwargs["cell"] = _scaled(kwargs["cell"], ANGSTROM_TO_BOHR)
        super().__init__(numbers, positions, *args, **kwargs)


def __getattr__(name):
    return getattr(_native, name)
