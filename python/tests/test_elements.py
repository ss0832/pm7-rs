# SPDX-License-Identifier: GPL-3.0-or-later
"""Every element with every variant of the method, against MOPAC.

``mopac_elements.json`` holds one small fluoride of each element with the heat of formation MOPAC gives
it: a diatomic where both programs meet one electronic state, and otherwise the tetra-, penta- or
hexafluoride. The heat of formation takes in every parameter of the element that a fluoride can reach.
Thorium is not among them, since MOPAC 23.2.5 stops on it for want of a van der Waals radius.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import angstrom as native

ROWS = json.loads((Path(__file__).parent / "mopac_elements.json").read_text())["rows"]
SYMBOLS = (
    "X H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr "
    "Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb "
    "Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi"
).split()


@pytest.mark.parametrize("row", ROWS, ids=[f"{r[3][0][0]}-{r[0]}" for r in ROWS])
def test_an_element_has_the_heat_of_formation_of_mopac(row):
    method, charge, multiplicity, atoms, heat = row
    numbers = [SYMBOLS.index(a[0]) for a in atoms]
    out = native.single_point(numbers, [a[1:] for a in atoms], charge, multiplicity, method)
    assert out["heat_of_formation_kcal"] == pytest.approx(heat, abs=2e-3)


def test_no_element_and_no_variant_is_left_out():
    seen = {(r[3][0][0], r[0]) for r in ROWS}
    parameterized = SYMBOLS[1:58] + SYMBOLS[71:]
    assert {(s, m) for s in parameterized for m in ("pm7", "pm7-ts", "pm7-", "pm7-hh")} <= seen
    assert {(s, "pm7-sparkle") for s in SYMBOLS[57:72]} <= seen
