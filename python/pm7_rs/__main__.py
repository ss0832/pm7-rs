# SPDX-License-Identifier: GPL-3.0-or-later
"""Command-line interface: ``pm7-rs <mode> structure.xyz [options]``.

The Rust ``pm7_rs_cli`` binary is not shipped inside the Python wheel, so this provides the same
capabilities to anyone who installed with ``pip``. Extended-XYZ ``Lattice=`` and ``pbc=`` keys in
the comment line are honoured, so a periodic structure written by ASE runs as a periodic
calculation with no extra flags.

The structure file, ``--cell`` and the other lengths beside it (``--dandc``, ``--slab-thickness``,
``--wire-cross-section``) are in Ångström. Everything else, printed or given, is in atomic units.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import warnings

import numpy as np

from . import constants, native

#: 15 Bohr in Angstrom, the default of the Rust command line.
_DANDC_BUFFER = 15.0 * constants.BOHR_TO_ANGSTROM

_MODES = (
    "energy",
    "charges",
    "gradient",
    "forces",
    "stress",
    "optimize",
    "frequencies",
    "hessian",
    "phonons",
    "dfpt",
    "born",
    "bands",
    "orbitals",
    "molden",
    "dielectric",
)


def _dipole_origin(name):
    """One of the names of ``--dipole-origin``, or another word for it."""
    name = name.lower()
    return {
        "origin": "coordinates",
        "mass": "com",
        "centre-of-mass": "com",
        "center-of-mass": "com",
        "centre-of-charge": "charge",
        "center-of-charge": "charge",
    }.get(name, name)


def _write_xyz(path, symbols, positions, cell=None, pbc=None, title="pm7-rs"):
    """Write an extended-XYZ file that :func:`_read_xyz` reads back to the same system.

    The cell is written whenever there is one. A geometry printed without its lattice cannot be
    read back as the system it came from -- the coordinates alone do not say what they repeat in --
    and that is what the ``optimize`` output used to do.
    """
    header = title.replace('"', " ").replace("\n", " ")
    if cell is not None:
        numbers = " ".join(f"{value:.12f}" for row in cell for value in row)
        flags = pbc if pbc is not None else (True, True, True)
        marks = " ".join("T" if f else "F" for f in flags)
        header = (
            f'Lattice="{numbers}" Properties=species:S:1:pos:R:3 pbc="{marks}" {header}'
        )
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(f"{len(symbols)}\n{header}\n")
        for symbol, p in zip(symbols, positions):
            handle.write(f"{symbol:<3} {p[0]:.9f} {p[1]:.9f} {p[2]:.9f}\n")


def _read_xyz(path):
    """Read an XYZ file, honouring the extended-XYZ ``Lattice``, ``pbc`` and ``Properties`` keys."""
    # `utf-8-sig`: Windows editors put a byte-order mark in front of the atom count.
    with open(path, "r", encoding="utf-8-sig") as handle:
        lines = handle.read().splitlines()
    if len(lines) < 2:
        raise SystemExit(f"{path}: not an XYZ file")
    try:
        count = int(lines[0])
    except ValueError:
        raise SystemExit(f"{path}: invalid XYZ atom count: {lines[0]!r}") from None
    if count < 0 or len(lines) < 2 + count:
        raise SystemExit(f"{path}: the first line says {count} atoms and {len(lines) - 2} follow")
    rest = sum(1 for line in lines[2 + count :] if line.strip())
    if rest and "PM7_QUIET" not in os.environ:
        print(
            f"pm7-rs: {path} has {rest} more lines after the {count} atoms its first line announces. Only "
            "the first structure of a file is read. Set PM7_QUIET to silence this.",
            file=sys.stderr,
        )
    comment = lines[1]
    species, first = _columns(comment)
    symbols, positions = [], []
    for line in lines[2 : 2 + count]:
        parts = line.split()
        if len(parts) < max(species + 1, first + 3):
            raise SystemExit(f"{path}: malformed atom line: {line!r}")
        symbols.append(parts[species])
        positions.append([float(x) for x in parts[first : first + 3]])
    return symbols, np.asarray(positions, dtype=float), _parse_lattice(comment)


def _columns(comment):
    """Where the element and the first coordinate stand: ``Properties=name:type:count:...``."""
    text = _quoted(comment, "Properties")
    if text is None:
        return 0, 1
    fields = text.split(":")
    if len(fields) % 3 or not all(count.isdigit() for count in fields[2::3]):
        raise SystemExit(f"extended-XYZ Properties is a list of name:type:count, got {text!r}")
    found, column = {}, 0
    for name, count in zip(fields[0::3], map(int, fields[2::3])):
        found[name, count] = column
        column += count
    species = found.get(("species", 1), found.get(("Z", 1)))
    first = found.get(("pos", 3))
    if species is None or first is None:
        raise SystemExit(
            f"extended-XYZ Properties needs `species:S:1` (or `Z:I:1`) and `pos:R:3`, got {text!r}"
        )
    return species, first


def _quoted(text, key):
    """Value of ``key="..."`` (or a bare ``key=value``) in an extended-XYZ comment line."""
    for token in (key + "=",):
        index = text.find(token)
        while index != -1:
            if index == 0 or text[index - 1].isspace():
                rest = text[index + len(token) :]
                if rest.startswith('"'):
                    return rest[1:].split('"', 1)[0]
                return rest.split()[0] if rest.split() else ""
            index = text.find(token, index + 1)
    return None


def _parse_lattice(comment):
    lattice = _quoted(comment, "Lattice")
    if lattice is None:
        return None, None
    values = [float(x) for x in lattice.split()]
    if len(values) != 9:
        raise SystemExit("extended-XYZ Lattice needs 9 numbers")
    cell = np.asarray(values, dtype=float).reshape(3, 3)
    flags = _quoted(comment, "pbc")
    pbc = None
    if flags is not None:
        pbc = _flags(flags.split(), "extended-XYZ pbc")
    return cell, pbc


def _flags(tokens, name):
    """Three ``T``/``F`` marks as booleans. Anything else is a typo, not an open direction."""
    marks = {"t": True, "true": True, "1": True, "f": False, "false": False, "0": False}
    if len(tokens) != 3:
        raise SystemExit(f'{name} needs three flags, e.g. "TTF"')
    unknown = [t for t in tokens if t.lower() not in marks]
    if unknown:
        raise SystemExit(f"{name}: flags are T or F, got {unknown[0]!r}")
    return [marks[t.lower()] for t in tokens]


_SYMBOLS: dict[str, int] = {}


def _z(symbol):
    if not _SYMBOLS:
        table = (
            "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn "
            "Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce "
            "Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn "
            "Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr"
        ).split()
        _SYMBOLS.update({s: i + 1 for i, s in enumerate(table)})
    try:
        return int(symbol)
    except ValueError:
        pass
    key = symbol[:1].upper() + symbol[1:].lower()
    if key not in _SYMBOLS:
        raise SystemExit(f"unknown element {symbol!r}")
    return _SYMBOLS[key]


def _count(text):
    """A whole number that is not negative."""
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError(f"must not be negative, got {value}")
    return value


def _build_parser():
    parser = argparse.ArgumentParser(
        prog="pm7-rs",
        description="PM7-family semiempirical calculations on molecules and periodic systems.",
        # No prefix abbreviation: by default argparse accepts `--kpoint` as a short form of
        # `--kpoints`, so a typo silently becomes a different flag — and if a future flag makes
        # the abbreviation ambiguous, a command that used to work starts failing. The Rust CLI
        # rejects unknown flags outright; this makes the two agree.
        allow_abbrev=False,
    )
    # A value that starts with a minus sign is a value: `--field -0.5,0,0`. By itself argparse sees
    # that only where the whole word is one number, and has no public setting for it.
    parser._negative_number_matcher = re.compile(r"-[.\d][-+.,\deE\s]*$")
    parser.add_argument("mode", choices=_MODES)
    parser.add_argument("structure", help="XYZ or extended-XYZ file (Angstrom)")
    parser.add_argument("--charge", type=float, default=0.0)
    parser.add_argument("--multiplicity", type=_count, default=1)
    parser.add_argument("--method", default="pm7")
    parser.add_argument("--reference", default="auto")
    parser.add_argument(
        "--cell",
        help="3, 6 or 9 comma- or space-separated lattice components in Angstrom (1-D, 2-D or "
        "3-D; nine is row-major); overrides an extended-XYZ Lattice key",
    )
    parser.add_argument("--pbc", help='per-direction periodicity, e.g. "TTF"')
    parser.add_argument(
        "--kpoints",
        nargs=3,
        type=int,
        metavar=("N1", "N2", "N3"),
        help="Monkhorst-Pack divisions (default: the Gamma point)",
    )
    parser.add_argument(
        "--smearing",
        nargs=2,
        metavar=("KIND", "WIDTH"),
        help="occupation broadening for metals: none | fermi | gauss | mp, and its width in Hartree",
    )
    parser.add_argument(
        "--kshift",
        nargs=3,
        type=float,
        metavar=("S1", "S2", "S3"),
        help="fractional offset of the Monkhorst-Pack mesh",
    )
    parser.add_argument(
        "--pbc-mode",
        type=str.lower,
        choices=("ewald", "mopac"),
        default=None,
        help="the electrostatics of a cell; ewald is the only mode there is, and mopac is refused",
    )
    parser.add_argument(
        "--supercell",
        nargs=3,
        type=int,
        metavar=("N1", "N2", "N3"),
        help="force-constant supercell (phonons; default 1 1 1)",
    )
    parser.add_argument(
        "--qpoints",
        nargs="+",
        metavar="X,Y,Z",
        help="fractional q points (phonons) or k points (bands)",
    )
    parser.add_argument(
        "--acoustic-sum-rule",
        action="store_true",
        help="project the acoustic sum rule out of the force constants (the default since 0.2.3)",
    )
    parser.add_argument(
        "--no-acoustic-sum-rule",
        action="store_true",
        help="keep the raw force constants, residual and all",
    )
    parser.add_argument(
        "--lo-to",
        nargs=1,
        metavar="X,Y,Z",
        help="Cartesian direction for the LO-TO term (born, dfpt, phonons; no default because "
        "the q -> 0 limit is direction dependent; zero in 1-D and 2-D)",
    )
    parser.add_argument(
        "--molden-basis",
        default="sto-6g",
        help='molden basis: "sto-6g" (default, readable everywhere) or "sto" (exact Slater, '
        "s/p only)",
    )
    parser.add_argument(
        "--output",
        "-o",
        # The Rust CLI parsed only `--opt-output` before 0.2.3 and now takes all three spellings;
        # accepting the old name here too keeps the two sets of accepted flags equal, which
        # `test_the_two_command_lines_offer_the_same_flags` requires.
        "--opt-output",
        default=None,
        help="write the result here (the relaxed geometry, or the molden file) instead of "
        "standard output",
    )
    parser.add_argument(
        "--dandc",
        type=float,
        nargs="?",
        const=_DANDC_BUFFER,
        metavar="BUFFER",
        help="divide-and-conquer SCF with this buffer radius in Angstrom (default 7.9); "
        "do not go below 7, where the accuracy falls off a cliff",
    )
    parser.add_argument(
        "--field",
        metavar="FX,FY,FZ",
        help="uniform external electric field in atomic units (51.4 V/Angstrom), in MOPAC's FIELD= convention "
        "(the potential gradient, so the interaction energy is +F.mu)",
    )
    parser.add_argument(
        "--dipole-origin",
        type=_dipole_origin,
        choices=("coordinates", "com", "charge"),
        default=None,
        help="origin for the point-charge dipole of a charged species (default: com, as MOPAC)",
    )
    parser.add_argument(
        "--ir",
        action="store_true",
        help="with `frequencies`, also report IR intensities and dipole derivatives",
    )
    parser.add_argument(
        "--projection",
        type=lambda name: {"raw": "none", "translation": "translations"}.get(
            name.lower(), name.lower()
        ),
        choices=("rigid", "translations", "none"),
        default=None,
        help="what to project out of the spectrum before diagonalizing (default: rigid, which "
        "removes the translations and the rotations the system actually has). `none` returns the "
        "raw 3N set",
    )
    # On every PyO3 signature and on ``PM7(...)`` since 0.2.0, and on neither command line until
    # 0.2.3. A periodic cell that stalls is exactly the case someone reaches for a command line
    # for, and the two knobs that diagnose it were the ones a command line could not set.
    parser.add_argument(
        "--scf-tolerance",
        type=float,
        metavar="TOL",
        help="SCF density-convergence threshold (default: the built-in one)",
    )
    parser.add_argument(
        "--max-scf",
        type=_count,
        metavar="N",
        help="maximum SCF iterations",
    )
    # A private constant through 0.2.2, which meant a small-gap cell whose orbital response needed
    # more than 100 applications could only be told to use a different mode.
    parser.add_argument(
        "--cphf-max-iterations",
        type=_count,
        metavar="N",
        help="CPHF orbital-response budget (default 400); raise it when a small-gap cell "
             "reports an unconverged response",
    )
    parser.add_argument(
        "--stability",
        type=lambda name: {"none": "off"}.get(name.lower(), name.lower()),
        choices=("off", "check", "follow"),
        help="is the converged SCF solution a minimum? `check` reports the orbital-Hessian "
             "curvature; `follow` also re-converges from a rotated guess when it is negative "
             "and keeps the lower of the two. Off by default: the check costs about a CPHF solve. "
             "`frequencies`, `hessian` and `molden` only warn, when it is not one",
    )
    parser.add_argument(
        "--no-diis",
        action="store_true",
        help="turn off DIIS acceleration (the first thing to try when an SCF oscillates)",
    )
    parser.add_argument(
        "--opt-cell",
        action="store_true",
        help="with `optimize`, relax the lattice as well as the atoms",
    )
    parser.add_argument(
        "--gtol",
        type=float,
        metavar="HARTREE_PER_BOHR",
        help="optimizer force convergence (default 3.7e-5)",
    )
    parser.add_argument(
        "--stress-tol",
        type=float,
        metavar="HARTREE_PER_BOHR3",
        help="optimizer stress convergence, with --opt-cell (default 1.8e-7)",
    )
    parser.add_argument(
        "--opt-max-iter",
        type=_count,
        metavar="N",
        help="optimizer iteration limit (default 200)",
    )
    parser.add_argument(
        "--stability-every",
        type=_count,
        metavar="N",
        help="re-check SCF stability every Nth optimizer step (default 0, never)",
    )
    parser.add_argument(
        "--exchange-cutoff",
        nargs=2,
        type=float,
        metavar=("INNER", "OUTER"),
        help="smooth long-range-exchange cutoff in Bohr for the analytic Hessian; omitting it "
        "keeps the Hessian bit-identical",
    )
    parser.add_argument(
        "--slab-thickness",
        type=float,
        metavar="ANGSTROM",
        help="thickness of the material for `dielectric` on a 2-D cell. Required: a supercell "
        "says where the atoms are, not where the material ends",
    )
    parser.add_argument(
        "--wire-cross-section",
        type=float,
        metavar="ANGSTROM2",
        help="cross-sectional area of the material for `dielectric` on a 1-D cell",
    )
    parser.add_argument("--json", action="store_true", help="print the full result as JSON")
    return parser


#: Which flags each mode reads, beyond those every mode reads. The Rust CLI's table, so the two
#: command lines refuse the same things: a flag that is accepted and dropped looks, to the person
#: who typed it, exactly like one that worked.
_MODE_FLAGS = {
    "energy": ("--dandc",),
    "charges": ("--dandc",),
    "gradient": ("--dandc",),
    "forces": ("--dandc",),
    "optimize": (
        "--dandc",
        "--output",
        "--opt-cell",
        "--gtol",
        "--stress-tol",
        "--opt-max-iter",
        "--stability-every",
    ),
    "frequencies": ("--ir", "--projection"),
    "molden": ("--molden-basis", "--output"),
    "phonons": (
        "--supercell",
        "--qpoints",
        "--acoustic-sum-rule",
        "--no-acoustic-sum-rule",
        "--lo-to",
    ),
    "dfpt": ("--qpoints", "--lo-to"),
    "born": ("--lo-to",),
    "bands": ("--qpoints",),
    "dielectric": ("--slab-thickness", "--wire-cross-section"),
}
_SPECIFIC_FLAGS = {flag for flags in _MODE_FLAGS.values() for flag in flags}
#: Flags that say something about a Brillouin zone, and so need a cell.
_PERIODIC_FLAGS = ("--kpoints", "--kshift", "--smearing", "--pbc-mode")


def _refuse_unread_flags(mode, given, periodic):
    """Refuse a flag ``mode`` does not read, and a Brillouin-zone flag on a molecule."""
    names = [token.split("=", 1)[0] for token in given if token.startswith("-")]
    names = ["--output" if name in ("-o", "--opt-output") else name for name in names]
    for name in names:
        if name in _SPECIFIC_FLAGS and name not in _MODE_FLAGS.get(mode, ()):
            where = "`, `".join(m for m, flags in _MODE_FLAGS.items() if name in flags)
            raise SystemExit(
                f"`{name}` does nothing for mode `{mode}`, so it is refused rather than ignored. "
                f"It applies to `{where}`."
            )
        if name in _PERIODIC_FLAGS and not periodic:
            raise SystemExit(
                f"`{name}` describes Brillouin-zone sampling, and this structure has no cell, so "
                "there is no zone to sample"
            )
    if mode == "molden" and "--json" in names:
        raise SystemExit("`--json` does nothing for mode `molden`: a Molden file is a text format")


def _triples(values, flag):
    """Parse a list of ``x,y,z`` strings into a list of three-element lists."""
    out = []
    for text in values:
        parts = [p for p in text.replace(",", " ").split() if p]
        if len(parts) != 3:
            raise SystemExit(f"{flag} wants `x,y,z`, got {text!r}")
        out.append([float(p) for p in parts])
    return out


def main(argv=None) -> int:
    """Run one mode, reporting a refusal the way a command line should.

    Every validation failure this module raises itself is a one-line ``SystemExit``. A refusal
    from the extension module -- an unusable cell, an unsupported combination, an SCF that will
    not converge -- used to escape as a raw ``ValueError`` traceback, which is a different user
    experience for the same class of problem and buries the sentence that says what to fix. So did
    a missing structure file, which is worse: ``python -m pm7_rs energy nope.xyz`` answered with
    twenty frames of interpreter, and the traceback was the only thing that named the file.

    ``OSError`` is caught for that reason and not to swallow I/O problems generally: at this level
    there is nothing to recover, and a command line reporting "no such file" is more useful than
    the same fact spelled as a stack. The Rust CLI has always printed ``pm7-rs: <message>`` and
    exited 1; both now leave through the same door.
    """
    # A warning on one line, without the path of the library and its source.
    usual = warnings.formatwarning
    warnings.formatwarning = lambda message, *_, **__: f"pm7-rs: warning: {message}\n"
    try:
        return _main(argv)
    except (ValueError, RuntimeError, OSError, OverflowError) as error:
        raise SystemExit(f"pm7-rs: {error}") from None
    finally:
        warnings.formatwarning = usual


def _main(argv=None) -> int:
    given = sys.argv[1:] if argv is None else [str(a) for a in argv]
    args = _build_parser().parse_args(argv)
    symbols, positions, (cell, pbc) = _read_xyz(args.structure)
    numbers = [_z(s) for s in symbols]
    positions = native._converted(positions, constants.ANGSTROM_TO_BOHR)

    if args.cell is not None:
        values = [float(x) for x in args.cell.replace(",", " ").split()]
        if len(values) not in (3, 6, 9) or not values:
            raise SystemExit("--cell wants 3, 6 or 9 numbers (1-D, 2-D or 3-D)")
        # Three or six numbers name a chain or a slab, which is what the Rust CLI has always
        # accepted and this one refused. The native layer takes a full 3x3 plus `pbc`, so the
        # missing rows are filled with placeholders that `pbc` then marks non-periodic; they are
        # never used as lattice vectors, only as slots the reordering can skip.
        periodic_rows = len(values) // 3
        rows = [values[3 * k : 3 * k + 3] for k in range(periodic_rows)]
        placeholders = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        while len(rows) < 3:
            rows.append(placeholders[len(rows)])
        cell = np.asarray(rows, dtype=float)
        # The flag replaces the file's lattice, its `pbc` key included.
        pbc = [k < periodic_rows for k in range(3)]
    if args.pbc is not None:
        if args.cell is not None and len(args.cell.replace(",", " ").split()) != 9:
            # The short forms of --cell have already chosen a pattern, and the rows --pbc would be
            # choosing among do not all exist. Same refusal as the Rust CLI's.
            raise SystemExit(
                "--pbc chooses among three lattice vectors, so --cell needs all nine numbers"
            )
        spelled = args.pbc.replace(",", " ")
        pbc = _flags(spelled.split() if " " in spelled else list(spelled), "--pbc")
        if cell is None:
            raise SystemExit("--pbc needs a cell: use an extended-XYZ Lattice key, or --cell")

    _refuse_unread_flags(args.mode, given, cell is not None and (pbc is None or any(pbc)))
    if args.kshift and not args.kpoints:
        raise SystemExit(
            "--kshift moves a mesh, and no --kpoints were given; use `--kpoints 1 1 1` for a "
            "single shifted point"
        )

    common = dict(
        charge=args.charge,
        multiplicity=args.multiplicity,
        method=args.method,
        reference=args.reference,
    )
    field = None
    if args.field is not None:
        parts = [p for p in args.field.replace(",", " ").split() if p]
        if len(parts) != 3:
            raise SystemExit("--field wants `fx,fy,fz` in atomic units")
        field = [float(p) for p in parts]
    common["field"] = field
    common["dipole_origin"] = args.dipole_origin
    # These reach every native entry point, molecular and periodic alike, which is why they go in
    # `common` and not in the periodic block below.
    if args.scf_tolerance is not None:
        common["scf_tolerance"] = args.scf_tolerance
    if args.max_scf is not None:
        common["max_scf"] = args.max_scf
    if args.cphf_max_iterations is not None:
        if args.cphf_max_iterations < 1:
            raise SystemExit(
                "--cphf-max-iterations must be at least 1: the orbital response is solved "
                "iteratively, and a budget of zero asks for no iterations at all rather than "
                "for a cheap answer"
            )
        common["cphf_max_iterations"] = args.cphf_max_iterations
    if args.stability is not None:
        common["stability"] = args.stability
    if args.no_diis:
        common["use_diis"] = False
    if args.exchange_cutoff:
        common["exchange_cutoff"] = (
            float(args.exchange_cutoff[0]),
            float(args.exchange_cutoff[1]),
        )
    without_origin = {k: v for k, v in common.items() if k != "dipole_origin"}
    periodic = {}
    if cell is not None:
        cell = np.asarray(cell, dtype=float) * constants.ANGSTROM_TO_BOHR
        periodic["cell"] = cell
        if pbc is not None:
            periodic["pbc"] = pbc
        if args.kpoints:
            periodic["kpoints"] = args.kpoints
        if args.kshift:
            periodic["kpoint_shift"] = args.kshift
        if args.smearing:
            periodic["smearing"] = (args.smearing[0], float(args.smearing[1]))
        if args.pbc_mode:
            periodic["pbc_mode"] = args.pbc_mode

    # `born` and `dfpt` belong on this list and were missing from it. Without a cell they reached
    # `np.asarray(None, dtype=float)`, which is a 0-d array of `nan` whose `.tolist()` is a bare
    # float, and the extension then said `argument 'cell': 'float' object cannot be converted to
    # 'Sequence'` from inside a twenty-frame traceback. True, unhelpful, and a crash rather than a
    # refusal. The Rust CLI has refused both by name all along (`require_cell`); the full
    # `pytest -m matrix` tier is what found the divergence.
    if args.mode in ("phonons", "bands", "born", "dfpt") and cell is None:
        raise SystemExit(
            f"{args.mode} needs a periodic cell: use an extended-XYZ file with a "
            'Lattice="..." key, or pass --cell'
        )

    # Divide and conquer is a different driver rather than a flag on the SCF.
    if args.dandc is not None:
        if args.kpoints or args.kshift or args.smearing:
            raise SystemExit(
                "--dandc samples the Brillouin zone by its buffer and fills the subsystems at its "
                "own small width, so --kpoints, --kshift and --smearing do not apply to it"
            )
    if args.dandc is not None and args.mode != "optimize":
        out = native.divide_and_conquer(
            numbers,
            positions,
            buffer=native._converted(args.dandc, constants.ANGSTROM_TO_BOHR),
            **common,
            **periodic,
        )
    elif args.mode in ("energy", "charges"):
        # `dict(...)` because `single_point` is typed as a `TypedDict`: it *is* a dict at run
        # time, but a checker will not let one flow into a variable the branch above already
        # inferred as a plain dict.
        out = dict(native.single_point(numbers, positions, **common, **periodic))
    elif args.mode == "gradient":
        out = native.gradient(numbers, positions, **common, **periodic)
    elif args.mode == "forces":
        out = native.forces(numbers, positions, **common, **periodic)
    elif args.mode == "stress":
        if cell is None:
            raise SystemExit("stress needs a periodic cell")
        out = native.stress(numbers, positions, **common, **periodic)
    elif args.mode == "optimize":
        out = native.optimize(
            numbers,
            positions,
            relax_cell=args.opt_cell,
            gtol=args.gtol,
            stress_tol=args.stress_tol,
            max_iter=args.opt_max_iter,
            stability_every=args.stability_every,
            dandc=None if args.dandc is None else native._converted(args.dandc, constants.ANGSTROM_TO_BOHR),
            **common,
            **periodic,
        )
        if args.output:
            # The Rust CLI's `--opt-output` has always written the relaxed geometry; here the same
            # flag was accepted, exited 0, and wrote nothing -- the worst shape a flag can have,
            # because the user waits for a file that was never going to arrive and the exit status
            # says the run worked. The Python CLI also dropped the cell when printing, so a
            # periodic optimization could not round-trip at all; the extended-XYZ header fixes
            # that too.
            _write_xyz(
                args.output,
                symbols,
                out["positions_angstrom"],
                out.get("cell_angstrom"),
                out.get("pbc"),
                title="pm7-rs optimized",
            )
            # Standard output is the JSON document when there is one.
            print(f"wrote {args.output}", file=sys.stderr if args.json else sys.stdout)
    elif args.mode == "phonons":
        qpoints = _triples(args.qpoints, "--qpoints") if args.qpoints else [[0.0, 0.0, 0.0]]
        out = native.phonons(
            numbers,
            positions,
            cell,
            qpoints,
            # `(1, 1, 1)` when the flag is absent, not `None`. `native.phonons` defaults to the
            # zone centre, but passing `None` **overrides** that default rather than falling back
            # to it, so `python -m pm7_rs phonons cell.xyz` without `--supercell` died on
            # "supercell must have three entries" — the Rust CLI has defaulted to 1x1x1 all along.
            # Every existing test passed the flag, so the default path was never run.
            supercell=tuple(args.supercell) if args.supercell else (1, 1, 1),
            # On unless explicitly turned off. `--acoustic-sum-rule` still names the default, which
            # is harmless and keeps a script written against 0.2.2 working.
            acoustic_sum_rule=not args.no_acoustic_sum_rule,
            lo_to_direction=_triples(args.lo_to, "--lo-to")[0] if args.lo_to else None,
            **common,
            **{k: v for k, v in periodic.items() if k != "cell"},
        )
    elif args.mode == "dfpt":
        qpoints = _triples(args.qpoints, "--qpoints") if args.qpoints else [[0.0, 0.0, 0.0]]
        out = native.dfpt(
            numbers,
            positions,
            cell,
            qpoints,
            lo_to_direction=_triples(args.lo_to, "--lo-to")[0] if args.lo_to else None,
            **common,
            **{k: v for k, v in periodic.items() if k != "cell"},
        )
        # The force constants are `nq * (2 * 3N * 3N)` floats and nobody reads them off a
        # terminal; the frequencies are the answer. `--json` still carries everything.
        if not args.json:
            out = {k: v for k, v in out.items() if not k.startswith("force_constants_")}
    elif args.mode == "born":
        out = native.born_charges(
            numbers,
            positions,
            cell,
            lo_to_direction=_triples(args.lo_to, "--lo-to")[0] if args.lo_to else None,
            **without_origin,
            **{k: v for k, v in periodic.items() if k != "cell"},
        )
    elif args.mode == "molden":
        if cell is not None and (pbc is None or any(pbc)):
            raise SystemExit(
                "molden is a molecular format: its [MO] section lists molecular orbitals, not "
                "the Bloch states of a cell. Remove the lattice to write the isolated molecule"
            )
        text = native.molden(numbers, positions, basis=args.molden_basis, **common)
        if args.output:
            with open(args.output, "w", encoding="utf-8") as handle:
                handle.write(text)
            print(f"wrote {args.output}")
        else:
            print(text, end="")
        return 0
    elif args.mode == "orbitals":
        out = native.orbitals(numbers, positions, **common, **periodic)
    elif args.mode == "bands":
        if not args.qpoints:
            raise SystemExit("bands needs a k path: --qpoints kx,ky,kz kx,ky,kz ...")
        out = native.band_structure(
            numbers,
            positions,
            cell,
            _triples(args.qpoints, "--qpoints"),
            **common,
            **{k: v for k, v in periodic.items() if k != "cell"},
        )
    elif args.mode == "hessian":
        out = native.hessian(numbers, positions, **common, **periodic)
    elif args.mode == "dielectric":
        if cell is None:
            raise SystemExit("dielectric needs a periodic cell")
        if args.slab_thickness is None and args.wire_cross_section is None:
            raise SystemExit(
                "dielectric needs the material's extent: --slab-thickness A for a layer, or "
                "--wire-cross-section A^2 for a chain. A supercell says where the atoms are, "
                "not where the material ends, so there is nothing to infer it from. Pass "
                "neither only for a 3-D cell, where the cell volume *is* the extent; use "
                "`born` for that."
            )
        # The library takes the extent in **Bohr**; the flag is documented in Angstrom, as the
        # Rust CLI's is. Passing the raw value made the two command lines disagree by a factor of
        # 1.889 on a flag whose metavar says ANGSTROM -- and the disagreement was visible in the
        # two outputs side by side (6.292788 Bohr against 3.33) without being noticed.
        a0 = constants.ANGSTROM_TO_BOHR
        thickness = None if args.slab_thickness is None else args.slab_thickness * a0
        section = None if args.wire_cross_section is None else args.wire_cross_section * a0 * a0
        out = native.dielectric_with_extent(
            numbers,
            positions,
            cell,
            slab_thickness=thickness,
            wire_cross_section=section,
            **without_origin,
            **{k: v for k, v in periodic.items() if k != "cell"},
        )
    else:
        # The periodic keywords are forwarded here too. They were not until v0.2.2, so
        # `python -m pm7_rs frequencies crystal.xyz` answered with the frequencies of those atoms
        # **as an isolated molecule** — a two-atom diamond cell came back as a C2 diatomic at
        # -772, 654, 654 cm^-1 where the crystal's zone centre is 0, 0, 0, 1248, 1248, 1248. The
        # library layers were fixed first and this one was missed, because no test ran this mode
        # on a cell; `test_cli.py` now compares it against `phonons` on the same file.
        projection = {"projection": args.projection} if args.projection else {}
        if args.ir:
            out = native.vibrations(
                numbers, positions, ir=True, modes=True, **projection, **common, **periodic
            )
        else:
            # Every keyword is forwarded, `field` included. Calling positionally and dropping the
            # rest is how `--field frequencies` used to return the field-free spectrum without
            # saying so.
            out = native.frequencies(numbers, positions, **projection, **common, **periodic)

    if args.json:
        print(json.dumps(_jsonable(out), indent=2))
        return 0
    _print_human(args.mode, symbols, out)
    return 0


def _jsonable(value):
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    return value


def _print_q_frequencies(out):
    """One block per q: the frequencies, and the LO-TO split beside them when it exists.

    `frequencies_cm_lo_to` is `None` for a q away from the zone centre -- the non-analytic
    term is a `q -> 0` limit and does not belong there -- so those q points print one column.
    """
    split = out.get("frequencies_cm_lo_to")
    for index, (q, frequencies) in enumerate(zip(out["qpoints"], out["frequencies_cm"])):
        print(f"q = ({q[0]:.6f}, {q[1]:.6f}, {q[2]:.6f})")
        here = None if split is None else split[index]
        if here is None:
            for f in frequencies:
                print(f"  {f:12.4f} cm^-1")
        else:
            print(f"  {'cm^-1':>12}  {'with LO-TO':>16}")
            for f, lo in zip(frequencies, here):
                print(f"  {f:12.4f}  {lo:16.4f}")

def _print_human(mode, symbols, out):
    if "energy_hartree" in out:
        print(f"total energy:       {out['energy_hartree']:.12f} Hartree")
    if "heat_of_formation_kcal" in out:
        print(f"heat of formation:  {out['heat_of_formation_kcal']:.12f} kcal/mol")
    if out.get("spin_squared") is not None:
        print(f"<S^2>:              {out['spin_squared']:.6f}")
    if out.get("n_kpoints") is not None:
        print(f"k points:           {out['n_kpoints']}")
    # `bands` prints its own Fermi level next to the path it belongs to.
    if out.get("fermi_hartree") is not None and mode != "bands":
        print(f"Fermi level:        {out['fermi_hartree']:.6f} Hartree")
    stability = out.get("stability")
    if stability is not None:
        verdict = "NOT a minimum" if stability["unstable"] else "a minimum"
        triplet = stability["lowest_triplet_hartree"]
        spins = "" if triplet is None else f", {triplet:.6f} Hartree when the spins may differ"
        print(
            f"SCF stability:      {verdict} "
            f"(lowest orbital-Hessian eigenvalue {stability['lowest_hartree']:.6f} Hartree{spins})"
        )
        lowered = stability["lowered_hartree"]
        if lowered is not None:
            print(f"following the instability lowered the energy by {lowered:.6f} Hartree")
    if mode == "charges":
        for symbol, q in zip(symbols, out["charges"]):
            print(f"{symbol:<3} {q:+.8f}")
    if mode in ("gradient", "forces"):
        # `--dandc` sends every mode it applies to through `native.divide_and_conquer`, whose
        # result carries the forces and **not** the gradient, so
        # `gradient --dandc` ended in `KeyError` after a good energy had already been printed.
        #
        # The gradient is the negated force, so it is derived rather than refused: refusing would
        # be withholding a number the run already computed, and the sign is the only thing between
        # them.
        vectors = out.get(f"{mode}_hartree_per_bohr")
        if vectors is None:
            vectors = -out["forces_hartree_per_bohr"]
        print(f"{mode} (Hartree/Bohr):")
        for symbol, v in zip(symbols, vectors):
            print(f"{symbol:<3} {v[0]:+.12f} {v[1]:+.12f} {v[2]:+.12f}")
    if mode == "stress":
        xx, yy, zz, yz, xz, xy = out["stress_voigt"]
        # Per unit of what repeats: a volume, an area or a length.
        unit = {1: "Hartree/Bohr", 2: "Hartree/Bohr^2", 3: "Hartree/Bohr^3"}[out["periodicity"]]
        print(f"stress ({unit}, Voigt xx yy zz yz xz xy):")
        print(f"  {xx:+.12f} {yy:+.12f} {zz:+.12f} {yz:+.12f} {xz:+.12f} {xy:+.12f}")
        if "pressure_gpa" in out:
            pressure = out["pressure_hartree_per_bohr3"]
            print(f"pressure:           {pressure:.12f} Hartree/Bohr^3  ({out['pressure_gpa']:.6f} GPa)")
    if mode == "optimize":
        if out["driver"] != "exact":
            print("driver:             divide and conquer")
        print(f"converged: {out['converged']} after {out['iterations']} iterations")
        print("positions (Angstrom):")
        for symbol, p in zip(symbols, out["positions_angstrom"]):
            print(f"{symbol:<3} {p[0]:.9f} {p[1]:.9f} {p[2]:.9f}")
        # The cell was dropped here, so a periodic optimization could not round-trip: the printed
        # coordinates say nothing about what they repeat in.
        if out.get("cell_angstrom") is not None:
            print("cell (Angstrom):")
            for row in out["cell_angstrom"]:
                print(f"    {row[0]:.9f} {row[1]:.9f} {row[2]:.9f}")
    if mode == "frequencies":
        intensities = out.get("ir_intensities_km_per_mol")
        if intensities is None:
            for f in out["frequencies_cm"]:
                print(f"{f:.6f}")
        else:
            print(f"{'frequency (cm^-1)':>18}  {'IR (km/mol)':>12}  {'DIPT (D/A)':>11}")
            dipt = out.get("mopac_dipt")
            if dipt is None or len(dipt) == 0:
                dipt = [float("nan")] * len(intensities)
            for f, intensity, d in zip(out["frequencies_cm"], intensities, dipt):
                print(f"{f:18.4f}  {intensity:12.4f}  {d:11.5f}")
    if mode == "orbitals":
        homo, lumo = out.get("homo_hartree"), out.get("lumo_hartree")
        if homo is not None and lumo is not None:
            gap = out["gap_hartree"]
            print(f"HOMO / LUMO:        {homo:.6f} / {lumo:.6f} Hartree  (gap {gap:.6f} Hartree)")
        print(f"orbitals reported at: {out['orbital_source']}")
        print(f"{'index':>5} {'occ':>6} {'energy (Hartree)':>18}")
        occupations = out["occupations"]
        for index, (energy, occupation) in enumerate(zip(out["mo_energies_hartree"], occupations)):
            marker = ""
            if index + 1 == out["n_occ"]:
                marker = "  <-- HOMO"
            elif index == out["n_occ"]:
                marker = "  <-- LUMO"
            print(f"{index:5d} {occupation:6.3f} {energy:18.8f}{marker}")
        if out.get("mo_energies_beta_hartree") is not None:
            print("beta:")
            for index, energy in enumerate(out["mo_energies_beta_hartree"]):
                marker = {out["n_occ_beta"] - 1: "  <-- HOMO", out["n_occ_beta"]: "  <-- LUMO"}
                occupation = out["occupations_beta"][index]
                print(f"{index:5d} {occupation:6.3f} {energy:18.8f}{marker.get(index, '')}")
    if mode == "phonons":
        supercell = out["supercell"]
        print(f"supercell:          {supercell[0]}x{supercell[1]}x{supercell[2]}")
        # Reported whether or not it was projected out: projecting hides how well the force
        # constants respected translational invariance in the first place.
        print(f"acoustic residual:  {out['acoustic_residual_hartree_per_bohr2']:.6e} Hartree/Bohr^2")
        _print_q_frequencies(out)
    if mode == "bands":
        print(f"Fermi level:        {out['fermi_hartree']:.9f} Hartree")
        beta = out.get("energies_beta_hartree")
        for index, (k, energies) in enumerate(zip(out["kpath"], out["energies_hartree"])):
            print(f"k = ({k[0]:.6f}, {k[1]:.6f}, {k[2]:.6f})")
            for band, e in enumerate(energies):
                other = "" if beta is None else f"  (beta {beta[index][band]:14.8f} Hartree)"
                print(f"  {e:14.8f} Hartree{other}")
    if mode == "dfpt":
        # `dfpt` and `born` share none of the generic keys above — no `energy_ev`, no
        # `heat_of_formation_kcal`, no `n_kpoints` — so without these two branches
        # `python -m pm7_rs dfpt cell.xyz` exited 0 having printed nothing at all. The Rust CLI
        # printed both all along; no test ran either mode through this one.
        print(f"response iterations: {out['iterations']}  (converged: {out['converged']})")
        print(f"response residual:   {out['residual']:.6e}")
        _print_q_frequencies(out)
    if mode == "born":
        print(f"response iterations: {out['iterations']}  (converged: {out['converged']})")
        print(f"acoustic residual:   {out['acoustic_residual']:.6e} e")
        print("Born effective charges Z* (rows: field a, columns: displacement b)")
        for symbol, z in zip(symbols, out["born_charges"]):
            print(f"{symbol:<3}")
            for row in z:
                print(f"     {row[0]:+.6f} {row[1]:+.6f} {row[2]:+.6f}")
        volume = out.get("volume_bohr3") or 0.0
        if volume > 0.0:
            print("dielectric tensor (electronic, clamped ion)")
            for row in out["dielectric"]:
                print(f"     {row[0]:+.6f} {row[1]:+.6f} {row[2]:+.6f}")
        else:
            print("dielectric tensor: not defined without a 3-D cell; raw d(mu)/d(f) in Bohr^3:")
            for row in out["polarizability"]:
                print(f"     {row[0]:+.6f} {row[1]:+.6f} {row[2]:+.6f}")
        if out.get("lo_to_force_constants_hartree_per_bohr2") is not None:
            direction = out["lo_to_direction"]
            print(
                "LO-TO force constants along "
                f"({direction[0]:.4f}, {direction[1]:.4f}, {direction[2]:.4f}) "
                "in Hartree/Bohr^2 (real part)"
            )
            # `complex_rows` hands back `(real, imag)` as two whole matrices, not a matrix of
            # pairs — numpy builds a complex array from that in one step. The real part is what
            # is worth reading here; `D^NA` is real for a real `q̂`.
            real, _imag = out["lo_to_force_constants_hartree_per_bohr2"]
            for row in real:
                print("     " + " ".join(f"{value:+.6f}" for value in row))
    if mode == "dielectric":
        slab = out["extent_convention"] == "slab_thickness"
        kind = "slab thickness" if slab else "wire cross-section"
        unit = "Bohr" if slab else "Bohr^2"
        # The cell's own periodic measure: an **area** for a slab, a **length** for a wire. The
        # units differ per dimensionality, so they are printed rather than assumed.
        measure_unit = "Bohr^2" if slab else "Bohr"
        print(f"{kind}: {out['extent']:.6f} {unit}   (assigned, not derived)")
        print(f"cell measure:       {out['measure_bohr']:.6f} {measure_unit}")
        axis = out["axis"]
        print(f"axis:               ({axis[0]:+.6f}, {axis[1]:+.6f}, {axis[2]:+.6f})")
        print("dielectric tensor (electronic, clamped ion, depolarization corrected)")
        for row in out["dielectric"]:
            print(f"     {row[0]:+.6f} {row[1]:+.6f} {row[2]:+.6f}")
        # The two numbers that do *not* depend on the thickness you assumed. If a reader takes
        # one number away from this mode it should be one of these, not a tensor element whose
        # value moves with a guess.
        print(f"sheet parallel      (eps_par - 1) d: {out['sheet_parallel_bohr']:.6f} Bohr")
        print(f"sheet perpendicular (1 - 1/eps) d:   {out['sheet_perpendicular_bohr']:.6f} Bohr")
        print(f"axis mixing (0 = the axis is an eigenvector): {out['axis_mixing']:.3e}")

    if mode == "hessian":
        rows = out["hessian_hartree_per_bohr2"]
        print(f"Hessian, {len(rows)}x{len(rows[0])} Hartree/Bohr^2")
        for row in rows:
            print("     " + " ".join(f"{value:+.8f}" for value in row))

    if "subsystems" in out:
        print(f"subsystems:         {out['subsystems']} (divide and conquer)")


if __name__ == "__main__":
    sys.exit(main())
