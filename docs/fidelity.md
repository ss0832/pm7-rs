<!-- SPDX-License-Identifier: GPL-3.0-or-later -->
# PM7 fidelity audit

This document records the line-by-line audit of `pm7-rs` against the pinned **MOPAC v23.2.5**
source (`.mopac-source/`, Apache-2.0). Every entry names the MOPAC file and line range that the
Rust code was checked against, so the claim can be re-verified rather than trusted.

Status legend:

| status | meaning |
|---|---|
| **match** | the Rust expression is algebraically identical to MOPAC's, including branch conditions |
| **match (bounded)** | identical except for a difference that can only change the result on a measure-zero set of inputs, stated explicitly |
| **residual** | a numeric difference remains; the size and the isolated cause are recorded |
| **open** | not yet audited at this level of detail |

---

## Core–core repulsion (`ccrep`)

Rust: [`src/repulsion.rs`](../src/repulsion.rs) `pair_core_energy_scalar`
MOPAC: `.mopac-source/src/integrals/ccrep.F90:16-262`

| term | MOPAC | status |
|---|---|---|
| monopole `E = Z_i Z_j · gab` with feathered `gab` | `ccrep.F90:48` (`gab` passed in from `mndod`/`reppd`) | match |
| defined-pair scale `1 + 2·xfac·exp(−alpb·(r + 3e-4 r⁶))` | `ccrep.F90:80` | match |
| `alpb < 1e-6 → 1.2` | `ccrep.F90:75` | match |
| H–C / H–N: `1 + 2·xfac·exp(−alpb·r²)` | `ccrep.F90:93` | match |
| H–O: `… − par3·exp(−2·par4·r)` | `ccrep.F90:98` | match — MOPAC writes `exp(-par4*r*2)`, i.e. `exp(−2·par4·r)`, and the Rust `(-2.0*vpar(4)*r).exp()*vpar(3)` is the same |
| C–C: `+ par1·exp(−par2·r)` | `ccrep.F90:104` | match |
| O–Si: `− 7e-4·exp(−(r − 2.9)²)` | `ccrep.F90:116` | match |
| H–H, N–N: **no** special case (fall through to the general form) | `ccrep.F90:91,107-110` (empty `case` bodies) | match — the Rust `_ => {}` arm reproduces this |
| **the special-case set is exactly** `{(1,6), (1,7), (1,8), (6,6), (8,14)}` for PM7 | `ccrep.F90:86-120` | **match — confirmed complete**; no PM7 branch is missing |
| undefined pair: `scale = 10·exp(−2.18 r)`, or `−3.0` for Z 57–71 | `ccrep.F90:156-162` | match — MOPAC's `ni > 56 .and. ni < 72` is Z 57–71, and `enuclr = abs(scale·enuc) + enuc` equals `enuc·(1+scale)` because `enuc > 0` for positive cores and positive `gab` |
| "probable dead code" `nt = ni+nj ∈ {8,9}` | `ccrep.F90:173-179` | match — for PM6/PM7 `eni = enj = 0` (`ccrep.F90:164-165`), so the term is identically zero; the Rust code correctly omits it |
| missing-pair completion `xfac = ½(xfac_ii + xfac_jj)`, `alpb = ½(alpb_ii + alpb_jj)` | `ccrep.F90:56-69` | match — `Pm7Parameters::pair` ([`src/params.rs:149`](../src/params.rs)) does the same average. MOPAC applies it only when `\|xfac(ni,nj)\| < 1e-5`; **no shipped PM7 pair row has `\|xfac\| < 1e-5`** (verified: 0 of 1028 rows in `src/data/pm7_pairs.csv`), so returning the stored entry and testing it afterwards is equivalent |
| core Gaussians: slot 1 always added for **both** atoms, plus the full `ig = 1..4` loop **only** when the pair is undefined | `ccrep.F90:186-192` (always) and `ccrep.F90:193-196, 231-243` (`i = 0` if `abond > 1e-4`, else `i = 4`) | **match — the apparent double-count of slot 0 is what MOPAC does.** MOPAC adds the "VdW term" (slot 1) unconditionally and then, for an undefined pair (`abond = 0`), runs `ig = 1..4` which re-adds slot 1. `pair_core_energy_scalar` reproduces this exactly. The gate is equivalent: a defined pair always has `abond ≥ 1.2` after the `< 1e-6 → 1.2` clamp |
| unpolarizable-core `1e-8/ax¹²` guard, `ax = r/(Z_i^⅓ + Z_j^⅓) < 3`, capped at `1e5` | `ccrep.F90:252-260` | match |
| Gaussian exponent cutoff | `ccrep.F90:189` uses `ax < 25`, `ccrep.F90:234,239` use `ax <= 25` | **match (bounded)** — `core_gaussian_slot` uses `ax < 25` everywhere. The two differ only at exactly `ax == 25.0`, where the term is `e⁻²⁵ ≈ 1.4e-11` times a prefactor. Not reachable in practice from double-precision geometry. |

**Conclusion:** `ccrep` is a faithful port. The two suspicions raised while reading the Rust code
(an incomplete special-case set, and a double-counted Gaussian slot) are both **false alarms** —
MOPAC does exactly what the Rust code does.

---

## One-centre two-electron Fock contribution

Rust: [`src/fock.rs`](../src/fock.rs) `oc_two_electron` and the `n == 9` branch of `build_fock_spin_x`
MOPAC: `.mopac-source/src/SCF/fock1.F90:16-89` and `wstore` in `.mopac-source/src/integrals/mndod.F90`

MOPAC builds a packed one-centre integral matrix `w(ilim, ilim)` in `wstore` and contracts it in
`fock1` as `F_ij += Σ_kl [ P_tot(kl)·w(ij,kl) − P_α(kl)·w(ik,jl) ]`. The Rust code contracts
`p_tot·g(μν,λσ) − p_spin·g(μλ,νσ)` — the same J and K index patterns.

`wstore` sets, in the lower-triangle pair order `1=(s,s), 2=(pₓ,s), 3=(pₓ,pₓ), 4=(p_y,s),
5=(p_y,pₓ), 6=(p_y,p_y), 7=(p_z,s), 8=(p_z,pₓ), 9=(p_z,p_y), 10=(p_z,p_z)`:

| `wstore` entry | value | `oc_two_electron` branch | status |
|---|---|---|---|
| `w(1,1)` | `gss` | `(a==b, c==d, both s)` | match |
| `w(3,1) w(6,1) w(10,1)` + transposes | `gsp` | `(a==b, c==d, one s)` | match |
| `w(3,3) w(6,6) w(10,10)` | `gpp` | `(a==b, c==d, a==c, both p)` | match |
| `w(6,3) w(10,3) w(10,6)` + transposes | `gp2` | `(a==b, c==d, a!=c, both p)` | match |
| `w(2,2) w(4,4) w(7,7)` | `hsp` | `(s pᵢ \| s pᵢ)` | match |
| `w(5,5) w(8,8) w(9,9)` | `½(gpp − gp2)` | `(pᵢ pⱼ \| pᵢ pⱼ), i ≠ j` | match |
| every other entry | `0` (the matrix is zeroed first, `mndod.F90` `wstore`) | falls through to `0.0` | match |
| `ilim > 10` d block, filled from `repd` via `intij/intkl/intrep` | | `elem.dshell.onecenter` (45×45) | match in structure; the numbers are covered by the oracle |
| H (`natorb == 1`): only `w(1,1) = gss` | `wstore` guards the p/d fill on `natorb(ni) > 2` | Rust `n == 1` reaches only `(0,0,0,0)` | match |

**Conclusion:** the zeros returned by `oc_two_electron` are genuine MOPAC zeros. The second
suspicion (that MOPAC might have non-zero integrals where the Rust returns 0) is a **false alarm**.

---

## SCF initial density guess

Rust: [`src/scf.rs`](../src/scf.rs) `sad_density`
MOPAC: `.mopac-source/src/moldat.F90:731-789`

| item | MOPAC | status |
|---|---|---|
| `yy = charge / (norbs + 1e-10)` | `moldat.F90:731` | match — the Rust `(total_tore − n_electrons)/nao` is the same quantity |
| sparkle (0 AOs) skipped | `moldat.F90:736` (`nlast − nfirst == -1` → cycle) | match |
| H: `P = tore − yy` | `moldat.F90:742` | match |
| sp: `P = tore/4 − yy` on all four AOs | `moldat.F90:747-748` | match |
| main-group d test `Z<21 ∨ 30<Z<39 ∨ 48<Z<57` | `moldat.F90:751` | match |
| main-group spd: sp gets `tore/4 − yy`, d gets `−yy` | `moldat.F90:757-760` | match |
| transition metal: `sum = tore − 9yy`; s ← `clamp(sum,0,2)`; `sum −= 2`; then 5 d ← `clamp(0.2·sum,0,2)`; `sum −= 10`; then 3 p ← `sum/3` | `moldat.F90:765-786` | match — identical order, identical clamps |

**Conclusion:** the MOPAC starting point is reproduced exactly.

---

## Point-charge feathering (`l_feather`)

Rust: [`src/integrals.rs`](../src/integrals.rs) `feather_to_point`, `feather_ri`
MOPAC: `to_point` in `.mopac-source/src/integrals/mndod.F90`, `nddo_to_point` in
`.mopac-source/src/integrals/solrot.F90:108-138`

Status: **match** (already validated bit-wise by `tests/molecules.rs::pm7_feathering_matches_mopac_bitwise`).

Audit note for the periodic work: in a solid-state run MOPAC composes feathering with a *second*
mechanism — `solrot` switches to a pure `point()` beyond `clower` (13 Å default) and `trunk(r)`
compresses distances toward `cutofp` (30 Å default for solids). The two must not be conflated;
see [pbc.md](pbc.md).

---

## The oracle

`tools/oracle/baseline.py` compares **174** structures with MOPAC. They cover all 71 elements PM7 is
parameterized for (`validate_coverage` reads `src/data/pm7_elements.csv`, so an element cannot lose
its case unnoticed), five multiplicities, charges −2 to +2 and sixteen organometallics.

Of **1085** comparisons, 1084 pass: `1e-4` kcal/mol on the heat of formation, `2e-3` eV on the
frontier orbitals, `2e-3` D on the dipole, `1e-4` e on every Mulliken charge, `1e-5` on `⟨S²⟩`. The
other one:

| case | difference | reading |
|---|---|---|
| `oxygen_dication_triplet`, ΔHf | −22.81 kcal/mol | another SCF solution, and the lower one: a minimum by the stability analysis |

The same structures were compared in every method, together with copies displaced at random by
0.03 Å: PM7, PM7-minus, PM7-HH, PM7-TS, and Sparkle/PM7 with a lanthanide in place. The heats, charges
and orbital energies agree to the same thresholds in all of them, apart from the case above.
MOPAC 23.2.5 cannot run the thorium fluoride, so that rests on the parameter tables and on internal
checks alone. Its californium and nobelium entries are place-holders for capped bonds and not elements,
and `pm7-rs` refuses both.

Gradients agree within `0.05` kcal/mol/Å, except where MOPAC's own analytic gradient departs from the
finite difference of MOPAC's own energy (chains of hydrogen-bonded water, up to 3.7 kcal/mol/Å in
PM7-HH). There `pm7-rs` agrees with both finite differences. A peptide bond differs by MOPAC's
molecular-mechanics amide term, which MOPAC adds by default and `pm7-rs` never does: compare against
MOPAC with the `NOMM` keyword.

### Differences found and removed before 1.0.0

Several of these were on record here as residuals, with explanations that turned out to be wrong.

| what was wrong | effect |
|---|---|
| The two-centre two-electron integrals took their additive terms from the bounded search (`poij`) MOPAC uses for the core attraction only | Ti, Cu, Ag, Tc, Re, Ir, Lu: CuCl 5.18, CuCN 8.65, AgCl 3.82, TiF₄ 0.35 kcal/mol |
| Noble gases took the wrong principal quantum numbers | XeF₄ 145, XeF₂ 88 kcal/mol |
| PM7-minus omitted the C≡C and Si–O–H corrections, which MOPAC keeps | 12 kcal/mol per triple bond |
| The dispersion coefficient of carbon counted bonds by another rule than MOPAC's | CH₃MgCl 0.04 kcal/mol |
| Cobalt's dispersion was missing | Co(CO)₄⁻ 0.03 kcal/mol |

---

## Where the SCF solution is not MOPAC's

An SCF iteration finds a stationary point, which can be a saddle. Since 1.0.0 the default SCF looks at
the curvature for every molecule of up to 36 orbitals, every unrestricted solution and every frontier gap below 10 eV, and when the solution is a saddle **within
its own spin treatment** it goes down from there. MOPAC does not look, so where MOPAC stops on such a
saddle `pm7-rs` returns the lower solution:

| system | MOPAC | `pm7-rs` | lowest curvature at MOPAC's solution |
|---|---|---|---|
| AsF, 1.74 Å | 51.595 | 50.752 | −0.086 eV |

A solution can also be one minimum of several, and nothing in the curvature of one says that another is
lower. **Neither program searches for the lowest, and `stability="check"` cannot tell either**: it calls every
minimum stable. This is not limited to small gaps. Along the bond of 210 neutral main-group diatomics
(H, Li to F, Na to Cl, Ga to Br; 7350 points), `pm7-rs` ends higher than MOPAC at 54 points and lower at 1736. Between
two neighbouring points the solution can change and the energy jump, by up to tens of kcal/mol: `pm7-rs`
does so for 44 of the pairs and MOPAC for 55. Si₂ jumps from 150 to 204 kcal/mol between 2.28 and 2.29 Å, and in
MOPAC from 151 to 205 between 2.29 and 2.30 Å. On such a boundary the last digit of a coordinate can decide. In 440 random
clusters of two to four atoms of any element `pm7-rs` ended higher than MOPAC in 37 and lower in 61, by up to 91 kcal/mol
(GeKOHB⁺). In
ordinary organic molecules it is rare, and most likely in radical ions: CH₃COCl⁺ ends 7.8 kcal/mol above
MOPAC, and five of 2760 *g2* molecules with random charges, spins and displacements ended higher.

What helps:

- `optimize` begins the SCF of every step from the density of the last one, so it stays on one solution; at the
  end it solves once more from the beginning and goes on from there if that is lower.
- In Rust, `Pm7Options::initial_density` does the same for a scan or a trajectory of your own.
- Compare several starting points: `reference="uhf"`, a structure moved by 0.01 Å, and in Rust another accelerator
  (`Pm7Options::accelerator`) or a level shift (`Pm7Options::level_shift`). `stability="follow"` goes down from a saddle to one minimum near it, which need not be the one
  that `reference="uhf"` finds.

Transition-metal diatomics have more solutions still: of 498 in their singlet, doublet and triplet states,
`pm7-rs` ends higher than MOPAC in 25 and lower in 198, and all of them converge.

### Bending vibrations of a linear radical

The unpaired electron of a linear Π radical sits in one of two equal orbitals, so the unrestricted solution is not
symmetric about the axis, and the two bends that symmetry makes equal come out apart. That is the curvature of the
solution found; MOPAC's `FORCE` prints one value near the root mean square of the two.

| radical | `pm7-rs`, cm⁻¹ | MOPAC, cm⁻¹ |
|---|---|---|
| CO₂⁺ | 474.1, 494.0 | 484.19 |
| NCO | 439.4, 486.4 | 463.55 |
| HCCH⁺ | 650.5, 804.3 and 677.7, 850.3 | 731.49 and 768.93 |

### Atomic masses

The masses are the IUPAC values. MOPAC's table differs in the third or fourth digit for some elements (Ti, Ni,
Ga, Ge, Se, Os; Tc 97 against 98.9). They enter the frequencies and, through the centre of mass, the origin of the
dipole moment of an ion.

---

## `eps^inf` is too small, and that is the model

| system | mesh | `pm7-rs` | experiment |
|---|---|---|---|
| diamond | 8×8×8 | 4.24 | 5.7 |
| LiF | 8×8×8 | 1.32 | 1.92 |
| NaCl | 8×8×8 | 1.32 | 2.3 |

PM7's valence basis is minimal: one s and three p functions per main-group atom, and no polarization
functions. The electronic response is built from transitions inside that space, and what a real crystal
polarizes into beyond it is missing. Born effective charges are a transfer of charge rather than a
polarization of atoms and do not share the problem: LiF's `Z* = +1.033` sits on the measured ~1.04.

MOPAC computes neither for a crystal, so these rest on internal checks: the polarizability of a molecule in a
large box, finite differences, the Berry phase, and the Lyddane–Sachs–Teller relation. Through 0.2.4 a
missing unit factor made `eps^inf − 1` 27 times smaller than this.

---

## MOPAC's printed vibrational dipoles are half the derivative

`FORCE LARGE` prints `DIPX`/`DIPY`/`DIPZ`/`DIPT` per mode, built from `deldip = ∂mu/∂x`. That
derivative is formed in `src/forces/fmat.F90:197-252`:

```text
xparam(i) += 0.5*delta      →  dipole → deldip(:,i)
xparam(i) -= delta          →  dipole → del2          (so the two points are ±delta/2)
xparam(i) += 0.5*delta      →  back to the origin
deldip = (deldip - del2) * 0.5 / delta
```

The two evaluations are separated by `delta`, so the central difference is
`(mu(+d/2) − mu(−d/2)) / delta`. MOPAC divides by `2*delta` instead, making the printed quantity
**half** the true dipole derivative.

Found empirically before being found in the source: water's three vibrations gave ratios of
**1.995, 2.002 and 1.995** against this implementation's analytic derivative. `IrSpectrum::mopac_dipt`
reproduces the factor deliberately, so a `FORCE LARGE` run can be compared number for number
(`tests/ir.rs::the_vibrational_dipoles_match_mopac_force_large`, agreement better than 0.01 D/Å);
`IrSpectrum::intensities_km_per_mol` is the physical quantity and carries no such factor.

`deldip` feeds only the printed table and `anavib`, so nothing else in MOPAC is affected.

| status | scope |
|---|---|
| **residual (MOPAC)** | the printed `DIPT`/`DIPX`/`DIPY`/`DIPZ` table only |

---

## MOPAC's own SCF is the looser side on a large system

Worth stating because it changes how the oracle has to be run. The heat of formation is
variational and so is second-order insensitive to a density error; the Mulliken charges are not,
and move at first order. On the 62-atom `alkane_c20` case of `tools/oracle/baseline.py`, with
`pm7-rs` converged to `1e-12`:

| MOPAC keywords | worst Mulliken charge difference | heat-of-formation difference |
|---|---|---|
| `PM7 1SCF PRECISE` | 2.23e-4 e | −6.6e-6 kcal/mol |
| `… RELSCF=0.01` | 2.39e-5 e | +3.4e-6 kcal/mol |
| `… RELSCF=0.0001` | **1.89e-6 e** | +3.4e-6 kcal/mol |

The residual falls to MOPAC's six-decimal print precision and the heat of formation stops moving,
so the 2.2e-4 seen at plain `PRECISE` was measuring **MOPAC's convergence, not this
implementation's fidelity**. The oracle therefore runs with `RELSCF=0.0001`; without it a charge
threshold tight enough to be useful would fail on MOPAC's own noise.

---

## Audit coverage

| area | status |
|---|---|
| `ccrep` core–core repulsion | audited — match |
| one-centre two-electron Fock (`fock1` + `wstore`) | audited — match |
| SCF initial guess (`moldat`) | audited — match |
| point-charge feathering | audited — match (bit-wise test exists) |
| MNDO/d two-centre `w` / one-centre `repd` numeric values | covered numerically by the oracle suite in every method |
| sp two-centre `rotate`/`reppd` | **open** at the line level; covered numerically by the MOPAC oracle suite |
| dispersion / EH+ / PM7-HH corrections | **open** at the line level; covered numerically by the oracle suite |
| solid-state image sums (`hcore` `id ≠ 0`, `solrot`, `trunk`) | audited for the v0.2.0 periodic port — see [pbc.md](pbc.md) |
| `⟨S²⟩` (`(S**2)`) on all 20 open-shell cases | audited — match to 1e-6, and the oracle now compares it |

### `⟨S²⟩` joined the oracle in 0.2.4

Twenty of the 174 cases are open-shell — ten doublets, seven triplets, two quartets and a
quintet — and MOPAC prints `(S**2)` for every one. All twenty agree to **1e-6 or better**, the
worst being the quintet C₂ at `6.013492` against `6.013491`. The threshold is `1e-5`, set by
MOPAC's six-decimal print rather than by any expected difference.

It also does one thing the other columns cannot: it catches a **disagreement about the spin path**.
Both codes decide RHF-or-UHF from the multiplicity and the shell, so a case where MOPAC prints
`(S**2)` and `pm7-rs` does not — or the reverse — is not a small numerical gap, it is the two codes
running different methods on the same input. That is reported as a failure rather than a skip, with
no tolerance to hide behind. Zero cases disagree today.
