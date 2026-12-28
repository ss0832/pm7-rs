# Scope and status

`pm7-rs` implements the PM7 semiempirical NDDO method and its PM7-family methods for **molecules
and for periodic systems in one, two and three dimensions**, validated against the official MOPAC
v23.2.5 executable.

## What is implemented

- **Elements** — the 71 that PM7 parameterizes, with the full minimal-valence s/p/d MNDO/d kernel: 1 AO (s), 4 AOs (s,p), 9 AOs
  (s,p,d), and 0 AOs for Sparkle lanthanide sites (Z 57–71, treated as +3 point cores).
  MOPAC takes the lanthanides from Ce to Yb as sparkles under the keyword `PM7` alone; here the method has to be
  `Pm7Sparkle`.
- **Methods** — `Pm7`, `Pm7Ts`, `Pm7Minus` (corrections off), `Pm7Hh`, and `Pm7Sparkle`, selected
  through the `method` field/keyword on every API surface.
- **SCF** — RHF and UHF, with the spin treatment selectable independently of the multiplicity via
  `ScfReference::{Auto, Restricted, Unrestricted}`. A level-shift controller engages when a run
  stalls; see [performance.md](performance.md).
- **Post-SCF corrections** — PM6-DH-style D2 dispersion, the PM7 EH+ hydrogen-bond correction, and
  the PM7-HH H–H repulsion. All three are periodic, in the energy, gradient, stress and force
  constants.
- **Periodic boundary conditions** — 1-D, 2-D and 3-D; Γ point and Monkhorst–Pack k meshes;
  neutral and charged cells; restricted and unrestricted. Energy, analytic gradient, analytic
  stress and analytic zone-centre force constants. See [pbc.md](pbc.md).

  **Any per-axis pattern**, on every surface: `--pbc TFT` on both command lines, `pbc=(True,
  False, True)` in Python, and an ASE `Atoms` built as a slab along *y*. A `Cell` still stores its
  periodic vectors contiguously — that is what keeps `cell.dim()` and `cell.vectors()` sufficient
  for every periodic module — and a non-leading pattern is reached by cyclically reordering the
  three lattice vectors, with `--kpoints`, `--kshift`, `--supercell` and fractional `q` reordered
  with them so everything stays in the caller's axis order. Through 0.2.2 all three surfaces
  refused it and told the user to reorder the cell themselves.
- **Perturbation theory at arbitrary `q`** — `dynamical_matrix_dfpt` solves the linear response
  directly at each wavevector, coupling `k` with `k + q` through a complex CPHF, with no supercell
  and no commensurability condition, for **restricted and unrestricted** cells and for **smeared
  metals**, the shift of the Fermi level at the zone centre included. The unrestricted path carries a band set and a response density per spin: Coulomb
  couples each channel to the total density, exchange only to its own. Validated against the
  zone-centre analytic Hessian, against the numerical Hessian on multi-point meshes, and against a
  commensurate supercell. A response that fails to converge is an error, not a flag — it is a
  linear fixed point, so a failure is a divergence rather than a near miss.
- **Phonons** — real-space force constants `Φ(0A, TB)` from a supercell's analytic Hessian, the
  dynamical matrix `D(q)` at any wavevector, frequencies in cm⁻¹, and the acoustic sum rule as
  both a diagnostic and a projection — **enforced by default since 0.2.3**, with the residual
  reported either way and `--no-acoustic-sum-rule` / `acoustic_sum_rule=False` to keep the raw set.
- **Geometry optimization** — L-BFGS on the analytic gradient, with the **lattice** as an optional
  degree of freedom (`--opt-cell`, `relax_cell=True`). The variables are the strain components
  inside the periodic subspace, which makes the analytic stress their exact conjugate; the atoms
  are carried affinely so a cell step and an atomic step are independent directions. Two separate
  convergence tests, on the force and on the largest free stress component. Opt-in, because the
  fixed-cell behaviour is what every published periodic number was computed with.
- **Divide and conquer** — a linear-scaling SCF for large systems, with gradient and stress, for
  molecules and for periodic cells, restricted and unrestricted. See
  [divide_and_conquer.md](divide_and_conquer.md).
- **Derivatives** — forward-mode AD gradients and AD/CPHF(UCPHF) Hessians for both RHF and UHF,
  harmonic vibrational analysis, and L-BFGS geometry optimization. The CPHF is solved by
  preconditioned conjugate gradient, for both spins at once in an open shell, with the damped DIIS fixed point as the fallback for an
  orbital Hessian that is not positive definite; a response that does not converge is an **error**,
  not a silently returned last iterate.
- **SCF stability analysis** — Seeger–Pople, on the same orbital Hessian the CPHF already applies:
  is the converged solution a minimum, or only a stationary point? Singlet and triplet channels for
  a restricted solution, the internal channel for an unrestricted one, and — with
  `stability="follow"` — a rotation along the unstable eigenvector and a re-converged SCF, keeping
  whichever solution is lower. Reachable as its own call (`scf_stability`, `stability::check`), as
  an option on every entry point, and every `n`-th and the last step of the built-in optimizer
  (`stability_every`). **Off by default**; molecules only. The default SCF does one thing of its own:
  for every molecule of up to 36 orbitals, every unrestricted solution and every frontier gap below
  10 eV, it checks the channel that keeps the spin treatment, and goes down from a saddle there. That
  is a search and no proof: of 641 random clusters with transition metals one stayed on a saddle. In the other direction,
  a degenerate minimum can be called a saddle by the analysis, with a curvature of some −5e-5 eV that is rounding: one of
  712 random clusters. The energy is right, and `scf_tolerance=1e-9` takes the warning away. And a minimum
  need not be the lowest one. A molecule in a box, more than 5 Å from its images, counts as one at the Γ
  point. A crystal is left on the solution the iteration finds, since the way down from a saddle there
  gives up the symmetry of the lattice. See the limitation note below for the channel the analysis omits.
- **External electric field** — MOPAC's `FIELD=(x,y,z)` operator, in atomic units, with the
  energy, an exact closed-form analytic gradient (`∂E/∂R_A = q_A f`), and an analytic Hessian
  through the CPHF. Molecules, and any **non-periodic** direction of a periodic cell; a component
  along a periodic direction is refused, because the potential `−f·r` is unbounded there — that
  case is `run_finite_field`, below.
- **Properties** — the dipole moment split into its point-charge, s–p hybrid and p–d hybrid terms
  (matching MOPAC's `POINT-CHG. / HYBRID / SUM`), orbital energies and coefficients for both spin
  channels, and the frontier gap. See [theory.md](theory.md) for the sign and operator conventions,
  which are load-bearing and not all obvious.
- **Field response of a cell** — Born effective charges, the polarizability `α = ∂μ/∂f`, the
  infrared intensities of a crystal's zone-centre modes, the
  clamped-ion `ε^∞` (3-D) and `dielectric_with_extent` for a chain or a slab, the static
  `static_dielectric_tensor` (`ε⁰ = ε^∞ +` the ionic term), the LO–TO non-analytic term, and
  `dielectric_origin_sensitivity`, which measures the approximation the position operator rests on
  rather than arguing it. Restricted and unrestricted. See [properties.md](properties.md).
- **Polarization and a finite field along a periodic direction** — `berry_polarization` gives the
  King-Smith–Vanderbilt polarization modulo its quantum, and `run_finite_field` converges a cell in
  a finite field applied *along* a lattice vector by minimizing the Nunes–Gonze electric enthalpy
  `E − Ω 𝓔·P`. Both are 3-D and closed-shell, and exist as **independent checks** on the Born charges
  and the polarizability.
- **Band structures** — `band_structure` diagonalizes the converged Fock along a k path, reachable
  from ASE as `PM7.get_band_structure`.
- **Interfaces** — Rust library, a `pm7_rs_cli` command-line tool, Python native bindings
  (`pm7_rs.native`), a `pm7-rs` console script (`python -m pm7_rs`), and an ASE calculator
  (`pm7_rs.ase.PM7`, eV/Å, with stress in Voigt order so `FrechetCellFilter` and `NPT` work). The
  two command lines offer the **same** fifteen modes — `energy`, `charges`, `gradient`, `forces`,
  `stress`, `optimize`, `frequencies`, `hessian`, `phonons`, `dfpt`, `born`, `bands`, `orbitals`,
  `molden`, `dielectric` — and the same flags, both enumerated by tests to keep it that way.


## Boundaries and known limitations

These are properties of the current implementation, stated explicitly rather than silently
approximated.

### Periodic

- **Γ-only sampling of a small cell is qualitatively wrong for the exchange**, not merely coarse:
  at Γ the density matrix does not decay with distance, so the long-range exchange is over-counted.
  For a two-atom diamond cell it costs 29 eV/atom. Use a k mesh, or a large enough supercell.
- **The analytic Hessian is the zone centre.** For a closed shell at Γ it is the periodic analytic
  Hessian; on a k mesh, with smearing or for an open shell it is `dynamical_matrix_dfpt` at `q = 0`,
  which costs `3N` linear-response solves over the unfolded mesh. Other wavevectors come from
  `dynamical_matrix_dfpt`, or from a supercell, which is exact at every commensurate `q`.
- **A small frontier gap makes the supercell CPHF slow.** `--cphf-max-iterations` /
  `cphf_max_iterations` / `Pm7Options` set the budget, 400 by default.

  Measured on cubic SrTiO₃, whose PM7 gap is 0.28 eV, at `phonons --supercell 2 2 2`: residual
  `6e-9` at 100, `9e-7` at 200, `1e-7` at 400, `2e-9` at 800, and **converged at
  1600** — 144 s, fifteen modes, the lowest at −289.0 cm⁻¹, which is the instability the
  ten-crystal audit finds for this cell by its own route. Two things are worth reading off that
  sequence. The budget genuinely was the binding constraint. And the residual is **not monotone in
  it**, so a run that stops at 9e-7 is not evidence that the answer is out of reach; the conjugate
  gradient hands over to the DIIS fixed point when the operator stops looking positive definite,
  and a fixed point's last iterate is not its best one.

  `dfpt` is still far cheaper here — 13 iterations to `9.2e-11` in 4 s — because it solves the
  response directly rather than through a supercell Hessian. It is **not** a cross-check on the
  number, though: `--supercell 2 2 2` samples the zone on a 2×2×2 mesh and a bare `dfpt` call
  samples it at Γ, so the two spectra differ (−412.1 to 448.8 against −289.0 to 512.5) for the
  ordinary reason that they are different calculations. Tightening `--scf-tolerance` also improves
  the conditioning, and on its own was not sufficient here.
- **Charged cells depend on the background convention.** The absolute energy includes the
  neutralizing jellium, and `background_ev` is only one term of its Ewald sum; the
  Makov–Payne estimate is reported as a diagnostic and never added.
- **MOPAC's truncated lattice sum is not implemented.** `PbcMode::MopacCluster` (`"mopac"`) is a
  recognized name that every entry point refuses. Solid-state heats of formation therefore differ
  from MOPAC's for two reasons, both deliberate: the monopoles are summed by Ewald rather than cut
  off, and the dispersion is summed out to 30 Å where MOPAC damps it to nothing at 6.5 Å in a solid.
  The second is the larger: −29.4 against −21.6 kcal/mol for a cell of 64 H₂ molecules on a 3.2 Å cubic lattice, −8.1 against
  −6.9 for a polyethylene chain of 22 carbons per cell.
- **Only k-mesh shifts of 0 and ½ are supported**, per periodic direction. The mesh `{(i+s)/n}` is
  closed under `k → −k` only when `2s` is an integer, and both the real-part density assembly
  `P(T) = Σ_k w_k Re[e^{−ik·T}P(k)]` and the Born–von Kármán exchange construction require that
  closure. Any other shift is now **refused**; before v0.2.1 it was accepted and made the SCF stall
  at a small non-zero residual (5.8e-6 on a 1-D HF chain at `shift = 0.25`, unchanged after 2000
  iterations and unaffected by smearing, in a system with a 19 eV gap) — which reads as a
  convergence problem and is really an unrepresentable request.
- **The EH+ gradient diverges on the acceptor's dihedral axis.** The correction uses a dihedral
  about the acceptor's `R–X` axis, which is undefined when the hydrogen sits on that axis, and
  nothing damps it there — the force grows as `1/ρ`, reaching 50 kcal/mol/Bohr half a degree out
  against about 3 for a normal hydrogen bond, and on the axis itself the energy takes another value, 0.26 kcal/mol off in the
  measured case. A property of the model, MOPAC's included; measured in
  [singularities.md](singularities.md), which also gives the repair and why it is not applied.

### Perturbation theory and fields

- **A partially occupied cell has no field response.** A metal screens a static uniform field completely,
  so its Born charges, `ε^∞`, `ε⁰`, LO–TO term and infrared intensities do not exist and are refused.
  Its phonons are complete at every `q` as long as the occupations are smeared. Without smearing a
  gapless cell is refused: its response is a `0/0`. Some cells, PM7's
  MgO, CaF₂ and ZnS among them, have no gap in the solution with the symmetry of the lattice, and without a
  smearing go to a lower one that opens a gap by giving that symmetry up ([pbc.md](pbc.md)).
- **A metal's SCF can have several solutions**, above all with a wide Methfessel–Paxton smearing on a few
  k points, where the occupations are not monotone in the energy. The one with the symmetry of the lattice is reported,
  though lower ones may exist. The forces belong to the solution that was found; a displacement can lead to another one.
- **Nothing splits at the zone centre of a chain or a slab.** The macroscopic field of a long
  polarization wave vanishes there with `q`, so the LO–TO term is zero in one and two dimensions, and
  the longitudinal branch separates with a finite slope that `dfpt` at small `q` shows. In a crystal the
  limit depends on the direction, so `q̂` has to be given.
- **`ε^∞` is too small, `Z*` is quantitative.** PM7's minimal valence basis has no polarization
  functions, so the dielectric tensor comes out a quarter to a third low (diamond 4.24 vs 5.7; LiF 1.32
  vs 1.92) while Born charges land on experiment (LiF `Z* = +1.03` vs ~1.04). See
  [fidelity.md](fidelity.md).
- **`Z*` along a periodic direction needs a converged k mesh, and a folded supercell needs more
  of one.** A cell and its commensurate double agree to `10⁻⁶` once the mesh is reasonable
  (`dbl n` vs `prim 2n` for `n ≥ 3` on an HF chain), but disagree by ~5 % at the two coarsest
  meshes, where the primitive cell is itself far from converged. The **transverse** components
  agree to `10⁻⁹` at every mesh including the coarsest, so the effect is specific to the periodic
  axis, where a folded cell has to recover from degenerate band pairs at one k what the primitive
  cell reads off distinct k points. Both facts are asserted in `tests/born.rs`.
- **No stress under an external field.** The field's strain derivative is not part of the virial,
  so `analytic_stress` refuses rather than returning the field-free stress. Forces under a field
  are exact and available from `closed_form_gradient`.
- **`Pm7Options::field` is transverse only, and there is a separate route along the lattice.** The
  ordinary field operator takes field components along **non-periodic** directions; along a periodic
  direction `−f·r` is unbounded, the spectrum has no lower bound, and the ground state of `H − 𝓔·R`
  on a lattice does not exist, so it is refused rather than approximated. `run_finite_field`
  covers the other case by minimizing the electric enthalpy `E − Ω 𝓔·P` instead, with `P` the
  Berry-phase polarization. It is **3-D and closed-shell**, its `divisions` argument is the k mesh
  and the Berry string length at once, and an axis with fewer than three points is reported
  unresolved rather than as zero. The two treatments refuse to be combined.

  Crystals whose solution has given the symmetry of the lattice up are a **known limit** of `run_finite_field`, which is
  `finite_field` in Python: ZnS, ZnSe, MgO, CaO and CaF₂ often stop with "did not converge" in a field that is not zero. What runs out is
  `field_max_iterations`, whatever the message says of `max_scf`. A `scf_tolerance` of 1e-9 helps for ZnS and ZnSe. For MgO and
  CaO the polarization itself is not defined: the Berry phases of neighbouring strings are half a turn apart, and that is an error.

  Divide and conquer refuses a field outright, because each subsystem builds its own core
  Hamiltonian.
- **The Berry-phase polarization is 3-D and closed-shell.** The quantum is `a_α/Ω` and `Ω` has to
  be a volume; a slab or a chain has a polarization along its periodic directions only, which this
  does not separate out. Fewer than three points on a string is refused: the discretized phase is a
  product of nearest-neighbour overlaps and two points cannot resolve a winding. `strings` is the
  convergence parameter and the answer has to stop moving with it.
- **`ε⁰` is 3-D, and a soft mode makes it meaningless.** Both halves of
  `static_dielectric_tensor` carry a `4π/Ω` that needs `Ω` to be a volume, and the ionic term's
  `1/ω²` means a mode near zero dominates. The acoustic modes are removed by their overlap with the
  mass-weighted uniform translations — a subspace of dimension three, so `skipped_modes` is three by
  construction rather than by a threshold. `soft_optical_modes` counts optical modes at or below
  zero: non-zero means the geometry is not at a minimum and the number returned is missing most of
  the ionic term while still looking like an answer.

### Divide and conquer

- **No second derivatives.** A Hessian needs the coupled-perturbed response of the whole system,
  which does not decompose the way the density does.
- **The energy is non-variational.** The assembled density is not the exact SCF density, so the
  energy and the gradient both carry a residual that shrinks with the buffer. Below a 7 Å buffer
  the accuracy falls off a cliff.
- **Below roughly 350 atoms it is slower than the exact SCF**, which is also exact.
- **It can find another SCF solution than the exact SCF** where there are several; it neither checks for
  saddles nor minimizes the energy directly.
- **Diffuse atoms need a wider buffer.** The resonance integral of a pair of alkali or 5d atoms is still
  electron-volts at 7 Å, and the buffer cuts it.

### General

- **No thermochemistry.** Harmonic frequencies are computed, but no entropy, enthalpy, or
  free-energy quantities are derived from them.
- **A 1-D cell has a free rotation at Γ that a 3-D acoustic sum rule does not remove.** The
  admissible rotation generators are those satisfying `ω × T = 0` for every lattice vector, which
  the lattice decides and no magnitude test can: a chain has exactly one (about its own axis), and
  a slab or a crystal has none. `Projection::Rigid` removes that set; `projection="translations"`,
  which is the acoustic sum rule alone, leaves the chain's rotation standing.
- **A periodic spectrum keeps its `3N` length**, unlike a molecular one. The removed generators are
  re-inserted at *exactly* zero in ascending order rather than dropped, because a phonon branch
  index has to mean the same thing at every `q` and a `q`-dependent array length would break every
  band plot. So a wire returns `3N` numbers of which four are `0.000000`, where the same molecule
  without a cell would return `3N − 6`. The molecular case drops them because there is no branch
  index to keep.
- **Hydrogen-bond topology is perceived from geometry**, and the EH+ derivatives are evaluated at
  *fixed* topology. A topology change is therefore a piecewise-smooth boundary on the potential
  energy surface, as it is in MOPAC.
- **Singular two-center frame orientations.** When a bond lies exactly on the singular axis of a
  local two-center rotation frame, the integral *value* stays analytic while that one pair's
  derivative comes from a localized symmetric finite difference.
- **The stability analysis covers the real channels, not the complex one.** It is Seeger and
  Pople's test (*J. Chem. Phys.* **66** (1977) 3045): the singlet channel asks whether the solution
  is a minimum among closed-shell ones, the triplet channel whether it still is once α and β may
  differ, and for an already-unrestricted solution the internal UHF channel asks the same question
  in both spin blocks. All three are eigenvalues of `A + B`, the second derivative with respect to
  **real** orbital rotations. The third of Seeger and Pople's channels — the complex, RHF→CHF
  instability, governed by `A − B` — is **not implemented**, deliberately: the rest of the crate is
  real throughout, so a complex solution is not one any other part of pm7-rs could carry, and an
  instability that cannot be followed is worse than one not reported. The analysis is **off by
  default**; `stability="check"` reports, `"follow"` acts.
- **Several SCF solutions.** Many molecules have more than one minimum of the SCF energy, main-group diatomics and
  transition metals above all. Neither `pm7-rs` nor MOPAC finds the lowest reliably, the two can differ by tens of
  kcal/mol, and a scan of a bond can jump from one to the other. See
  [fidelity.md](fidelity.md#where-the-scf-solution-is-not-mopacs) for how often, and what helps. On a k mesh
  a run without smearing, and an open shell that is no metal, is solved from several starts and the lowest is kept, which is
  no guarantee either ([pbc.md](pbc.md#which-solution-is-reported)). A molecule is solved from one.
- **A long saturated chain that has lost an electron converges slowly.** The hole can sit almost anywhere
  along the chain at the same energy. The cation of C60H122 takes some 500 iterations, about two minutes on
  two cores, where its neutral molecule takes a second. It ends at MOPAC's solution.
- **An Si–O–H oxygen with two silicons or two hydrogens** (a protonated siloxane, `Si–OH₂⁺`). The Si–O–H
  correction takes one of each, the one that comes last in the input, as MOPAC does. So the energy of such
  an ion depends on the order of its atoms, by up to a few kcal/mol.
- **No molecular-mechanics amide term.** MOPAC adds one to every peptide bond by default. To compare
  such a molecule, run MOPAC with `NOMM`.

PM7 is an empirical model. Agreement with a MOPAC implementation does not imply ab-initio accuracy
outside the model's parameterization domain.

## Where to read next

| | |
|---|---|
| The formalism | [theory.md](theory.md) |
| Where the model is not smooth | [singularities.md](singularities.md) |
| Building and releasing | [packaging.md](packaging.md) |
| Periodic systems | [pbc.md](pbc.md) |
| Linear scaling | [divide_and_conquer.md](divide_and_conquer.md) |
| Measured timings and scaling | [performance.md](performance.md) |
| The MOPAC audit | [fidelity.md](fidelity.md) |
| API | [Rust](rust-api.md) · [Python](python-api.md) |
