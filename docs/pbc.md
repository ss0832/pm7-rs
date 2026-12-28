# Periodic boundary conditions

`pm7-rs` runs PM7 on 1-D chains, 2-D sheets and 3-D crystals, at the Γ point or on a k mesh, for
neutral and charged cells, restricted and unrestricted. Energy, analytic gradient, analytic stress
and analytic zone-centre force constants are all available, and the post-SCF corrections
(dispersion, EH+ hydrogen bonding, PM7-HH) are periodic too.

Giving a `Molecule` a `Cell` is the whole API change: `run_pm7`, `closed_form_gradient`,
`analytic_hessian` and `optimize` stay single entry points and dispatch on it.

A `Cell` stores its periodic translation vectors contiguously, which is what lets every periodic
module reach the lattice through a count (`cell.dim()`) and a slice (`cell.vectors()`) rather than
a per-direction flag each of them has to remember to honour. **Any** per-axis pattern is still
expressible: `Cell::from_angstrom_rows_pbc` takes an ASE-style `[bool; 3]` and cyclically reorders
the three vectors so the periodic ones lead, returning the `AxisRotation` it used so the caller can
put its own per-lattice-vector inputs — `--kpoints`, `--supercell`, fractional `q` — into the same
order. All eight patterns are reachable by one of the three cyclic rotations, and a rotation
preserves handedness where a transposition would not; handedness is load-bearing for
`Cell::reciprocal`, which divides by a signed determinant.

Through 0.2.2 a non-leading pattern was refused on every surface, so an ASE `Atoms` built as a slab
along *y* — `pbc=(True, False, True)` — was rejected rather than run.

```rust
use pm7_rs::{run_pm7, Cell, KMesh, Molecule, PbcOptions, Pm7Options, Pm7Parameters};

let cell = Cell::from_angstrom_rows(&[[0.0, 2.715, 2.715], [2.715, 0.0, 2.715], [2.715, 2.715, 0.0]])?;
let molecule = silicon_atoms().with_cell(cell);
let options = Pm7Options {
    pbc: Some(PbcOptions { kmesh: KMesh::grid(4, 4, 4), ..PbcOptions::default() }),
    ..Pm7Options::default()
};
let result = run_pm7(&molecule, &Pm7Parameters::standard()?, &options)?;
```

```python
from ase.build import bulk
from pm7_rs.ase import PM7

atoms = bulk("Si", "diamond", a=5.43)
atoms.calc = PM7(kpts=(4, 4, 4))
atoms.get_potential_energy(), atoms.get_forces(), atoms.get_stress()
```

## What makes this tractable: PM7 feathers to a point charge

Beyond 7 Å every two-centre **two-electron** integral in PM7 becomes **exactly** the point-charge monopole
`q_A q_B / r` — not approximately, exactly, because the feathering in `integrals.rs` interpolates
onto `to_point` and stays there. So the two-electron integral splits with no truncation anywhere:

```text
I_{μν,λσ}(R) = [ I_{μν,λσ}(R) − δ_μν δ_λσ v(R) ]  +  δ_μν δ_λσ v(R)
               └── identically 0 beyond 7 Å ──┘      └── 1/r, summed by Ewald ──┘
```

The first bracket has compact support, so it is a finite neighbour-list sum with the ordinary NDDO
kernels. The second is a conditionally convergent lattice sum of monopoles, which is exactly what
Ewald is for. Nothing is cut off and no parameter decides where the split happens; PM7's own
functional form does.

The same decomposition handles the core–core repulsion and the electron–core attraction.

The **resonance integrals** are not Coulomb integrals and do not end there. They decay with the
overlap, which for diffuse valence shells is still electron-volts at 7 Å (Li₂ 3.6, K₂ 14, Pt₂ 2), so
their neighbour list runs, element pair by element pair, to where they fall below `1e-9` eV.
Through 0.2.4 it stopped at 7 Å.

`PbcOptions::mode` names this treatment `PbcMode::Ewald`, and it is the only one. `MopacCluster`, the
truncated image sum of MOPAC (`hcore.F90`, `solrot.F90`, `trunk`), is a recognized name that is
refused: it is not implemented. [scope.md](scope.md#periodic) has what that means for a comparison
with MOPAC's solid-state numbers.

## k points

`KMesh::Gamma` (the default) is the Γ point. `KMesh::grid(n1, n2, n3)` is a Γ-centred
Monkhorst–Pack mesh; `KMesh::Explicit` takes such a mesh written out as a list of fractional points
and weights, whole or folded by time reversal. A list that is not a uniform mesh is refused: the
density of a mesh repeats with a supercell, and the exchange is built on that. Time-reversal folding
halves the number of points actually diagonalized.

**Use a k mesh for a small cell.** Γ-only sampling is not merely coarse, it is qualitatively wrong
for the exchange: at Γ the density matrix `P(T)` does not decay with `T`, so the long-range
exchange is summed as though every image were as correlated as the home cell. For a two-atom
diamond cell the effect is 29 eV per atom:

| mesh | k points | E/atom (eV) |
|---|---|---|
| 1×1×1 (Γ) | 1 | −94.07 |
| 2×2×2 | 8 | −121.56 |
| 3×3×3 | 14 | −123.19 |
| 4×4×4 | 36 | −123.14 |
| 6×6×6 | 112 | −123.07 |
| 8×8×8 | 260 | −123.05 |

Converged by 3×3×3 to about 0.15 eV/atom, and Γ is nowhere near. The same cell described as a
large supercell at Γ is fine — Born–von Kármán says an `n₁×n₂×n₃` mesh *is* the Γ point of the
corresponding supercell, and `tests/pbc_equivalence.rs` checks that identity holds to 1e-8 eV/atom.

Γ-only sampling of a small cell is also numerically harder: it flattens the SCF surface enough that
plain iteration oscillates and DIIS alone settles into a limit cycle. The level-shift controller in
`scf.rs` exists for that, and `tests/scf_convergence.rs` pins the case that motivated it.

### Metals

Set `Smearing::{FermiDirac, Gaussian, MethfesselPaxton}` with a width. Without smearing the
occupations are aufbau, which is right for an insulator and will oscillate for a metal. The
entropy term is reported separately as `entropy_ev`, already carrying the sign that lowers the
free energy, so the free energy and the internal energy stay distinguishable.

Without smearing, a cell whose highest occupied and lowest empty level coincide prints a warning, and
the perturbation solver refuses it: its response is not defined — see [below](#metals-need-smearing).

Both are available, and they are not interchangeable:

| | |
|---|---|
| `total_ev` / `energy_ev` | the internal electronic energy at the converged occupations |
| `Pm7Result::free_energy_ev()` / `free_energy_ev` | the **Mermin electronic** free energy `E − TS` |

`free_energy_ev` is what ASE returns for `get_potential_energy(force_consistent=True)`, and it is
the one to use with an optimizer or an MD run: with smeared occupations the analytic force is
`−∂F/∂R`, not `−∂E/∂R`. Without smearing `entropy_ev` is exactly zero and the two are the same
number, bit for bit, so nothing about an insulator or a molecule changes.

Neither is a **thermochemical** free energy. No vibrational partition function enters either, so
neither is the Gibbs free energy a normal-mode analysis would give — this crate computes harmonic
frequencies and derives nothing from them (see [scope.md](scope.md)). The name is shared; the
physics is not.

### Any `q`, on any mesh

`dfpt` answers at every wavevector, whether the k mesh contains it or not. What the mesh decides is how well the
ground state is sampled, as for the energy.

The exchange is what needs care. The mesh stands for a supercell, and in that supercell the exchange between two atoms goes
to the nearest image. The ground state leaves the `G = 0` term of its lattice sum out. The response to a wave `q` takes the same
sum, for the same images, and puts the phase of the wave on each. Were the wave put into the sum itself, the term left out
would come back as `1/|q − q₀|²`, with `q₀` the nearest wavevector of the mesh: right at `q₀` and wrong without
bound next to it. That was so before 1.0.0. Diamond on a `3³` mesh at `q = 1/160` had acoustic modes at −2979 and
−231 cm⁻¹. They are at 11.3, 11.3 and 21.4.

`max_A |Σ_B Φ_{Aα,Bβ}(q)|`, which has to vanish as `q → 0`, on LiF at `q = 1/160` along `a₁`, where the largest force
constant is about 1.1 eV/Bohr²:

| mesh | before 1.0.0 (eV/Bohr²) | now |
|---|---|---|
| 3³ | 2.95e-1 | 1.97e-2 |
| 5³ | 6.74e-2 | 2.20e-2 |
| 7³ | 3.20e-2 | 2.23e-2 |

What is left belongs to that `q`: it falls as `O(q)`, halving with each halving of `q`, and hardly depends on the mesh. At `q = 0` the
sum rule holds to `1.8e-15`, the Born sum rule `Σ_A Z*_A` to `2.2e-15`, and the non-analytic term's own
`Σ_B D^NA(q̂)` to `2.6e-16`.

`tests/dfpt_long_wavelength.rs` pins all of it: the exact identities, the `O(q)` approach, that the
non-analytic term is scale-free in `q̂` (it is homogeneous of degree zero, so it cannot introduce a
`1/q²`), and that the residue is small on every mesh. `python/tests/test_v1_phase8.py` crosses the points of the mesh in one,
two and three dimensions.

## Charged cells

`charge ≠ 0` works in every dimensionality. The `G = 0` divergence is removed by a uniform
neutralizing background (jellium), which makes the absolute energy a matter of convention.

`background_ev` is one term of the Ewald sum behind that energy, `−πQ²/(2α²V)` in a 3-D cell and
zero in a slab or a chain, whose sums carry the background elsewhere. It depends on the splitting
parameter `α`, which is chosen from the cell and the number of atoms, so it says that a background is there and
how the sum was split. It is **not** the energy of the background, and subtracting it from the total gives no
physical quantity.

* The background exerts **no force** (it is uniform) but does contribute to the **stress**, through
  its volume dependence. `tests/stress.rs` finite-differences a charged cell's stress for exactly
  this reason.
* The total energy is independent of the Ewald splitting parameter `α` and of the reciprocal
  cutoff, for charged cells as well as neutral ones. That invariance is tested.
* `makov_payne_ev` is reported as a **diagnostic** of the finite-size error. It is never added:
  adding it would make the energy inconsistent with its own gradient and stress, and its validity
  rests on assumptions (near-cubic cell, localized charge) the code cannot check.

## Stress

`σ = (1/Ω) ∂E/∂ε`, positive under tension, in ASE's Voigt order `[xx, yy, zz, yz, xz, xy]`. `Ω` is
the volume in 3-D, the area in 2-D and the length in 1-D, so the units follow.

Every PM7 term depends on the nuclei only through pair displacement vectors, so the virial form
`σ_αβ = (1/Ω) Σ (∂E/∂d_α) d_β` is **exact**, not an approximation — and the NDDO basis is
orthonormal and carries no cell dependence, so unlike a Gaussian-basis code there is no Pulay
stress term at all. The long-range part needs more than the pair virial, because the Ewald
reciprocal sum depends on the cell through `1/Ω` and through the reciprocal vectors; those
derivatives are in `pbc/ewald.rs`.

The stress is checked against finite differences of the **full SCF energy** under strain, in 1-D,
2-D and 3-D, at Γ and on k meshes, neutral and charged.

## Phonons

`force_constants(molecule, params, options, supercell)` returns `Φ(0A, TB)` in real space, from the
analytic Hessian of the supercell repeat. From those:

* `dynamical_matrix(q)` and `frequencies_cm(q)` at any fractional `q` — exact at every `q`
  commensurate with the supercell, Fourier-interpolated between them;
* `modes(q)` for the frequencies **and** their polarization vectors, mass-weighted and as Cartesian
  displacements. Both phonon routes return the same `PhononModes`, and `frequencies_cm` is that
  object with one field taken, so the two cannot drift apart;
* `acoustic_residual()` as the honesty check, and `enforce_acoustic_sum_rule()` to project it out.

```python
out = native.phonons(numbers, positions, cell, [[0, 0, 0], [0.5, 0, 0]],
                     supercell=(2, 2, 2))                    # sum rule on by default
e = out["modes"][0][0] + 1j * out["modes"][0][1]             # one mode per column
u = out["cartesian_modes"][0]                                # the displacements to move atoms by
raw = native.phonons(numbers, positions, cell, [[0, 0, 0]],
                     supercell=(2, 2, 2), acoustic_sum_rule=False)
```

**The sum rule is enforced by default since 0.2.3.** A uniform translation of the whole crystal
costs no energy, so a non-zero residual is numerical noise, and leaving it in reports a non-zero
acoustic frequency at the zone centre — on diamond, `0.0001` where the projected answer is
`-0.0000 cm⁻¹`. It is a genuine two-sided projector `Φ(0) += PΓP − Γ`, not a shift. The residual is
reported either way, because it is the honest measure of how well the force constants respect
translational invariance and projecting hides it.

Between the commensurate wavevectors each force constant is taken at the nearest image of its pair, and
shared equally among images at the same distance, so the interpolation does not depend on which cell
an atom is listed in. Open-shell and smeared supercells go through the perturbation solver below, and
give its answer at every commensurate `q`.

PM7's converged zone-centre optical mode for diamond is **1238 cm⁻¹**, triply degenerate, 7 % below
the measured Raman line at 1332. A 2×2×2 supercell gives 1318, which looks like much better
agreement and is under-converged — the near-match is a coincidence of that supercell, not a result.

`analytic_hessian` on a periodic cell gives the `q = 0` force constants directly. A closed shell at Γ
has its own route; on a k mesh, for an open shell and with smearing it is
`dynamical_matrix_dfpt` at `q = 0`, whose force constants are the zone-centre Hessian. The imaginary
part is checked to vanish there rather than dropped.

## Perturbation theory: phonons at arbitrary `q`, with no supercell

`dynamical_matrix_dfpt` solves the linear response at each `q` directly, coupling `k` with `k + q`.
There is no commensurability condition — any `q` is reachable, not only those a supercell folds
onto — and no `n₁n₂n₃`-times-larger SCF.

```python
out = native.dfpt(numbers, positions, cell, [[0.3, -0.15, 0.42]], kpoints=(4, 4, 4))
```

It takes **restricted and unrestricted** cells. The unrestricted path carries a band set and a
response density per spin: Coulomb couples each channel to the total density, exchange only to its
own. All five methods, 1-D to 3-D, charged cells, d orbitals, Sparkles, the post-SCF corrections and the
smooth dispersion are covered, and `q` may lie outside the first zone: `D(q + G) = D(q)`.

### Metals need smearing

A partially occupied band is the *normal* state of a metal and no reason to stop. What makes the
response ill-defined is a band crossing `E_F` with **no smearing**: each pair contributes `Δf/Δε`,
which is a `0/0` for a step occupation. A smeared occupation has the limit `f′(ε)`, and that is what a
degenerate pair contributes.

So the refusal is on gaplessness without smearing, and it names the highest occupied level, the lowest
empty one and `E_F`.

At `q = 0` a displacement moves the Fermi level of a metal, and the term that keeps the number of
electrons fixed (de Gironcoli, *Phys. Rev. B* **51**, 6773 (1995)) is included, for each spin on its own
when the multiplicity is fixed. The zone centre is checked against finite differences of the forces and
other wavevectors against displaced supercells, in `python/tests/test_v1_crystals.py`. Through 0.2.4 a
metal was refused at the zone centre, and elsewhere the degenerate pairs were left out of its response.

A static uniform field is another matter: a metal screens it completely. **Born charges, `ε^∞`, `ε⁰`,
the LO–TO term and infrared intensities of a partially occupied cell do not exist, and are refused.** A
smearing that leaves the occupations integral — a width applied to a cell that has a gap — changes
nothing and is admitted.

Some cells have a gap only by giving up the symmetry of the lattice. The cubic solution of PM7's zinc blende ZnS is
gapless, and without smearing the SCF goes to a lower one that is not cubic, with a gap of 3.7 eV at 3×3×3, 2.9 at
4×4×4 and 2.0 at 6×6×6. Its stress is not isotropic, and its triply degenerate mode splits and turns
imaginary. MgO, CaO and CaF₂ behave alike. Check the gap and the degeneracies before reading a spectrum.

With a smearing the same cell keeps its symmetry, and its free energy is then above the energy without one:
0.08 eV for ZnS at 3×3×3, and 0.1 to 0.8 eV for MgO, CaO, AlP and ZnSe on such coarse meshes. `pm7-rs` does not
return the lower solution there, since the degeneracies are what a smearing is used to keep, but it prints a line when
it sees one with a gap. A distorted cell can end in either: two diamond cells 0.004 Å apart differ by 0.3 eV with a smearing
of 0.1 eV at 2×2×2. Use no smearing for an insulator, or a finer mesh.

### Which solution is reported

- **Without smearing** the SCF starts from the atomic guess, from the density of the Γ point and from those of wide
  smearings. The lowest result is then followed down directly, as a function of the orbitals, from a density with no
  symmetry at all, and what is more than 1 meV lower is taken. So a cell that is exactly symmetric and one that is a little distorted end in the same solution, and
  a run that the iteration cannot finish is finished this way. The iteration has to confirm the result to `p_tol`.
- **An open shell with smearing** that is no metal, such as a radical in a box, starts from the same densities and from
  that of whole occupations.
- **A metal with smearing**, of either spin, keeps the solution that the guess leads to, which has the symmetry of the
  lattice. Lower ones that gave it up exist: 0.4 eV lower for aluminium at 3×3×3. There are many, and which one a run
  would find changes with the last digit of a coordinate. A run from the guess that does not end, or that lost the
  symmetry on the way, goes on by longer steps in the direction it was moving, and then from wider smearings, and the
  first solution with the symmetry is taken. Only if none is found, the lowest of all starts is reported, whatever
  its symmetry. If the smearing is narrower than 0.2 eV, the solution that a run with 0.2 eV leads to is compared as
  well, and the lower of the two is kept. A closed shell without any level between 1 % and 99 % full may be a
  semiconductor whose bands were filled in the wrong order. It is compared with the solution that the Γ point leads to, too, if that has the symmetry.

A metal has several solutions with the symmetry of the lattice too, some meV apart, and each exists over a range of
geometries. Where the one that the guess leads to ends, the energy steps to the next: by 1 meV for aluminium
(4×4×4, 0.2 eV) at a lattice constant of 3.688 Å, and by more on coarser meshes or with a narrower smearing. Close to such an end the
run is ten to thirty times as long. A wider smearing or a finer mesh moves the steps apart and makes them smaller.

**Known limits, for transition metals above all.** Fcc nickel at 4×4×4 with 0.1 eV ends in a solution without the cubic
symmetry at a = 3.52 and 3.626 Å, and fcc osmium at 3.95 Å, because no start converges to one that has it. At 3.52 Å and 3×3×3 nickel ends
in different solutions, up to 2.6 eV apart, for widths of 0.02 to 0.05 eV. The stress shows it: its three diagonal elements differ in a cubic
cell. Compare a few widths and meshes before you trust an energy difference, and prefer a width of 0.2 eV or more for a coarse mesh.

The lowest solution found is not always the lowest there is. When two geometries have to be on one surface, start the
second from the density of the first (`Pm7Options::initial_density` in Rust), or use a finer mesh, where the solutions move together. Direct
minimization needs whole occupations. A smeared run that does not converge is not finished by it: use a wider smearing,
or a larger `max_scf`.

### What it still refuses

A **diverged response**. It is a linear fixed point, so a failure is a geometric divergence
returning numbers around `1e33`, not a near miss. `DfptOptions::require_convergence` is on by
default; the solver also detects divergence early and retries on a damping ladder first.

`D(q)` is checked for Hermiticity — which it is by construction — *before* the assembly averages
out the rounding, so a defect surfaces instead of being symmetrized into a plausible matrix. That
check is what caught the exchange response building its `F(T)` and `F(−T)` blocks from the same
`Δp(T)`, which was valid only at `q = 0` and `q = ½` and wrong at every other wavevector from
v0.2.0 until v0.2.1.

**The threshold is `1e-6`, and it was calibrated rather than chosen.** The residual asymmetry is set
by how well the eigenvectors are determined, and inside a near-degenerate manifold that is poorly. A
cubic CsPbI₃ went past the old `1e-8` outright with a response converged to `1e-10` and a
value stable to three figures across four decades of SCF tolerance, which is a conditioning limit
and not a defect. `tests/dfpt_hermiticity.rs` holds the well-conditioned case to
`1e-12` — far tighter than the threshold, because that is where a real error would show.
`DfptResult::hermiticity` reports the measured value, so a run sitting close to the line is visible
rather than merely allowed.

### The long-range monopole term can be switched off, so its effect is a number

`DfptOptions::long_range` is `Auto` (carry it wherever there is a lattice to sum over), `Require` (a cell whose periodic mode has no lattice sum is an
error rather than a quiet difference in what was computed), or `Off`.

The switch is **all three sites or none** — the fixed-charge second derivative, the bare
perturbation's per-atom channel, and the `∂q_A(q)` shift in the coupled-perturbed kernel — because
leaving it out of any one alone would let the skeleton carry a term the response could not screen.
The point of `Off` is that it makes the term's effect measurable instead of arguable: on LiF at
`q = (¼, 0, 0)` on a 4×4×4 mesh the lowest mode moves from **100.9 to 76.9 cm⁻¹** with it off, and the
highest from 612 to 469.

`DfptOptions::keep_response` retains the first-order densities in `DfptResult::response`, moved
rather than cloned. Off by default: it is `3N × n_k × 2·nao²` floats, the largest array the
calculation touches, and the force constants never need it kept.

Born effective charges, `α`, `ε^∞`, `ε⁰` and LO–TO come from the same solver with a homogeneous
field as the perturbation, and the infrared intensities of the zone-centre modes from the Born
charges; see [properties.md](properties.md).

## Polarization, and a field along a lattice vector

The dipole of a crystal is not a function of its density — moving the cell boundary moves charge
across it — so `Σ q r` is not the polarization and the Berry phase is.

```python
out = native.berry_polarization(numbers, positions, cell, strings=16, kpoints=(3, 3, 3))
out["polarization"], out["quantum"], out["phase"]
```

`berry_polarization` returns the electronic and ionic halves, the raw phase (of the electrons, so a full band
counts twice; `finite_field` counts it once), and the polarization
**quantum** along each lattice vector. What it gives is defined *modulo* that quantum: a different
branch of the logarithm puts the electrons in a different cell, which is an equally valid choice.
Compare two polarizations by reducing their difference onto the nearest branch
(`BerryPolarization::difference`), never by subtracting the totals — a finite displacement commonly
crosses a branch, and the raw difference is then wrong by exactly one quantum, a number that looks
like a catastrophic error rather than a bookkeeping choice.

`strings` is the number of k points along each Brillouin-zone string, and it is **the** convergence
parameter: the answer has to become independent of it. 3-D and closed-shell; the quantum is `a_α/Ω`
and `Ω` has to be a volume.

The reason to have it is that it reaches the Born charge by a route sharing only the Hamiltonian and
the basis with the CPHF, and `tests/pbc_berry.rs` makes that comparison.

### A finite field along a periodic direction

`Pm7Options::field` handles a field orthogonal to every lattice vector — a slab's normal, a chain's
transverse axes — and refuses one along a periodic direction, correctly: `𝓔·R` shifts by `𝓔·T`
under a lattice translation, so the potential is unbounded and the ground state of `H − 𝓔·R` on a
lattice does not exist. No care in the assembly repairs that.

`run_finite_field` minimizes the **Nunes–Gonze electric enthalpy** `F = E − Ω 𝓔·P` instead, with
`P` the Berry-phase polarization above. Because `P` is built from overlaps between *neighbouring* k
points, its derivative couples them: the field term at `k` reads the coefficients at `k ± b`, so the
k points can no longer be solved one at a time. That is the structural reason this is not a small
change to the SCF, and why `scf_pbc::run_kpoint_scf_with_terms` takes a per-k operator that is not a
Bloch sum of any `H(T)`.

`divisions` is the k mesh **and** the string length at once, so it is the convergence parameter for
the polarization as well as for the zone integral; `resolved` says which axes had at least the three
points a phase needs, because an axis that cannot carry one is reported unresolved rather than as
zero.

The polarization is the point charges' and the one-centre hybrid dipoles' together, the same dipole that
the Born charges and the polarizability use. `field=` has MOPAC's operator, which leaves out the p–d part
([theory.md](theory.md), C-2), so for elements with d orbitals the two treatments differ.

**Units.** The field is a physical field in atomic units: a positive component pushes electrons towards
`−x`. `Pm7Options::field` and `field=` carry MOPAC's opposite sign.

**What validates it is not the derivation.** The coupling `λ_α = (𝓔·a_α) J / 4π`, and the
Hermitization `M + M†` rather than half of it, are choices that fail silently — a wrong factor of
two, a missing `J` or a flipped sign all give a converged calculation and a plausible
polarizability. `tests/pbc_finite_field.rs` takes `α = Ω ∂P/∂𝓔` by finite differences and compares
it against the CPHF polarizability: `α_xx = 3.99546` Bohr³ against `3.97050`, a **ratio of 1.0063** on
two formalisms that share only the SCF. Half that ratio would be the Hermitization. The polarization
is exactly antisymmetric in the sign of the field (`±2.0146e-8`), which no factor error would
produce by accident.

## Post-SCF corrections

All three are periodic, in the energy, the gradient, the stress and the force constants.

* **Dispersion** — `−C6/R⁶` converges absolutely, so it is an image sum with a cutoff. The carbon
  `C6` is coordination-number dependent, so the bond counts are taken over the minimum image;
  leaving that molecular would get diamond and graphite wrong by whole coefficients.
* **PM7-HH** — a short-range pair potential, image-summed the same way.
* **EH+ hydrogen bonding** — a many-body geometric term. Donor/H/acceptor perception runs over the
  minimum image, each bond's ≤9 atoms are unwrapped into a concrete image cluster, and the forces
  are folded back onto the central cell. A molecule can hydrogen bond to its own image (ice does),
  so `A == B` with `T ≠ 0` is allowed.

The image cutoff is a public parameter (`PbcOptions::correction_cutoff`), and the sums are tapered
with a C² smootherstep over the last 15 % of it. Without the taper the energy steps as an image
crosses the cutoff, and a strain finite difference then diverges as `1/h` — which is how the taper
came to be there.

A k mesh does not change the corrections: they are purely geometric, so the per-cell correction
energy is the same real-space image sum computed once. They do contribute to phonons at every `q`,
through their real-space force constants.

### One sharp edge

The EH+ functional form contains a dihedral about the `R–X` axis of the acceptor, and that dihedral
is **undefined** when the hydrogen lies on the axis. Nothing in the expression vanishes there to
damp it, so the gradient diverges as `1/ρ`: at half a degree off the axis the EH+ force is already
50 kcal/mol/Bohr against about 3 for a normal hydrogen bond. Within `1e-6` rad, MOPAC's own
degenerate branch switches formula and the energy jumps by 0.26 kcal/mol.

This is a property of the model — MOPAC's included — not of this implementation, which reproduces
it faithfully. A symmetric hand-built geometry sits on it; relaxed structures do not, because the
divergent force pushes them off. [singularities.md](singularities.md) has the measurements, the
mechanism, and the one-line repair that would remove it at the cost of changing the model.

## Convergence checklist

1. **k mesh** — increase until the energy per atom stops moving. For anything smaller than a few
   nanometres, Γ is not enough.
2. **`short_range_cutoff`** — the compact-support remainder. The default covers the 7 Å feather
   range with room; there is nothing to converge beyond that, by construction.
3. **`correction_cutoff`** — the dispersion and hydrogen-bond image sums. Widen it and check the
   energy and stress settle.
4. **`ewald_accuracy`** — the Ewald split. The energy must not depend on it, or on `ewald_alpha`;
   if it does, something is wrong rather than unconverged.
5. **Charged cells** — compare `makov_payne_ev` against the energy you care about, and if it is not
   small, use a bigger cell.
6. **The mesh, again, if you are computing phonons.** DFPT frees you from the *supercell*, not from the k mesh:
   the ground state and its response are sampled on it at every `q`. Refine it until the frequencies settle.

## Two examples worth running

* `examples/crystal_phonons.py` — the zone centre of ten structure types (diamond, zinc blende,
  rocksalt, fluorite, perovskite, wurtzite, rutile, spinel, layered rocksalt, and the Zn(CN)₂
  coordination polymer), each checked against **the degeneracies its space group requires**. That is
  a property no unit test in this repository asserts and one that fails loudly when a two-centre
  rotation, a lattice sum or an image list is wrong in a way no energy comparison notices.
* `examples/zncn2_phonon_bands.py` — a full dispersion along Γ–X–M–Γ–R–X by DFPT, over a
  variable-cell relaxation, with the broken-axis plot a spectrum spanning two decades needs.
