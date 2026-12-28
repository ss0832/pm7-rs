<!-- SPDX-License-Identifier: GPL-3.0-or-later -->
# What is tested, and against what

Each row of the tables names something the program is required to do, where the requirement is stated, and
tests that fail when it does not. The last column says where the expected value comes from. It is never an
earlier output of the program itself.

- **MOPAC**: a value printed by MOPAC 23.2.5.
- **derivative**: a finite difference of the energy, the forces or the dipole.
- **identity**: something that holds whatever the numbers are, such as an invariance or a sum rule.
- **second route**: two independent calculations of one quantity inside the program.
- **closed form**: a formula or a quadrature.
- **statement**: a refusal, a message, a type or a unit that the documentation promises.

`tests/documentation.rs` checks that every test named here exists.

## Energies

| Requirement | Stated in | Tests | Expected value |
|---|---|---|---|
| Heat of formation of every element, in PM7, PM7-TS, PM7-minus and PM7-HH, and of every Sparkle | [scope.md](scope.md) | `test_an_element_has_the_heat_of_formation_of_mopac`, `test_no_element_and_no_variant_is_left_out` | MOPAC |
| The variants for ordinary molecules | [scope.md](scope.md) | `pm7_methods_match_mopac`, `test_heat_of_formation_matches_mopac`, `test_changing_the_method_changes_the_answer` | MOPAC |
| Two-centre integrals, feathering, core repulsion | [fidelity.md](fidelity.md) | `pm7_feathering_matches_mopac_bitwise`, `scandium_fluoride_core_core_uses_poc`, `one_center_dshell_transition_metal`, `standard_table_matches_mopac_sp_references` | MOPAC |
| Every pair of elements has finite integrals and a core repulsion whose derivative is right | [scope.md](scope.md) | `all_element_pairs_core_core_finite_and_gradient_consistent`, `all_element_pairs_two_electron_integrals_finite` | derivative |
| Dispersion, hydrogen bonds, H–H repulsion | [theory.md](theory.md) | `pair_dispersion_exact_value`, `water_dimer_hydrogen_bond_matches_mopac`, `poly_matches_mopac_branches` | MOPAC, closed form |
| C≡C and Si–O–H corrections, also across a cell boundary | [fidelity.md](fidelity.md) | `test_a_protonated_silanol_has_the_heat_of_formation_of_mopac`, `test_the_triple_bond_and_silanol_terms_see_lattice_images`, `a_bond_across_the_cell_boundary_counts_the_same` | MOPAC, identity |
| Charges, spins and ⟨S²⟩ | [scope.md](scope.md) | `test_spin_squared_matches_mopac`, `spin_contamination_matches_mopac_and_the_dissociation_limit`, `test_two_spins_are_never_above_one` | MOPAC, identity |
| The electrons of either spin follow from charge and multiplicity | [scope.md](scope.md) | `test_more_electrons_than_orbitals_is_refused`, `invalid_physical_inputs_fail_before_integral_build` | closed form |

## The self-consistent field

| Requirement | Stated in | Tests | Expected value |
|---|---|---|---|
| The accelerator does not change the solution | [performance.md](performance.md) | `accelerators_agree_on_energy` | second route |
| A run that does not converge is an error | [scope.md](scope.md) | `the_iteration_limit_covers_the_direct_minimization`, `test_running_out_of_iterations_below_a_saddle_is_not_convergence`, `a_density_that_stands_still_is_not_converged` | statement |
| The solution is not a saddle in its own spin treatment | [scope.md](scope.md) | `a_saddle_is_seen_and_left`, `test_the_scf_does_not_stop_on_a_saddle`, `test_a_shallow_saddle_is_left`, `test_a_saddle_next_to_other_soft_directions_is_left` | MOPAC, identity |
| Which molecules are examined for a saddle | [scope.md](scope.md) | `each_condition_of_the_saddle_check_decides_by_itself` | statement |
| Distant atoms and ions reach their separate states | [fidelity.md](fidelity.md) | `test_distant_atoms_reach_the_solution_mopac_finds`, `test_a_halide_ion_has_the_orbital_energies_of_its_own_density` | MOPAC, identity |
| Stability analysis and following an instability | [properties.md](properties.md) | `stretched_h2_is_triplet_unstable_and_equilibrium_h2_is_not`, `following_the_instability_dissociates_h2_correctly`, `a_stable_molecule_is_not_moved` | closed form |
| Starts of a crystal calculation, and which is kept | [pbc.md](pbc.md) | `each_condition_of_a_second_start_decides_by_itself`, `test_a_closed_shell_without_smearing_is_not_above_a_smeared_run_of_whole_occupations`, `test_a_radical_in_a_box_is_the_free_one` | second route |

## Derivatives

| Requirement | Stated in | Tests | Expected value |
|---|---|---|---|
| Gradient of a molecule, s, p and d orbitals, both spins | [scope.md](scope.md) | `analytic_matches_full_scf_gradient`, `d_shell_closed_form_gradient_matches_numerical`, `closed_form_gradient_uhf_radical` | derivative |
| Hessian of a molecule | [scope.md](scope.md) | `analytic_hessian_matches_numerical`, `d_shell_uhf_hessian_matches_numerical`, `test_a_response_with_an_almost_flat_direction_is_solved`, `test_the_hessian_of_a_soft_radical_converges` | derivative |
| Derivatives where a bond or a hydrogen bond is straight, flat or along an axis | [singularities.md](singularities.md) | `every_axis_direction_is_guarded_against_the_frame_singularity`, `eh_plus_derivatives_near_each_singular_angle`, `test_the_force_on_a_hydrogen_bond_along_an_axis_is_the_slope_of_the_energy`, `test_the_force_does_not_depend_on_the_order_of_two_equally_far_neighbours`, `the_hydrogen_bond_gradient_survives_a_straight_bond`, `test_a_flat_dimer_feels_no_force_out_of_its_plane`, `test_the_hessian_of_a_cis_planar_hydrogen_bond_is_the_derivative_of_the_force` | derivative, identity |
| Forces and frequencies of a molecule turned to another direction | [singularities.md](singularities.md) | `test_forces_and_curvature_turn_with_the_molecule` | identity |
| Frequencies, and which motions are removed | [singularities.md](singularities.md) | `a_linear_molecule_gives_three_n_minus_five`, `the_projected_frequencies_are_invariant_under_a_rigid_motion`, `test_a_planar_hydrogen_bonded_dimer_has_the_same_modes_in_every_orientation`, `test_the_frequencies_are_the_square_roots_of_the_eigenvalues` | identity |
| Gradient and stress in one, two and three dimensions, with k points | [pbc.md](pbc.md) | `periodic_gradient_matches_finite_difference_in_three_dimensions`, `kpoint_stress_matches_finite_difference_in_two_dimensions`, `the_d_path_analytic_stress_matches_a_strain_finite_difference`, `hydrostatic_pressure_matches_minus_de_by_dv` | derivative |
| Forces with smearing belong to the free energy | [pbc.md](pbc.md) | `test_the_forces_are_the_derivative_of_the_free_energy` | derivative |
| Force constants of a crystal | [pbc.md](pbc.md) | `periodic_analytic_hessian_matches_finite_differences_in_three_dimensions`, `test_the_periodic_hessian_is_the_derivative_of_the_gradient`, `a_huge_cell_reproduces_the_molecular_hessian` | derivative, second route |

## Crystals

| Requirement | Stated in | Tests | Expected value |
|---|---|---|---|
| Lattice sums in one, two and three dimensions | [theory.md](theory.md) | `madelung_constant_of_rocksalt_is_reproduced`, `energy_is_independent_of_the_splitting_parameter`, `two_dimensional_sum_matches_a_direct_neutral_group_summation` | closed form, identity |
| A mesh is the supercell it stands for | [pbc.md](pbc.md) | `born_von_karman_identity_holds_for_a_one_dimensional_chain`, `test_a_mesh_and_its_supercell_have_one_solution` | second route |
| Nothing depends on how a crystal is written down | [pbc.md](pbc.md) | `test_moving_an_atom_by_lattice_vectors_changes_nothing`, `test_the_dipole_across_a_layer_or_chain_turns_with_it`, `test_a_skewed_basis_of_the_same_lattice_is_the_same_crystal`, `test_bands_do_not_depend_on_how_the_crystal_is_written`, `every_axis_pattern_describes_the_same_slab` | identity |
| A large box holds the free molecule | [pbc.md](pbc.md) | `a_molecule_in_a_large_box_converges_to_the_molecular_energy`, `test_a_large_box_holds_the_free_molecule`, `test_the_box_may_cut_the_molecule` | second route |
| One crystal has one energy, wherever it is placed, and converges when it is distorted | [pbc.md](pbc.md) | `test_the_energy_does_not_depend_on_how_a_crystal_is_placed`, `test_a_metal_that_converges_slowly_keeps_the_symmetry_of_its_lattice`, `test_a_metal_whose_last_step_has_no_level_partly_filled_keeps_the_symmetry`, `test_the_energy_of_nickel_is_smooth_where_it_jumped_by_four_electronvolts`, `test_a_slightly_distorted_crystal_converges_near_the_perfect_one`, `test_an_open_shell_chain_moves_smoothly`, `sums_over_classes_are_those_over_all_translations` | identity, second route |
| Occupations and entropy | [pbc.md](pbc.md) | `occupations_are_monotone_and_have_the_right_limits`, `smeared_filling_conserves_the_electron_count_and_lowers_the_free_energy`, `a_full_or_empty_channel_has_no_entropy` | closed form |
| Relaxing the cell | [pbc.md](pbc.md) | `a_stretched_and_a_compressed_cell_relax_to_the_same_volume`, `the_free_stress_components_vanish_at_the_end`, `test_a_cell_relaxes_past_half_its_size` | second route |

## Perturbation theory and fields

| Requirement | Stated in | Tests | Expected value |
|---|---|---|---|
| Phonons at any wavevector | [pbc.md](pbc.md) | `at_a_commensurate_wavevector_it_reproduces_the_supercell`, `at_a_complex_phase_wavevector_it_reproduces_the_supercell`, `test_supercell_phonons_agree_with_perturbation_theory`, `test_a_third_typed_with_three_digits_is_nearly_a_third`, `test_a_wavevector_between_the_points_of_a_coarse_mesh_agrees_with_a_finer_one`, `test_a_long_wave_is_answered_on_a_coarse_mesh` | second route |
| Metals and open shells | [scope.md](scope.md) | `test_a_metal_phonon_counts_the_degenerate_pairs`, `test_the_zone_centre_hessian_of_a_metal`, `an_open_shell_chain_reproduces_the_numerical_hessian` | derivative, second route |
| Sum rules | [pbc.md](pbc.md) | `the_acoustic_sum_rule_is_exact_at_the_zone_centre`, `the_born_charges_obey_the_acoustic_sum_rule`, `the_translational_sum_rule_holds` | identity |
| Born charges and polarizability | [properties.md](properties.md) | `a_transverse_born_charge_matches_a_finite_field`, `the_berry_born_charge_agrees_with_the_cphf_one`, `the_finite_field_polarizability_agrees_with_the_cphf_one`, `test_a_finite_field_starts_from_the_crystal_that_a_single_point_finds`, `test_a_polarization_whose_strings_are_half_a_turn_apart_is_an_error`, `test_the_effective_charges_of_a_layer_in_a_field_are_the_derivatives_of_its_dipole` | derivative, second route |
| Dielectric tensors, LO–TO splitting | [properties.md](properties.md) | `the_ionic_term_satisfies_lyddane_sachs_teller`, `test_the_longitudinal_mode_is_the_limit_of_the_phonons_that_approach_it`, `test_the_dielectric_constant_of_a_dilute_gas_is_that_of_its_molecules`, `the_low_dimensional_law_closes_on_the_three_dimensional_one` | closed form, second route |
| A smearing leaves the response of an insulator alone | [pbc.md](pbc.md) | `test_a_smearing_does_not_change_the_polarizability_of_an_insulator` | second route |
| External field | [theory.md](theory.md) | `the_field_energy_matches_mopac`, `the_field_gradient_matches_a_full_scf_finite_difference`, `the_energy_derivative_with_respect_to_the_field_is_the_conjugate_dipole` | MOPAC, derivative |
| Polarization | [properties.md](properties.md) | `inversion_symmetry_quantizes_the_polarization`, `test_a_berry_phase_moves_with_the_crystal`, `test_a_semimetal_has_no_polarization` | identity, statement |
| Dipole, orbitals, infrared intensities | [properties.md](properties.md) | `the_dipole_breakdown_matches_mopac`, `the_frontier_orbitals_match_mopac`, `the_vibrational_dipoles_match_mopac_force_large`, `the_coefficients_are_orthonormal` | MOPAC, identity |

## Divide and conquer

| Requirement | Stated in | Tests | Expected value |
|---|---|---|---|
| The exact result as the buffer grows | [divide_and_conquer.md](divide_and_conquer.md) | `the_energy_converges_to_the_exact_scf_as_the_buffer_grows`, `one_subsystem_gives_the_energy_of_the_exact_scf`, `test_open_shell_divide_and_conquer_is_the_exact_uhf`, `test_periodic_divide_and_conquer_is_the_exact_scf` | second route |
| Work grows linearly | [divide_and_conquer.md](divide_and_conquer.md) | `the_diagonalization_work_grows_linearly`, `the_subsystem_size_does_not_grow_with_the_system` | closed form |
| What it cannot do is refused | [divide_and_conquer.md](divide_and_conquer.md) | `test_divide_and_conquer_refuses_what_it_cannot_do`, `test_divide_and_conquer_refuses_a_setting_it_does_not_read` | statement |

## Interfaces

| Requirement | Stated in | Tests | Expected value |
|---|---|---|---|
| Atomic units everywhere but in ASE | [python-api.md](python-api.md), [rust-api.md](rust-api.md) | `test_a_gradient_and_a_hessian_are_derivatives_in_atomic_units`, `test_a_stress_is_the_strain_derivative_over_the_volume`, `test_ase_is_in_angstrom_and_electronvolt`, `gradients_and_hessians_expand_the_energy_in_hartree`, `test_no_screen_shows_electronvolts` | derivative, statement |
| NumPy arrays with the documented shapes | [python-api.md](python-api.md) | `test_the_arrays_of_a_molecule`, `test_the_arrays_of_a_crystal`, `test_the_stub_names_every_key_a_single_point_returns` | statement |
| Every function on every surface | [python-api.md](python-api.md) | `test_every_native_entry_point_has_a_decided_ase_route`, `test_the_two_command_lines_offer_the_same_flags`, `test_every_argument_is_used` | statement |
| Every flag changes the answer or is known not to | [scope.md](scope.md) | `the_full_matrix_holds_the_invariant_on_every_combination`, `a_flag_either_changes_the_answer_or_is_a_pinned_no_op` | statement |
| The result does not depend on the number of threads | [performance.md](performance.md) | `a_molecular_energy_and_gradient_are_thread_count_independent`, `the_dfpt_response_is_thread_count_independent` | second route |
| ASE dynamics and relaxation | [python-api.md](python-api.md) | `test_nve_conserves_the_total_energy`, `test_cell_relaxation_converges_and_lowers_the_stress` | identity |
| Input that is no number, infinite, empty, of the wrong shape, out of range or physically impossible is an error with a reason, in every entry point | [python-api.md](python-api.md) | `test_a_coordinate_that_is_no_number`, `test_a_lattice_vector_that_is_none`, `test_atoms_that_are_none`, `test_a_setting_outside_its_domain`, `test_the_smallest_systems`, `test_a_k_mesh_that_fits_nowhere_is_an_error`, `an_absurd_atom_count_is_an_error_and_not_an_abort` | statement |

## Conditions that decide a result

Where several conditions together decide which calculation is done, a table in the unit tests lists enough
combinations to show that each condition changes the decision by itself, everything else being equal. The
helper `condition_table::check` fails for a table that does not show it. The tables are

- `each_condition_of_the_saddle_check_decides_by_itself`: which molecules are examined for a saddle.
- `an_iteration_stands_still_when_neither_the_step_nor_the_energy_moves`: when an SCF has stalled.
- `each_condition_of_a_second_start_decides_by_itself`: from where a crystal is started again.
- `a_filling_is_described_by_its_occupations`: whether a channel has a gap.
- `each_condition_of_the_stability_check_decides_by_itself`: at which steps an optimization looks.
- `the_main_group_is_that_of_the_periodic_table`: which elements count as main group.

## Proofs of the integer handling

The modules named `proofs` are checked with [Kani](https://model-checking.github.io/kani/), which covers every
value in the stated range and not a sample of it. Overflow, division by zero and indexing out of bounds are
checked along the way.

| What is proved | Range |
|---|---|
| A pair of orbitals has a place of its own in the packed blocks, in all four numberings (`fock`, `integrals`, `mndod_twocenter`) | the nine orbitals of an atom, all pairs of pairs |
| Charge and multiplicity give two numbers of electrons that add up, or a refusal (`scf`) | every `usize` |
| A k mesh or a supercell above 2²⁴ points is refused, and nothing overflows on the way (`pbc::kpoints`) | every `usize` |
| The number of points is the product of the divisions (`pbc::kpoints`) | up to 256 along each axis |
| Two points of a mesh have two indices, both inside it (`pbc::finite_field`) | up to 32 along each axis |
| A translation belongs to one class of the supercell, and its representative to the same (`hamiltonian`) | every `i32`, up to 256 divisions |
| Moving by the supercell keeps the class (`hamiltonian`) | 4096 cells either way, up to 64 divisions |
| A finite position falls inside the grid of the neighbour search, whatever its size (`spatial`) | every finite `f64`, up to 2⁴⁰ cells along each axis |
| Two cells of that grid have two buckets, both inside it (`spatial`) | up to 32 cells along each axis |

Run them with

```bash
cargo kani -Z unstable-options --ignore-global-asm
```

The option is needed because a dependency of the linear algebra holds assembly code. No proof calls it.

**Not proved**: anything about the floating-point results, the libraries `faer`, `rayon` and `pyo3`, the
memory estimates (Kani 0.69 cannot compile them), the sizes between the ranges above and 2²⁴, and the integer
handling that is not listed here. Those rest on the tests.

