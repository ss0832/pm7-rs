// SPDX-License-Identifier: GPL-3.0-or-later

//! Physical constants and unit conversions.
//!
//! Units policy: the crate's **public API is in Hartree atomic units**, except where the name of an
//! item says otherwise (`total_ev`, `frequencies_cm`, `volts_per_angstrom`). Underneath, the
//! semiempirical block is computed in **eV with distances in Bohr**, as MOPAC does it, and the
//! low-level building blocks (Hamiltonian, Fock matrix, integrals, core repulsion, lattice sums)
//! keep eV; `docs/rust-api.md` lists which is which.
//! MOPAC v23.2.5 (our oracle) uses the **2018 CODATA** fundamental constants by default
//! (the legacy MOPAC7 values apply only under the `OLDFPC` keyword), so we adopt the same
//! CODATA values here to reproduce MOPAC bit-for-bit: `ev = 27.211386245988`,
//! `a0 = 0.529177210903 Å`, `1 eV = 23.060547830619029 kcal/mol`.

/// eV per Hartree (2018 CODATA, MOPAC v23.2.5 `fpcref(1,4)`).
pub const PM7_EV: f64 = 27.211_386_245_988;
/// Bohr radius in Ångström (2018 CODATA, MOPAC v23.2.5 `fpcref(1,3)`).
pub const PM7_A0: f64 = 0.529_177_210_903;

pub const HARTREE_TO_EV: f64 = PM7_EV;
pub const EV_TO_HARTREE: f64 = 1.0 / PM7_EV;

pub const ANGSTROM_TO_BOHR: f64 = 1.0 / PM7_A0;
pub const BOHR_TO_ANGSTROM: f64 = PM7_A0;

/// 1 eV in kcal/mol (2018 CODATA, MOPAC v23.2.5 `fpcref(1,9)`); heats of formation
/// are reported in kcal/mol.
pub const EV_TO_KCAL: f64 = 23.060_547_830_619_03;
pub const KCAL_TO_EV: f64 = 1.0 / EV_TO_KCAL;

/// Hartree/Bohr → eV/Å, for a gradient or a force. Also the atomic unit of electric field in V/Å.
pub const HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM: f64 = HARTREE_TO_EV / BOHR_TO_ANGSTROM;

/// Hartree/Bohr² → eV/Å², for a Hessian or a force constant.
pub const HARTREE_PER_BOHR2_TO_EV_PER_ANGSTROM2: f64 =
    HARTREE_TO_EV / (BOHR_TO_ANGSTROM * BOHR_TO_ANGSTROM);

/// Electron masses in one unified atomic mass unit (2018 CODATA). Atomic masses are in amu
/// throughout; this takes them to the atomic unit of mass.
pub const AMU_TO_ELECTRON_MASS: f64 = 1_822.888_486_209;

/// An eigenvalue `ω²` of a mass-weighted Hessian, from atomic units (Hartree/(Bohr²·mₑ), so that `ω`
/// is an energy in Hartree) to eV/(Å²·amu).
pub const MASS_WEIGHTED_AU_TO_EV_PER_ANGSTROM2_AMU: f64 =
    HARTREE_PER_BOHR2_TO_EV_PER_ANGSTROM2 * AMU_TO_ELECTRON_MASS;

/// Atomic-unit dipole (e·a0) to Debye.
pub const AU_DIPOLE_TO_DEBYE: f64 = 2.541_746_473;

/// Debye to e·Ångström: the conversion the ASE boundary needs for a dipole.
///
/// Derived rather than tabulated — `1 e·a0 = AU_DIPOLE_TO_DEBYE` Debye and `a0` is the Bohr radius
/// in Ångström, so one Debye is `a0 / AU_DIPOLE_TO_DEBYE` e·Å. Equals 0.2081943…
pub const DEBYE_TO_E_ANGSTROM: f64 = PM7_A0 / AU_DIPOLE_TO_DEBYE;

/// The elementary charge expressed as Debye per Ångström: `1 e = 4.803204…  D/Å`.
///
/// A dipole *derivative* `∂mu/∂x` in atomic units (e·Bohr per Bohr, i.e. `e`) becomes D/Å by this
/// factor, which is the unit the spectroscopy literature — and MOPAC's `DIPT` — reports.
pub const E_IN_DEBYE_PER_ANGSTROM: f64 = 1.0 / DEBYE_TO_E_ANGSTROM;

/// `|∂mu/∂Q|²` in (D/Å)²/amu to the conventional IR intensity unit, km/mol.
///
/// The double-harmonic integrated absorption coefficient is `A = (N_A π / 3c²) |∂mu/∂Q|²`; in
/// these working units that group is 42.2561 km/mol per (D/Å)²/amu, the value every
/// spectroscopy text quotes for exactly this conversion.
pub const IR_DEBYE_ANG2_PER_AMU_TO_KM_PER_MOL: f64 = 42.256_1;

/// `|∂mu/∂Q|²` in e²/amu to km/mol — the same conversion with the derivative left in atomic units.
///
/// Two routes to one number: a test asserts they agree, so a slip in either cannot pass silently.
pub const IR_E2_PER_AMU_TO_KM_PER_MOL: f64 =
    IR_DEBYE_ANG2_PER_AMU_TO_KM_PER_MOL * E_IN_DEBYE_PER_ANGSTROM * E_IN_DEBYE_PER_ANGSTROM;

/// `|∂mu/∂Q|²` in atomic units (e²/mₑ) to km/mol.
pub const IR_AU_TO_KM_PER_MOL: f64 = IR_E2_PER_AMU_TO_KM_PER_MOL * AMU_TO_ELECTRON_MASS;

/// Cordero/Pyykkö-style covalent radii (Å), used only for geometric bond perception
/// in geometry utilities — generic element data, not PM7 model parameters.
/// Index by atomic number; unknown Z falls back to 1.5 Å.
pub fn covalent_radius_angstrom(z: u8) -> f64 {
    const RAD_A: [f64; 87] = [
        0.0, 0.31, 0.28, 1.28, 0.96, 0.84, 0.76, 0.71, 0.66, 0.57, 0.58, 1.66, 1.41, 1.21, 1.11,
        1.07, 1.05, 1.02, 1.06, 2.03, 1.76, 1.70, 1.60, 1.53, 1.39, 1.39, 1.32, 1.26, 1.24, 1.32,
        1.22, 1.22, 1.20, 1.19, 1.20, 1.20, 1.16, 2.20, 1.95, 1.90, 1.75, 1.64, 1.54, 1.47, 1.46,
        1.42, 1.39, 1.45, 1.44, 1.42, 1.39, 1.39, 1.38, 1.39, 1.40, 2.44, 2.15, 2.07, 2.04, 2.03,
        2.01, 1.99, 1.98, 1.98, 1.96, 1.94, 1.92, 1.92, 1.89, 1.90, 1.87, 1.87, 1.75, 1.70, 1.62,
        1.51, 1.44, 1.41, 1.36, 1.36, 1.32, 1.45, 1.46, 1.48, 1.40, 1.50, 1.50,
    ];
    RAD_A.get(z as usize).copied().unwrap_or(1.5)
}
