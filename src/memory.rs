// SPDX-License-Identifier: GPL-3.0-or-later

//! Pre-flight memory estimation and an optional budget guard.
//!
//! Dense NDDO working sets grow as `O(n_basis²)` and the analytic-Hessian CPHF stacks as
//! `O(n_atoms · n_basis²)`; for a large enough system these can exhaust RAM and the process is
//! OOM-killed mid-run with no diagnostic. This module estimates the peak resident bytes *before*
//! the large allocations and, if a budget is in effect, returns a clean
//! [`Pm7Error::InsufficientMemory`] instead.
//!
//! The budget is resolved as: `Pm7Options::max_memory_mb` if set, else the `PM7_MEM_BUDGET_MB`
//! environment variable, else 80 % of currently available physical RAM (Windows/Linux), else no
//! guard. Using available rather than installed RAM leaves room for the OS, the linker, Python,
//! and other processes while the estimate itself remains deliberately conservative.

use crate::error::{Pm7Error, Result};

/// Bytes of one dense `n_basis × n_basis` f64 matrix.
#[inline]
fn matrix_bytes(n_basis: usize) -> u64 {
    (n_basis as u64)
        .saturating_mul(n_basis as u64)
        .saturating_mul(8)
}

/// Estimated peak resident bytes for a single-point SCF (`want_hessian = false`) or an analytic
/// Hessian (`want_hessian = true`). Deliberately an over-estimate.
pub fn estimate_peak_bytes(
    n_basis: usize,
    n_pairs: usize,
    n_atoms: usize,
    has_d: bool,
    want_hessian: bool,
) -> u64 {
    let mat = matrix_bytes(n_basis);
    // Per-pair two-electron cache: sp ≈ 2.3 KB, spd (45×45 `w` + 9×9 e1b/e2a) ≈ 18 KB.
    let per_pair: u64 = if has_d { 18_000 } else { 2_400 };
    let integral_cache = (n_pairs as u64).saturating_mul(per_pair);
    // SCF working set: h_core, density, Fock, MO coeffs, up to ~24 DIIS matrices, temporaries.
    let scf = mat.saturating_mul(30).saturating_add(integral_cache);
    let hess = if want_hessian {
        let threads = rayon::current_num_threads().max(1) as u64;
        // CPHF ov-block stacks (~6·n_atoms·n_occ·n_vir ≲ 6·n_atoms·nao²/4), the transient
        // per-thread skeleton Focks (~3·threads·nao², ×2 for UHF), and the 3N×3N Hessian.
        let ov_stacks = (6 * n_atoms as u64).saturating_mul(mat) / 4;
        // A CPHF worker can transiently own response, Fock, projection, DIIS and matmul buffers.
        // Ten matrices per worker is conservative for both RHF and UHF without scaling with DOF.
        let skeleton = (10 * threads).saturating_mul(mat);
        let dense_hess = (3 * n_atoms as u64)
            .saturating_mul(3 * n_atoms as u64)
            .saturating_mul(8);
        ov_stacks
            .saturating_add(skeleton)
            .saturating_add(dense_hess)
    } else {
        0
    };
    scf.saturating_add(hess)
}

/// Resolve the memory budget in bytes, or `None` for "no guard".
pub fn budget_bytes(explicit_mb: Option<usize>) -> Option<u64> {
    if let Some(mb) = explicit_mb {
        return Some((mb as u64).saturating_mul(1 << 20));
    }
    if let Ok(s) = std::env::var("PM7_MEM_BUDGET_MB") {
        match s.trim().parse::<u64>() {
            Ok(mb) => return Some(mb.saturating_mul(1 << 20)),
            Err(_) => {
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| {
                    eprintln!(
                        "pm7-rs: warning: PM7_MEM_BUDGET_MB is a whole number of megabytes; \
                         `{s}` is ignored and the default budget applies"
                    );
                });
            }
        }
    }
    // Default: 80 % of memory available *now*. Unknown platforms retain the previous no-guard
    // behaviour; callers that require a hard limit should set max_memory_mb explicitly.
    available_memory_bytes().map(|available| available / 5 * 4)
}

/// Maximum number of independent memory-heavy tasks that may run concurrently under the
/// current budget. At least one task is returned so its own pre-flight guard can report a useful
/// error when even a single task does not fit.
pub fn parallel_task_limit(
    per_task_bytes: u64,
    task_count: usize,
    explicit_mb: Option<usize>,
) -> usize {
    if task_count == 0 {
        return 0;
    }
    let rayon_limit = rayon::current_num_threads().max(1);
    let memory_limit = budget_bytes(explicit_mb)
        .map(|budget| (budget / per_task_bytes.max(1)).max(1) as usize)
        .unwrap_or(rayon_limit);
    task_count.min(rayon_limit).min(memory_limit).max(1)
}

/// Lattice translations no longer than `radius` in a cell of `measure` (length, area or volume), as many
/// as the ball of that radius holds.
fn translations_within(radius: f64, dim: usize, measure: f64) -> f64 {
    let ball = match dim {
        1 => 2.0 * radius,
        2 => std::f64::consts::PI * radius.powi(2),
        _ => 4.0 / 3.0 * std::f64::consts::PI * radius.powi(3),
    };
    1.0 + ball / measure
}

/// How many translations of a k mesh the long-range exchange is written at, see
/// [`crate::hamiltonian::bvk_images`]: every point of the mesh stands for the images of its class that are
/// as near as the nearest to within a Bohr. In a supercell much longer than it is wide a whole ring of
/// images is equally far, so the number grows as the square of the length.
fn exchange_translations(cell: &crate::cell::Cell, divisions: [usize; 3]) -> f64 {
    let dim = cell.dim();
    let (mut points, mut longest) = (1.0, 0.0_f64);
    for (a, &n) in cell.vectors().iter().zip(&divisions) {
        points *= n as f64;
        longest = longest.max(n as f64 * a.norm());
    }
    // A class lies up to half the longest side away. The images that are no more than a width `w` further
    // than the nearest at `s` are in the disc of radius `√(2sw)` across it; the mean over `s`.
    let width = crate::hamiltonian::IMAGE_SHARE_WIDTH;
    let across = points * cell.measure().max(1.0e-30) / longest.max(1.0e-30);
    let ring = match dim {
        1 => 0.0,
        2 => 4.0 / 3.0 * (longest * width).sqrt(),
        _ => 0.5 * std::f64::consts::PI * longest * width,
    };
    points * (1.0 + ring / across)
}

/// [`guard`] for what a cell adds: the images of its atoms and the points of its k mesh.
///
/// Both have no bound in the input: a cell of a hundredth of an ångström has 10⁹ images of its one
/// atom, and a mesh can be asked for with any number.
pub(crate) fn guard_periodic(
    n_basis: usize,
    n_atoms: usize,
    has_d: bool,
    cell: &crate::cell::Cell,
    pbc: &crate::pbc::PbcOptions,
    explicit_mb: Option<usize>,
) -> Result<()> {
    let Some(budget) = budget_bytes(explicit_mb) else {
        return Ok(());
    };
    let dim = cell.dim();
    // In f64: a saturating estimate, whatever the numbers are.
    let points: f64 = pbc.kmesh.divisions()[..dim]
        .iter()
        .map(|&n| n as f64)
        .product();
    let (nao, nat) = (n_basis as f64, n_atoms as f64);
    // Per k point: complex Fock, density and coefficients. Per translation that the exchange is written
    // at: the mixing histories of the runs from several starts, measured at 1.2 kB an element, and the
    // shares of each pair of atoms.
    let mesh = if points > 1.0 {
        points * (64.0 * nao * nao + 64.0 * nat * nat)
            + exchange_translations(cell, pbc.kmesh.divisions())
                * (1200.0 * nao * nao + 64.0 * nat * nat)
    } else {
        0.0
    };
    let pairs = |cutoff: f64| {
        0.5 * nat * nat * translations_within(cutoff, dim, cell.measure().max(1.0e-30))
    };
    let listed = std::mem::size_of::<crate::pbc::ImagePair>() as f64;
    let per_pair = if has_d { 18_000.0 } else { 2_400.0 };
    let images = listed * pairs(pbc.correction_cutoff) + per_pair * pairs(pbc.short_range_cutoff);
    let need = mesh + images;
    if need > budget as f64 {
        return Err(Pm7Error::InsufficientMemory {
            needed_mb: (need / (1u64 << 20) as f64).ceil() as u64,
            budget_mb: budget >> 20,
            what: if mesh > images {
                "k mesh"
            } else {
                "lattice sum (a cell this small has too many images)"
            },
        });
    }
    Ok(())
}

/// [`guard`] for the perturbation solver: every perturbation keeps its operator at every translation, and every
/// thread the history of the one it is solving. Measured for LiF and diamond with 2 to 8 atoms.
pub(crate) fn guard_response(
    n_basis: usize,
    n_perturbations: usize,
    n_translations: usize,
    pbc: &crate::pbc::PbcOptions,
    unrestricted: bool,
    explicit_mb: Option<usize>,
) -> Result<()> {
    let Some(budget) = budget_bytes(explicit_mb) else {
        return Ok(());
    };
    let spins = if unrestricted { 2.0 } else { 1.0 };
    let block = 16.0 * (n_basis as f64).powi(2) * spins;
    let all = n_perturbations as f64;
    let at_once = rayon::current_num_threads().min(n_perturbations) as f64;
    let points: f64 = pbc.kmesh.divisions().iter().map(|&n| n as f64).product();
    let need =
        block * (n_translations as f64 * (all + 32.0 * at_once) + points * (all + 16.0 * at_once));
    if need > budget as f64 {
        return Err(Pm7Error::InsufficientMemory {
            needed_mb: (need / (1u64 << 20) as f64).ceil() as u64,
            budget_mb: budget >> 20,
            what: "perturbation solver",
        });
    }
    Ok(())
}

/// Guard: if a budget is in effect and the estimate exceeds it, return a clean error.
pub fn guard(
    n_basis: usize,
    n_pairs: usize,
    n_atoms: usize,
    has_d: bool,
    want_hessian: bool,
    explicit_mb: Option<usize>,
) -> Result<()> {
    if let Some(budget) = budget_bytes(explicit_mb) {
        let need = estimate_peak_bytes(n_basis, n_pairs, n_atoms, has_d, want_hessian);
        if need > budget {
            return Err(Pm7Error::InsufficientMemory {
                needed_mb: need.saturating_add((1 << 20) - 1) >> 20,
                budget_mb: budget >> 20,
                what: if want_hessian {
                    "analytic Hessian"
                } else {
                    "SCF"
                },
            });
        }
    }
    Ok(())
}

/// Best-effort total physical RAM in bytes (`None` if it cannot be determined).
///
/// This is the **only** `unsafe` block in the crate; `src/lib.rs` carries
/// `#![deny(unsafe_code)]` so that stays machine-checked rather than merely true today. There is
/// no safe Rust path to the Windows memory counters and no dependency worth taking for one call:
/// the crate's whole dependency list is `faer`, `rayon`, and an optional `pyo3`.
#[cfg(windows)]
#[allow(unsafe_code)]
fn available_memory_bytes() -> Option<u64> {
    #[repr(C)]
    struct MemoryStatusEx {
        length: u32,
        memory_load: u32,
        total_phys: u64,
        avail_phys: u64,
        total_page_file: u64,
        avail_page_file: u64,
        total_virtual: u64,
        avail_virtual: u64,
        avail_extended_virtual: u64,
    }
    // SAFETY: `MemoryStatusEx` is `#[repr(C)]` and matches the Win32 `MEMORYSTATUSEX` layout
    // field for field; every field is a plain integer, so the all-zero bit pattern
    // `mem::zeroed` writes is a valid value of the type. `GlobalMemoryStatusEx` requires
    // `length` to be set to the struct size before the call — done on the next line — and
    // writes only within the struct it is handed. The pointer comes from a live local, so it
    // is non-null, aligned, and valid for the whole call. The return value is checked before
    // any field is read.
    #[link(name = "kernel32")]
    extern "system" {
        fn GlobalMemoryStatusEx(buffer: *mut MemoryStatusEx) -> i32;
    }
    unsafe {
        let mut status: MemoryStatusEx = std::mem::zeroed();
        status.length = std::mem::size_of::<MemoryStatusEx>() as u32;
        if GlobalMemoryStatusEx(&mut status) != 0 && status.avail_phys > 0 {
            Some(status.avail_phys)
        } else {
            None
        }
    }
}

/// Best-effort currently available physical RAM in bytes from `/proc/meminfo`.
#[cfg(target_os = "linux")]
fn available_memory_bytes() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb.saturating_mul(1024));
        }
    }
    None
}

#[cfg(not(any(windows, target_os = "linux")))]
fn available_memory_bytes() -> Option<u64> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn estimate_grows_quadratically_in_basis() {
        // Isolate the dense working set (no integral cache) so the O(n_basis²) growth is clean.
        let small = estimate_peak_bytes(100, 0, 50, false, false);
        let big = estimate_peak_bytes(200, 0, 50, false, false);
        // Doubling n_basis quadruples the dense working set.
        assert_eq!(big, small * 4);
    }

    #[test]
    fn explicit_budget_takes_priority_and_guards() {
        // 1 MB budget vs a large system → must error.
        let err = guard(2000, 100_000, 500, true, true, Some(1));
        assert!(matches!(err, Err(Pm7Error::InsufficientMemory { .. })));
        // A generous budget passes.
        assert!(guard(50, 100, 10, false, false, Some(100_000)).is_ok());
    }

    #[test]
    fn parallel_task_limit_respects_memory_budget() {
        let mib = 1_u64 << 20;
        let limited = parallel_task_limit(40 * mib, 20, Some(100));
        assert!((1..=2).contains(&limited));
        assert_eq!(parallel_task_limit(200 * mib, 20, Some(100)), 1);
        assert_eq!(parallel_task_limit(40 * mib, 0, Some(100)), 0);
    }

    /// The estimate against the list itself, for meshes of every shape.
    #[test]
    fn the_translations_of_a_long_mesh_are_counted() {
        use crate::math::Vec3;
        let a = 3.8;
        let fcc = [
            Vec3::new(0.0, a, a),
            Vec3::new(a, 0.0, a),
            Vec3::new(a, a, 0.0),
        ];
        for (vectors, meshes) in [
            (
                &fcc[..],
                vec![[4, 4, 4], [1, 1, 40], [1, 1, 160], [1, 12, 12], [2, 2, 60]],
            ),
            (&fcc[..2], vec![[6, 6, 1], [1, 90, 1]]),
            (&fcc[..1], vec![[50, 1, 1]]),
        ] {
            let cell = crate::cell::Cell::new(vectors).unwrap();
            for n in meshes {
                let images =
                    crate::hamiltonian::bvk_images(&cell, &[Vec3::new(0.0, 0.0, 0.0)], n).unwrap();
                let listed: usize = images.iter().flatten().map(Vec::len).sum();
                let ratio = exchange_translations(&cell, n) / listed as f64;
                assert!((0.4..3.0).contains(&ratio), "{n:?}: {listed}, {ratio:.2}");
            }
        }
    }
}
