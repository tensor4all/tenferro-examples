//! One closed-shell CCSD step with independently checked ladder schedules.

mod ccsd;
mod contraction;
mod fixture;
mod packing;

use ccsd::{correlation_energy, one_step_update, t2_symmetry_residual, tau};
use contraction::{contract_w_vvvv_dense, contract_w_vvvv_tiled, ContractionSchedule};
use fixture::{Amplitudes, Fixture, NO, NV};
use std::path::Path;
use tenferro_cpu::CpuEngine;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn max_diff(left: &[f64], right: &[f64]) -> Result<f64> {
    if left.len() != right.len() || left.is_empty() {
        return Err("cannot compare empty or unequal buffers".into());
    }
    // CONTRACTION-LOOP-OK: scalar residual check, rejecting NaN before max.
    left.iter().zip(right).try_fold(0.0_f64, |max, (a, b)| {
        let error = (a - b).abs();
        if !error.is_finite() {
            return Err("non-finite residual".into());
        }
        Ok(max.max(error))
    })
}

fn check(name: &str, error: f64, tolerance: f64) -> Result<()> {
    if !error.is_finite() || error > tolerance {
        return Err(format!("{name} residual {error:e} exceeds {tolerance:e}").into());
    }
    Ok(())
}

fn amplitude_errors(a: &Amplitudes, b: &Amplitudes) -> Result<(f64, f64)> {
    Ok((
        max_diff(a.t1.as_slice()?, b.t1.as_slice()?)?,
        max_diff(a.t2.as_slice()?, b.t2.as_slice()?)?,
    ))
}

fn checked_update(
    engine: &mut CpuEngine,
    f: &Fixture,
    schedule: ContractionSchedule,
) -> Result<(Amplitudes, f64)> {
    let next = one_step_update(engine, f, &f.initial, schedule)?;
    let energy = correlation_energy(engine, f, &next)?;
    let (d1, d2) = amplitude_errors(&next, &f.reference)?;
    let de = (energy - f.e_ref).abs();
    let sym = t2_symmetry_residual(engine, &next.t2)?;
    println!("{schedule:?} vs PySCF: t1={d1:e} t2={d2:e} e_corr_next={de:e} symmetry={sym:e}");
    check("t1", d1, 1e-12)?;
    check("t2", d2, 1e-12)?;
    check("e_corr_next", de, 1e-12)?;
    check("T2 symmetry", sym, 1e-14)?;
    Ok((next, energy))
}

/// Validate the water fixture, both schedules and the tile-size sweep.
///
/// # Errors
/// Returns an error for unreadable or malformed fixtures, zero tile size,
/// failed backend operations, non-finite results or excessive residuals.
///
/// # Examples
/// ```
/// ccsd::verify(None, 3)?;
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn verify(directory: Option<&Path>, tile_size: usize) -> Result<()> {
    let f = Fixture::load(directory)?;
    println!(
        "H2O / 6-31G, frozen=1, SHA-256 verified, E_RHF={:.15}",
        f.e_rhf
    );
    let mut engine = CpuEngine::serial();
    let tau = tau(&mut engine, &f.initial)?;
    let dense = contract_w_vvvv_dense(&mut engine, &tau, &f.vvvv_s8, NV, NO)?;
    let (tiled, report) = contract_w_vvvv_tiled(tau.as_slice()?, &f.vvvv_s8, NV, NO, tile_size)?;
    let reference = f.w_ref.as_slice()?;
    let d = max_diff(&dense, reference)?;
    let t = max_diff(&tiled, reference)?;
    let dt = max_diff(&dense, &tiled)?;
    println!(
        "ijcd,acbd->ijab: dense vs reference={d:e} tiled vs reference={t:e} dense vs tiled={dt:e}"
    );
    println!("tile_size={tile_size} full_tiles={} full_plan_reuses={} remainder_tiles={} tile_scratch_bytes={} full_dense_bytes={}",
        report.full_tiles,report.full_plan_reuses,report.remainder_tiles,report.tile_scratch_bytes,report.full_dense_bytes);
    check("dense ladder", d, 1e-13)?;
    check("tiled ladder", t, 1e-13)?;
    check("ladder schedules", dt, 1e-13)?;

    let de = (correlation_energy(&mut engine, &f, &f.initial)? - f.e_init).abs();
    println!("e_corr_init vs PySCF={de:e}");
    check("e_corr_init", de, 1e-12)?;
    let (baseline, energy) = checked_update(&mut engine, &f, ContractionSchedule::DenseEinsum)?;
    // CONTRACTION-LOOP-OK: verify the selected schedule and every required width.
    for width in
        std::iter::once(tile_size).chain([1, 2, 3, 4, 8].into_iter().filter(|&n| n != tile_size))
    {
        let (next, e) = checked_update(
            &mut engine,
            &f,
            ContractionSchedule::TiledTcontract { tile_size: width },
        )?;
        let (d1, d2) = amplitude_errors(&baseline, &next)?;
        let step = d1.max(d2).max((e - energy).abs());
        let dw = if width == tile_size {
            dt
        } else {
            let (w, _) = contract_w_vvvv_tiled(tau.as_slice()?, &f.vvvv_s8, NV, NO, width)?;
            check("sweep ladder vs reference", max_diff(&w, reference)?, 1e-13)?;
            max_diff(&w, &dense)?
        };
        println!("tile_size={width} vs dense: ladder={dw:e} step={step:e}");
        check("tile-size ladder", dw, 1e-13)?;
        check("tile-size step", step, 1e-13)?;
    }
    Ok(())
}
