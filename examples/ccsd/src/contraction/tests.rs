use super::*;
use crate::{
    ccsd::tau,
    fixture::{Fixture, NO, NV},
    max_diff,
};

#[test]
fn ladder_matches_oracle_and_is_tile_invariant() -> Result<()> {
    let f = Fixture::load(None)?;
    let mut engine = CpuEngine::serial();
    let tau = tau(&mut engine, &f.initial)?;
    let dense = contract_w_vvvv_dense(&mut engine, &tau, &f.vvvv_s8, NV, NO)?;
    let reference = f.w_ref.as_slice()?;
    let error = max_diff(&dense, reference)?;
    assert!(error <= 1e-13, "dense vs NumPy {error:e}");
    // CONTRACTION-LOOP-OK: test the sweep and the remainder-only case.
    for width in [1, 2, 3, 4, 8, 9] {
        let (tiled, report) = contract_w_vvvv_tiled(tau.as_slice()?, &f.vvvv_s8, NV, NO, width)?;
        let error = max_diff(&tiled, &dense)?.max(max_diff(&tiled, reference)?);
        assert!(error <= 1e-13, "width {width} residual {error:e}");
        assert_eq!(report.full_tiles, NV / width);
        assert_eq!(report.full_plan_reuses, (NV / width).saturating_sub(1));
        assert_eq!(
            report.remainder_tiles,
            usize::from(!NV.is_multiple_of(width))
        );
        assert_eq!(report.tile_scratch_bytes, 4096 * width.min(NV));
        assert_eq!(report.full_dense_bytes, 32768);
        if width == 3 {
            assert_eq!(
                (
                    report.full_tiles,
                    report.full_plan_reuses,
                    report.remainder_tiles
                ),
                (2, 1, 1)
            );
            assert_eq!(report.tile_scratch_bytes, 12288);
        }
    }
    Ok(())
}

#[test]
fn sentinel_is_overwritten_then_accumulated() -> Result<()> {
    // Every c,d contributes one, including the last short tile.
    let (w, _) = contract_w_vvvv_tiled(&[1.0; 9], &[1.0; 21], 3, 1, 2)?;
    assert_eq!(w, [9.0; 9]);
    assert!(contract_w_vvvv_tiled(&[f64::NAN; 9], &[1.0; 21], 3, 1, 2).is_err());
    Ok(())
}

#[test]
fn invalid_tile_and_storage_are_rejected() {
    assert!(contract_w_vvvv_tiled(&[1.0; 9], &[1.0; 21], 3, 1, 0).is_err());
    assert!(contract_w_vvvv_tiled(&[1.0; 8], &[1.0; 21], 3, 1, 1).is_err());
    assert!(contract_w_vvvv_tiled(&[1.0; 9], &[1.0; 20], 3, 1, 1).is_err());
}
