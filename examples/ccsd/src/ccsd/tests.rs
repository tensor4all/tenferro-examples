use super::*;
use crate::amplitude_errors;

#[test]
fn complete_step_matches_pyscf_across_schedules() -> Result<()> {
    let f = Fixture::load(None)?;
    let mut engine = CpuEngine::serial();
    let initial_error = (correlation_energy(&mut engine, &f, &f.initial)? - f.e_init).abs();
    assert!(initial_error <= 1e-12, "initial energy {initial_error:e}");
    let dense = one_step_update(
        &mut engine,
        &f,
        &f.initial,
        ContractionSchedule::DenseEinsum,
    )?;
    let e_dense = correlation_energy(&mut engine, &f, &dense)?;
    check_reference(&mut engine, &f, &dense, e_dense)?;
    // CONTRACTION-LOOP-OK: compare complete updates for all required tile sizes.
    for tile_size in [1, 2, 3, 4, 8] {
        let tiled = one_step_update(
            &mut engine,
            &f,
            &f.initial,
            ContractionSchedule::TiledTcontract { tile_size },
        )?;
        let energy = correlation_energy(&mut engine, &f, &tiled)?;
        check_reference(&mut engine, &f, &tiled, energy)?;
        let (d1, d2) = amplitude_errors(&dense, &tiled)?;
        let de = (energy - e_dense).abs();
        assert!(
            d1 <= 1e-13 && d2 <= 1e-13 && de <= 1e-13,
            "width {tile_size} t1={d1:e} t2={d2:e} energy={de:e}"
        );
    }
    Ok(())
}

fn check_reference(
    engine: &mut CpuEngine,
    f: &Fixture,
    next: &Amplitudes,
    energy: f64,
) -> Result<()> {
    let (d1, d2) = amplitude_errors(next, &f.reference)?;
    let de = (energy - f.e_ref).abs();
    let sym = t2_symmetry_residual(engine, &next.t2)?;
    assert!(
        d1 <= 1e-12 && d2 <= 1e-12 && de <= 1e-12,
        "t1={d1:e} t2={d2:e} energy={de:e}"
    );
    assert!(sym <= 1e-14, "T2 symmetry {sym:e}");
    Ok(())
}

#[test]
fn nonfinite_comparisons_and_zero_gaps_fail() -> Result<()> {
    assert!(crate::max_diff(&[0.0, f64::NAN], &[0.0; 2]).is_err());
    let mut t = Fixture::load(None)?.initial;
    assert!(divide_denominators(&mut t.t1, &mut t.t2, &[0.0; NO], &[0.0; NV]).is_err());
    Ok(())
}
