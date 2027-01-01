use super::*;

#[test]
fn centered_repeated_spectrum() -> Fallible<()> {
    let s = [8.0, 4.0, 4.0];
    let r = analyze(fixture(s), N, P)?;
    check(&r, s, (3, 3), TOL)?;
    assert!(relative_error(&r.svd_variance, &[2.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0, 0.0]) < TOL);
    // Only the entire tied pair is identifiable, not its individual vectors.
    assert!(subspace_residual(&r.svd.left[N..3 * N], &r.gram.left[N..3 * N], N) < TOL);
    assert!(subspace_residual(&r.svd.right[P..3 * P], &r.gram.right[P..3 * P], P) < TOL);
    Ok(())
}

#[test]
fn weak_mode_is_detectable_by_svd_but_not_gram() -> Fallible<()> {
    let s = [8.0, 4.0, 1e-8];
    let r = analyze(fixture(s), N, P)?;
    check(&r, s, (3, 2), 2e-9)?;
    assert!((r.svd.singular[2] / s[2] - 1.0).abs() < 1e-5);
    assert!(r.svd.singular[2] > r.svd.cutoff);
    assert!(r.svd.singular[2] < r.gram.cutoff);
    let discarded_fraction = s[2] / norm(&s);
    assert!((r.gram_reconstruction - discarded_fraction).abs() < TOL);
    Ok(())
}

#[test]
fn constant_columns_have_zero_rank_without_division() -> Fallible<()> {
    let s = [0.0; 3];
    let r = analyze(fixture(s), N, P)?;
    check(&r, s, (0, 0), TOL)?;
    assert_eq!(r.svd_variance, vec![0.0; N]);
    assert!(r.gram.right.is_empty());
    Ok(())
}

#[test]
fn invalid_shape_and_nonfinite_data_are_rejected() {
    assert!(analyze(vec![0.0; 3], 2, 2).is_err());
    assert!(analyze(vec![0.0; 6], 3, 2).is_err());
    assert!(analyze(vec![0.0; 2], 1, 2).is_err());
    let mut values = fixture([8.0, 4.0, 4.0]);
    values[0] = f64::NAN;
    assert!(analyze(values, N, P).is_err());
}
