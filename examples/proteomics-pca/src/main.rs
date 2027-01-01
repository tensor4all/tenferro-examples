//! Rank-aware PCA on a deterministic, already-quantified abundance matrix.
//! The analytic fixture uses orthogonal sign contrasts; no external dataset or
//! implementation is embedded. Tenferro calls follow its public LinalgOps and
//! CoreOps conventions (see tenferro-linalg 0.19.1, src/lib.rs).

use std::error::Error;
use tenferro_cpu::CpuEngine;
use tenferro_linalg::prelude::*;
use tenferro_runtime::CoreOps;

#[cfg(test)]
mod tests;

const N: usize = 4;
const P: usize = 16;
const TOL: f64 = 1e-10;

type Fallible<T> = Result<T, Box<dyn Error>>;

/// Column-major sample-by-feature matrix of log2 abundances. The three
/// centered sample contrasts and three feature contrasts are orthonormal, so
/// the requested singular values are known independently of either solver.
fn fixture(singular: [f64; 3]) -> Vec<f64> {
    let sign = |index: usize, mask: usize| {
        if (index & mask).count_ones().is_multiple_of(2) {
            1.0
        } else {
            -1.0
        }
    };
    let mut data = Vec::with_capacity(N * P);
    for feature in 0..P {
        for sample in 0..N {
            let signal: f64 = singular
                .iter()
                .zip([1, 2, 3].into_iter().zip([1, 2, 4]))
                .map(|(&s, (u, v))| s * sign(sample, u) * sign(feature, v) / 8.0)
                .sum();
            data.push(10.0 + feature as f64 / 16.0 + signal);
        }
    }
    data
}

fn center(data: &mut [f64], n: usize) {
    for col in data.chunks_exact_mut(n) {
        let mean = col.iter().sum::<f64>() / n as f64;
        for value in col {
            *value -= mean;
        }
    }
}

fn norm(values: &[f64]) -> f64 {
    values.iter().map(|v| v * v).sum::<f64>().sqrt()
}

fn relative_error(actual: &[f64], reference: &[f64]) -> f64 {
    assert_eq!(actual.len(), reference.len());
    let delta = actual
        .iter()
        .zip(reference)
        .map(|(a, b)| (a - b).powi(2))
        .sum::<f64>()
        .sqrt();
    let denominator = norm(reference);
    if denominator == 0.0 {
        delta
    } else {
        delta / denominator
    }
}

#[derive(Debug)]
struct Modes {
    // Descending singular values, including discarded modes for reporting.
    singular: Vec<f64>,
    // Only retained columns, both column-major.
    left: Vec<f64>,
    right: Vec<f64>,
    rank: usize,
    cutoff: f64,
}

fn svd_modes(x: &TypedTensor<f64>, n: usize, p: usize, engine: &mut CpuEngine) -> Fallible<Modes> {
    let Svd { u, s, vh } = x.svd(engine)?;
    let k = n.min(p);
    assert_eq!(u.shape(), &[n, k]);
    assert_eq!(s.shape(), &[k]);
    assert_eq!(vh.shape(), &[k, p]);
    let singular = s.host_data()?.to_vec();
    let cutoff = f64::EPSILON * n.max(p) as f64 * singular[0];
    let rank = singular.iter().take_while(|&&s| s > cutoff).count();
    let left = u.host_data()?[..n * rank].to_vec();
    let vh = vh.host_data()?;
    let right = (0..rank)
        .flat_map(|i| (0..p).map(move |j| vh[i + j * k]))
        .collect();
    Ok(Modes {
        singular,
        left,
        right,
        rank,
        cutoff,
    })
}

fn gram_modes(
    x: &TypedTensor<f64>,
    n: usize,
    p: usize,
    engine: &mut CpuEngine,
) -> Fallible<(Modes, f64)> {
    let values = x.host_data()?;
    let transpose: Vec<f64> = (0..n)
        .flat_map(|i| (0..p).map(move |j| values[i + j * n]))
        .collect();
    let xt = TypedTensor::from_vec_col_major(vec![p, n], transpose)?;
    let gram = x.matmul(&xt, engine)?;
    let Eigh { values, vectors } = gram.eigh(engine)?;
    assert_eq!(values.shape(), &[n]);
    assert_eq!(vectors.shape(), &[n, n]);
    // Eigh returns ascending eigenvalues. Gram roundoff is on the squared
    // scale, so use a separate cutoff before taking square roots/dividing.
    let eigenvalues = values.host_data()?;
    let eigvec = vectors.host_data()?;
    let lambda_max = eigenvalues[n - 1].max(0.0);
    let lambda_cutoff = f64::EPSILON * n.max(p) as f64 * lambda_max;
    if eigenvalues.iter().any(|&v| v < -lambda_cutoff) {
        return Err("Gram matrix has a negative eigenvalue beyond roundoff cutoff".into());
    }
    let singular: Vec<f64> = eigenvalues
        .iter()
        .rev()
        .map(|&v| v.max(0.0).sqrt())
        .collect();
    let rank = eigenvalues
        .iter()
        .rev()
        .take_while(|&&v| v > lambda_cutoff)
        .count();
    let left: Vec<f64> = (n - rank..n)
        .rev()
        .flat_map(|i| eigvec[i * n..(i + 1) * n].iter().copied())
        .collect();
    let mut right = Vec::new();
    if rank > 0 {
        let u = TypedTensor::from_vec_col_major(vec![n, rank], left.clone())?;
        right = xt.matmul(&u, engine)?.host_data()?.to_vec();
        for (col, s) in right.chunks_exact_mut(p).zip(&singular[..rank]) {
            for value in col {
                *value /= s;
            }
        }
    }

    // Independently check all eigenpairs, including the null mode.
    let g = gram.host_data()?;
    let mut gu = vec![0.0; n * n];
    let mut ulambda = vec![0.0; n * n];
    for (j, &lambda) in eigenvalues.iter().enumerate() {
        for i in 0..n {
            gu[i + j * n] = (0..n).map(|k| g[i + k * n] * eigvec[k + j * n]).sum();
            ulambda[i + j * n] = eigvec[i + j * n] * lambda;
        }
    }
    let residual = relative_error(&gu, &ulambda);
    Ok((
        Modes {
            singular,
            left,
            right,
            rank,
            cutoff: lambda_cutoff.sqrt(),
        },
        residual,
    ))
}

fn orthogonality(cols: &[f64], rows: usize) -> f64 {
    let mut residual = 0.0_f64;
    for (i, a) in cols.chunks_exact(rows).enumerate() {
        for (j, b) in cols.chunks_exact(rows).enumerate() {
            let dot = a.iter().zip(b).map(|(u, v)| u * v).sum::<f64>();
            residual = residual.max((dot - f64::from(i == j)).abs());
        }
    }
    residual
}

fn reconstruct(modes: &Modes, n: usize, p: usize, rank: usize) -> Vec<f64> {
    assert!(rank <= modes.rank);
    (0..p)
        .flat_map(|j| {
            (0..n).map(move |i| {
                (0..rank)
                    .map(|k| modes.left[i + k * n] * modes.singular[k] * modes.right[j + k * p])
                    .sum()
            })
        })
        .collect()
}

/// Norm of (I - BB^T)A, normalized by ||A||_F. Compares subspaces, not the
/// signs or arbitrary rotations of eigenvectors in a repeated-value block.
fn subspace_residual(a: &[f64], b: &[f64], rows: usize) -> f64 {
    let mut residual = a.to_vec();
    for (column, r) in a.chunks_exact(rows).zip(residual.chunks_exact_mut(rows)) {
        for basis in b.chunks_exact(rows) {
            let dot: f64 = column.iter().zip(basis).map(|(u, v)| u * v).sum();
            for (value, component) in r.iter_mut().zip(basis) {
                *value -= dot * component;
            }
        }
    }
    norm(&residual) / norm(a).max(1.0)
}

fn variance_fractions(singular: &[f64], sum_squares: f64) -> Vec<f64> {
    singular
        .iter()
        .map(|s| {
            if sum_squares == 0.0 {
                0.0
            } else {
                s * s / sum_squares
            }
        })
        .collect()
}

#[derive(Debug)]
struct Report {
    svd: Modes,
    gram: Modes,
    eigen_residual: f64,
    center_residual: f64,
    spectrum_error: f64,
    variance_error: f64,
    svd_variance: Vec<f64>,
    svd_reconstruction: f64,
    gram_reconstruction: f64,
    common_reconstruction: f64,
    sample_subspace: f64,
    feature_subspace: f64,
    svd_orthogonality: f64,
    gram_orthogonality: f64,
}

fn analyze(mut raw: Vec<f64>, n: usize, p: usize) -> Fallible<Report> {
    if n < 2
        || p < n
        || raw.len() != n.checked_mul(p).ok_or("matrix size overflow")?
        || raw.iter().any(|v| !v.is_finite())
    {
        return Err(
            "expected finite column-major samples × features, 2 <= samples <= features".into(),
        );
    }
    center(&mut raw, n);
    let scale = norm(&raw);
    let center_residual = norm(
        &raw.chunks_exact(n)
            .map(|c| c.iter().sum())
            .collect::<Vec<f64>>(),
    ) / (scale * (n as f64).sqrt()).max(f64::MIN_POSITIVE);
    let x = TypedTensor::from_vec_col_major(vec![n, p], raw.clone())?;
    let mut engine = CpuEngine::serial();
    let svd = svd_modes(&x, n, p, &mut engine)?;
    let (gram, eigen_residual) = gram_modes(&x, n, p, &mut engine)?;
    let squared = |m: &Modes| m.singular.iter().map(|s| s * s).collect::<Vec<_>>();
    let common = svd.rank.min(gram.rank);
    let svd_variance = variance_fractions(&svd.singular, scale * scale);
    let gram_variance = variance_fractions(&gram.singular, scale * scale);
    Ok(Report {
        center_residual,
        eigen_residual,
        spectrum_error: relative_error(&squared(&gram), &squared(&svd)),
        variance_error: relative_error(&gram_variance, &svd_variance),
        svd_variance,
        svd_reconstruction: relative_error(&reconstruct(&svd, n, p, svd.rank), &raw),
        gram_reconstruction: relative_error(&reconstruct(&gram, n, p, gram.rank), &raw),
        common_reconstruction: relative_error(
            &reconstruct(&gram, n, p, common),
            &reconstruct(&svd, n, p, common),
        ),
        sample_subspace: subspace_residual(&svd.left[..common * n], &gram.left[..common * n], n),
        feature_subspace: subspace_residual(&svd.right[..common * p], &gram.right[..common * p], p),
        svd_orthogonality: orthogonality(&svd.left, n).max(orthogonality(&svd.right, p)),
        gram_orthogonality: orthogonality(&gram.left, n).max(orthogonality(&gram.right, p)),
        svd,
        gram,
    })
}

fn check(
    report: &Report,
    expected: [f64; 3],
    ranks: (usize, usize),
    gram_reconstruction_tol: f64,
) -> Fallible<()> {
    let expected_spectrum = [expected[0], expected[1], expected[2], 0.0];
    // The Gram route is checked via squared spectrum, not small singular values.
    let errors = [
        (
            "analytic SVD spectrum",
            relative_error(&report.svd.singular, &expected_spectrum),
            TOL,
        ),
        ("Gram eigen residual", report.eigen_residual, TOL),
        ("centering residual", report.center_residual, TOL),
        ("squared spectrum difference", report.spectrum_error, TOL),
        ("variance fraction difference", report.variance_error, TOL),
        ("direct reconstruction", report.svd_reconstruction, TOL),
        (
            "Gram reconstruction",
            report.gram_reconstruction,
            gram_reconstruction_tol,
        ),
        (
            "common-rank reconstruction agreement",
            report.common_reconstruction,
            TOL,
        ),
        ("sample subspace agreement", report.sample_subspace, TOL),
        ("feature subspace agreement", report.feature_subspace, TOL),
        ("direct orthogonality", report.svd_orthogonality, TOL),
        ("Gram orthogonality", report.gram_orthogonality, TOL),
    ];
    for (name, error, tol) in errors {
        if !error.is_finite() || error > tol {
            return Err(format!("{name}: residual {error:e} exceeds {tol:e}").into());
        }
    }
    if (report.svd.rank, report.gram.rank) != ranks || report.svd.rank >= N || report.gram.rank >= N
    {
        return Err(format!(
            "expected ranks {ranks:?} and centered rank <= {}, got ({},{})",
            N - 1,
            report.svd.rank,
            report.gram.rank
        )
        .into());
    }
    // Direct zero mode must be below direct threshold; Gram zero mode may be
    // inflated by sqrt(roundoff), but must still be excluded by its own cutoff.
    if report.svd.singular[N - 1] > report.svd.cutoff
        || report.gram.singular[N - 1] > report.gram.cutoff
    {
        return Err("centering null mode was retained".into());
    }
    Ok(())
}

fn main() -> Fallible<()> {
    for (label, expected, ranks, gram_tol) in [
        ("repeated spectrum", [8.0, 4.0, 4.0], (3, 3), TOL),
        ("weak mode", [8.0, 4.0, 1e-8], (3, 2), 2e-9),
        ("constant features", [0.0, 0.0, 0.0], (0, 0), TOL),
    ] {
        let report = analyze(fixture(expected), N, P)?;
        check(&report, expected, ranks, gram_tol)?;
        println!(
            "{label}: {N} samples × {P} features, rank SVD={} Gram={}, cutoffs {:.3e}/{:.3e}",
            report.svd.rank, report.gram.rank, report.svd.cutoff, report.gram.cutoff
        );
        println!(
            "  direct singular values {:?}; Gram {:?}",
            report.svd.singular, report.gram.singular
        );
        println!("  direct variance fractions {:?}", report.svd_variance);
        println!("  errors: spectrum={:.3e}, variance={:.3e}, center={:.3e}, eigen={:.3e}, recon SVD/Gram={:.3e}/{:.3e}, common={:.3e}, sample/feature subspace={:.3e}/{:.3e}, orthogonality SVD/Gram={:.3e}/{:.3e}",report.spectrum_error, report.variance_error,report.center_residual,report.eigen_residual,report.svd_reconstruction,report.gram_reconstruction,report.common_reconstruction,report.sample_subspace,report.feature_subspace,report.svd_orthogonality,report.gram_orthogonality);
    }
    Ok(())
}
