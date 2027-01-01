# Rank-aware PCA for quantitative omics

This small CPU example shows principal component analysis (PCA) when the
number of quantified features is larger than the number of samples, as in a
processed proteomics abundance table. It compares two routes using the public
Tenferro API, not a new PCA library API. This first example uses a deterministic
synthetic fixture only: no raw spectra, real data, or external Python/Julia tools.

## Run

From the workspace root:

```sh
cargo run --locked --release -p proteomics_pca
cargo test --locked -p proteomics_pca
```

The default run is also the CI short run. It checks three 4-sample × 16-feature
matrices and exits with an error if a numerical check fails. The released
Tenferro core crates resolve to 0.19.1 in the workspace lockfile.

## Two routes

Each column is a feature, each row a sample. The synthetic input represents
already log2-transformed complete abundances. Subtract each feature's mean
across samples to obtain the centered matrix X (n samples × p features), using
f64 and explicit column-major storage. We do not scale features or impute.

* **Economy SVD:** X = U diag(s) Vᵀ via `LinalgOps::svd`. The default Thin
  shape retains at most n singular vectors for n ≤ p. Variance along mode i
  is sᵢ²/(n − 1), and its fraction of measured variance is sᵢ²/‖X‖²_F.
* **Sample-space Gram:** use `CoreOps::matmul` to form G = XXᵀ (n × n) and
  `LinalgOps::eigh` for G = U diag(λ) Uᵀ. Eigh returns ascending eigenvalues;
  reverse them for PCA. For positive retained λᵢ, sᵢ = √λᵢ, and recover the
  loading vᵢ = Xᵀuᵢ/sᵢ using a second matrix multiplication. No p × p
  covariance or feature-space projector is constructed. Both routes yield
  sample scores U diag(s) and feature loading vectors V; no sample data or
  loading matrix is saved by this example.

Centering forces 1ᵀX = 0, so rank is at most n − 1 even when all features
vary. Direct SVD uses a singular-value cutoff ε max(n,p) s₁. Gram works on
squared singular values and uses a separate eigenvalue cutoff
ε max(n,p) λ₁; positive eigenvalues below that cutoff are not used to recover
loadings. Negative eigenvalues below minus the cutoff fail the check, rather
than being silently clamped; near-zero negative values are interpreted as
roundoff. Gram squares the condition number, so its practical resolution in
singular-value units is coarser. These are conventional, scale-relative
heuristics, not guaranteed rank estimators for noisy biological samples. In
particular, a truly weak mode may be lost even when direct SVD can resolve it.

## Validation

The fixture combines three orthonormal sample sign contrasts and three
orthonormal feature sign contrasts, with nonzero per-feature offsets removed
by centering. This gives independently specified singular values:

| Fixture | Expected s | Expected SVD / Gram rank |
| --- | --- | --- |
| Repeated spectrum | 8, 4, 4, 0 | 3 / 3 |
| Weak mode | 8, 4, 10⁻⁸, 0 | 3 / 2 |
| Constant features | 0, 0, 0, 0 | 0 / 0 |

The program prints the spectra, retained ranks, cutoffs, explained-variance
fractions, relative squared-spectrum and variance-fraction differences,
centering and eigenpair residuals, retained-factor orthogonality, normalized
reconstruction errors, and common-rank agreement. It compares sample and
feature subspaces by projection residuals, not individual vector signs or
rotations. The tests also check the entire repeated singular-value block and
that the weak mode's discarded energy, not a divide-by-zero artifact, accounts
for the Gram reconstruction error. Zero variance has no defined percentage
allocation; the example reports zero fractions and no retained factors.

Measured on x86_64 Linux, rustc 1.101.0, released Tenferro 0.19.1,
serial CPU engine (local unoptimized build):

| Fixture | SVD / Gram rank | Relative SVD reconstruction | Relative Gram reconstruction | Common-rank agreement |
| --- | --- | ---: | ---: | ---: |
| Repeated spectrum | 3 / 3 | 8.47e-16 | 6.28e-16 | 5.77e-16 |
| Weak mode | 3 / 2 | 8.64e-16 | 1.12e-9 | 3.80e-16 |
| Constant features | 0 / 0 | 0 | 0 | 0 |

In the weak-mode case direct SVD measured a singular value of about 1.0000001e-8;
the Gram eigenvalue's square root was about 1.31e-7, a roundoff-level estimate
below its 4.77e-7 cutoff. The expected discarded relative energy in the
Frobenius norm is 1e-8 / √80 ≈ 1.12e-9. The two retained modes agree with direct
SVD despite that loss. Exact values vary with platform and numerical backend.

No speed comparisons are made on this tiny fixture. The goal is numerical
correctness and illustrating the rank trade-off; real quantitative omics
matrices, external-reference comparisons and paired CPU timings are follow-up
work for [issue #43](https://github.com/tensor4all/tenferro-examples/issues/43).
