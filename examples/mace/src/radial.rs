//! Analytic radial functions for both the generated EF smoke fixture and the
//! production `mace-mp0b-runtime-plan-v1` path (Agnesi distance transform,
//! 10 Bessel features, polynomial cutoff on raw distance, ZBL repulsion,
//! 4-layer scaled-SiLU radial MLP, and density network).

use num_traits::Float;

use crate::Result;

pub(crate) const CUTOFF: f64 = 6.0;

/// MACE scaled SiLU constant (`llmlip.rs@1929f8ab`).
pub(crate) const MACE_SILU_SCALE: f64 = 1.679_176_792_398_941_8;

// Agnesi distance transform & ZBL constants pinned to `e3nn-core-rs@4ce6ae45`.
const MACE_AGNESI_A: f64 = 1.0805;
const MACE_AGNESI_Q: f64 = 0.9183;
const MACE_AGNESI_P: f64 = 4.5791;
const MACE_ZBL_A_EXP: f64 = 0.300;
const MACE_ZBL_A_PREFACTOR: f64 = 0.4543;
const MACE_ZBL_COEFFICIENTS: [f64; 4] = [0.1818, 0.5099, 0.2802, 0.02817];
const MACE_ZBL_EXPONENTS: [f64; 4] = [3.2, 0.9423, 0.4028, 0.2016];
const MACE_ZBL_ENERGY_FACTOR: f64 = 14.3996;
const BOHR_RADIUS_ANGSTROM: f64 = 0.529;

// ASE covalent radii (Å), Cordero et al., matching `e3nn-core-rs@4ce6ae45`.
const MACE_COVALENT_RADII: [f64; 119] = [
    0.20, 0.31, 0.28, 1.28, 0.96, 0.84, 0.76, 0.71, 0.66, 0.57, 0.58, 1.66, 1.41, 1.21, 1.11, 1.07,
    1.05, 1.02, 1.06, 2.03, 1.76, 1.70, 1.60, 1.53, 1.39, 1.39, 1.32, 1.26, 1.24, 1.32, 1.22, 1.22,
    1.20, 1.19, 1.20, 1.20, 1.16, 2.20, 1.95, 1.90, 1.75, 1.64, 1.54, 1.47, 1.46, 1.42, 1.39, 1.45,
    1.44, 1.42, 1.39, 1.39, 1.38, 1.39, 1.40, 2.44, 2.15, 2.07, 2.04, 2.03, 2.01, 1.99, 1.98, 1.98,
    1.96, 1.94, 1.92, 1.92, 1.89, 1.90, 1.87, 1.87, 1.75, 1.70, 1.62, 1.51, 1.44, 1.41, 1.36, 1.36,
    1.32, 1.45, 1.46, 1.48, 1.40, 1.50, 1.50, 2.60, 2.21, 2.15, 2.06, 2.00, 1.96, 1.90, 1.87, 1.80,
    1.69, 0.20, 0.20, 0.20, 0.20, 0.20, 0.20, 0.20, 0.20, 0.20, 0.20, 0.20, 0.20, 0.20, 0.20, 0.20,
    0.20, 0.20, 0.20, 0.20, 0.20, 0.20, 0.20,
];

// --- Synthetic smoke fixture radial functions ---

// A smooth raw-distance cutoff, with its derivative.
pub(crate) fn envelope(r: f64) -> (f64, f64) {
    if r >= CUTOFF {
        return (0.0, 0.0);
    }
    let t = 1.0 - r / CUTOFF;
    (t * t, -2.0 * t / CUTOFF)
}

pub(crate) struct Radial {
    pub(crate) w: f64,
    pub(crate) dw: f64,
    pub(crate) rho: f64,
    pub(crate) drho: f64,
}

impl Radial {
    pub(crate) fn at(r: f64, [a, b, density]: [f64; 3]) -> Self {
        let (c, dc) = envelope(r);
        Self {
            w: c * (a + b * r),
            dw: dc * (a + b * r) + c * b,
            rho: c * density,
            drho: dc * density,
        }
    }
}

pub(crate) fn pair(r: f64, amplitude: f64) -> (f64, f64) {
    let (c, dc) = envelope(r);
    let f = amplitude * (-r).exp();
    (c * f, (dc - c) * f)
}

// --- Production MACE-MP-0b3 radial primitives ---

pub(crate) fn covalent_radius(z: u32) -> Result<f64> {
    MACE_COVALENT_RADII
        .get(z as usize)
        .copied()
        .filter(|&r| r.is_finite() && r > 0.0)
        .ok_or_else(|| format!("covalent radius unavailable for atomic number {z}").into())
}

/// Polynomial cutoff `1 - ((p+1)(p+2)/2) x^p + p(p+2) x^(p+1) - (p(p+1)/2) x^(p+2)` on raw distance `r`.
pub(crate) fn polynomial_cutoff(distance: f64, radius: f64, p: usize) -> Result<(f64, f64)> {
    if !distance.is_finite() || distance < 0.0 {
        return Err(format!("invalid distance {distance} for polynomial cutoff").into());
    }
    if !radius.is_finite() || radius <= 0.0 || p == 0 {
        return Err(format!("invalid polynomial cutoff parameters: radius={radius}, p={p}").into());
    }
    if distance >= radius {
        return Ok((0.0, 0.0));
    }
    let p_i = p as i32;
    let pf = p as f64;
    let x = distance / radius;
    let a = (pf + 1.0) * (pf + 2.0) / 2.0;
    let b = pf * (pf + 2.0);
    let c = pf * (pf + 1.0) / 2.0;
    let x_pm1 = if p_i == 1 { 1.0 } else { x.powi(p_i - 1) };
    let x_p = x_pm1 * x;
    let x_p1 = x_p * x;
    let x_p2 = x_p1 * x;
    let val = 1.0 - a * x_p + b * x_p1 - c * x_p2;
    let deriv = (-a * pf * x_pm1 + b * (pf + 1.0) * x_p - c * (pf + 2.0) * x_p1) / radius;
    Ok((val, deriv))
}

/// Agnesi distance transform `(value, dvalue/dr)` pinned to `e3nn-core-rs@4ce6ae45`.
pub(crate) fn agnesi_transform(distance: f64, z_src: u32, z_dst: u32) -> Result<(f64, f64)> {
    if !distance.is_finite() || distance <= 0.0 {
        return Err(format!("Agnesi distance must be positive and finite, got {distance}").into());
    }
    let r0 = 0.5 * (covalent_radius(z_src)? + covalent_radius(z_dst)?);
    let x = distance / r0;
    let x_q = x.powf(MACE_AGNESI_Q);
    let x_qmp = x.powf(MACE_AGNESI_Q - MACE_AGNESI_P);
    let denom = 1.0 + x_qmp;
    let inner = MACE_AGNESI_A * x_q / denom;
    let value = 1.0 / (1.0 + inner);
    let d_inner_dx = MACE_AGNESI_A
        * (MACE_AGNESI_Q * x.powf(MACE_AGNESI_Q - 1.0) * denom
            - x_q * (MACE_AGNESI_Q - MACE_AGNESI_P) * x.powf(MACE_AGNESI_Q - MACE_AGNESI_P - 1.0))
        / (denom * denom);
    let derivative = -d_inner_dx / ((1.0 + inner) * (1.0 + inner)) / r0;
    Ok((value, derivative))
}

/// Radial Bessel features multiplied by the raw-distance polynomial cutoff, plus their
/// exact analytic derivatives with respect to the raw distance `r`.
pub(crate) fn radial_embedding_and_slopes(
    distance: f64,
    z_src: u32,
    z_dst: u32,
    cutoff: f64,
    num_bessel: usize,
    cutoff_p: usize,
    use_agnesi: bool,
) -> Result<(Vec<f64>, Vec<f64>)> {
    if !distance.is_finite() || distance <= 0.0 {
        return Err(format!("radial distance must be positive and finite, got {distance}").into());
    }
    if num_bessel == 0 {
        return Err("num_bessel must be nonzero".into());
    }
    let (t, dt_dr) = if use_agnesi {
        agnesi_transform(distance, z_src, z_dst)?
    } else {
        (distance, 1.0)
    };
    let (cut, dcut_dr) = polynomial_cutoff(distance, cutoff, cutoff_p)?;
    let prefactor = (2.0 / cutoff).sqrt();
    let theta = std::f64::consts::PI * t / cutoff;
    let (sin_theta, cos_theta) = theta.sin_cos();
    let mut sin_n = sin_theta;
    let mut cos_n = cos_theta;
    let mut features = vec![0.0; num_bessel];
    let mut slopes = vec![0.0; num_bessel];
    for idx in 0..num_bessel {
        if idx > 0 {
            let next_sin = sin_n * cos_theta + cos_n * sin_theta;
            let next_cos = cos_n * cos_theta - sin_n * sin_theta;
            sin_n = next_sin;
            cos_n = next_cos;
        }
        let bessel = prefactor * sin_n / t;
        let freq = std::f64::consts::PI * (idx + 1) as f64 / cutoff;
        let dbessel_dt = prefactor * (freq * cos_n * t - sin_n) / (t * t);
        features[idx] = bessel * cut;
        slopes[idx] = bessel * dcut_dr + cut * dbessel_dt * dt_dr;
    }
    Ok((features, slopes))
}

/// Directed-edge ZBL pair repulsion `(value, dvalue/dr)` pinned to `e3nn-core-rs@4ce6ae45`.
///
/// Includes the `0.5` directed-edge pair-counting factor; cutoff radius is `r_cov(z_src) + r_cov(z_dst)`.
pub(crate) fn zbl_edge_energy(
    distance: f64,
    z_src: u32,
    z_dst: u32,
    cutoff_p: usize,
) -> Result<(f64, f64)> {
    if !distance.is_finite() || distance <= 0.0 {
        return Err(format!("ZBL distance must be positive and finite, got {distance}").into());
    }
    let r_cut = covalent_radius(z_src)? + covalent_radius(z_dst)?;
    if distance >= r_cut {
        return Ok((0.0, 0.0));
    }
    let z1 = f64::from(z_src);
    let z2 = f64::from(z_dst);
    let a = MACE_ZBL_A_PREFACTOR * BOHR_RADIUS_ANGSTROM
        / (z1.powf(MACE_ZBL_A_EXP) + z2.powf(MACE_ZBL_A_EXP));
    let r_over_a = distance / a;
    let mut phi = 0.0;
    let mut dphi = 0.0;
    for (&c, &exp_k) in MACE_ZBL_COEFFICIENTS.iter().zip(&MACE_ZBL_EXPONENTS) {
        let e = (-exp_k * r_over_a).exp();
        phi += c * e;
        dphi += c * e * (-exp_k / a);
    }
    let pre = MACE_ZBL_ENERGY_FACTOR * z1 * z2;
    let base = pre * phi / distance;
    let dbase = pre * (dphi * distance - phi) / (distance * distance);
    let (cut, dcut) = polynomial_cutoff(distance, r_cut, cutoff_p)?;
    Ok((0.5 * base * cut, 0.5 * (dbase * cut + base * dcut)))
}

// --- Production radial MLP (4-layer input-major dense + scaled SiLU) and density network ---

#[inline]
pub(crate) fn cast_f64<T: Float>(v: f64) -> T {
    T::from(v).unwrap()
}

#[inline]
pub(crate) fn scaled_silu_with_deriv<T: Float>(x: T) -> (T, T) {
    let scale: T = cast_f64(MACE_SILU_SCALE);
    let one = T::one();
    let sig = one / (one + (-x).exp());
    (scale * x * sig, scale * sig * (one + x * (one - sig)))
}

pub(crate) fn dense_input_major<T: Float>(
    input: &[T],
    rows: usize,
    in_dim: usize,
    weight: &[T],
    out: &mut [T],
) {
    let out_dim = weight.len() / in_dim;
    debug_assert_eq!(weight.len(), in_dim * out_dim);
    debug_assert_eq!(input.len(), rows * in_dim);
    debug_assert_eq!(out.len(), rows * out_dim);
    let inv_norm: T = cast_f64(1.0 / (in_dim as f64).sqrt());
    out.fill(T::zero());
    for row in 0..rows {
        let x_row = &input[row * in_dim..(row + 1) * in_dim];
        let y_row = &mut out[row * out_dim..(row + 1) * out_dim];
        for (i, &xv) in x_row.iter().enumerate() {
            let s = xv * inv_norm;
            let w_row = &weight[i * out_dim..(i + 1) * out_dim];
            for (y, &w) in y_row.iter_mut().zip(w_row) {
                *y = *y + s * w;
            }
        }
    }
}

pub(crate) fn dense_input_major_vjp<T: Float>(
    rows: usize,
    in_dim: usize,
    weight: &[T],
    bar_out: &[T],
    bar_in: &mut [T],
) {
    let out_dim = weight.len() / in_dim;
    debug_assert_eq!(weight.len(), in_dim * out_dim);
    debug_assert_eq!(bar_out.len(), rows * out_dim);
    debug_assert_eq!(bar_in.len(), rows * in_dim);
    let inv_norm: T = cast_f64(1.0 / (in_dim as f64).sqrt());
    for row in 0..rows {
        let g_row = &bar_out[row * out_dim..(row + 1) * out_dim];
        let dx_row = &mut bar_in[row * in_dim..(row + 1) * in_dim];
        for (i, dx) in dx_row.iter_mut().enumerate() {
            let w_row = &weight[i * out_dim..(i + 1) * out_dim];
            let mut acc = T::zero();
            for (&g, &w) in g_row.iter().zip(w_row) {
                acc = acc + g * w;
            }
            *dx = *dx + acc * inv_norm;
        }
    }
}

pub(crate) struct RadialMlpWeights<'a, T> {
    pub(crate) in_dim: usize,
    pub(crate) hidden_dim: usize,
    pub(crate) out_dim: usize,
    pub(crate) w0: &'a [T],
    pub(crate) w1: &'a [T],
    pub(crate) w2: &'a [T],
    pub(crate) w3: &'a [T],
}

pub(crate) struct RadialMlpSaved<T> {
    pub(crate) weights: Vec<T>,
    pub(crate) d0: Vec<T>,
    pub(crate) d1: Vec<T>,
    pub(crate) d2: Vec<T>,
}

/// Forward pass of the 4-layer radial weight MLP (`num_bessel -> H -> H -> H -> out_dim`).
pub(crate) fn radial_mlp_forward<T: Float>(
    mlp: &RadialMlpWeights<'_, T>,
    edge_feats: &[T],
    num_edges: usize,
) -> RadialMlpSaved<T> {
    let h = mlp.hidden_dim;
    let mut h0 = vec![T::zero(); num_edges * h];
    dense_input_major(edge_feats, num_edges, mlp.in_dim, mlp.w0, &mut h0);
    let mut d0 = vec![T::zero(); h0.len()];
    for (v, d) in h0.iter_mut().zip(&mut d0) {
        (*v, *d) = scaled_silu_with_deriv(*v);
    }

    let mut h1 = vec![T::zero(); num_edges * h];
    dense_input_major(&h0, num_edges, h, mlp.w1, &mut h1);
    let mut d1 = vec![T::zero(); h1.len()];
    for (v, d) in h1.iter_mut().zip(&mut d1) {
        (*v, *d) = scaled_silu_with_deriv(*v);
    }

    let mut h2 = vec![T::zero(); num_edges * h];
    dense_input_major(&h1, num_edges, h, mlp.w2, &mut h2);
    let mut d2 = vec![T::zero(); h2.len()];
    for (v, d) in h2.iter_mut().zip(&mut d2) {
        (*v, *d) = scaled_silu_with_deriv(*v);
    }

    let mut weights = vec![T::zero(); num_edges * mlp.out_dim];
    dense_input_major(&h2, num_edges, h, mlp.w3, &mut weights);
    RadialMlpSaved {
        weights,
        d0,
        d1,
        d2,
    }
}

/// Analytic forward-mode JVP of the 4-layer radial MLP (`dphi/dr -> dW/dr`),
/// providing the direct `W'` slope reference required by issue #50.
pub(crate) fn radial_mlp_jvp_slopes<T: Float>(
    mlp: &RadialMlpWeights<'_, T>,
    saved: &RadialMlpSaved<T>,
    edge_slopes: &[T],
    num_edges: usize,
) -> Vec<T> {
    let h = mlp.hidden_dim;
    let mut t0 = vec![T::zero(); num_edges * h];
    dense_input_major(edge_slopes, num_edges, mlp.in_dim, mlp.w0, &mut t0);
    for (t, &d) in t0.iter_mut().zip(&saved.d0) {
        *t = *t * d;
    }

    let mut t1 = vec![T::zero(); num_edges * h];
    dense_input_major(&t0, num_edges, h, mlp.w1, &mut t1);
    for (t, &d) in t1.iter_mut().zip(&saved.d1) {
        *t = *t * d;
    }

    let mut t2 = vec![T::zero(); num_edges * h];
    dense_input_major(&t1, num_edges, h, mlp.w2, &mut t2);
    for (t, &d) in t2.iter_mut().zip(&saved.d2) {
        *t = *t * d;
    }

    let mut dw = vec![T::zero(); num_edges * mlp.out_dim];
    dense_input_major(&t2, num_edges, h, mlp.w3, &mut dw);
    dw
}

/// Reverse pass of the 4-layer radial MLP (`bar_W -> accumulates into bar_edge_feats`).
pub(crate) fn radial_mlp_vjp<T: Float>(
    mlp: &RadialMlpWeights<'_, T>,
    saved: &RadialMlpSaved<T>,
    bar_w: &[T],
    num_edges: usize,
    bar_edge_feats: &mut [T],
) {
    let h = mlp.hidden_dim;
    let mut g2 = vec![T::zero(); num_edges * h];
    dense_input_major_vjp(num_edges, h, mlp.w3, bar_w, &mut g2);
    for (g, &d) in g2.iter_mut().zip(&saved.d2) {
        *g = *g * d;
    }

    let mut g1 = vec![T::zero(); num_edges * h];
    dense_input_major_vjp(num_edges, h, mlp.w2, &g2, &mut g1);
    for (g, &d) in g1.iter_mut().zip(&saved.d1) {
        *g = *g * d;
    }

    let mut g0 = vec![T::zero(); num_edges * h];
    dense_input_major_vjp(num_edges, h, mlp.w1, &g1, &mut g0);
    for (g, &d) in g0.iter_mut().zip(&saved.d0) {
        *g = *g * d;
    }

    dense_input_major_vjp(num_edges, mlp.in_dim, mlp.w0, &g0, bar_edge_feats);
}

/// Density network forward: `z_e = dense(phi_e, w_d)`, `edge_rho[e] = tanh(z_e^2)`,
/// `rho[dst] = sum_{e -> dst} edge_rho[e]`.
/// Returns `(node_density, raw_linear_z)`.
pub(crate) fn density_forward<T: Float>(
    edge_feats: &[T],
    num_bessel: usize,
    weight: &[T],
    receivers: &[usize],
    num_nodes: usize,
) -> (Vec<T>, Vec<T>) {
    let num_edges = receivers.len();
    let mut z = vec![T::zero(); num_edges];
    dense_input_major(edge_feats, num_edges, num_bessel, weight, &mut z);
    let mut density = vec![T::zero(); num_nodes];
    for (e, &dst) in receivers.iter().enumerate() {
        let ze = z[e];
        density[dst] = density[dst] + (ze * ze).tanh();
    }
    (density, z)
}

/// Density network VJP (`bar_density -> accumulates into bar_edge_feats`).
pub(crate) fn density_vjp<T: Float>(
    num_bessel: usize,
    weight: &[T],
    receivers: &[usize],
    raw_z: &[T],
    bar_density: &[T],
    bar_edge_feats: &mut [T],
) {
    let num_edges = receivers.len();
    let mut bar_z = vec![T::zero(); num_edges];
    let two: T = cast_f64(2.0);
    for (e, &dst) in receivers.iter().enumerate() {
        let ze = raw_z[e];
        let th = (ze * ze).tanh();
        bar_z[e] = bar_density[dst] * (T::one() - th * th) * two * ze;
    }
    dense_input_major_vjp(num_edges, num_bessel, weight, &bar_z, bar_edge_feats);
}

/// Analytic per-edge density slopes `d(edge_rho)/dr` for scalar-distance checks.
pub(crate) fn density_edge_slopes<T: Float>(
    edge_slopes: &[T],
    num_bessel: usize,
    weight: &[T],
    raw_z: &[T],
) -> Vec<T> {
    let num_edges = raw_z.len();
    let mut dz_dr = vec![T::zero(); num_edges];
    dense_input_major(edge_slopes, num_edges, num_bessel, weight, &mut dz_dr);
    let two: T = cast_f64(2.0);
    raw_z
        .iter()
        .zip(dz_dr)
        .map(|(&ze, dz)| {
            let th = (ze * ze).tanh();
            (T::one() - th * th) * two * ze * dz
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check_scalar_fd(f: impl Fn(f64) -> f64, r: f64, analytic: f64, label: &str) {
        let close = [1e-4, 1e-5, 1e-6].map(|h| {
            let fd = (f(r + h) - f(r - h)) / (2.0 * h);
            (fd - analytic).abs() < 1e-7 * (1.0 + fd.abs())
        });
        assert!(
            close[1] && (close[0] || close[2]),
            "{label}: analytic={analytic} failed FD sweep at r={r}"
        );
    }

    #[test]
    fn production_radial_primitives_match_fd() -> Result<()> {
        for r in [0.9, 1.85, 3.7, 5.6] {
            let (_, dc) = polynomial_cutoff(r, 6.0, 5)?;
            check_scalar_fd(
                |x| polynomial_cutoff(x, 6.0, 5).unwrap().0,
                r,
                dc,
                "poly_cutoff",
            );

            let (_, da) = agnesi_transform(r, 14, 8)?;
            check_scalar_fd(|x| agnesi_transform(x, 14, 8).unwrap().0, r, da, "agnesi");

            let (_, slopes) = radial_embedding_and_slopes(r, 14, 8, 6.0, 10, 5, true)?;
            for (k, &s) in slopes.iter().enumerate() {
                check_scalar_fd(
                    |x| {
                        radial_embedding_and_slopes(x, 14, 8, 6.0, 10, 5, true)
                            .unwrap()
                            .0[k]
                    },
                    r,
                    s,
                    &format!("bessel_agnesi[{k}]"),
                );
            }
        }

        // Cutoff at and beyond 6.0 Å is identically zero with zero derivative.
        for r in [6.0, 6.5] {
            assert_eq!(polynomial_cutoff(r, 6.0, 5)?, (0.0, 0.0));
            let (feats, slopes) = radial_embedding_and_slopes(r, 14, 8, 6.0, 10, 5, true)?;
            assert!(feats.iter().all(|&v| v == 0.0));
            assert!(slopes.iter().all(|&v| v == 0.0));
        }

        // ZBL pair repulsion: active below r_cov(14) + r_cov(8) = 1.11 + 0.66 = 1.77 Å,
        // strictly repulsive (dE/dr < 0), and zero at/above r_cut.
        for r in [0.8, 1.25, 1.6] {
            let (val, dz) = zbl_edge_energy(r, 14, 8, 5)?;
            assert!(
                val > 0.0 && dz < 0.0,
                "ZBL must be positive and repulsive at r={r}"
            );
            check_scalar_fd(|x| zbl_edge_energy(x, 14, 8, 5).unwrap().0, r, dz, "zbl");
        }
        assert_eq!(zbl_edge_energy(1.77, 14, 8, 5)?, (0.0, 0.0));
        assert_eq!(zbl_edge_energy(2.5, 14, 8, 5)?, (0.0, 0.0));
        Ok(())
    }

    #[test]
    fn radial_mlp_and_density_vjp_and_jvp_agree() -> Result<()> {
        let num_edges = 2;
        let in_dim = 10;
        let hidden = 8;
        let out_dim = 12;
        let make_w = |n: usize, seed: f64| -> Vec<f64> {
            (0..n)
                .map(|i| ((i as f64 + 1.0) * 0.23 + seed).sin() * 0.4)
                .collect()
        };
        let w0 = make_w(in_dim * hidden, 0.1);
        let w1 = make_w(hidden * hidden, 0.2);
        let w2 = make_w(hidden * hidden, 0.3);
        let w3 = make_w(hidden * out_dim, 0.4);
        let wd = make_w(in_dim, 0.5);
        let mlp = RadialMlpWeights {
            in_dim,
            hidden_dim: hidden,
            out_dim,
            w0: &w0,
            w1: &w1,
            w2: &w2,
            w3: &w3,
        };

        let rs = [1.4, 2.3];
        let pairs = [(14u32, 8u32), (8u32, 14u32)];
        let receivers = [1usize, 0usize];
        let mut feats = Vec::new();
        let mut slopes = Vec::new();
        for (e, &r) in rs.iter().enumerate() {
            let (f, s) =
                radial_embedding_and_slopes(r, pairs[e].0, pairs[e].1, 6.0, in_dim, 5, true)?;
            feats.extend(f);
            slopes.extend(s);
        }

        let saved = radial_mlp_forward(&mlp, &feats, num_edges);
        let dw_dr = radial_mlp_jvp_slopes(&mlp, &saved, &slopes, num_edges);
        let (rho, raw_z) = density_forward(&feats, in_dim, &wd, &receivers, 2);
        let drho_dr = density_edge_slopes(&slopes, in_dim, &wd, &raw_z);

        let bar_w = make_w(num_edges * out_dim, 1.1);
        let bar_rho = [0.7, -0.4];
        let mut bar_feats = vec![0.0; num_edges * in_dim];
        radial_mlp_vjp(&mlp, &saved, &bar_w, num_edges, &mut bar_feats);
        density_vjp(in_dim, &wd, &receivers, &raw_z, &bar_rho, &mut bar_feats);

        // Compare two routes for bar_r:
        // (1) reverse-mode bar_feats . dphi/dr
        // (2) direct forward-mode bar_W . (dW/dr) + bar_rho[dst] * (drho/dr)
        // (3) central finite difference w.r.t. r[e]
        for e in 0..num_edges {
            let bar_r_vjp: f64 = bar_feats[e * in_dim..(e + 1) * in_dim]
                .iter()
                .zip(&slopes[e * in_dim..(e + 1) * in_dim])
                .map(|(&g, &s)| g * s)
                .sum();
            let bar_r_direct: f64 = bar_w[e * out_dim..(e + 1) * out_dim]
                .iter()
                .zip(&dw_dr[e * out_dim..(e + 1) * out_dim])
                .map(|(&g, &s)| g * s)
                .sum::<f64>()
                + bar_rho[receivers[e]] * drho_dr[e];
            assert!(
                (bar_r_vjp - bar_r_direct).abs() < 1e-12,
                "edge {e}: vjp={bar_r_vjp} vs direct={bar_r_direct}"
            );

            let eval = |r_e: f64| {
                let mut f_all = feats.clone();
                let (f_e, _) =
                    radial_embedding_and_slopes(r_e, pairs[e].0, pairs[e].1, 6.0, in_dim, 5, true)
                        .unwrap();
                f_all[e * in_dim..(e + 1) * in_dim].copy_from_slice(&f_e);
                let s = radial_mlp_forward(&mlp, &f_all, num_edges);
                let (r_node, _) = density_forward(&f_all, in_dim, &wd, &receivers, 2);
                let lw: f64 = s.weights.iter().zip(&bar_w).map(|(&a, &b)| a * b).sum();
                let lr: f64 = r_node.iter().zip(&bar_rho).map(|(&a, &b)| a * b).sum();
                lw + lr
            };
            check_scalar_fd(eval, rs[e], bar_r_vjp, &format!("mlp+density[{e}]"));
        }
        assert!(rho[0] > 0.0 && rho[1] > 0.0);
        Ok(())
    }
}
