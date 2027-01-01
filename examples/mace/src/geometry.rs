//! Periodic geometry, directed neighbor construction, and component-normalized
//! real spherical harmonics through l = 3 (with explicit derivatives).

use crate::Result;

pub(crate) type Vec3 = [f64; 3];
pub(crate) type Edge = (usize, usize, [i32; 3]);

/// Near-zero distance clamp matching `e3nn-core` / `llmlip.rs` (`1929f8ab`).
pub(crate) const DISTANCE_EPS: f64 = 1.0e-12;

/// Number of spherical-harmonic components for `l_max = 3`: `(3 + 1)^2 = 16`.
pub(crate) const SH_DIM_L3: usize = 16;

pub(crate) fn dot(a: Vec3, b: Vec3) -> f64 {
    a.into_iter().zip(b).map(|(a, b)| a * b).sum()
}

pub(crate) struct Geometry {
    pub(crate) r: f64,
    pub(crate) unit: Vec3,
}

impl Geometry {
    pub(crate) fn new(
        positions: &[Vec3],
        cell: &[Vec3; 3],
        (src, dst, image): Edge,
    ) -> Result<Self> {
        let d = edge_displacement(positions[src], positions[dst], cell, image);
        let r = dot(d, d).sqrt();
        if !r.is_finite() || r <= DISTANCE_EPS {
            return Err(format!("invalid distance on edge {src}->{dst}, image {image:?}").into());
        }
        Ok(Self {
            r,
            unit: d.map(|x| x / r),
        })
    }

    // J(d/|d|)^T g = (g - u(u·g))/|d|.
    pub(crate) fn reverse(&self, gr: f64, gu: Vec3) -> Vec3 {
        let parallel = dot(self.unit, gu);
        std::array::from_fn(|k| self.unit[k] * gr + (gu[k] - self.unit[k] * parallel) / self.r)
    }
}

/// Directed edge geometry for the production MACE-MP-0b3 route.
#[derive(Clone, Debug)]
pub(crate) struct DirectedEdge {
    pub(crate) src: usize,
    pub(crate) dst: usize,
    pub(crate) shift: [i32; 3],
    pub(crate) vector: Vec3,
    pub(crate) distance: f64,
    pub(crate) unit: Vec3,
}

/// Compute `d = r_dst + shift * cell - r_src` (row-vector lattice convention).
pub(crate) fn edge_displacement(
    pos_src: Vec3,
    pos_dst: Vec3,
    cell: &[Vec3; 3],
    shift: [i32; 3],
) -> Vec3 {
    std::array::from_fn(|k| pos_dst[k] - pos_src[k] + dot(shift.map(f64::from), cell.map(|a| a[k])))
}

/// Evaluate a fixed list of directed edges against current positions and cell.
///
/// Rejects exact coincident points (`distance == 0` or non-finite), and clamps
/// `unit = d / max(distance, DISTANCE_EPS)` per `e3nn-core/src/radial.rs`.
pub(crate) fn evaluate_fixed_edges(
    positions: &[Vec3],
    cell: &[Vec3; 3],
    edges: &[Edge],
) -> Result<Vec<DirectedEdge>> {
    let n = positions.len();
    let mut out = Vec::with_capacity(edges.len());
    for &(src, dst, shift) in edges {
        if src >= n || dst >= n {
            return Err(format!("edge endpoint out of range: {src}->{dst} for {n} atoms").into());
        }
        let vector = edge_displacement(positions[src], positions[dst], cell, shift);
        let distance = dot(vector, vector).sqrt();
        if !distance.is_finite() || distance == 0.0 {
            return Err(format!(
                "coincident or nonfinite edge distance on {src}->{dst}, image {shift:?}"
            )
            .into());
        }
        let denom = distance.max(DISTANCE_EPS);
        out.push(DirectedEdge {
            src,
            dst,
            shift,
            vector,
            distance,
            unit: vector.map(|x| x / denom),
        });
    }
    Ok(out)
}

fn invert_cell(cell: &[Vec3; 3]) -> Option<[[f64; 3]; 3]> {
    let [a, b, c] = *cell;
    let c00 = b[1] * c[2] - b[2] * c[1];
    let c01 = -(b[0] * c[2] - b[2] * c[0]);
    let c02 = b[0] * c[1] - b[1] * c[0];
    let det = a[0] * c00 + a[1] * c01 + a[2] * c02;
    if !det.is_finite() || det.abs() <= 1.0e-12 {
        return None;
    }
    let inv_det = 1.0 / det;
    let c10 = -(a[1] * c[2] - a[2] * c[1]);
    let c11 = a[0] * c[2] - a[2] * c[0];
    let c12 = -(a[0] * c[1] - a[1] * c[0]);
    let c20 = a[1] * b[2] - a[2] * b[1];
    let c21 = -(a[0] * b[2] - a[2] * b[0]);
    let c22 = a[0] * b[1] - a[1] * b[0];
    // Transpose of cofactor matrix divided by det: cell * inv = I (row-vector convention:
    // frac = cart * inv).
    Some([
        [c00 * inv_det, c10 * inv_det, c20 * inv_det],
        [c01 * inv_det, c11 * inv_det, c21 * inv_det],
        [c02 * inv_det, c12 * inv_det, c22 * inv_det],
    ])
}

fn cart_to_frac(inv: &[[f64; 3]; 3], v: Vec3) -> Vec3 {
    std::array::from_fn(|j| v[0] * inv[0][j] + v[1] * inv[1][j] + v[2] * inv[2][j])
}

/// Build the canonical multi-image directed neighbor list (`distance < cutoff`).
///
/// Matches `llmlip.rs@1929f8ab` (`all_pairs_multi_image_neighbor_list`):
/// - Periodic image `[sa, sb, sc]` is part of edge identity.
/// - Excludes the zero-shift self-edge `(i, i, [0, 0, 0])`.
/// - Retains valid nonzero periodic self-images `(i, i, shift != 0)`.
/// - Preserves isolated nodes (atoms with zero edges).
/// - Rejects coincident points (`distance == 0`) with a contextual error.
/// - Sorts deterministically by `(src, shift[0], shift[1], shift[2], dst)`.
pub(crate) fn build_directed_edges(
    positions: &[Vec3],
    cell: &[Vec3; 3],
    pbc: [bool; 3],
    cutoff: f64,
) -> Result<Vec<DirectedEdge>> {
    if !cutoff.is_finite() || cutoff <= 0.0 {
        return Err(format!("cutoff must be positive and finite, got {cutoff}").into());
    }
    if positions.iter().flatten().any(|v| !v.is_finite()) {
        return Err("positions contain nonfinite values".into());
    }
    if cell.iter().flatten().any(|v| !v.is_finite()) {
        return Err("cell contains nonfinite values".into());
    }
    if positions.is_empty() {
        return Ok(Vec::new());
    }

    let max_shifts = if pbc.iter().any(|&p| p) {
        let inv = invert_cell(cell)
            .ok_or("periodic boundary conditions require a non-singular 3x3 cell")?;
        let mut min_frac = [f64::INFINITY; 3];
        let mut max_frac = [f64::NEG_INFINITY; 3];
        for &pos in positions {
            let f = cart_to_frac(&inv, pos);
            for axis in 0..3 {
                min_frac[axis] = min_frac[axis].min(f[axis]);
                max_frac[axis] = max_frac[axis].max(f[axis]);
            }
        }
        let mut bounds = [0_i32; 3];
        for axis in 0..3 {
            if pbc[axis] {
                let recip_norm =
                    (inv[0][axis].powi(2) + inv[1][axis].powi(2) + inv[2][axis].powi(2)).sqrt();
                let span = max_frac[axis] - min_frac[axis];
                let bound = (span + cutoff * recip_norm).ceil();
                if !bound.is_finite() || bound > 1024.0 {
                    return Err(format!(
                        "periodic image shift bound {bound} on axis {axis} is invalid or too large"
                    )
                    .into());
                }
                bounds[axis] = bound.max(0.0) as i32;
            }
        }
        bounds
    } else {
        [0, 0, 0]
    };

    let cutoff2 = cutoff * cutoff;
    let mut edges = Vec::new();
    for (src, &pos_src) in positions.iter().enumerate() {
        for sa in -max_shifts[0]..=max_shifts[0] {
            for sb in -max_shifts[1]..=max_shifts[1] {
                for sc in -max_shifts[2]..=max_shifts[2] {
                    let shift = [sa, sb, sc];
                    let shift_cart: Vec3 = if shift == [0, 0, 0] {
                        [0.0; 3]
                    } else {
                        std::array::from_fn(|k| dot(shift.map(f64::from), cell.map(|a| a[k])))
                    };
                    for (dst, &pos_dst) in positions.iter().enumerate() {
                        if shift == [0, 0, 0] && src == dst {
                            continue;
                        }
                        let vector: Vec3 =
                            std::array::from_fn(|k| pos_dst[k] + shift_cart[k] - pos_src[k]);
                        let dist2 = dot(vector, vector);
                        if dist2 < cutoff2 {
                            let distance = dist2.sqrt();
                            if !distance.is_finite() || distance == 0.0 {
                                return Err(format!(
                                    "coincident atoms on edge {src}->{dst}, image {shift:?}"
                                )
                                .into());
                            }
                            let denom = distance.max(DISTANCE_EPS);
                            edges.push(DirectedEdge {
                                src,
                                dst,
                                shift,
                                vector,
                                distance,
                                unit: vector.map(|x| x / denom),
                            });
                        }
                    }
                }
            }
        }
    }

    edges.sort_unstable_by_key(|e| (e.src, e.shift[0], e.shift[1], e.shift[2], e.dst));
    Ok(edges)
}

#[derive(Clone, Copy)]
struct ShTerm {
    output: usize,
    coeff: f64,
    x_pow: u8,
    y_pow: u8,
    z_pow: u8,
}

// Component-normalized real spherical harmonics through l = 3 (16 components, 28 monomials),
// pinned to `e3nn-core-rs@4ce6ae45` (`crates/e3nn-core/src/sh.rs`, e3nn convention
// `normalization="component"`, `normalize=true`).
const SH_L3_TERMS: [ShTerm; 28] = [
    // l = 0 (output 0)
    ShTerm {
        output: 0,
        coeff: 1.0,
        x_pow: 0,
        y_pow: 0,
        z_pow: 0,
    },
    // l = 1 (outputs 1..=3)
    ShTerm {
        output: 1,
        coeff: 1.732_050_807_568_876_5,
        x_pow: 1,
        y_pow: 0,
        z_pow: 0,
    },
    ShTerm {
        output: 2,
        coeff: 1.732_050_807_568_877,
        x_pow: 0,
        y_pow: 1,
        z_pow: 0,
    },
    ShTerm {
        output: 3,
        coeff: 1.732_050_807_568_876_5,
        x_pow: 0,
        y_pow: 0,
        z_pow: 1,
    },
    // l = 2 (outputs 4..=8)
    ShTerm {
        output: 4,
        coeff: 3.872_983_346_207_422_4,
        x_pow: 1,
        y_pow: 0,
        z_pow: 1,
    },
    ShTerm {
        output: 5,
        coeff: 3.872_983_346_207_419,
        x_pow: 1,
        y_pow: 1,
        z_pow: 0,
    },
    ShTerm {
        output: 6,
        coeff: -1.118_033_988_749_894_5,
        x_pow: 2,
        y_pow: 0,
        z_pow: 0,
    },
    ShTerm {
        output: 6,
        coeff: 2.236_067_977_499_789,
        x_pow: 0,
        y_pow: 2,
        z_pow: 0,
    },
    ShTerm {
        output: 6,
        coeff: -1.118_033_988_749_895,
        x_pow: 0,
        y_pow: 0,
        z_pow: 2,
    },
    ShTerm {
        output: 7,
        coeff: 3.872_983_346_207_416_6,
        x_pow: 0,
        y_pow: 1,
        z_pow: 1,
    },
    ShTerm {
        output: 8,
        coeff: -1.936_491_673_103_708_5,
        x_pow: 2,
        y_pow: 0,
        z_pow: 0,
    },
    ShTerm {
        output: 8,
        coeff: 1.936_491_673_103_707_8,
        x_pow: 0,
        y_pow: 0,
        z_pow: 2,
    },
    // l = 3 (outputs 9..=15)
    ShTerm {
        output: 9,
        coeff: -2.091_650_066_335_189_4,
        x_pow: 3,
        y_pow: 0,
        z_pow: 0,
    },
    ShTerm {
        output: 9,
        coeff: 6.274_950_199_005_567,
        x_pow: 1,
        y_pow: 0,
        z_pow: 2,
    },
    ShTerm {
        output: 10,
        coeff: 10.246_950_765_959_598,
        x_pow: 1,
        y_pow: 1,
        z_pow: 1,
    },
    ShTerm {
        output: 11,
        coeff: -1.620_185_174_601_965_8,
        x_pow: 3,
        y_pow: 0,
        z_pow: 0,
    },
    ShTerm {
        output: 11,
        coeff: 6.480_740_698_407_86,
        x_pow: 1,
        y_pow: 2,
        z_pow: 0,
    },
    ShTerm {
        output: 11,
        coeff: -1.620_185_174_601_965,
        x_pow: 1,
        y_pow: 0,
        z_pow: 2,
    },
    ShTerm {
        output: 12,
        coeff: -3.968_626_966_596_884_7,
        x_pow: 2,
        y_pow: 1,
        z_pow: 0,
    },
    ShTerm {
        output: 12,
        coeff: 2.645_751_311_064_59,
        x_pow: 0,
        y_pow: 3,
        z_pow: 0,
    },
    ShTerm {
        output: 12,
        coeff: -3.968_626_966_596_887_4,
        x_pow: 0,
        y_pow: 1,
        z_pow: 2,
    },
    ShTerm {
        output: 13,
        coeff: -1.620_185_174_601_965_8,
        x_pow: 2,
        y_pow: 0,
        z_pow: 1,
    },
    ShTerm {
        output: 13,
        coeff: 6.480_740_698_407_861,
        x_pow: 0,
        y_pow: 2,
        z_pow: 1,
    },
    ShTerm {
        output: 13,
        coeff: -1.620_185_174_601_964_6,
        x_pow: 0,
        y_pow: 0,
        z_pow: 3,
    },
    ShTerm {
        output: 14,
        coeff: -5.123_475_382_979_797,
        x_pow: 2,
        y_pow: 1,
        z_pow: 0,
    },
    ShTerm {
        output: 14,
        coeff: 5.123_475_382_979_8,
        x_pow: 0,
        y_pow: 1,
        z_pow: 2,
    },
    ShTerm {
        output: 15,
        coeff: -6.274_950_199_005_564_5,
        x_pow: 2,
        y_pow: 0,
        z_pow: 1,
    },
    ShTerm {
        output: 15,
        coeff: 2.091_650_066_335_187,
        x_pow: 0,
        y_pow: 0,
        z_pow: 3,
    },
];

#[inline]
fn pow_table(v: f64) -> [f64; 4] {
    let v2 = v * v;
    [1.0, v, v2, v2 * v]
}

/// Forward component-normalized real spherical harmonics through `l = 3`.
/// Normalizes `d` using `denom = |d|.max(DISTANCE_EPS)`.
pub(crate) fn sh_forward_l3(d: Vec3) -> [f64; SH_DIM_L3] {
    let dist = dot(d, d).sqrt();
    let denom = dist.max(DISTANCE_EPS);
    let u = d.map(|x| x / denom);
    let px = pow_table(u[0]);
    let py = pow_table(u[1]);
    let pz = pow_table(u[2]);
    let mut out = [0.0; SH_DIM_L3];
    for t in SH_L3_TERMS {
        out[t.output] +=
            t.coeff * px[t.x_pow as usize] * py[t.y_pow as usize] * pz[t.z_pow as usize];
    }
    out
}

/// Explicit VJP of `sh_forward_l3` with respect to the raw edge vector `d`.
///
/// Differentiates the `u = d / max(|d|, DISTANCE_EPS)` normalization exactly once,
/// matching `e3nn-core-rs@4ce6ae45` (`vjp_edge_vector`).
pub(crate) fn sh_vjp_l3(d: Vec3, bar_y: &[f64; SH_DIM_L3]) -> Vec3 {
    let dist = dot(d, d).sqrt();
    let denom = dist.max(DISTANCE_EPS);
    let u = d.map(|x| x / denom);
    let px = pow_table(u[0]);
    let py = pow_table(u[1]);
    let pz = pow_table(u[2]);
    let mut grad_u = [0.0; 3];
    for t in SH_L3_TERMS {
        let b = bar_y[t.output];
        if t.x_pow > 0 {
            grad_u[0] += b
                * t.coeff
                * f64::from(t.x_pow)
                * px[(t.x_pow - 1) as usize]
                * py[t.y_pow as usize]
                * pz[t.z_pow as usize];
        }
        if t.y_pow > 0 {
            grad_u[1] += b
                * t.coeff
                * f64::from(t.y_pow)
                * px[t.x_pow as usize]
                * py[(t.y_pow - 1) as usize]
                * pz[t.z_pow as usize];
        }
        if t.z_pow > 0 {
            grad_u[2] += b
                * t.coeff
                * f64::from(t.z_pow)
                * px[t.x_pow as usize]
                * py[t.y_pow as usize]
                * pz[(t.z_pow - 1) as usize];
        }
    }
    if dist <= DISTANCE_EPS {
        grad_u.map(|g| g / DISTANCE_EPS)
    } else {
        let proj = dot(u, grad_u);
        std::array::from_fn(|k| (grad_u[k] - u[k] * proj) / dist)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sh_l3_addition_theorem_and_vjp_fd() {
        let vectors = [
            [1.3, -0.7, 2.1],
            [-0.4, 1.9, -0.2],
            [0.0, 0.0, 1.5],
            [2.0, 0.0, 0.0],
        ];
        let bar_y: [f64; SH_DIM_L3] = std::array::from_fn(|i| ((i as f64) * 0.37 - 1.2).sin());

        for d in vectors {
            let y = sh_forward_l3(d);
            // Addition theorem for component-normalized real SH: sum_{m=-l}^l Y_{lm}(u)^2 == 2l + 1.
            let ranges = [(0..1, 1.0), (1..4, 3.0), (4..9, 5.0), (9..16, 7.0)];
            for (range, expected) in ranges {
                let sum_sq: f64 = y[range].iter().map(|v| v * v).sum();
                assert!(
                    (sum_sq - expected).abs() < 1e-12,
                    "d={d:?}: sum_sq={sum_sq} vs {expected}"
                );
            }

            let grad = sh_vjp_l3(d, &bar_y);
            // Tangential derivative: d . grad == 0 because Y(d/|d|) is scale-invariant.
            assert!(dot(d, grad).abs() < 1e-11);

            for axis in 0..3 {
                let close = [1e-4, 1e-5, 1e-6].map(|h| {
                    let mut dp = d;
                    dp[axis] += h;
                    let yp = sh_forward_l3(dp);
                    let mut dm = d;
                    dm[axis] -= h;
                    let ym = sh_forward_l3(dm);
                    let fd: f64 = yp
                        .iter()
                        .zip(ym.iter())
                        .zip(bar_y.iter())
                        .map(|((&p, &m), &b)| b * (p - m) / (2.0 * h))
                        .sum();
                    (fd - grad[axis]).abs() < 1e-7 * (1.0 + fd.abs())
                });
                assert!(close[1] && (close[0] || close[2]), "d={d:?}, axis={axis}");
            }
        }
    }

    #[test]
    fn sh_l3_near_zero_clamp_vjp_matches_fd() {
        let d = [3e-13, -4e-13, 2e-13]; // |d| < DISTANCE_EPS
        let bar_y: [f64; SH_DIM_L3] = std::array::from_fn(|i| 0.25 * (i as f64 - 7.0));
        let grad = sh_vjp_l3(d, &bar_y);
        let h = 1e-16;
        for axis in 0..3 {
            let mut dp = d;
            dp[axis] += h;
            let mut dm = d;
            dm[axis] -= h;
            let fd: f64 = sh_forward_l3(dp)
                .iter()
                .zip(sh_forward_l3(dm))
                .zip(bar_y)
                .map(|((&p, m), b)| b * (p - m) / (2.0 * h))
                .sum();
            assert!(
                (fd - grad[axis]).abs() < 1e-5 * (1.0 + fd.abs()),
                "axis={axis}: fd={fd} vs grad={}",
                grad[axis]
            );
        }
    }

    #[test]
    fn periodic_neighbor_list_images_self_isolated_and_coincident() -> Result<()> {
        // Small cell along x (a = 3.5 < 6.0) forces multi-image edges including self-images!
        let positions = [[0.0, 0.0, 0.0], [1.2, 0.5, 0.0], [0.0, 10.0, 10.0]];
        let cell = [[3.5, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 20.0]];
        let edges = build_directed_edges(&positions, &cell, [true, false, false], 6.0)?;

        // Zero-shift self-edges must be excluded.
        assert!(!edges.iter().any(|e| e.src == e.dst && e.shift == [0, 0, 0]));
        // Nonzero periodic self-image (0 -> 0, [±1, 0, 0], distance 3.5 < 6.0) must be retained.
        assert!(edges
            .iter()
            .any(|e| e.src == 0 && e.dst == 0 && e.shift == [1, 0, 0]));
        assert!(edges
            .iter()
            .any(|e| e.src == 0 && e.dst == 0 && e.shift == [-1, 0, 0]));
        // Duplicate periodic images of pair (0, 1) must both appear.
        assert!(edges
            .iter()
            .any(|e| e.src == 0 && e.dst == 1 && e.shift == [0, 0, 0]));
        assert!(edges
            .iter()
            .any(|e| e.src == 0 && e.dst == 1 && e.shift == [-1, 0, 0]));
        // Non-periodic axes must have zero shift.
        assert!(edges.iter().all(|e| e.shift[1] == 0 && e.shift[2] == 0));
        // Atom 2 is isolated from atoms 0 and 1, though it has its own periodic self-image at 3.5 Å.
        assert!(!edges
            .iter()
            .any(|e| (e.src == 2 && e.dst != 2) || (e.dst == 2 && e.src != 2)));

        // Truly isolated node with non-PBC.
        let non_pbc = build_directed_edges(&positions, &cell, [false, false, false], 6.0)?;
        assert_eq!(non_pbc.len(), 2);
        assert!(!non_pbc.iter().any(|e| e.src == 2 || e.dst == 2));

        // Coincident atoms rejected.
        let dup = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
        assert!(build_directed_edges(&dup, &cell, [false, false, false], 6.0).is_err());

        // Singular cell under PBC rejected.
        let singular = [[0.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 20.0]];
        assert!(build_directed_edges(&positions, &singular, [true, false, false], 6.0).is_err());
        Ok(())
    }
}
