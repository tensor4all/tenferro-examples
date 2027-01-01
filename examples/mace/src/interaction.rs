//! Interaction-layer primitives for both the generated smoke fixture and the
//! production `mace-mp0b-runtime-plan-v1` architecture.

use num_traits::Float;
use strided_multilinear::SegPolyElem;

use crate::geometry::{Edge, Geometry, SH_DIM_L3};
use crate::product::Product;
use crate::radial::{cast_f64, Radial};
use crate::Result;

// --- Synthetic smoke fixture interaction ---

pub(crate) struct Interaction<T> {
    pub(crate) output: Vec<T>,
    density: Vec<T>,
    scalar: Vec<T>,
    vector: Vec<[T; 3]>,
    selected: Vec<T>,
    radial: Vec<Radial>,
}

fn dot<T: Float>(a: [T; 3], b: [T; 3]) -> T {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub(crate) struct Layer<'a, T> {
    pub(crate) product: &'a Product<T>,
    pub(crate) selector: &'a [T],
    pub(crate) edges: &'a [Edge],
    pub(crate) geo: &'a [Geometry],
    pub(crate) radial: [f64; 3],
    pub(crate) angular: T,
    pub(crate) residual: T,
}

impl<T: Float + SegPolyElem> Layer<'_, T> {
    pub(crate) fn forward(&self, input: &[T], scratch: &mut [T]) -> Result<Interaction<T>> {
        let n = input.len();
        let z = T::zero();
        let cast = T::from_coefficient;
        let mut s = Interaction {
            output: vec![z; n],
            density: vec![T::one(); n],
            scalar: vec![z; n],
            vector: vec![[z; 3]; n],
            selected: vec![z; n],
            radial: self
                .geo
                .iter()
                .map(|g| Radial::at(g.r, self.radial))
                .collect(),
        };
        for ((&(src, dst, _), g), r) in self.edges.iter().zip(self.geo).zip(&s.radial) {
            let m = input[src] * cast(r.w);
            s.density[dst] = s.density[dst] + cast(r.rho);
            s.scalar[dst] = s.scalar[dst] + m;
            for (v, u) in s.vector[dst].iter_mut().zip(g.unit) {
                *v = *v + m * cast(u);
            }
        }
        for (i, &select) in self.selector.iter().enumerate() {
            let (a, v, rho) = (s.scalar[i], s.vector[i], s.density[i]);
            s.selected[i] = select * (a / rho + self.angular * dot(v, v) / (rho * rho));
        }
        self.product
            .replay(&s.selected, None, &mut s.output, scratch)?;
        for (h, &x) in s.output.iter_mut().zip(input) {
            *h = *h + self.residual * x;
        }
        Ok(s)
    }

    pub(crate) fn reverse(
        &self,
        saved: &Interaction<T>,
        input: &[T],
        seed: &[T],
        edge_grad: &mut [(T, [T; 3])],
        scratch: &mut [T],
    ) -> Result<Vec<T>> {
        let cast = T::from_coefficient;
        let mut selected_bar = vec![T::zero(); input.len()];
        self.product
            .replay(&saved.selected, Some(seed), &mut selected_bar, scratch)?;
        let mut x_bar: Vec<_> = seed.iter().map(|&s| self.residual * s).collect();
        for (i, &(src, dst, _)) in self.edges.iter().enumerate() {
            let rho = saved.density[dst];
            let v = saved.vector[dst];
            let b = selected_bar[dst] * self.selector[dst] / rho;
            let v_bar = v.map(|x| cast(2.) * self.angular * b * x / rho);
            let rho_bar = -(b * saved.scalar[dst] + dot(v_bar, v)) / rho;
            let m_bar = b + dot(v_bar, self.geo[i].unit.map(cast));
            let r = &saved.radial[i];
            x_bar[src] = x_bar[src] + m_bar * cast(r.w);
            edge_grad[i].0 =
                edge_grad[i].0 + m_bar * input[src] * cast(r.dw) + rho_bar * cast(r.drho);
            for (u_bar, v_bar) in edge_grad[i].1.iter_mut().zip(v_bar) {
                *u_bar = *u_bar + v_bar * input[src] * cast(r.w);
            }
        }
        Ok(x_bar)
    }
}

// --- Production MACE-MP-0b3 interaction kernels ---

#[derive(Clone, Copy, Debug)]
pub(crate) struct IrrepSegment {
    pub(crate) start: usize,
    pub(crate) dim: usize,
}

/// Parse an e3nn irreps string such as `"128x0e+128x1o"` into its expanded segments.
pub(crate) fn parse_irreps_segments(spec: &str) -> Result<(Vec<IrrepSegment>, usize)> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Err("empty irreps string".into());
    }
    let mut segments = Vec::new();
    let mut offset = 0usize;
    for part in trimmed.split('+') {
        let part = part.trim();
        let (mul_str, irrep_str) = part
            .split_once('x')
            .ok_or_else(|| format!("invalid irreps term {part:?}"))?;
        let mul: usize = mul_str
            .parse()
            .map_err(|_| format!("invalid irreps multiplicity in {part:?}"))?;
        let parity = irrep_str
            .chars()
            .last()
            .ok_or_else(|| format!("missing parity in {part:?}"))?;
        if parity != 'e' && parity != 'o' {
            return Err(format!("invalid parity {parity:?} in {part:?}").into());
        }
        let l: usize = irrep_str[..irrep_str.len() - 1]
            .parse()
            .map_err(|_| format!("invalid angular degree l in {part:?}"))?;
        let dim = 2 * l + 1;
        for _ in 0..mul {
            segments.push(IrrepSegment { start: offset, dim });
            offset = offset
                .checked_add(dim)
                .ok_or("irreps total dimension overflow")?;
        }
    }
    Ok((segments, offset))
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct CgEntry {
    pub(crate) i_m: usize,
    pub(crate) j_m: usize,
    pub(crate) k_m: usize,
    pub(crate) value: f64,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct ConvTpInstruction {
    pub(crate) in1_start: usize,
    pub(crate) in2_start: usize,
    pub(crate) out_start: usize,
    pub(crate) cg_offset: usize,
    pub(crate) cg_len: usize,
    pub(crate) weight_offset: usize,
    pub(crate) path_weight: f64,
}

/// Validated sparse Clebsch-Gordan tensor-product plan for message passing.
#[derive(Clone, Debug)]
pub(crate) struct ConvTpPlan {
    pub(crate) in1_dim: usize,
    pub(crate) in2_dim: usize,
    pub(crate) out_dim: usize,
    pub(crate) weight_numel: usize,
    pub(crate) instructions: Vec<ConvTpInstruction>,
    pub(crate) cg_entries: Vec<CgEntry>,
}

impl ConvTpPlan {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_raw(
        irreps_in1: &str,
        irreps_in2: &str,
        irreps_out: &str,
        weight_numel: usize,
        in1_seg: &[usize],
        in2_seg: &[usize],
        out_seg: &[usize],
        cg_offset: &[usize],
        cg_len: &[usize],
        weight_offset: &[usize],
        path_weight: &[f64],
        cg_i_m: &[usize],
        cg_j_m: &[usize],
        cg_k_m: &[usize],
        cg_value: &[f64],
    ) -> Result<Self> {
        let (seg1, in1_dim) = parse_irreps_segments(irreps_in1)?;
        let (seg2, in2_dim) = parse_irreps_segments(irreps_in2)?;
        let (seg_out, out_dim) = parse_irreps_segments(irreps_out)?;

        let n_inst = in1_seg.len();
        if in2_seg.len() != n_inst
            || out_seg.len() != n_inst
            || cg_offset.len() != n_inst
            || cg_len.len() != n_inst
            || weight_offset.len() != n_inst
            || path_weight.len() != n_inst
        {
            return Err("conv_tp instruction arrays have mismatched lengths".into());
        }
        let n_cg = cg_value.len();
        if cg_i_m.len() != n_cg || cg_j_m.len() != n_cg || cg_k_m.len() != n_cg {
            return Err("conv_tp CG arrays have mismatched lengths".into());
        }
        let mut cg_entries = Vec::with_capacity(n_cg);
        for idx in 0..n_cg {
            if !cg_value[idx].is_finite() {
                return Err(format!("nonfinite CG value at index {idx}").into());
            }
            cg_entries.push(CgEntry {
                i_m: cg_i_m[idx],
                j_m: cg_j_m[idx],
                k_m: cg_k_m[idx],
                value: cg_value[idx],
            });
        }

        let mut instructions = Vec::with_capacity(n_inst);
        for idx in 0..n_inst {
            let s1 = *seg1
                .get(in1_seg[idx])
                .ok_or_else(|| format!("conv_tp instruction {idx}: in1 segment out of bounds"))?;
            let s2 = *seg2
                .get(in2_seg[idx])
                .ok_or_else(|| format!("conv_tp instruction {idx}: in2 segment out of bounds"))?;
            let so = *seg_out
                .get(out_seg[idx])
                .ok_or_else(|| format!("conv_tp instruction {idx}: out segment out of bounds"))?;
            let wo = weight_offset[idx];
            if wo >= weight_numel {
                return Err(format!(
                    "conv_tp instruction {idx}: weight_offset {wo} >= weight_numel {weight_numel}"
                )
                .into());
            }
            let pw = path_weight[idx];
            if !pw.is_finite() {
                return Err(format!("conv_tp instruction {idx}: nonfinite path_weight").into());
            }
            let co = cg_offset[idx];
            let cl = cg_len[idx];
            let end = co
                .checked_add(cl)
                .filter(|&e| e <= n_cg)
                .ok_or_else(|| format!("conv_tp instruction {idx}: CG slice out of bounds"))?;
            for cg in &cg_entries[co..end] {
                if cg.i_m >= s1.dim || cg.j_m >= s2.dim || cg.k_m >= so.dim {
                    return Err(format!(
                        "conv_tp instruction {idx}: CG indices ({}, {}, {}) exceed dims ({}, {}, {})",
                        cg.i_m, cg.j_m, cg.k_m, s1.dim, s2.dim, so.dim
                    )
                    .into());
                }
            }
            instructions.push(ConvTpInstruction {
                in1_start: s1.start,
                in2_start: s2.start,
                out_start: so.start,
                cg_offset: co,
                cg_len: cl,
                weight_offset: wo,
                path_weight: pw,
            });
        }
        Ok(Self {
            in1_dim,
            in2_dim,
            out_dim,
            weight_numel,
            instructions,
            cg_entries,
        })
    }

    /// Gather sender features, apply sparse CG tensor product with radial weights and SH,
    /// apply output mask, and scatter-sum onto receiver nodes.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward<T: Float>(
        &self,
        linear_up: &[T],
        edge_attrs: &[T],
        tp_weights: &[T],
        output_mask: &[T],
        senders: &[usize],
        receivers: &[usize],
        scatter_out: &mut [T],
    ) {
        scatter_out.fill(T::zero());
        let mut msg = vec![T::zero(); self.out_dim];
        for (edge, (&src, &dst)) in senders.iter().zip(receivers).enumerate() {
            let x = &linear_up[src * self.in1_dim..(src + 1) * self.in1_dim];
            let y = &edge_attrs[edge * self.in2_dim..(edge + 1) * self.in2_dim];
            let w = &tp_weights[edge * self.weight_numel..(edge + 1) * self.weight_numel];
            msg.fill(T::zero());
            for inst in &self.instructions {
                let scale = cast_f64::<T>(inst.path_weight) * w[inst.weight_offset];
                for cg in &self.cg_entries[inst.cg_offset..inst.cg_offset + inst.cg_len] {
                    msg[inst.out_start + cg.k_m] = msg[inst.out_start + cg.k_m]
                        + scale
                            * cast_f64::<T>(cg.value)
                            * x[inst.in1_start + cg.i_m]
                            * y[inst.in2_start + cg.j_m];
                }
            }
            let acc = &mut scatter_out[dst * self.out_dim..(dst + 1) * self.out_dim];
            for ((a, &m), &mask) in acc.iter_mut().zip(&msg).zip(output_mask) {
                *a = *a + m * mask;
            }
        }
    }

    /// Explicit VJP accumulating `bar_linear_up`, `bar_edge_attrs`, and `bar_tp_weights`
    /// (the split `bar_W` route).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn vjp_split<T: Float>(
        &self,
        linear_up: &[T],
        edge_attrs: &[T],
        tp_weights: &[T],
        output_mask: &[T],
        senders: &[usize],
        receivers: &[usize],
        bar_scatter: &[T],
        bar_linear_up: &mut [T],
        bar_edge_attrs: &mut [T],
        bar_tp_weights: &mut [T],
    ) {
        let mut g_msg = vec![T::zero(); self.out_dim];
        for (edge, (&src, &dst)) in senders.iter().zip(receivers).enumerate() {
            let x = &linear_up[src * self.in1_dim..(src + 1) * self.in1_dim];
            let y = &edge_attrs[edge * self.in2_dim..(edge + 1) * self.in2_dim];
            let w = &tp_weights[edge * self.weight_numel..(edge + 1) * self.weight_numel];
            let bar_dst = &bar_scatter[dst * self.out_dim..(dst + 1) * self.out_dim];
            for ((gm, &bd), &mask) in g_msg.iter_mut().zip(bar_dst).zip(output_mask) {
                *gm = bd * mask;
            }
            let bx = &mut bar_linear_up[src * self.in1_dim..(src + 1) * self.in1_dim];
            let by = &mut bar_edge_attrs[edge * self.in2_dim..(edge + 1) * self.in2_dim];
            let bw = &mut bar_tp_weights[edge * self.weight_numel..(edge + 1) * self.weight_numel];
            for inst in &self.instructions {
                let pw: T = cast_f64(inst.path_weight);
                let scale = pw * w[inst.weight_offset];
                let mut w_acc = T::zero();
                for cg in &self.cg_entries[inst.cg_offset..inst.cg_offset + inst.cg_len] {
                    let c: T = cast_f64(cg.value);
                    let gm = g_msg[inst.out_start + cg.k_m];
                    let xv = x[inst.in1_start + cg.i_m];
                    let yv = y[inst.in2_start + cg.j_m];
                    bx[inst.in1_start + cg.i_m] = bx[inst.in1_start + cg.i_m] + scale * c * yv * gm;
                    by[inst.in2_start + cg.j_m] = by[inst.in2_start + cg.j_m] + scale * c * xv * gm;
                    w_acc = w_acc + c * xv * yv * gm;
                }
                bw[inst.weight_offset] = bw[inst.weight_offset] + pw * w_acc;
            }
        }
    }

    /// Explicit VJP accumulating `bar_r` directly using analytic `dw_dr` slopes without
    /// materializing `bar_tp_weights` (the direct `bar_r` route from issue #50).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn vjp_direct_bar_r<T: Float>(
        &self,
        linear_up: &[T],
        edge_attrs: &[T],
        tp_weights: &[T],
        dw_dr: &[T],
        output_mask: &[T],
        senders: &[usize],
        receivers: &[usize],
        bar_scatter: &[T],
        bar_linear_up: &mut [T],
        bar_edge_attrs: &mut [T],
        bar_r: &mut [f64],
    ) {
        let mut g_msg = vec![T::zero(); self.out_dim];
        for (edge, (&src, &dst)) in senders.iter().zip(receivers).enumerate() {
            let x = &linear_up[src * self.in1_dim..(src + 1) * self.in1_dim];
            let y = &edge_attrs[edge * self.in2_dim..(edge + 1) * self.in2_dim];
            let w = &tp_weights[edge * self.weight_numel..(edge + 1) * self.weight_numel];
            let dw = &dw_dr[edge * self.weight_numel..(edge + 1) * self.weight_numel];
            let bar_dst = &bar_scatter[dst * self.out_dim..(dst + 1) * self.out_dim];
            for ((gm, &bd), &mask) in g_msg.iter_mut().zip(bar_dst).zip(output_mask) {
                *gm = bd * mask;
            }
            let bx = &mut bar_linear_up[src * self.in1_dim..(src + 1) * self.in1_dim];
            let by = &mut bar_edge_attrs[edge * self.in2_dim..(edge + 1) * self.in2_dim];
            let mut r_acc = T::zero();
            for inst in &self.instructions {
                let pw: T = cast_f64(inst.path_weight);
                let scale = pw * w[inst.weight_offset];
                let mut w_acc = T::zero();
                for cg in &self.cg_entries[inst.cg_offset..inst.cg_offset + inst.cg_len] {
                    let c: T = cast_f64(cg.value);
                    let gm = g_msg[inst.out_start + cg.k_m];
                    let xv = x[inst.in1_start + cg.i_m];
                    let yv = y[inst.in2_start + cg.j_m];
                    bx[inst.in1_start + cg.i_m] = bx[inst.in1_start + cg.i_m] + scale * c * yv * gm;
                    by[inst.in2_start + cg.j_m] = by[inst.in2_start + cg.j_m] + scale * c * xv * gm;
                    w_acc = w_acc + c * xv * yv * gm;
                }
                r_acc = r_acc + pw * w_acc * dw[inst.weight_offset];
            }
            bar_r[edge] += r_acc.to_f64().unwrap_or(f64::NAN);
        }
    }
}

/// Masked row-wise linear map on the leading `in_features` entries of each row (`input_row_len >= in_features`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn masked_linear<T: Float>(
    input: &[T],
    input_row_len: usize,
    in_features: usize,
    out_features: usize,
    weight: &[T],
    output_mask: &[T],
    path_weight: f64,
    out: &mut [T],
) {
    let rows = input.len() / input_row_len;
    let pw: T = cast_f64(path_weight);
    for row in 0..rows {
        let x = &input[row * input_row_len..row * input_row_len + in_features];
        let y = &mut out[row * out_features..(row + 1) * out_features];
        for o in 0..out_features {
            let mut acc = T::zero();
            for (i, &xv) in x.iter().enumerate() {
                acc = acc + xv * weight[i * out_features + o];
            }
            y[o] = acc * pw * output_mask[o];
        }
    }
}

/// Accumulating VJP for `masked_linear` into the leading `in_features` entries of each row.
#[allow(clippy::too_many_arguments)]
pub(crate) fn masked_linear_vjp<T: Float>(
    input_row_len: usize,
    in_features: usize,
    out_features: usize,
    weight: &[T],
    output_mask: &[T],
    path_weight: f64,
    bar_out: &[T],
    bar_input: &mut [T],
) {
    let rows = bar_out.len() / out_features;
    let pw: T = cast_f64(path_weight);
    for row in 0..rows {
        let g = &bar_out[row * out_features..(row + 1) * out_features];
        let dx = &mut bar_input[row * input_row_len..row * input_row_len + in_features];
        for (i, dxi) in dx.iter_mut().enumerate() {
            let w_row = &weight[i * out_features..(i + 1) * out_features];
            let mut acc = T::zero();
            for o in 0..out_features {
                acc = acc + g[o] * output_mask[o] * w_row[o];
            }
            *dxi = *dxi + acc * pw;
        }
    }
}

/// Scalar+vector (`Fx0e + Fx1o`) block linear map (`weight: [2*F*F]`, `output_mask: [4*F]`).
pub(crate) fn scalar_vector_linear<T: Float>(
    input: &[T],
    features: usize,
    weight: &[T],
    output_mask: &[T],
    out: &mut [T],
) {
    let row_len = 4 * features;
    let block_w = features * features;
    let pw: T = cast_f64(1.0 / (features as f64).sqrt());
    for (x, y) in input
        .chunks_exact(row_len)
        .zip(out.chunks_exact_mut(row_len))
    {
        for o in 0..features {
            let mut acc = T::zero();
            for i in 0..features {
                acc = acc + x[i] * weight[i * features + o];
            }
            y[o] = acc * pw * output_mask[o];
        }
        for o in 0..features {
            for m in 0..3 {
                let mut acc = T::zero();
                for i in 0..features {
                    acc = acc + x[features + i * 3 + m] * weight[block_w + i * features + o];
                }
                let out_idx = features + o * 3 + m;
                y[out_idx] = acc * pw * output_mask[out_idx];
            }
        }
    }
}

/// Accumulating VJP for `scalar_vector_linear`.
pub(crate) fn scalar_vector_linear_vjp<T: Float>(
    features: usize,
    weight: &[T],
    output_mask: &[T],
    bar_out: &[T],
    bar_input: &mut [T],
) {
    let row_len = 4 * features;
    let block_w = features * features;
    let pw: T = cast_f64(1.0 / (features as f64).sqrt());
    for (g, dx) in bar_out
        .chunks_exact(row_len)
        .zip(bar_input.chunks_exact_mut(row_len))
    {
        for i in 0..features {
            let mut acc = T::zero();
            for o in 0..features {
                acc = acc + g[o] * output_mask[o] * weight[i * features + o];
            }
            dx[i] = dx[i] + acc * pw;
        }
        for i in 0..features {
            for m in 0..3 {
                let mut acc = T::zero();
                for o in 0..features {
                    let out_idx = features + o * 3 + m;
                    acc = acc
                        + g[out_idx] * output_mask[out_idx] * weight[block_w + i * features + o];
                }
                dx[features + i * 3 + m] = dx[features + i * 3 + m] + acc * pw;
            }
        }
    }
}

/// Layer 0 per-degree linear map (`4` blocks `[1, 3, 5, 7]`) + density normalization `/(1 + rho)`.
pub(crate) fn layer0_hidden_linear_norm<T: Float>(
    scatter: &[T],
    density: &[T],
    features: usize,
    weight: &[T],
    output_mask: &[T],
    out: &mut [T],
) {
    let block_dims = [1usize, 3, 5, 7];
    let row_len = SH_DIM_L3 * features;
    let block_w = features * features;
    let pw: T = cast_f64(1.0 / (features as f64).sqrt());
    let num_nodes = density.len();
    for node in 0..num_nodes {
        let x = &scatter[node * row_len..(node + 1) * row_len];
        let y = &mut out[node * row_len..(node + 1) * row_len];
        let inv_norm = T::one() / (density[node] + T::one());
        let mut block_off = 0usize;
        for (block, &dim) in block_dims.iter().enumerate() {
            let w_off = block * block_w;
            for m in 0..dim {
                for o in 0..features {
                    let mut acc = T::zero();
                    for i in 0..features {
                        acc = acc + x[block_off + i * dim + m] * weight[w_off + i * features + o];
                    }
                    let idx = block_off + o * dim + m;
                    y[idx] = acc * pw * output_mask[idx] * inv_norm;
                }
            }
            block_off += features * dim;
        }
    }
}

/// VJP of `layer0_hidden_linear_norm` producing both `bar_scatter` and `bar_density`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn layer0_hidden_linear_norm_vjp<T: Float>(
    density: &[T],
    linear_out: &[T],
    features: usize,
    weight: &[T],
    output_mask: &[T],
    bar_out: &[T],
    bar_scatter: &mut [T],
    bar_density: &mut [T],
) {
    let block_dims = [1usize, 3, 5, 7];
    let row_len = SH_DIM_L3 * features;
    let block_w = features * features;
    let pw: T = cast_f64(1.0 / (features as f64).sqrt());
    bar_scatter.fill(T::zero());
    bar_density.fill(T::zero());
    for node in 0..density.len() {
        let g = &bar_out[node * row_len..(node + 1) * row_len];
        let y = &linear_out[node * row_len..(node + 1) * row_len];
        let dx = &mut bar_scatter[node * row_len..(node + 1) * row_len];
        let inv_norm = T::one() / (density[node] + T::one());
        let mut rho_dot = T::zero();
        for (&gv, &yv) in g.iter().zip(y) {
            rho_dot = rho_dot + gv * yv;
        }
        bar_density[node] = -rho_dot * inv_norm;

        let mut block_off = 0usize;
        for (block, &dim) in block_dims.iter().enumerate() {
            let w_off = block * block_w;
            for m in 0..dim {
                for i in 0..features {
                    let mut acc = T::zero();
                    for o in 0..features {
                        let idx = block_off + o * dim + m;
                        acc = acc + g[idx] * output_mask[idx] * weight[w_off + i * features + o];
                    }
                    dx[block_off + i * dim + m] = acc * pw * inv_norm;
                }
            }
            block_off += features * dim;
        }
    }
}

/// Layer 1 10-block (`40*F`) -> 4-block (`16*F`) projection + density normalization `/(1 + rho)`.
pub(crate) fn layer1_hidden_linear_norm<T: Float>(
    scatter: &[T],
    density: &[T],
    features: usize,
    weight: &[T],
    output_mask: &[T],
    out: &mut [T],
) {
    let in_dims = [1usize, 1, 3, 3, 3, 5, 5, 5, 7, 7];
    let out_blocks = [0usize, 0, 1, 1, 1, 2, 2, 2, 3, 3];
    let out_counts = [2usize, 2, 3, 3, 3, 3, 3, 3, 2, 2];
    let out_dims = [1usize, 3, 5, 7];
    let in_row_len = 40 * features;
    let out_row_len = SH_DIM_L3 * features;
    let block_w = features * features;
    let mut in_offs = [0usize; 10];
    for b in 1..10 {
        in_offs[b] = in_offs[b - 1] + features * in_dims[b - 1];
    }
    let mut out_offs = [0usize; 4];
    for b in 1..4 {
        out_offs[b] = out_offs[b - 1] + features * out_dims[b - 1];
    }

    for node in 0..density.len() {
        let x = &scatter[node * in_row_len..(node + 1) * in_row_len];
        let y = &mut out[node * out_row_len..(node + 1) * out_row_len];
        y.fill(T::zero());
        for (block, &dim) in in_dims.iter().enumerate() {
            let in_off = in_offs[block];
            let out_off = out_offs[out_blocks[block]];
            let w_off = block * block_w;
            let pw: T = cast_f64(1.0 / ((out_counts[block] * features) as f64).sqrt());
            for m in 0..dim {
                for o in 0..features {
                    let mut acc = T::zero();
                    for i in 0..features {
                        acc = acc + x[in_off + i * dim + m] * weight[w_off + i * features + o];
                    }
                    let idx = out_off + o * dim + m;
                    y[idx] = y[idx] + acc * pw;
                }
            }
        }
        let inv_norm = T::one() / (density[node] + T::one());
        for (yv, &mask) in y.iter_mut().zip(output_mask) {
            *yv = *yv * mask * inv_norm;
        }
    }
}

/// VJP of `layer1_hidden_linear_norm` producing both `bar_scatter` and `bar_density`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn layer1_hidden_linear_norm_vjp<T: Float>(
    density: &[T],
    linear_out: &[T],
    features: usize,
    weight: &[T],
    output_mask: &[T],
    bar_out: &[T],
    bar_scatter: &mut [T],
    bar_density: &mut [T],
) {
    let in_dims = [1usize, 1, 3, 3, 3, 5, 5, 5, 7, 7];
    let out_blocks = [0usize, 0, 1, 1, 1, 2, 2, 2, 3, 3];
    let out_counts = [2usize, 2, 3, 3, 3, 3, 3, 3, 2, 2];
    let out_dims = [1usize, 3, 5, 7];
    let in_row_len = 40 * features;
    let out_row_len = SH_DIM_L3 * features;
    let block_w = features * features;
    let mut in_offs = [0usize; 10];
    for b in 1..10 {
        in_offs[b] = in_offs[b - 1] + features * in_dims[b - 1];
    }
    let mut out_offs = [0usize; 4];
    for b in 1..4 {
        out_offs[b] = out_offs[b - 1] + features * out_dims[b - 1];
    }

    bar_scatter.fill(T::zero());
    bar_density.fill(T::zero());
    for node in 0..density.len() {
        let g = &bar_out[node * out_row_len..(node + 1) * out_row_len];
        let y = &linear_out[node * out_row_len..(node + 1) * out_row_len];
        let dx = &mut bar_scatter[node * in_row_len..(node + 1) * in_row_len];
        let inv_norm = T::one() / (density[node] + T::one());
        let mut rho_dot = T::zero();
        for (&gv, &yv) in g.iter().zip(y) {
            rho_dot = rho_dot + gv * yv;
        }
        bar_density[node] = -rho_dot * inv_norm;

        for (block, &dim) in in_dims.iter().enumerate() {
            let in_off = in_offs[block];
            let out_off = out_offs[out_blocks[block]];
            let w_off = block * block_w;
            let pw: T = cast_f64(1.0 / ((out_counts[block] * features) as f64).sqrt());
            for m in 0..dim {
                for i in 0..features {
                    let mut acc = T::zero();
                    for o in 0..features {
                        let idx = out_off + o * dim + m;
                        acc = acc + g[idx] * output_mask[idx] * weight[w_off + i * features + o];
                    }
                    dx[in_off + i * dim + m] = acc * pw * inv_norm;
                }
            }
        }
    }
}

/// Layer 0 species-conditioned message selector (`interactions.0.skip_tp`, `4*F*E*F`).
///
/// Exact block scale is `path_weight[l] / sqrt(2l+1) = 1 / sqrt(F * E)` for all 4 blocks,
/// matching `llmlip.rs@1929f8ab` (`mp0b_hidden_message_selector`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn hidden_message_selector<T: Float>(
    input: &[T],
    type_ids: &[usize],
    num_elements: usize,
    features: usize,
    weight: &[T],
    output_mask: &[T],
    out: &mut [T],
) {
    let block_dims = [1usize, 3, 5, 7];
    let row_len = SH_DIM_L3 * features;
    let block_w = features * num_elements * features;
    let scale: T = cast_f64(1.0 / ((features * num_elements) as f64).sqrt());
    for (node, &t) in type_ids.iter().enumerate() {
        let x = &input[node * row_len..(node + 1) * row_len];
        let y = &mut out[node * row_len..(node + 1) * row_len];
        let mut block_off = 0usize;
        for (block, &dim) in block_dims.iter().enumerate() {
            let w_off = block * block_w;
            for m in 0..dim {
                for o in 0..features {
                    let mut acc = T::zero();
                    for i in 0..features {
                        let w_idx = w_off + (i * num_elements + t) * features + o;
                        acc = acc + x[block_off + i * dim + m] * weight[w_idx];
                    }
                    let idx = block_off + o * dim + m;
                    y[idx] = acc * scale * output_mask[idx];
                }
            }
            block_off += features * dim;
        }
    }
}

/// VJP of `hidden_message_selector`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn hidden_message_selector_vjp<T: Float>(
    type_ids: &[usize],
    num_elements: usize,
    features: usize,
    weight: &[T],
    output_mask: &[T],
    bar_out: &[T],
    bar_input: &mut [T],
) {
    let block_dims = [1usize, 3, 5, 7];
    let row_len = SH_DIM_L3 * features;
    let block_w = features * num_elements * features;
    let scale: T = cast_f64(1.0 / ((features * num_elements) as f64).sqrt());
    bar_input.fill(T::zero());
    for (node, &t) in type_ids.iter().enumerate() {
        let g = &bar_out[node * row_len..(node + 1) * row_len];
        let dx = &mut bar_input[node * row_len..(node + 1) * row_len];
        let mut block_off = 0usize;
        for (block, &dim) in block_dims.iter().enumerate() {
            let w_off = block * block_w;
            for m in 0..dim {
                for i in 0..features {
                    let mut acc = T::zero();
                    for o in 0..features {
                        let idx = block_off + o * dim + m;
                        let w_idx = w_off + (i * num_elements + t) * features + o;
                        acc = acc + g[idx] * output_mask[idx] * weight[w_idx];
                    }
                    dx[block_off + i * dim + m] = acc * scale;
                }
            }
            block_off += features * dim;
        }
    }
}

/// Layer 1 species-conditioned scalar residual skip (`interactions.1.skip_tp`, `F*E*F`),
/// acting on the leading `F` scalar channels of `h0` (`[N, 4*F]`) and adding into `out` (`[N, F]`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn scalar_residual_skip_add<T: Float>(
    h0: &[T],
    type_ids: &[usize],
    num_elements: usize,
    features: usize,
    weight: &[T],
    output_mask: &[T],
    out: &mut [T],
) {
    let h0_row_len = 4 * features;
    let scale: T = cast_f64(1.0 / ((features * num_elements) as f64).sqrt());
    for (node, &t) in type_ids.iter().enumerate() {
        let x = &h0[node * h0_row_len..node * h0_row_len + features];
        let y = &mut out[node * features..(node + 1) * features];
        for (o, yv) in y.iter_mut().enumerate() {
            let mut acc = T::zero();
            for (i, &xv) in x.iter().enumerate() {
                acc = acc + xv * weight[(i * num_elements + t) * features + o];
            }
            *yv = *yv + acc * scale * output_mask[o];
        }
    }
}

/// Accumulating VJP of `scalar_residual_skip_add` into the leading `F` scalar channels of `bar_h0`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn scalar_residual_skip_vjp<T: Float>(
    type_ids: &[usize],
    num_elements: usize,
    features: usize,
    weight: &[T],
    output_mask: &[T],
    bar_out: &[T],
    bar_h0: &mut [T],
) {
    let h0_row_len = 4 * features;
    let scale: T = cast_f64(1.0 / ((features * num_elements) as f64).sqrt());
    for (node, &t) in type_ids.iter().enumerate() {
        let g = &bar_out[node * features..(node + 1) * features];
        let dx = &mut bar_h0[node * h0_row_len..node * h0_row_len + features];
        for (i, dxi) in dx.iter_mut().enumerate() {
            let mut acc = T::zero();
            for o in 0..features {
                acc = acc + g[o] * output_mask[o] * weight[(i * num_elements + t) * features + o];
            }
            *dxi = *dxi + acc * scale;
        }
    }
}

/// Reshape hidden irreps from `[node, block(1,3,5,7), feature(F), m]` into
/// `[node, ell(16), channel(F)]` expected by `product::Product`.
pub(crate) fn reshape_blocks_to_ell_channel<T: Float>(input: &[T], features: usize, out: &mut [T]) {
    let block_dims = [1usize, 3, 5, 7];
    let row_len = SH_DIM_L3 * features;
    for (x, y) in input
        .chunks_exact(row_len)
        .zip(out.chunks_exact_mut(row_len))
    {
        let mut block_off = 0usize;
        let mut ell_off = 0usize;
        for &dim in &block_dims {
            for f in 0..features {
                for m in 0..dim {
                    y[(ell_off + m) * features + f] = x[block_off + f * dim + m];
                }
            }
            block_off += features * dim;
            ell_off += dim;
        }
    }
}

/// Inverse/adjoint of `reshape_blocks_to_ell_channel`.
pub(crate) fn reshape_ell_channel_to_blocks<T: Float>(input: &[T], features: usize, out: &mut [T]) {
    let block_dims = [1usize, 3, 5, 7];
    let row_len = SH_DIM_L3 * features;
    for (x, y) in input
        .chunks_exact(row_len)
        .zip(out.chunks_exact_mut(row_len))
    {
        let mut block_off = 0usize;
        let mut ell_off = 0usize;
        for &dim in &block_dims {
            for f in 0..features {
                for m in 0..dim {
                    y[block_off + f * dim + m] = x[(ell_off + m) * features + f];
                }
            }
            block_off += features * dim;
            ell_off += dim;
        }
    }
}

/// Transpose Layer 0 product output from `[node, 4(scalar+3vec), F]` to `[node, F + F*3]`.
pub(crate) fn transpose_prod0_to_sv<T: Float>(input: &[T], features: usize, out: &mut [T]) {
    let row_len = 4 * features;
    for (x, y) in input
        .chunks_exact(row_len)
        .zip(out.chunks_exact_mut(row_len))
    {
        y[..features].copy_from_slice(&x[..features]);
        for m in 0..3 {
            for f in 0..features {
                y[features + f * 3 + m] = x[(1 + m) * features + f];
            }
        }
    }
}

/// Adjoint transpose `[node, F + F*3]` -> `[node, 4(scalar+3vec), F]`.
pub(crate) fn transpose_sv_to_prod0<T: Float>(input: &[T], features: usize, out: &mut [T]) {
    let row_len = 4 * features;
    for (x, y) in input
        .chunks_exact(row_len)
        .zip(out.chunks_exact_mut(row_len))
    {
        y[..features].copy_from_slice(&x[..features]);
        for m in 0..3 {
            for f in 0..features {
                y[(1 + m) * features + f] = x[features + f * 3 + m];
            }
        }
    }
}
