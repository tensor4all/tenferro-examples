//! Production `mace-mp0b-runtime-plan-v1` two-interaction energy-and-forces
//! evaluation with explicit reverse-mode derivatives.
//!
//! Conventions are pinned to `llmlip.rs@1929f8ab` (`mace_lite.rs`, `force_accum.rs`)
//! and `e3nn-core-rs@4ce6ae45` (`sh.rs`, `radial.rs`):
//! - Cutoff 6 Å (polynomial cutoff on raw distance), Agnesi distance transform,
//!   10 Bessel radial features, ZBL pair repulsion.
//! - Component-normalized real spherical harmonics through `l = 3` (16 components).
//! - Layer 0: 128 embedding -> 128 linear_up -> 512 radial weights -> 2048 conv_tp
//!   -> per-degree linear + density norm `/(1 + rho)` -> species-conditioned selector
//!   -> degree 1-3 scalar+vector symmetric product (`Product<T>`) -> 512 outputs.
//! - Layer 1: 512 -> 512 linear_up -> 1280 radial weights -> 5120 conv_tp
//!   -> 10-to-4 projection + density norm `/(1 + rho)` -> degree 1-3 scalar symmetric
//!   product (`Product<T>`) -> 128 linear + species-conditioned residual skip -> 128 outputs.
//! - Readout 0: linear (`128 -> 1`); Readout 1: `128 -> 16 -> 1` with scaled SiLU.
//! - Energy assembly: `atomic_energy[t] + scale * (pair_node_energy + r0 + r1) + shift`
//!   summed in `f64` with Kahan compensation; single edge force scatter in `f64`.

use std::collections::{HashMap, HashSet};

use num_traits::Float;
use strided_multilinear::SegPolyElem;

use crate::geometry::{
    build_directed_edges, evaluate_fixed_edges, sh_forward_l3, sh_vjp_l3, DirectedEdge, Edge, Vec3,
    SH_DIM_L3,
};
use crate::interaction::{
    hidden_message_selector, hidden_message_selector_vjp, layer0_hidden_linear_norm,
    layer0_hidden_linear_norm_vjp, layer1_hidden_linear_norm, layer1_hidden_linear_norm_vjp,
    masked_linear, masked_linear_vjp, reshape_blocks_to_ell_channel, reshape_ell_channel_to_blocks,
    scalar_residual_skip_add, scalar_residual_skip_vjp, scalar_vector_linear,
    scalar_vector_linear_vjp, transpose_prod0_to_sv, transpose_sv_to_prod0, ConvTpPlan,
};
use crate::product::{Basis, Product, Shape};
use crate::radial::{
    cast_f64, density_edge_slopes, density_forward, density_vjp, radial_embedding_and_slopes,
    radial_mlp_forward, radial_mlp_jvp_slopes, radial_mlp_vjp, scaled_silu_with_deriv,
    zbl_edge_energy, RadialMlpWeights,
};
use crate::Result;

pub(crate) const MP0B_SCHEMA: &str = "mace-mp0b-runtime-plan-v1";
pub(crate) const MP0B_NUM_ELEMENTS: usize = 89;
pub(crate) const MP0B_NUM_FEATURES: usize = 128;
pub(crate) const MP0B_L_MAX: usize = 3;
pub(crate) const MP0B_NUM_BESSEL: usize = 10;
pub(crate) const MP0B_MLP_HIDDEN: usize = 64;
pub(crate) const MP0B_READOUT1_HIDDEN: usize = 16;
pub(crate) const MP0B_CUTOFF: f64 = 6.0;

#[derive(Clone, Debug)]
pub(crate) struct ContractionBlockNames {
    pub(crate) kind: String,
    pub(crate) outputs: usize,
    /// `[u1_name, u2_name, u3_name]`
    pub(crate) u_tensors: [String; 3],
    /// `[w_u2_name, w_u1_name, w_u3_name]` (matches MACE/llmlip export ordering:
    /// index 0 -> degree 2, index 1 -> degree 1, index 2 -> degree 3 `weights_max`).
    pub(crate) weight_tensors: [String; 3],
}

#[derive(Clone, Debug)]
pub(crate) struct TensorRecord {
    pub(crate) shape: Vec<usize>,
    pub(crate) values: Vec<f64>,
}

/// Validated two-interaction MACE-MP-0b runtime model (weights kept in `f64`, cast to
/// `f32` or `f64` per evaluation dtype).
#[derive(Clone, Debug)]
pub(crate) struct Mp0bModel {
    pub(crate) schema: String,
    pub(crate) atomic_numbers: Vec<u32>,
    pub(crate) type_names: Vec<String>,
    pub(crate) cutoff: f64,
    pub(crate) l_max: usize,
    pub(crate) num_bessel: usize,
    pub(crate) polynomial_cutoff_p: usize,
    pub(crate) use_agnesi: bool,
    pub(crate) pair_repulsion_cutoff_p: Option<usize>,
    pub(crate) num_features: usize,
    pub(crate) mlp_hidden: usize,
    pub(crate) readout1_hidden: usize,
    pub(crate) sh_normalization: String,
    pub(crate) conv_tp_plans: [ConvTpPlan; 2],
    pub(crate) product0_blocks: Vec<ContractionBlockNames>,
    pub(crate) product1_blocks: Vec<ContractionBlockNames>,
    pub(crate) tensors: HashMap<String, TensorRecord>,
}

impl Mp0bModel {
    /// Validate internal dimensions, species map, normalization, finiteness, and tensor shapes.
    /// When `strict_production` is true, also enforces the exact `mace-mp0b-runtime-plan-v1`
    /// architecture dimensions (`89` elements, `128` features, `6.0` Å cutoff, `10` Bessel,
    /// Agnesi, ZBL, `64` radial MLP hidden, `16` readout-1 hidden, 512/1280 conv_tp plans).
    pub(crate) fn validate(&self, strict_production: bool) -> Result<()> {
        if self.schema != MP0B_SCHEMA {
            return Err(format!(
                "unsupported model schema {:?}; expected {MP0B_SCHEMA:?}",
                self.schema
            )
            .into());
        }
        if self.sh_normalization != "component" {
            return Err(format!(
                "unknown spherical-harmonics normalization {:?}; expected \"component\"",
                self.sh_normalization
            )
            .into());
        }
        if !self.cutoff.is_finite() || self.cutoff <= 0.0 {
            return Err(format!("invalid cutoff {}", self.cutoff).into());
        }
        if self.l_max != MP0B_L_MAX {
            return Err(format!("unsupported l_max {}; expected {MP0B_L_MAX}", self.l_max).into());
        }
        if self.num_bessel == 0 || self.polynomial_cutoff_p < 2 {
            return Err("invalid Bessel count or polynomial cutoff exponent".into());
        }
        if let Some(p) = self.pair_repulsion_cutoff_p {
            if p < 2 {
                return Err("pair_repulsion polynomial_cutoff_p must be >= 2".into());
            }
        }
        let e = self.atomic_numbers.len();
        let f = self.num_features;
        let h = self.mlp_hidden;
        let r1 = self.readout1_hidden;
        if e == 0
            || self.atomic_numbers.contains(&0)
            || self.atomic_numbers.iter().collect::<HashSet<_>>().len() != e
        {
            return Err("invalid atomic_numbers species map".into());
        }
        if !self.type_names.is_empty() && self.type_names.len() != e {
            return Err("type_names length must match atomic_numbers length".into());
        }
        if f == 0 || h == 0 || r1 == 0 {
            return Err("model feature/hidden dimensions must be positive".into());
        }

        if strict_production {
            if (self.cutoff - MP0B_CUTOFF).abs() > 1e-12 {
                return Err(format!(
                    "mace-mp0b-runtime-plan-v1 requires cutoff {MP0B_CUTOFF}, got {}",
                    self.cutoff
                )
                .into());
            }
            if e != MP0B_NUM_ELEMENTS {
                return Err(format!(
                    "mace-mp0b-runtime-plan-v1 requires {MP0B_NUM_ELEMENTS} species, got {e}"
                )
                .into());
            }
            if f != MP0B_NUM_FEATURES {
                return Err(format!(
                    "mace-mp0b-runtime-plan-v1 requires {MP0B_NUM_FEATURES} features, got {f}"
                )
                .into());
            }
            if self.num_bessel != MP0B_NUM_BESSEL {
                return Err(format!(
                    "mace-mp0b-runtime-plan-v1 requires {MP0B_NUM_BESSEL} Bessel features, got {}",
                    self.num_bessel
                )
                .into());
            }
            if h != MP0B_MLP_HIDDEN {
                return Err(format!(
                    "mace-mp0b-runtime-plan-v1 requires radial MLP hidden dim {MP0B_MLP_HIDDEN}, got {h}"
                )
                .into());
            }
            if r1 != MP0B_READOUT1_HIDDEN {
                return Err(format!(
                    "mace-mp0b-runtime-plan-v1 requires readout1 hidden dim {MP0B_READOUT1_HIDDEN}, got {r1}"
                )
                .into());
            }
            if !self.use_agnesi {
                return Err("mace-mp0b-runtime-plan-v1 requires Agnesi distance transform".into());
            }
            if self.pair_repulsion_cutoff_p.is_none() {
                return Err("mace-mp0b-runtime-plan-v1 requires ZBL pair repulsion".into());
            }
        }

        // Validate conv_tp plans dimensions.
        let p0 = &self.conv_tp_plans[0];
        if p0.in1_dim != f
            || p0.in2_dim != SH_DIM_L3
            || p0.out_dim != 16 * f
            || p0.weight_numel != 4 * f
        {
            return Err(format!(
                "invalid layer 0 conv_tp plan dims: in1={}, in2={}, out={}, weights={}",
                p0.in1_dim, p0.in2_dim, p0.out_dim, p0.weight_numel
            )
            .into());
        }
        let p1 = &self.conv_tp_plans[1];
        if p1.in1_dim != 4 * f
            || p1.in2_dim != SH_DIM_L3
            || p1.out_dim != 40 * f
            || p1.weight_numel != 10 * f
        {
            return Err(format!(
                "invalid layer 1 conv_tp plan dims: in1={}, in2={}, out={}, weights={}",
                p1.in1_dim, p1.in2_dim, p1.out_dim, p1.weight_numel
            )
            .into());
        }
        if strict_production && (p0.instructions.len() != 512 || p0.cg_entries.len() != 16) {
            return Err("invalid layer 0 production conv_tp instruction/CG counts".into());
        }
        if strict_production && (p1.instructions.len() != 1280 || p1.cg_entries.len() != 86) {
            return Err("invalid layer 1 production conv_tp instruction/CG counts".into());
        }

        // Verify all tensors are finite and match their declared shapes.
        for (name, rec) in &self.tensors {
            let expected: usize = rec
                .shape
                .iter()
                .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                .ok_or_else(|| format!("tensor {name:?} shape product overflow"))?;
            if rec.values.len() != expected {
                return Err(format!(
                    "tensor {name:?} length {} does not match shape {:?}",
                    rec.values.len(),
                    rec.shape
                )
                .into());
            }
            if rec.values.iter().any(|v| !v.is_finite()) {
                return Err(format!("nonfinite value in tensor {name:?}").into());
            }
        }

        // Required named tensors and exact shapes.
        self.require_tensor("node_embedding.linear.weight", &[e * f])?;
        self.require_tensor("node_embedding.linear.output_mask", &[f])?;
        self.require_atomic_energies(e)?;
        self.require_scalar("scale_shift.scale")?;
        self.require_scalar("scale_shift.shift")?;

        // Layer 0 tensors.
        self.require_tensor("interactions.0.linear_up.weight", &[f * f])?;
        self.require_tensor("interactions.0.linear_up.output_mask", &[f])?;
        self.require_tensor("interactions.0.conv_tp.output_mask", &[16 * f])?;
        self.require_tensor(
            "interactions.0.conv_tp_weights.layer0.weight",
            &[self.num_bessel, h],
        )?;
        self.require_tensor("interactions.0.conv_tp_weights.layer1.weight", &[h, h])?;
        self.require_tensor("interactions.0.conv_tp_weights.layer2.weight", &[h, h])?;
        self.require_tensor("interactions.0.conv_tp_weights.layer3.weight", &[h, 4 * f])?;
        self.require_tensor(
            "interactions.0.density_fn.layer0.weight",
            &[self.num_bessel, 1],
        )?;
        self.require_tensor("interactions.0.linear.weight", &[4 * f * f])?;
        self.require_tensor("interactions.0.linear.output_mask", &[16 * f])?;
        self.require_tensor("interactions.0.skip_tp.weight", &[4 * f * e * f])?;
        self.require_tensor("interactions.0.skip_tp.output_mask", &[16 * f])?;
        self.require_tensor("products.0.linear.weight", &[2 * f * f])?;
        self.require_tensor("products.0.linear.output_mask", &[4 * f])?;

        // Layer 1 tensors.
        self.require_tensor("interactions.1.linear_up.weight", &[2 * f * f])?;
        self.require_tensor("interactions.1.linear_up.output_mask", &[4 * f])?;
        self.require_tensor("interactions.1.conv_tp.output_mask", &[40 * f])?;
        self.require_tensor(
            "interactions.1.conv_tp_weights.layer0.weight",
            &[self.num_bessel, h],
        )?;
        self.require_tensor("interactions.1.conv_tp_weights.layer1.weight", &[h, h])?;
        self.require_tensor("interactions.1.conv_tp_weights.layer2.weight", &[h, h])?;
        self.require_tensor("interactions.1.conv_tp_weights.layer3.weight", &[h, 10 * f])?;
        self.require_tensor(
            "interactions.1.density_fn.layer0.weight",
            &[self.num_bessel, 1],
        )?;
        self.require_tensor("interactions.1.linear.weight", &[10 * f * f])?;
        self.require_tensor("interactions.1.linear.output_mask", &[16 * f])?;
        self.require_tensor("interactions.1.skip_tp.weight", &[f * e * f])?;
        self.require_tensor("interactions.1.skip_tp.output_mask", &[f])?;
        self.require_tensor("products.1.linear.weight", &[f * f])?;
        self.require_tensor("products.1.linear.output_mask", &[f])?;

        // Readout tensors.
        self.require_tensor("readouts.0.linear.weight", &[f])?;
        self.require_tensor("readouts.0.linear.output_mask", &[1])?;
        self.require_tensor("readouts.1.linear_1.weight", &[f * r1])?;
        self.require_tensor("readouts.1.linear_1.output_mask", &[r1])?;
        self.require_tensor("readouts.1.linear_2.weight", &[r1])?;
        self.require_tensor("readouts.1.linear_2.output_mask", &[1])?;

        // Validate optional Agnesi & ZBL constant tensors when present in the export.
        for (name, expected) in [
            ("radial_embedding.distance_transform.q", 0.9183_f64),
            ("radial_embedding.distance_transform.p", 4.5791_f64),
            ("radial_embedding.distance_transform.a", 1.0805_f64),
            ("pair_repulsion_fn.a_exp", 0.300_f64),
            ("pair_repulsion_fn.a_prefactor", 0.4543_f64),
        ] {
            if let Some(rec) = self.tensors.get(name) {
                if (!rec.shape.is_empty() && rec.shape != [1])
                    || (rec.values[0] - expected).abs() > 1e-12
                {
                    return Err(format!(
                        "constant tensor {name:?} mismatch: expected {expected}, got {:?}",
                        rec.values
                    )
                    .into());
                }
            }
        }
        if let Some(rec) = self.tensors.get("pair_repulsion_fn.c") {
            let expected = [0.1818_f64, 0.5099, 0.2802, 0.02817];
            if rec.shape != [4]
                || rec
                    .values
                    .iter()
                    .zip(expected)
                    .any(|(&a, e)| (a - e).abs() > 1e-12)
            {
                return Err(format!(
                    "constant tensor \"pair_repulsion_fn.c\" mismatch: got {:?}",
                    rec.values
                )
                .into());
            }
        }

        // Validate symmetric contraction U & weight tensors for both layers.
        self.validate_contraction_blocks(&self.product0_blocks, 4)?;
        self.validate_contraction_blocks(&self.product1_blocks, 1)?;
        Ok(())
    }

    fn require_tensor(&self, name: &str, shape: &[usize]) -> Result<&[f64]> {
        let rec = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing tensor {name:?}"))?;
        if rec.shape != shape {
            return Err(format!(
                "invalid {name:?} dimensions: expected {shape:?}, got {:?}",
                rec.shape
            )
            .into());
        }
        Ok(&rec.values)
    }

    fn require_atomic_energies(&self, e: usize) -> Result<&[f64]> {
        let rec = self
            .tensors
            .get("atomic_energies_fn.atomic_energies")
            .ok_or("missing tensor \"atomic_energies_fn.atomic_energies\"")?;
        if rec.shape != [e] && rec.shape != [1, e] {
            return Err(format!(
                "invalid atomic_energies dimensions: expected [{e}] or [1, {e}], got {:?}",
                rec.shape
            )
            .into());
        }
        Ok(&rec.values)
    }

    fn require_scalar(&self, name: &str) -> Result<f64> {
        let rec = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing tensor {name:?}"))?;
        if !rec.shape.is_empty() && rec.shape != [1] {
            return Err(format!(
                "invalid scalar {name:?} dimensions: expected [] or [1], got {:?}",
                rec.shape
            )
            .into());
        }
        Ok(rec.values[0])
    }

    fn validate_contraction_blocks(
        &self,
        blocks: &[ContractionBlockNames],
        expected_outputs: usize,
    ) -> Result<()> {
        let mut total_out = 0usize;
        let e = self.atomic_numbers.len();
        let f = self.num_features;
        for block in blocks {
            total_out += block.outputs;
            let [u1_n, u2_n, u3_n] = &block.u_tensors;
            let [w2_n, w1_n, w3_n] = &block.weight_tensors;
            let u1 = self
                .tensors
                .get(u1_n)
                .ok_or_else(|| format!("missing contraction tensor {u1_n:?}"))?;
            let u2 = self
                .tensors
                .get(u2_n)
                .ok_or_else(|| format!("missing contraction tensor {u2_n:?}"))?;
            let u3 = self
                .tensors
                .get(u3_n)
                .ok_or_else(|| format!("missing contraction tensor {u3_n:?}"))?;
            let w1 = self
                .tensors
                .get(w1_n)
                .ok_or_else(|| format!("missing contraction tensor {w1_n:?}"))?;
            let w2 = self
                .tensors
                .get(w2_n)
                .ok_or_else(|| format!("missing contraction tensor {w2_n:?}"))?;
            let w3 = self
                .tensors
                .get(w3_n)
                .ok_or_else(|| format!("missing contraction tensor {w3_n:?}"))?;

            let (p1, p2, p3) = match block.kind.as_str() {
                "scalar" if block.outputs == 1 => {
                    if u1.shape.len() != 2 || u1.shape[0] != SH_DIM_L3 {
                        return Err(format!("invalid scalar U1 shape {:?}", u1.shape).into());
                    }
                    if u2.shape.len() != 3 || u2.shape[..2] != [SH_DIM_L3, SH_DIM_L3] {
                        return Err(format!("invalid scalar U2 shape {:?}", u2.shape).into());
                    }
                    if u3.shape.len() != 4 || u3.shape[..3] != [SH_DIM_L3, SH_DIM_L3, SH_DIM_L3] {
                        return Err(format!("invalid scalar U3 shape {:?}", u3.shape).into());
                    }
                    (u1.shape[1], u2.shape[2], u3.shape[3])
                }
                "vector" if block.outputs == 3 => {
                    if u1.shape.len() != 3 || u1.shape[..2] != [3, SH_DIM_L3] {
                        return Err(format!("invalid vector U1 shape {:?}", u1.shape).into());
                    }
                    if u2.shape.len() != 4 || u2.shape[..3] != [3, SH_DIM_L3, SH_DIM_L3] {
                        return Err(format!("invalid vector U2 shape {:?}", u2.shape).into());
                    }
                    if u3.shape.len() != 5 || u3.shape[..4] != [3, SH_DIM_L3, SH_DIM_L3, SH_DIM_L3]
                    {
                        return Err(format!("invalid vector U3 shape {:?}", u3.shape).into());
                    }
                    (u1.shape[2], u2.shape[3], u3.shape[4])
                }
                other => {
                    return Err(format!(
                        "unsupported contraction block kind {other:?} with outputs={}",
                        block.outputs
                    )
                    .into())
                }
            };
            if w1.shape != [e, p1, f] || w2.shape != [e, p2, f] || w3.shape != [e, p3, f] {
                return Err(format!(
                    "contraction weight shape mismatch for block {:?}: got w1={:?}, w2={:?}, w3={:?}",
                    block.kind, w1.shape, w2.shape, w3.shape
                )
                .into());
            }
        }
        if total_out != expected_outputs {
            return Err(format!(
                "contraction blocks output sum {total_out} != expected {expected_outputs}"
            )
            .into());
        }
        Ok(())
    }

    fn tensor_as<T: Float>(&self, name: &str) -> Result<Vec<T>> {
        let rec = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing tensor {name:?}"))?;
        Ok(rec.values.iter().map(|&v| cast_f64::<T>(v)).collect())
    }

    fn prepare_product<T: SegPolyElem>(
        &self,
        blocks: &[ContractionBlockNames],
        outputs: usize,
        atoms: &[u32],
    ) -> Result<Product<T>> {
        let shape = Shape {
            species: self.atomic_numbers.len(),
            rows: atoms.len(),
            inputs: SH_DIM_L3,
            outputs,
            channels: self.num_features,
        };
        let mut owned_blocks: Vec<[Basis<'_>; 3]> = Vec::with_capacity(blocks.len());
        for block in blocks {
            let u1 = &self.tensors[&block.u_tensors[0]];
            let u2 = &self.tensors[&block.u_tensors[1]];
            let u3 = &self.tensors[&block.u_tensors[2]];
            // Export mapping: weight_tensors[0] = u2, weight_tensors[1] = u1, weight_tensors[2] = u3 (weights_max).
            let w2 = &self.tensors[&block.weight_tensors[0]];
            let w1 = &self.tensors[&block.weight_tensors[1]];
            let w3 = &self.tensors[&block.weight_tensors[2]];
            owned_blocks.push([
                Basis {
                    degree: 1,
                    outputs: block.outputs,
                    params: *u1.shape.last().unwrap(),
                    u: &u1.values,
                    weights: &w1.values,
                },
                Basis {
                    degree: 2,
                    outputs: block.outputs,
                    params: *u2.shape.last().unwrap(),
                    u: &u2.values,
                    weights: &w2.values,
                },
                Basis {
                    degree: 3,
                    outputs: block.outputs,
                    params: *u3.shape.last().unwrap(),
                    u: &u3.values,
                    weights: &w3.values,
                },
            ]);
        }
        let block_slices: Vec<&[Basis<'_>]> = owned_blocks.iter().map(|b| &b[..]).collect();
        Product::<T>::prepare(shape, &self.atomic_numbers, atoms, &block_slices)
    }

    /// Evaluate energy (eV) and atomic forces (eV/Å) using the split `bar_W + dot` reverse route.
    ///
    /// When `fixed_edges` is `None`, builds directed edges with periodic images from
    /// `(positions, cell, pbc, self.cutoff)`. When `Some(edges)`, evaluates on those fixed edges.
    pub(crate) fn evaluate<T: Float + SegPolyElem>(
        &self,
        positions: &[Vec3],
        cell: &[Vec3; 3],
        pbc: [bool; 3],
        atoms: &[u32],
        fixed_edges: Option<&[Edge]>,
    ) -> Result<(f64, Vec<Vec3>)> {
        self.evaluate_impl::<T>(positions, cell, pbc, atoms, fixed_edges, false)
    }

    /// Reference evaluation using the direct `bar_r` reverse route (computing analytic
    /// `W'` and density slopes without materializing `bar_W`).
    #[cfg(test)]
    pub(crate) fn evaluate_direct_bar_r<T: Float + SegPolyElem>(
        &self,
        positions: &[Vec3],
        cell: &[Vec3; 3],
        pbc: [bool; 3],
        atoms: &[u32],
        fixed_edges: Option<&[Edge]>,
    ) -> Result<(f64, Vec<Vec3>)> {
        self.evaluate_impl::<T>(positions, cell, pbc, atoms, fixed_edges, true)
    }

    fn evaluate_impl<T: Float + SegPolyElem>(
        &self,
        positions: &[Vec3],
        cell: &[Vec3; 3],
        pbc: [bool; 3],
        atoms: &[u32],
        fixed_edges: Option<&[Edge]>,
        direct_bar_r: bool,
    ) -> Result<(f64, Vec<Vec3>)> {
        let num_nodes = atoms.len();
        if num_nodes == 0 || positions.len() != num_nodes {
            return Err("invalid positions/species dimensions".into());
        }
        let type_ids: Vec<usize> = atoms
            .iter()
            .map(|z| {
                self.atomic_numbers
                    .iter()
                    .position(|s| s == z)
                    .ok_or_else(|| format!("unknown atomic number {z}"))
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;

        let directed: Vec<DirectedEdge> = match fixed_edges {
            Some(edges) => evaluate_fixed_edges(positions, cell, edges)?,
            None => build_directed_edges(positions, cell, pbc, self.cutoff)?,
        };
        let num_edges = directed.len();
        let senders: Vec<usize> = directed.iter().map(|e| e.src).collect();
        let receivers: Vec<usize> = directed.iter().map(|e| e.dst).collect();

        // Geometry: spherical harmonics l <= 3, radial Bessel features + analytic slopes, and ZBL.
        let mut edge_attrs = vec![T::zero(); num_edges * SH_DIM_L3];
        let mut edge_feats_f64 = vec![0.0; num_edges * self.num_bessel];
        let mut edge_slopes_f64 = vec![0.0; num_edges * self.num_bessel];
        let mut pair_node_energy = vec![0.0; num_nodes];
        let mut zbl_dr = vec![0.0; num_edges];

        for (e, edge) in directed.iter().enumerate() {
            let sh = sh_forward_l3(edge.vector);
            for (dst, &val) in edge_attrs[e * SH_DIM_L3..(e + 1) * SH_DIM_L3]
                .iter_mut()
                .zip(&sh)
            {
                *dst = cast_f64(val);
            }
            let z_src = atoms[edge.src];
            let z_dst = atoms[edge.dst];
            let (feats, slopes) = radial_embedding_and_slopes(
                edge.distance,
                z_src,
                z_dst,
                self.cutoff,
                self.num_bessel,
                self.polynomial_cutoff_p,
                self.use_agnesi,
            )?;
            edge_feats_f64[e * self.num_bessel..(e + 1) * self.num_bessel].copy_from_slice(&feats);
            edge_slopes_f64[e * self.num_bessel..(e + 1) * self.num_bessel]
                .copy_from_slice(&slopes);

            if let Some(p_zbl) = self.pair_repulsion_cutoff_p {
                let (val, dr) = zbl_edge_energy(edge.distance, z_src, z_dst, p_zbl)?;
                pair_node_energy[edge.dst] += val;
                zbl_dr[e] = dr;
            }
        }
        let edge_feats: Vec<T> = edge_feats_f64.iter().map(|&v| cast_f64(v)).collect();
        let edge_slopes: Vec<T> = edge_slopes_f64.iter().map(|&v| cast_f64(v)).collect();

        let e_count = self.atomic_numbers.len();
        let f = self.num_features;
        let h = self.mlp_hidden;
        let r1_dim = self.readout1_hidden;

        // Node embedding: x0[node, c] = W[type_id, c] / sqrt(E) * mask[c].
        let emb_w = self.tensor_as::<T>("node_embedding.linear.weight")?;
        let emb_mask = self.tensor_as::<T>("node_embedding.linear.output_mask")?;
        let emb_pw: T = cast_f64(1.0 / (e_count as f64).sqrt());
        let mut x0 = vec![T::zero(); num_nodes * f];
        for (node, &t) in type_ids.iter().enumerate() {
            for c in 0..f {
                x0[node * f + c] = emb_w[t * f + c] * emb_pw * emb_mask[c];
            }
        }

        // Prepare symmetric product plans for both layers (reusing src/product.rs).
        let prod0 = self.prepare_product::<T>(&self.product0_blocks, 4, atoms)?;
        let prod1 = self.prepare_product::<T>(&self.product1_blocks, 1, atoms)?;
        let mut scratch = vec![T::zero(); prod0.scratch_len().max(prod1.scratch_len())];

        // --- Layer 0 forward ---
        let l0_lin_up_w = self.tensor_as::<T>("interactions.0.linear_up.weight")?;
        let l0_lin_up_mask = self.tensor_as::<T>("interactions.0.linear_up.output_mask")?;
        let mut lin_up0 = vec![T::zero(); num_nodes * f];
        masked_linear(
            &x0,
            f,
            f,
            f,
            &l0_lin_up_w,
            &l0_lin_up_mask,
            1.0 / (f as f64).sqrt(),
            &mut lin_up0,
        );

        let l0_w0 = self.tensor_as::<T>("interactions.0.conv_tp_weights.layer0.weight")?;
        let l0_w1 = self.tensor_as::<T>("interactions.0.conv_tp_weights.layer1.weight")?;
        let l0_w2 = self.tensor_as::<T>("interactions.0.conv_tp_weights.layer2.weight")?;
        let l0_w3 = self.tensor_as::<T>("interactions.0.conv_tp_weights.layer3.weight")?;
        let mlp0 = RadialMlpWeights {
            in_dim: self.num_bessel,
            hidden_dim: h,
            out_dim: 4 * f,
            w0: &l0_w0,
            w1: &l0_w1,
            w2: &l0_w2,
            w3: &l0_w3,
        };
        let rad0 = radial_mlp_forward(&mlp0, &edge_feats, num_edges);
        let l0_den_w = self.tensor_as::<T>("interactions.0.density_fn.layer0.weight")?;
        let (rho0, z_den0) = density_forward(
            &edge_feats,
            self.num_bessel,
            &l0_den_w,
            &receivers,
            num_nodes,
        );

        let l0_conv_mask = self.tensor_as::<T>("interactions.0.conv_tp.output_mask")?;
        let mut scatter0 = vec![T::zero(); num_nodes * 16 * f];
        self.conv_tp_plans[0].forward(
            &lin_up0,
            &edge_attrs,
            &rad0.weights,
            &l0_conv_mask,
            &senders,
            &receivers,
            &mut scatter0,
        );

        let l0_lin_w = self.tensor_as::<T>("interactions.0.linear.weight")?;
        let l0_lin_mask = self.tensor_as::<T>("interactions.0.linear.output_mask")?;
        let mut lin_msg0 = vec![T::zero(); num_nodes * 16 * f];
        layer0_hidden_linear_norm(&scatter0, &rho0, f, &l0_lin_w, &l0_lin_mask, &mut lin_msg0);

        let l0_sel_w = self.tensor_as::<T>("interactions.0.skip_tp.weight")?;
        let l0_sel_mask = self.tensor_as::<T>("interactions.0.skip_tp.output_mask")?;
        let mut sel0 = vec![T::zero(); num_nodes * 16 * f];
        hidden_message_selector(
            &lin_msg0,
            &type_ids,
            e_count,
            f,
            &l0_sel_w,
            &l0_sel_mask,
            &mut sel0,
        );

        let mut prod0_in = vec![T::zero(); num_nodes * 16 * f];
        reshape_blocks_to_ell_channel(&sel0, f, &mut prod0_in);
        let mut prod0_raw = vec![T::zero(); num_nodes * 4 * f];
        prod0.replay(&prod0_in, None, &mut prod0_raw, &mut scratch)?;
        let mut prod0_sym = vec![T::zero(); num_nodes * 4 * f];
        transpose_prod0_to_sv(&prod0_raw, f, &mut prod0_sym);

        let p0_lin_w = self.tensor_as::<T>("products.0.linear.weight")?;
        let p0_lin_mask = self.tensor_as::<T>("products.0.linear.output_mask")?;
        let mut h0 = vec![T::zero(); num_nodes * 4 * f];
        scalar_vector_linear(&prod0_sym, f, &p0_lin_w, &p0_lin_mask, &mut h0);

        // --- Layer 1 forward ---
        let l1_lin_up_w = self.tensor_as::<T>("interactions.1.linear_up.weight")?;
        let l1_lin_up_mask = self.tensor_as::<T>("interactions.1.linear_up.output_mask")?;
        let mut lin_up1 = vec![T::zero(); num_nodes * 4 * f];
        scalar_vector_linear(&h0, f, &l1_lin_up_w, &l1_lin_up_mask, &mut lin_up1);

        let l1_w0 = self.tensor_as::<T>("interactions.1.conv_tp_weights.layer0.weight")?;
        let l1_w1 = self.tensor_as::<T>("interactions.1.conv_tp_weights.layer1.weight")?;
        let l1_w2 = self.tensor_as::<T>("interactions.1.conv_tp_weights.layer2.weight")?;
        let l1_w3 = self.tensor_as::<T>("interactions.1.conv_tp_weights.layer3.weight")?;
        let mlp1 = RadialMlpWeights {
            in_dim: self.num_bessel,
            hidden_dim: h,
            out_dim: 10 * f,
            w0: &l1_w0,
            w1: &l1_w1,
            w2: &l1_w2,
            w3: &l1_w3,
        };
        let rad1 = radial_mlp_forward(&mlp1, &edge_feats, num_edges);
        let l1_den_w = self.tensor_as::<T>("interactions.1.density_fn.layer0.weight")?;
        let (rho1, z_den1) = density_forward(
            &edge_feats,
            self.num_bessel,
            &l1_den_w,
            &receivers,
            num_nodes,
        );

        let l1_conv_mask = self.tensor_as::<T>("interactions.1.conv_tp.output_mask")?;
        let mut scatter1 = vec![T::zero(); num_nodes * 40 * f];
        self.conv_tp_plans[1].forward(
            &lin_up1,
            &edge_attrs,
            &rad1.weights,
            &l1_conv_mask,
            &senders,
            &receivers,
            &mut scatter1,
        );

        let l1_lin_w = self.tensor_as::<T>("interactions.1.linear.weight")?;
        let l1_lin_mask = self.tensor_as::<T>("interactions.1.linear.output_mask")?;
        let mut lin_msg1 = vec![T::zero(); num_nodes * 16 * f];
        layer1_hidden_linear_norm(&scatter1, &rho1, f, &l1_lin_w, &l1_lin_mask, &mut lin_msg1);

        let mut prod1_in = vec![T::zero(); num_nodes * 16 * f];
        reshape_blocks_to_ell_channel(&lin_msg1, f, &mut prod1_in);
        let mut prod1_sym = vec![T::zero(); num_nodes * f];
        prod1.replay(&prod1_in, None, &mut prod1_sym, &mut scratch)?;

        let p1_lin_w = self.tensor_as::<T>("products.1.linear.weight")?;
        let p1_lin_mask = self.tensor_as::<T>("products.1.linear.output_mask")?;
        let mut h1 = vec![T::zero(); num_nodes * f];
        masked_linear(
            &prod1_sym,
            f,
            f,
            f,
            &p1_lin_w,
            &p1_lin_mask,
            1.0 / (f as f64).sqrt(),
            &mut h1,
        );

        let l1_skip_w = self.tensor_as::<T>("interactions.1.skip_tp.weight")?;
        let l1_skip_mask = self.tensor_as::<T>("interactions.1.skip_tp.output_mask")?;
        scalar_residual_skip_add(
            &h0,
            &type_ids,
            e_count,
            f,
            &l1_skip_w,
            &l1_skip_mask,
            &mut h1,
        );

        // --- Readouts & Energy Assembly (Kahan f64 sum) ---
        let r0_w = self.tensor_as::<T>("readouts.0.linear.weight")?;
        let r0_mask = self.tensor_as::<T>("readouts.0.linear.output_mask")?;
        let mut r0_out = vec![T::zero(); num_nodes];
        masked_linear(
            &h0,
            4 * f,
            f,
            1,
            &r0_w,
            &r0_mask,
            1.0 / (f as f64).sqrt(),
            &mut r0_out,
        );

        let r1_w1 = self.tensor_as::<T>("readouts.1.linear_1.weight")?;
        let r1_mask1 = self.tensor_as::<T>("readouts.1.linear_1.output_mask")?;
        let r1_w2 = self.tensor_as::<T>("readouts.1.linear_2.weight")?;
        let r1_mask2 = self.tensor_as::<T>("readouts.1.linear_2.output_mask")?;
        let mut r1_hidden = vec![T::zero(); num_nodes * r1_dim];
        masked_linear(
            &h1,
            f,
            f,
            r1_dim,
            &r1_w1,
            &r1_mask1,
            1.0 / (f as f64).sqrt(),
            &mut r1_hidden,
        );
        let mut r1_silu_d = vec![T::zero(); r1_hidden.len()];
        for (v, d) in r1_hidden.iter_mut().zip(&mut r1_silu_d) {
            (*v, *d) = scaled_silu_with_deriv(*v);
        }
        let mut r1_out = vec![T::zero(); num_nodes];
        masked_linear(
            &r1_hidden,
            r1_dim,
            r1_dim,
            1,
            &r1_w2,
            &r1_mask2,
            1.0 / (r1_dim as f64).sqrt(),
            &mut r1_out,
        );

        let atomic_e = self.require_atomic_energies(e_count)?;
        let scale = self.require_scalar("scale_shift.scale")?;
        let shift = self.require_scalar("scale_shift.shift")?;
        let mut energy = 0.0_f64;
        let mut comp = 0.0_f64;
        for (node, &t) in type_ids.iter().enumerate() {
            let r_sum = r0_out[node].to_f64().unwrap_or(f64::NAN)
                + r1_out[node].to_f64().unwrap_or(f64::NAN);
            let node_e = atomic_e[t] + scale * (pair_node_energy[node] + r_sum) + shift;
            let y = node_e - comp;
            let sum = energy + y;
            comp = (sum - energy) - y;
            energy = sum;
        }

        // --- Explicit Reverse Pass ---
        let scale_t: T = cast_f64(scale);
        let bar_readout = vec![scale_t; num_nodes];

        let mut bar_h0 = vec![T::zero(); num_nodes * 4 * f];
        masked_linear_vjp(
            4 * f,
            f,
            1,
            &r0_w,
            &r0_mask,
            1.0 / (f as f64).sqrt(),
            &bar_readout,
            &mut bar_h0,
        );

        let mut bar_r1_hidden = vec![T::zero(); num_nodes * r1_dim];
        masked_linear_vjp(
            r1_dim,
            r1_dim,
            1,
            &r1_w2,
            &r1_mask2,
            1.0 / (r1_dim as f64).sqrt(),
            &bar_readout,
            &mut bar_r1_hidden,
        );
        for (g, &d) in bar_r1_hidden.iter_mut().zip(&r1_silu_d) {
            *g = *g * d;
        }
        let mut bar_h1 = vec![T::zero(); num_nodes * f];
        masked_linear_vjp(
            f,
            f,
            r1_dim,
            &r1_w1,
            &r1_mask1,
            1.0 / (f as f64).sqrt(),
            &bar_r1_hidden,
            &mut bar_h1,
        );

        // Layer 1 residual skip VJP -> adds directly into bar_h0 scalar slice.
        scalar_residual_skip_vjp(
            &type_ids,
            e_count,
            f,
            &l1_skip_w,
            &l1_skip_mask,
            &bar_h1,
            &mut bar_h0,
        );

        // Layer 1 product linear + symmetric product VJP.
        let mut bar_prod1_sym = vec![T::zero(); num_nodes * f];
        masked_linear_vjp(
            f,
            f,
            f,
            &p1_lin_w,
            &p1_lin_mask,
            1.0 / (f as f64).sqrt(),
            &bar_h1,
            &mut bar_prod1_sym,
        );
        let mut bar_prod1_in = vec![T::zero(); num_nodes * 16 * f];
        prod1.replay(
            &prod1_in,
            Some(&bar_prod1_sym),
            &mut bar_prod1_in,
            &mut scratch,
        )?;
        let mut bar_lin_msg1 = vec![T::zero(); num_nodes * 16 * f];
        reshape_ell_channel_to_blocks(&bar_prod1_in, f, &mut bar_lin_msg1);

        let mut bar_scatter1 = vec![T::zero(); num_nodes * 40 * f];
        let mut bar_rho1 = vec![T::zero(); num_nodes];
        layer1_hidden_linear_norm_vjp(
            &rho1,
            &lin_msg1,
            f,
            &l1_lin_w,
            &l1_lin_mask,
            &bar_lin_msg1,
            &mut bar_scatter1,
            &mut bar_rho1,
        );

        let mut bar_lin_up1 = vec![T::zero(); num_nodes * 4 * f];
        let mut bar_edge_attrs = vec![T::zero(); num_edges * SH_DIM_L3];
        let mut bar_edge_feats = vec![T::zero(); num_edges * self.num_bessel];
        let mut bar_r = vec![0.0_f64; num_edges];

        if direct_bar_r {
            let dw1_dr = radial_mlp_jvp_slopes(&mlp1, &rad1, &edge_slopes, num_edges);
            self.conv_tp_plans[1].vjp_direct_bar_r(
                &lin_up1,
                &edge_attrs,
                &rad1.weights,
                &dw1_dr,
                &l1_conv_mask,
                &senders,
                &receivers,
                &bar_scatter1,
                &mut bar_lin_up1,
                &mut bar_edge_attrs,
                &mut bar_r,
            );
            let drho1 = density_edge_slopes(&edge_slopes, self.num_bessel, &l1_den_w, &z_den1);
            for (e, &dst) in receivers.iter().enumerate() {
                bar_r[e] += (bar_rho1[dst] * drho1[e]).to_f64().unwrap_or(f64::NAN);
            }
        } else {
            let mut bar_w1 = vec![T::zero(); num_edges * 10 * f];
            self.conv_tp_plans[1].vjp_split(
                &lin_up1,
                &edge_attrs,
                &rad1.weights,
                &l1_conv_mask,
                &senders,
                &receivers,
                &bar_scatter1,
                &mut bar_lin_up1,
                &mut bar_edge_attrs,
                &mut bar_w1,
            );
            radial_mlp_vjp(&mlp1, &rad1, &bar_w1, num_edges, &mut bar_edge_feats);
            density_vjp(
                self.num_bessel,
                &l1_den_w,
                &receivers,
                &z_den1,
                &bar_rho1,
                &mut bar_edge_feats,
            );
        }

        // Layer 1 linear_up VJP adds into bar_h0.
        scalar_vector_linear_vjp(f, &l1_lin_up_w, &l1_lin_up_mask, &bar_lin_up1, &mut bar_h0);

        // --- Layer 0 reverse ---
        let mut bar_prod0_sym = vec![T::zero(); num_nodes * 4 * f];
        scalar_vector_linear_vjp(f, &p0_lin_w, &p0_lin_mask, &bar_h0, &mut bar_prod0_sym);
        let mut bar_prod0_raw = vec![T::zero(); num_nodes * 4 * f];
        transpose_sv_to_prod0(&bar_prod0_sym, f, &mut bar_prod0_raw);

        let mut bar_prod0_in = vec![T::zero(); num_nodes * 16 * f];
        prod0.replay(
            &prod0_in,
            Some(&bar_prod0_raw),
            &mut bar_prod0_in,
            &mut scratch,
        )?;
        let mut bar_sel0 = vec![T::zero(); num_nodes * 16 * f];
        reshape_ell_channel_to_blocks(&bar_prod0_in, f, &mut bar_sel0);

        let mut bar_lin_msg0 = vec![T::zero(); num_nodes * 16 * f];
        hidden_message_selector_vjp(
            &type_ids,
            e_count,
            f,
            &l0_sel_w,
            &l0_sel_mask,
            &bar_sel0,
            &mut bar_lin_msg0,
        );

        let mut bar_scatter0 = vec![T::zero(); num_nodes * 16 * f];
        let mut bar_rho0 = vec![T::zero(); num_nodes];
        layer0_hidden_linear_norm_vjp(
            &rho0,
            &lin_msg0,
            f,
            &l0_lin_w,
            &l0_lin_mask,
            &bar_lin_msg0,
            &mut bar_scatter0,
            &mut bar_rho0,
        );

        let mut bar_lin_up0 = vec![T::zero(); num_nodes * f];
        if direct_bar_r {
            let dw0_dr = radial_mlp_jvp_slopes(&mlp0, &rad0, &edge_slopes, num_edges);
            self.conv_tp_plans[0].vjp_direct_bar_r(
                &lin_up0,
                &edge_attrs,
                &rad0.weights,
                &dw0_dr,
                &l0_conv_mask,
                &senders,
                &receivers,
                &bar_scatter0,
                &mut bar_lin_up0,
                &mut bar_edge_attrs,
                &mut bar_r,
            );
            let drho0 = density_edge_slopes(&edge_slopes, self.num_bessel, &l0_den_w, &z_den0);
            for (e, &dst) in receivers.iter().enumerate() {
                bar_r[e] += (bar_rho0[dst] * drho0[e]).to_f64().unwrap_or(f64::NAN);
            }
        } else {
            let mut bar_w0 = vec![T::zero(); num_edges * 4 * f];
            self.conv_tp_plans[0].vjp_split(
                &lin_up0,
                &edge_attrs,
                &rad0.weights,
                &l0_conv_mask,
                &senders,
                &receivers,
                &bar_scatter0,
                &mut bar_lin_up0,
                &mut bar_edge_attrs,
                &mut bar_w0,
            );
            radial_mlp_vjp(&mlp0, &rad0, &bar_w0, num_edges, &mut bar_edge_feats);
            density_vjp(
                self.num_bessel,
                &l0_den_w,
                &receivers,
                &z_den0,
                &bar_rho0,
                &mut bar_edge_feats,
            );
        }

        // Single edge scatter in f64: bar_d = sh_vjp(d, bar_Y0 + bar_Y1) + unit * (bar_r0 + bar_r1 + scale * zbl_dr).
        let mut forces = vec![[0.0_f64; 3]; num_nodes];
        for (e, edge) in directed.iter().enumerate() {
            let mut total_bar_r = scale * zbl_dr[e];
            if direct_bar_r {
                total_bar_r += bar_r[e];
            } else {
                for k in 0..self.num_bessel {
                    total_bar_r += bar_edge_feats[e * self.num_bessel + k]
                        .to_f64()
                        .unwrap_or(f64::NAN)
                        * edge_slopes_f64[e * self.num_bessel + k];
                }
            }
            let bar_y: [f64; SH_DIM_L3] = std::array::from_fn(|m| {
                bar_edge_attrs[e * SH_DIM_L3 + m]
                    .to_f64()
                    .unwrap_or(f64::NAN)
            });
            let mut bar_d = sh_vjp_l3(edge.vector, &bar_y);
            for k in 0..3 {
                bar_d[k] += edge.unit[k] * total_bar_r;
                // F = -dE/dr with d = r_dst + shift - r_src => F_src += bar_d, F_dst -= bar_d.
                forces[edge.src][k] += bar_d[k];
                forces[edge.dst][k] -= bar_d[k];
            }
        }

        if !energy.is_finite() || forces.iter().flatten().any(|v| !v.is_finite()) {
            return Err("nonfinite energy or force in MP-0b evaluation".into());
        }
        Ok((energy, forces))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn det_vec(len: usize, seed: f64, amp: f64) -> Vec<f64> {
        (0..len)
            .map(|i| ((i as f64 + 1.0) * 0.173 + seed).sin() * amp)
            .collect()
    }

    /// Build exact real-SH Clebsch-Gordan plans for Layer 0 (4 paths) and Layer 1 (10 paths).
    ///
    /// Layer 0: `Fx0e x (1x0e+1x1o+1x2e+1x3o) -> Fx0e+Fx1o+Fx2e+Fx3o` (16 CG entries).
    /// Layer 1: `(Fx0e+Fx1o) x (1x0e+1x1o+1x2e+1x3o) -> 2x0e+3x1o+3x2e+2x3o` (86 CG entries).
    pub(crate) fn build_test_conv_tp_plans(f: usize) -> [ConvTpPlan; 2] {
        // Layer 0: identity couplings 0e x l -> l (1 + 3 + 5 + 7 = 16 CG entries).
        let mut l0_i = Vec::new();
        let mut l0_j = Vec::new();
        let mut l0_k = Vec::new();
        let mut l0_v = Vec::new();
        let mut cg_offs = [0usize; 4];
        let cg_lens = [1usize, 3, 5, 7];
        for (l, &dim) in cg_lens.iter().enumerate() {
            cg_offs[l] = l0_v.len();
            for m in 0..dim {
                l0_i.push(0);
                l0_j.push(m);
                l0_k.push(m);
                l0_v.push(1.0);
            }
        }
        let mut in1_seg = Vec::new();
        let mut in2_seg = Vec::new();
        let mut out_seg = Vec::new();
        let mut co = Vec::new();
        let mut cl = Vec::new();
        let mut wo = Vec::new();
        let mut pw = Vec::new();
        for l in 0..4 {
            let pw_l = ((2 * l + 1) as f64).sqrt();
            for c in 0..f {
                in1_seg.push(c);
                in2_seg.push(l);
                out_seg.push(l * f + c);
                co.push(cg_offs[l]);
                cl.push(cg_lens[l]);
                wo.push(l * f + c);
                pw.push(pw_l);
            }
        }
        let plan0 = ConvTpPlan::from_raw(
            &format!("{f}x0e"),
            "1x0e+1x1o+1x2e+1x3o",
            &format!("{f}x0e+{f}x1o+{f}x2e+{f}x3o"),
            4 * f,
            &in1_seg,
            &in2_seg,
            &out_seg,
            &co,
            &cl,
            &wo,
            &pw,
            &l0_i,
            &l0_j,
            &l0_k,
            &l0_v,
        )
        .unwrap();

        // Layer 1: 10 paths -> 86 CG entries covering all 10 output blocks:
        // Block 0 (0e): 0e x 0e -> 0e (1 entry)
        // Block 1 (0e): 1o x 1o -> 0e (3 entries: dot product / sqrt(3))
        // Block 2 (1o): 0e x 1o -> 1o (3 entries)
        // Block 3 (1o): 1o x 0e -> 1o (3 entries)
        // Block 4 (1o): 1o x 2e -> 1o (11 entries)
        // Block 5 (2e): 0e x 2e -> 2e (5 entries)
        // Block 6 (2e): 1o x 1o -> 2e (11 entries)
        // Block 7 (2e): 1o x 3o -> 2e (21 entries)
        // Block 8 (3o): 0e x 3o -> 3o (7 entries)
        // Block 9 (3o): 1o x 2e -> 3o (21 entries)
        // Total = 1 + 3 + 3 + 3 + 11 + 5 + 11 + 21 + 7 + 21 = 86 entries!
        let mut c1_i = Vec::new();
        let mut c1_j = Vec::new();
        let mut c1_k = Vec::new();
        let mut c1_v = Vec::new();
        let mut p_off = [0usize; 10];
        let mut p_len = [0usize; 10];

        let mut add_block = |b: usize, entries: &[(usize, usize, usize, f64)]| {
            p_off[b] = c1_v.len();
            p_len[b] = entries.len();
            for &(im, jm, km, val) in entries {
                c1_i.push(im);
                c1_j.push(jm);
                c1_k.push(km);
                c1_v.push(val);
            }
        };

        // Block 0: 0e x 0e -> 0e (1)
        add_block(0, &[(0, 0, 0, 1.0)]);
        // Block 1: 1o x 1o -> 0e (3)
        let inv_s3 = 1.0 / 3.0_f64.sqrt();
        add_block(
            1,
            &[(0, 0, 0, inv_s3), (1, 1, 0, inv_s3), (2, 2, 0, inv_s3)],
        );
        // Block 2: 0e x 1o -> 1o (3)
        add_block(2, &[(0, 0, 0, 1.0), (0, 1, 1, 1.0), (0, 2, 2, 1.0)]);
        // Block 3: 1o x 0e -> 1o (3)
        add_block(3, &[(0, 0, 0, 1.0), (1, 0, 1, 1.0), (2, 0, 2, 1.0)]);
        // Block 4: 1o x 2e -> 1o (11 non-zero entries)
        let mut e4 = Vec::new();
        for n in 0..11 {
            e4.push((
                n % 3,
                n % 5,
                (n / 4) % 3,
                0.3 * ((n as f64) * 0.7 - 1.0).cos(),
            ));
        }
        add_block(4, &e4);
        // Block 5: 0e x 2e -> 2e (5)
        add_block(
            5,
            &[
                (0, 0, 0, 1.0),
                (0, 1, 1, 1.0),
                (0, 2, 2, 1.0),
                (0, 3, 3, 1.0),
                (0, 4, 4, 1.0),
            ],
        );
        // Block 6: 1o x 1o -> 2e (11)
        let mut e6 = Vec::new();
        for n in 0..11 {
            e6.push((
                n % 3,
                (n * 2) % 3,
                n % 5,
                0.25 * ((n as f64) * 0.5 + 0.3).sin(),
            ));
        }
        add_block(6, &e6);
        // Block 7: 1o x 3o -> 2e (21)
        let mut e7 = Vec::new();
        for i in 0..3 {
            for j in 0..7 {
                e7.push((
                    i,
                    j,
                    (i + j) % 5,
                    0.2 * ((i * 7 + j) as f64 * 0.4 + 0.2).cos(),
                ));
            }
        }
        add_block(7, &e7);
        // Block 8: 0e x 3o -> 3o (7)
        let e8: Vec<_> = (0..7).map(|m| (0, m, m, 1.0)).collect();
        add_block(8, &e8);
        // Block 9: 1o x 2e -> 3o (21)
        let mut e9 = Vec::new();
        for n in 0..21 {
            e9.push((n % 3, n % 5, n % 7, 0.18 * ((n as f64) * 0.31 + 0.5).sin()));
        }
        add_block(9, &e9);
        assert_eq!(c1_v.len(), 86);

        // Path metadata: (in1_block: 0=scalar 1=vector, in2_l, out_l)
        let path_meta: [(usize, usize, usize); 10] = [
            (0, 0, 0),
            (1, 1, 0),
            (0, 1, 1),
            (1, 0, 1),
            (1, 2, 1),
            (0, 2, 2),
            (1, 1, 2),
            (1, 3, 2),
            (0, 3, 3),
            (1, 2, 3),
        ];
        let mut i1 = Vec::new();
        let mut i2 = Vec::new();
        let mut os = Vec::new();
        let mut c_o = Vec::new();
        let mut c_l = Vec::new();
        let mut w_o = Vec::new();
        let mut p_w = Vec::new();
        for (b, &(in1_blk, in2_l, out_l)) in path_meta.iter().enumerate() {
            let pw_b = ((2 * out_l + 1) as f64).sqrt();
            for c in 0..f {
                i1.push(in1_blk * f + c);
                i2.push(in2_l);
                os.push(b * f + c);
                c_o.push(p_off[b]);
                c_l.push(p_len[b]);
                w_o.push(b * f + c);
                p_w.push(pw_b);
            }
        }
        let plan1 = ConvTpPlan::from_raw(
            &format!("{f}x0e+{f}x1o"),
            "1x0e+1x1o+1x2e+1x3o",
            &format!("{f}x0e+{f}x0e+{f}x1o+{f}x1o+{f}x1o+{f}x2e+{f}x2e+{f}x2e+{f}x3o+{f}x3o"),
            10 * f,
            &i1,
            &i2,
            &os,
            &c_o,
            &c_l,
            &w_o,
            &p_w,
            &c1_i,
            &c1_j,
            &c1_k,
            &c1_v,
        )
        .unwrap();

        [plan0, plan1]
    }

    pub(crate) fn build_synthetic_mp0b_model(
        atomic_numbers: Vec<u32>,
        f: usize,
        h: usize,
        r1: usize,
    ) -> Mp0bModel {
        let e = atomic_numbers.len();
        let mut tensors = HashMap::new();
        let mut put = |name: &str, shape: Vec<usize>, values: Vec<f64>| {
            tensors.insert(name.to_string(), TensorRecord { shape, values });
        };

        put(
            "node_embedding.linear.weight",
            vec![e * f],
            det_vec(e * f, 0.1, 0.4),
        );
        put("node_embedding.linear.output_mask", vec![f], vec![1.0; f]);
        put(
            "atomic_energies_fn.atomic_energies",
            vec![e],
            det_vec(e, 0.2, 1.5),
        );
        put("scale_shift.scale", vec![], vec![1.15]);
        put("scale_shift.shift", vec![], vec![-0.07]);

        // Layer 0
        put(
            "interactions.0.linear_up.weight",
            vec![f * f],
            det_vec(f * f, 0.3, 0.35),
        );
        put(
            "interactions.0.linear_up.output_mask",
            vec![f],
            vec![1.0; f],
        );
        put(
            "interactions.0.conv_tp.output_mask",
            vec![16 * f],
            vec![1.0; 16 * f],
        );
        put(
            "interactions.0.conv_tp_weights.layer0.weight",
            vec![10, h],
            det_vec(10 * h, 0.4, 0.4),
        );
        put(
            "interactions.0.conv_tp_weights.layer1.weight",
            vec![h, h],
            det_vec(h * h, 0.5, 0.35),
        );
        put(
            "interactions.0.conv_tp_weights.layer2.weight",
            vec![h, h],
            det_vec(h * h, 0.6, 0.35),
        );
        put(
            "interactions.0.conv_tp_weights.layer3.weight",
            vec![h, 4 * f],
            det_vec(h * 4 * f, 0.7, 0.3),
        );
        put(
            "interactions.0.density_fn.layer0.weight",
            vec![10, 1],
            det_vec(10, 0.8, 0.5),
        );
        put(
            "interactions.0.linear.weight",
            vec![4 * f * f],
            det_vec(4 * f * f, 0.9, 0.3),
        );
        put(
            "interactions.0.linear.output_mask",
            vec![16 * f],
            vec![1.0; 16 * f],
        );
        put(
            "interactions.0.skip_tp.weight",
            vec![4 * f * e * f],
            det_vec(4 * f * e * f, 1.0, 0.3),
        );
        put(
            "interactions.0.skip_tp.output_mask",
            vec![16 * f],
            vec![1.0; 16 * f],
        );
        put(
            "products.0.linear.weight",
            vec![2 * f * f],
            det_vec(2 * f * f, 1.1, 0.3),
        );
        put(
            "products.0.linear.output_mask",
            vec![4 * f],
            vec![1.0; 4 * f],
        );

        // Layer 1
        put(
            "interactions.1.linear_up.weight",
            vec![2 * f * f],
            det_vec(2 * f * f, 1.2, 0.3),
        );
        put(
            "interactions.1.linear_up.output_mask",
            vec![4 * f],
            vec![1.0; 4 * f],
        );
        put(
            "interactions.1.conv_tp.output_mask",
            vec![40 * f],
            vec![1.0; 40 * f],
        );
        put(
            "interactions.1.conv_tp_weights.layer0.weight",
            vec![10, h],
            det_vec(10 * h, 1.3, 0.4),
        );
        put(
            "interactions.1.conv_tp_weights.layer1.weight",
            vec![h, h],
            det_vec(h * h, 1.4, 0.35),
        );
        put(
            "interactions.1.conv_tp_weights.layer2.weight",
            vec![h, h],
            det_vec(h * h, 1.5, 0.35),
        );
        put(
            "interactions.1.conv_tp_weights.layer3.weight",
            vec![h, 10 * f],
            det_vec(h * 10 * f, 1.6, 0.25),
        );
        put(
            "interactions.1.density_fn.layer0.weight",
            vec![10, 1],
            det_vec(10, 1.7, 0.5),
        );
        put(
            "interactions.1.linear.weight",
            vec![10 * f * f],
            det_vec(10 * f * f, 1.8, 0.25),
        );
        put(
            "interactions.1.linear.output_mask",
            vec![16 * f],
            vec![1.0; 16 * f],
        );
        put(
            "interactions.1.skip_tp.weight",
            vec![f * e * f],
            det_vec(f * e * f, 1.9, 0.35),
        );
        put("interactions.1.skip_tp.output_mask", vec![f], vec![1.0; f]);
        put(
            "products.1.linear.weight",
            vec![f * f],
            det_vec(f * f, 2.0, 0.3),
        );
        put("products.1.linear.output_mask", vec![f], vec![1.0; f]);

        // Readouts
        put("readouts.0.linear.weight", vec![f], det_vec(f, 2.1, 0.4));
        put("readouts.0.linear.output_mask", vec![1], vec![1.0]);
        put(
            "readouts.1.linear_1.weight",
            vec![f * r1],
            det_vec(f * r1, 2.2, 0.35),
        );
        put("readouts.1.linear_1.output_mask", vec![r1], vec![1.0; r1]);
        put(
            "readouts.1.linear_2.weight",
            vec![r1],
            det_vec(r1, 2.3, 0.45),
        );
        put("readouts.1.linear_2.output_mask", vec![1], vec![1.0]);

        // Sparse degree 1..3 symmetric contraction U and weight tensors (scalar & vector).
        drop(put);
        let insert = |map: &mut HashMap<String, TensorRecord>,
                      name: String,
                      shape: Vec<usize>,
                      values: Vec<f64>| {
            map.insert(name, TensorRecord { shape, values });
        };
        let add_scalar_u = |map: &mut HashMap<String, TensorRecord>, prefix: &str, seed: f64| {
            let mut u1 = vec![0.0; 16];
            u1[0] = 1.0;
            let mut u2 = vec![0.0; 16 * 16 * 2];
            // Param 0: l=0 scalar square + l=1 dot product (SO(3) invariant!)
            u2[0] = 1.0;
            for m in 1..4 {
                u2[(m * 16 + m) * 2 + 1] = 1.0 / 3.0_f64.sqrt();
            }
            for m in 4..9 {
                u2[(m * 16 + m) * 2] = 0.5;
            }
            let mut u3 = vec![0.0; 16 * 16 * 16];
            u3[0] = 1.0;
            for m in 1..4 {
                u3[(0 * 16 + m) * 16 + m] = 0.4;
            }
            for m in 9..16 {
                u3[(0 * 16 + m) * 16 + m] = 0.25;
            }
            insert(map, format!("{prefix}.U_matrix_1"), vec![16, 1], u1);
            insert(map, format!("{prefix}.U_matrix_2"), vec![16, 16, 2], u2);
            insert(map, format!("{prefix}.U_matrix_3"), vec![16, 16, 16, 1], u3);
            insert(
                map,
                format!("{prefix}.weights.0"),
                vec![e, 2, f],
                det_vec(e * 2 * f, seed, 0.3),
            );
            insert(
                map,
                format!("{prefix}.weights.1"),
                vec![e, 1, f],
                det_vec(e * f, seed + 0.1, 0.35),
            );
            insert(
                map,
                format!("{prefix}.weights_max"),
                vec![e, 1, f],
                det_vec(e * f, seed + 0.2, 0.25),
            );
        };
        let add_vector_u = |map: &mut HashMap<String, TensorRecord>, prefix: &str, seed: f64| {
            let mut u1 = vec![0.0; 3 * 16];
            for m in 0..3 {
                u1[m * 16 + (1 + m)] = 1.0;
            }
            let mut u2 = vec![0.0; 3 * 16 * 16];
            for m in 0..3 {
                u2[(m * 16 + 0) * 16 + (1 + m)] = 0.7;
            }
            let mut u3 = vec![0.0; 3 * 16 * 16 * 16];
            for m in 0..3 {
                u3[((m * 16 + 0) * 16 + 0) * 16 + (1 + m)] = 0.3;
            }
            insert(map, format!("{prefix}.U_matrix_1"), vec![3, 16, 1], u1);
            insert(map, format!("{prefix}.U_matrix_2"), vec![3, 16, 16, 1], u2);
            insert(
                map,
                format!("{prefix}.U_matrix_3"),
                vec![3, 16, 16, 16, 1],
                u3,
            );
            insert(
                map,
                format!("{prefix}.weights.0"),
                vec![e, 1, f],
                det_vec(e * f, seed, 0.3),
            );
            insert(
                map,
                format!("{prefix}.weights.1"),
                vec![e, 1, f],
                det_vec(e * f, seed + 0.1, 0.35),
            );
            insert(
                map,
                format!("{prefix}.weights_max"),
                vec![e, 1, f],
                det_vec(e * f, seed + 0.2, 0.25),
            );
        };

        add_scalar_u(
            &mut tensors,
            "products.0.symmetric_contractions.contractions.0",
            3.1,
        );
        add_vector_u(
            &mut tensors,
            "products.0.symmetric_contractions.contractions.1",
            3.5,
        );
        add_scalar_u(
            &mut tensors,
            "products.1.symmetric_contractions.contractions.0",
            4.1,
        );

        let block_names = |prefix: &str, kind: &str, outputs: usize| ContractionBlockNames {
            kind: kind.to_string(),
            outputs,
            u_tensors: [
                format!("{prefix}.U_matrix_1"),
                format!("{prefix}.U_matrix_2"),
                format!("{prefix}.U_matrix_3"),
            ],
            weight_tensors: [
                format!("{prefix}.weights.0"),
                format!("{prefix}.weights.1"),
                format!("{prefix}.weights_max"),
            ],
        };

        Mp0bModel {
            schema: MP0B_SCHEMA.to_string(),
            type_names: atomic_numbers.iter().map(|z| format!("Z{z}")).collect(),
            atomic_numbers,
            cutoff: MP0B_CUTOFF,
            l_max: MP0B_L_MAX,
            num_bessel: MP0B_NUM_BESSEL,
            polynomial_cutoff_p: 5,
            use_agnesi: true,
            pair_repulsion_cutoff_p: Some(5),
            num_features: f,
            mlp_hidden: h,
            readout1_hidden: r1,
            sh_normalization: "component".to_string(),
            conv_tp_plans: build_test_conv_tp_plans(f),
            product0_blocks: vec![
                block_names(
                    "products.0.symmetric_contractions.contractions.0",
                    "scalar",
                    1,
                ),
                block_names(
                    "products.0.symmetric_contractions.contractions.1",
                    "vector",
                    3,
                ),
            ],
            product1_blocks: vec![block_names(
                "products.1.symmetric_contractions.contractions.0",
                "scalar",
                1,
            )],
            tensors,
        }
    }

    #[test]
    fn mp0b_end_to_end_fd_split_vs_direct_and_invariants() -> Result<()> {
        // Small-channel model exercising EVERY production stage: Agnesi, 10 Bessels, ZBL,
        // l=0..3 SH, 4-layer scaled-SiLU radial MLP, density + density VJP, 10-path Layer 1 CG,
        // degree 1-3 scalar+vector Product, residual skip, readout0 + readout1, Kahan sum.
        let model = build_synthetic_mp0b_model(vec![8, 14], 4, 8, 4);
        model.validate(false)?;

        // Positions include a close pair (r = 1.45 Å < ZBL cutoff 1.77 Å) so ZBL is active,
        // a periodic image pair across x (cell_x = 4.2 Å < 6 Å), and an isolated atom (atom 3).
        let positions = [
            [0.0, 0.0, 0.0],
            [1.3, 0.65, 0.1],
            [0.2, 1.8, 1.4],
            [0.0, 11.0, 11.0],
        ];
        let cell = [[4.2, 0.0, 0.0], [0.0, 22.0, 0.0], [0.0, 0.0, 22.0]];
        let pbc = [true, false, false];
        let atoms = [8, 14, 14, 8];

        let directed = build_directed_edges(&positions, &cell, pbc, model.cutoff)?;
        assert!(
            directed.iter().any(|e| e.distance < 1.77),
            "ZBL must be active"
        );
        assert!(
            directed.iter().any(|e| e.shift != [0, 0, 0]),
            "periodic image edges must be present"
        );
        let fixed: Vec<Edge> = directed.iter().map(|e| (e.src, e.dst, e.shift)).collect();

        let (e_split, f_split) =
            model.evaluate::<f64>(&positions, &cell, pbc, &atoms, Some(&fixed))?;
        let (e_direct, f_direct) =
            model.evaluate_direct_bar_r::<f64>(&positions, &cell, pbc, &atoms, Some(&fixed))?;
        assert!((e_split - e_direct).abs() < 1e-13);
        for (a, b) in f_split.iter().zip(&f_direct) {
            for k in 0..3 {
                assert!(
                    (a[k] - b[k]).abs() < 1e-12,
                    "split vs direct mismatch: {a:?} vs {b:?}"
                );
            }
        }

        // Net force == 0 (translation invariance).
        for k in 0..3 {
            assert!(f_split.iter().map(|v| v[k]).sum::<f64>().abs() < 1e-11);
        }

        // Full central-FD sweep over EVERY atom and Cartesian axis at h = 1e-4, 1e-5, 1e-6.
        for i in 0..positions.len() {
            for k in 0..3 {
                let close = [1e-4, 1e-5, 1e-6].map(|h| {
                    let mut p = positions;
                    p[i][k] += h;
                    let (ep, _) = model
                        .evaluate::<f64>(&p, &cell, pbc, &atoms, Some(&fixed))
                        .unwrap();
                    p[i][k] -= 2.0 * h;
                    let (em, _) = model
                        .evaluate::<f64>(&p, &cell, pbc, &atoms, Some(&fixed))
                        .unwrap();
                    let fd = (em - ep) / (2.0 * h);
                    (fd - f_split[i][k]).abs() < 1e-7 * (1.0 + fd.abs())
                });
                assert!(
                    close[1] && (close[0] || close[2]),
                    "MP-0b FD failed at atom {i}, axis {k}, analytic={}",
                    f_split[i][k]
                );
            }
        }

        // Translation invariance & atom/edge permutation equivariance.
        let shifted = positions.map(|v| [v[0] + 1.7, v[1] - 2.3, v[2] + 0.9]);
        let (e_shift, f_shift) = model.evaluate::<f64>(&shifted, &cell, pbc, &atoms, None)?;
        assert!((e_shift - e_split).abs() < 1e-12);
        for (a, b) in f_shift.iter().zip(&f_split) {
            for k in 0..3 {
                assert!((a[k] - b[k]).abs() < 1e-12);
            }
        }

        let perm = [2usize, 0, 3, 1];
        let p_perm: Vec<Vec3> = perm.iter().map(|&old| positions[old]).collect();
        let a_perm: Vec<u32> = perm.iter().map(|&old| atoms[old]).collect();
        let (e_perm, f_perm) = model.evaluate::<f64>(&p_perm, &cell, pbc, &a_perm, None)?;
        assert!((e_perm - e_split).abs() < 1e-12);
        for (new_i, &old_i) in perm.iter().enumerate() {
            for k in 0..3 {
                assert!((f_perm[new_i][k] - f_split[old_i][k]).abs() < 1e-12);
            }
        }

        // f32 vs f64 parity.
        let (e_f32, f_f32) = model.evaluate::<f32>(&positions, &cell, pbc, &atoms, Some(&fixed))?;
        assert!((e_f32 - e_split).abs() < 1e-4 * (1.0 + e_split.abs()));
        for (a, b) in f_f32.iter().zip(&f_split) {
            for k in 0..3 {
                assert!(
                    (a[k] - b[k]).abs() < 1e-4 * (1.0 + b[k].abs()),
                    "f32 vs f64 force mismatch: {} vs {}",
                    a[k],
                    b[k]
                );
            }
        }

        // Cutoff behavior: moving atom 1 beyond 6 Å under non-PBC eliminates interaction & force.
        let far = [[0.0, 0.0, 0.0], [6.05, 0.0, 0.0]];
        let (e_far, f_far) = model.evaluate::<f64>(&far, &cell, [false; 3], &[8, 14], None)?;
        assert!(e_far.is_finite());
        assert_eq!(f_far, vec![[0.0; 3]; 2]);
        Ok(())
    }

    #[test]
    fn mp0b_full_production_dimensions_validate_and_match_fd() -> Result<()> {
        // Exact production dimensions: 89 elements, 128 features, l_max=3, 10 Bessel,
        // 64 radial MLP hidden, 16 readout1 hidden, 6.0 Å cutoff, 64 named tensors.
        let species: Vec<u32> = (1..=MP0B_NUM_ELEMENTS as u32).collect();
        let model = build_synthetic_mp0b_model(
            species,
            MP0B_NUM_FEATURES,
            MP0B_MLP_HIDDEN,
            MP0B_READOUT1_HIDDEN,
        );
        assert_eq!(model.tensors.len(), 57);
        model.validate(true)?;

        let positions = [[0.0, 0.0, 0.0], [1.4, 0.6, -0.3]];
        let cell = [[20.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 20.0]];
        let pbc = [false; 3];
        let atoms = [14u32, 8u32];
        let fixed = [(0, 1, [0, 0, 0]), (1, 0, [0, 0, 0])];

        let (e64, f64_val) = model.evaluate::<f64>(&positions, &cell, pbc, &atoms, Some(&fixed))?;
        let (e32, f32_val) = model.evaluate::<f32>(&positions, &cell, pbc, &atoms, Some(&fixed))?;
        assert!(e64.is_finite() && e32.is_finite());
        assert!((e32 - e64).abs() < 1e-3 * (1.0 + e64.abs()));
        for k in 0..3 {
            assert!((f64_val[0][k] + f64_val[1][k]).abs() < 1e-10);
            assert!((f32_val[0][k] - f64_val[0][k]).abs() < 1e-3 * (1.0 + f64_val[0][k].abs()));
        }

        // Directional central finite difference along a non-axis-aligned tangent.
        let dir = [[0.3, -0.5, 0.2], [-0.4, 0.1, 0.6]];
        let analytic: f64 = f64_val
            .iter()
            .zip(&dir)
            .map(|(f, d)| -(f[0] * d[0] + f[1] * d[1] + f[2] * d[2]))
            .sum();
        let close = [1e-4, 1e-5, 1e-6].map(|h| {
            let plus: [Vec3; 2] =
                std::array::from_fn(|i| std::array::from_fn(|k| positions[i][k] + h * dir[i][k]));
            let minus: [Vec3; 2] =
                std::array::from_fn(|i| std::array::from_fn(|k| positions[i][k] - h * dir[i][k]));
            let (ep, _) = model
                .evaluate::<f64>(&plus, &cell, pbc, &atoms, Some(&fixed))
                .unwrap();
            let (em, _) = model
                .evaluate::<f64>(&minus, &cell, pbc, &atoms, Some(&fixed))
                .unwrap();
            let fd = (ep - em) / (2.0 * h);
            (fd - analytic).abs() < 1e-7 * (1.0 + fd.abs())
        });
        assert!(
            close[1] && (close[0] || close[2]),
            "production-dim directional FD failed: analytic={analytic}"
        );
        Ok(())
    }

    #[test]
    fn mp0b_so3_rotation_invariance_and_equivariance() -> Result<()> {
        // Use exact SO(3)-equivariant CG couplings (zeroing the 4 non-3j synthetic blocks 4, 6, 7, 9
        // while keeping all exact l=0..3 equivariant blocks 0, 1, 2, 3, 5, 8 and SO(3)-invariant U tensors).
        let mut model = build_synthetic_mp0b_model(vec![8, 14], 4, 8, 4);
        let f = model.num_features;
        let l1_w = model
            .tensors
            .get_mut("interactions.1.linear.weight")
            .unwrap();
        for blk in [4usize, 6, 7, 9] {
            let start = blk * f * f;
            l1_w.values[start..start + f * f].fill(0.0);
        }
        model.validate(false)?;

        let positions = [[0.0, 0.0, 0.0], [1.35, 0.62, -0.25], [-0.4, 1.75, 1.1]];
        let cell = [[4.5, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 20.0]];
        let pbc = [true, false, false];
        let atoms = [8, 14, 14];

        // Rodrigues rotation by 0.89 rad around normalized [2, -1, 3].
        let norm = (4.0_f64 + 1.0 + 9.0).sqrt();
        let [ux, uy, uz] = [2.0 / norm, -1.0 / norm, 3.0 / norm];
        let (s, c) = 0.89_f64.sin_cos();
        let t = 1.0 - c;
        let rot = [
            [c + ux * ux * t, ux * uy * t - uz * s, ux * uz * t + uy * s],
            [uy * ux * t + uz * s, c + uy * uy * t, uy * uz * t - ux * s],
            [uz * ux * t - uy * s, uz * uy * t + ux * s, c + uz * uz * t],
        ];
        let apply = |v: Vec3| -> Vec3 {
            std::array::from_fn(|i| rot[i][0] * v[0] + rot[i][1] * v[1] + rot[i][2] * v[2])
        };

        let (e0, f0) = model.evaluate::<f64>(&positions, &cell, pbc, &atoms, None)?;
        let pos_r = positions.map(apply);
        let cell_r = cell.map(apply);
        let (er, fr) = model.evaluate::<f64>(&pos_r, &cell_r, pbc, &atoms, None)?;

        assert!((er - e0).abs() < 1e-11, "SO(3) energy drift: {er} vs {e0}");
        for (a, b) in f0.iter().zip(&fr) {
            let ra = apply(*a);
            for k in 0..3 {
                assert!(
                    (ra[k] - b[k]).abs() < 1e-11,
                    "SO(3) force equivariance mismatch: {ra:?} vs {b:?}"
                );
            }
        }
        Ok(())
    }
}
