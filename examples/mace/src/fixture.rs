//! Reproducible tiny `f64` fixture and independent scalar reference for the
//! tensor contractions of one MACE message-passing layer with placeholder
//! coefficients.
//!
//! Provenance: the graph topology, coupling paths, deterministic coefficient
//! generator, edge permutations, and error tolerances follow the shared
//! fixture in `tensor4all/strided-rs`
//! (`strided-multilinear/examples/sparse_message_vjp/fixture.rs`, issue #626)
//! so both the kernel-level `strided-multilinear` example and this
//! application-level `tenferro` example verify the exact same numerical
//! contract.
//!
//! ## Index conventions and memory layout
//!
//! `tenferro::Tensor` stores elements in column-major order (axis 0 has
//! unit stride). Storing the lane/feature axis on axis 0 gives the exact same
//! flat element order as the row-major `[batch, segments, lanes]` convention
//! of `strided-multilinear`:
//!
//! - `x`, `grad_x`: column-major `[LANES, X_SEGMENTS, NODES]`
//!   (`offset = lane + LANES * (x_seg + X_SEGMENTS * node)`).
//! - `Y`, `grad_Y`: column-major `[Y_SEGMENTS, EDGES]`
//!   (`offset = y_seg + Y_SEGMENTS * edge`), broadcast over `LANES`.
//! - `W`, `grad_W`: column-major `[LANES, W_SEGMENTS, EDGES]`
//!   (`offset = lane + LANES * (w_seg + W_SEGMENTS * edge)`).
//! - `h`, `g` (output cotangent): column-major `[LANES, H_SEGMENTS, NODES]`
//!   (`offset = lane + LANES * (out_seg + H_SEGMENTS * node)`).
//! - `senders`, `receivers`: column-major `i64` tensors of shape `[EDGES, 1]`.

use tenferro_tensor::{GatherConfig, ScatterConfig, Tensor};

use crate::Result;

/// Number of atoms (nodes) in the tiny fixture graph.
pub const NODES: usize = 5;
/// Number of directed edges in the tiny fixture graph.
pub const EDGES: usize = 9;
/// Number of input feature segments in `x`.
pub const X_SEGMENTS: usize = 2;
/// Number of output message segments in `h`.
pub const H_SEGMENTS: usize = 2;
/// Number of angular-feature segments in `Y`.
pub const Y_SEGMENTS: usize = 3;
/// Number of radial-weight segments in `W`.
pub const W_SEGMENTS: usize = 2;
/// Number of feature channels (lanes) per segment.
pub const LANES: usize = 3;

/// Scale-relative tolerance for comparing AD, explicit, reordered, and scalar
/// reference outputs (`|actual - expected| <= TOLERANCE * max(|expected|, 1)`).
pub const TOLERANCE: f64 = 1e-12;
/// Central finite-difference step size for directional derivative verification.
pub const FINITE_DIFFERENCE_EPSILON: f64 = 1e-6;
/// Scale-relative tolerance for directional central finite-difference checks.
pub const FINITE_DIFFERENCE_TOLERANCE: f64 = 1e-6;

/// One nonzero coupling path with a placeholder coefficient:
/// `h[recv, out, lane] += coefficient * x[src, x, lane] * Y[edge, y] * W[edge, w, lane]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PathDef {
    pub x: usize,
    pub y: usize,
    pub w: usize,
    pub out: usize,
    pub coefficient: f64,
}

/// Four coupling paths with placeholder coefficients; two accumulate into
/// output segment `0` and two accumulate into output segment `1`.
pub const PATHS: [PathDef; 4] = [
    PathDef {
        x: 0,
        y: 0,
        w: 0,
        out: 0,
        coefficient: 1.0,
    },
    PathDef {
        x: 1,
        y: 1,
        w: 1,
        out: 1,
        coefficient: -0.5,
    },
    PathDef {
        x: 0,
        y: 2,
        w: 1,
        out: 0,
        coefficient: 0.25,
    },
    PathDef {
        x: 1,
        y: 0,
        w: 0,
        out: 1,
        coefficient: 0.75,
    },
];

/// Directed graph topology (`senders[e] -> receivers[e]` for each edge `e`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Graph {
    pub senders: Vec<i64>,
    pub receivers: Vec<i64>,
}

/// Canonical edge list: senders 0 and 2 each emit three edges, and receivers
/// 0, 1, 2, and 3 each receive two incoming edges.
pub const CANONICAL_SENDERS: [i64; EDGES] = [0, 0, 1, 2, 2, 2, 3, 4, 0];
pub const CANONICAL_RECEIVERS: [i64; EDGES] = [1, 2, 0, 1, 2, 3, 4, 0, 3];

/// Canonical edge ordering (`new_edge -> canonical_edge`).
pub const EDGE_ORDER_A: [usize; EDGES] = [0, 1, 2, 3, 4, 5, 6, 7, 8];
/// Permuted edge ordering (`new_edge -> canonical_edge`).
pub const EDGE_ORDER_B: [usize; EDGES] = [8, 3, 0, 5, 1, 7, 2, 4, 6];

/// Build the fixture graph in the given edge permutation.
pub fn graph(edge_order: &[usize]) -> Graph {
    assert_eq!(edge_order.len(), EDGES);
    Graph {
        senders: edge_order
            .iter()
            .map(|&edge| CANONICAL_SENDERS[edge])
            .collect(),
        receivers: edge_order
            .iter()
            .map(|&edge| CANONICAL_RECEIVERS[edge])
            .collect(),
    }
}

/// Synthetic `f64` inputs in flat column-major layout.
#[derive(Clone, Debug, PartialEq)]
pub struct Inputs {
    /// Sender node features, column-major `[LANES, X_SEGMENTS, NODES]`.
    pub x: Vec<f64>,
    /// Angular edge features, column-major `[Y_SEGMENTS, EDGES]`.
    pub y: Vec<f64>,
    /// Radial edge weights, column-major `[LANES, W_SEGMENTS, EDGES]`.
    pub w: Vec<f64>,
    /// Fixed output cotangent `g`, column-major `[LANES, H_SEGMENTS, NODES]`.
    pub cotangent: Vec<f64>,
}

/// Tangent direction `(dx, dY, dW)` for directional finite-difference checks.
#[derive(Clone, Debug, PartialEq)]
pub struct Tangent {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub w: Vec<f64>,
}

/// Message output `h`, scalar loss `sum(g * h)`, and gradients `(grad_x, grad_y, grad_w)`.
#[derive(Clone, Debug, PartialEq)]
pub struct Outputs {
    pub h: Vec<f64>,
    pub loss: f64,
    pub grad_x: Vec<f64>,
    pub grad_y: Vec<f64>,
    pub grad_w: Vec<f64>,
}

impl Outputs {
    pub fn zeros(nodes: usize, edges: usize) -> Self {
        Self {
            h: vec![0.0; LANES * H_SEGMENTS * nodes],
            loss: 0.0,
            grad_x: vec![0.0; LANES * X_SEGMENTS * nodes],
            grad_y: vec![0.0; Y_SEGMENTS * edges],
            grad_w: vec![0.0; LANES * W_SEGMENTS * edges],
        }
    }
}

/// Concrete `tenferro::Tensor` bundle matching a `(Graph, Inputs)` pair.
pub struct TensorInputs {
    pub x: Tensor,
    pub y: Tensor,
    pub w: Tensor,
    pub g: Tensor,
    pub senders: Tensor,
    pub receivers: Tensor,
}

impl TensorInputs {
    pub fn from_fixture(graph: &Graph, inputs: &Inputs) -> Result<Self> {
        let edges = graph.senders.len();
        if graph.receivers.len() != edges {
            return Err("senders and receivers lengths must match".into());
        }
        Ok(Self {
            x: Tensor::from_vec_col_major(vec![LANES, X_SEGMENTS, NODES], inputs.x.clone())?,
            y: Tensor::from_vec_col_major(vec![Y_SEGMENTS, edges], inputs.y.clone())?,
            w: Tensor::from_vec_col_major(vec![LANES, W_SEGMENTS, edges], inputs.w.clone())?,
            g: Tensor::from_vec_col_major(
                vec![LANES, H_SEGMENTS, NODES],
                inputs.cotangent.clone(),
            )?,
            senders: Tensor::from_vec_col_major(vec![edges, 1], graph.senders.clone())?,
            receivers: Tensor::from_vec_col_major(vec![edges, 1], graph.receivers.clone())?,
        })
    }
}

/// Flat offset into a column-major `[LANES, segments, batch]` buffer.
#[inline]
pub const fn node_or_edge_offset(
    batch: usize,
    segment: usize,
    segments: usize,
    lane: usize,
) -> usize {
    lane + LANES * (segment + segments * batch)
}

/// Flat offset into a column-major `[Y_SEGMENTS, EDGES]` buffer.
#[inline]
pub const fn angular_offset(edge: usize, segment: usize) -> usize {
    segment + Y_SEGMENTS * edge
}

/// Deterministic small `f64` values in `[-1.125, 1.125]` (exact dyadic rationals
/// with denominator 16, matching `strided-rs#626`).
fn fill(len: usize, phase: i64) -> Vec<f64> {
    (0..len)
        .map(|index| {
            let numerator = ((index as i64 * 19 + phase * 31) % 37) - 18;
            numerator as f64 / 16.0
        })
        .collect()
}

pub fn reorder_edge_rows(canonical: &[f64], edge_order: &[usize], row_len: usize) -> Vec<f64> {
    let mut out = vec![0.0; edge_order.len() * row_len];
    for (new_edge, &old_edge) in edge_order.iter().enumerate() {
        out[new_edge * row_len..(new_edge + 1) * row_len]
            .copy_from_slice(&canonical[old_edge * row_len..(old_edge + 1) * row_len]);
    }
    out
}

/// Build synthetic inputs with `Y` and `W` ordered according to `edge_order`.
pub fn inputs(edge_order: &[usize]) -> Inputs {
    assert_eq!(edge_order.len(), EDGES);
    let x = fill(NODES * X_SEGMENTS * LANES, 1);
    let canonical_y = fill(EDGES * Y_SEGMENTS, 2);
    let canonical_w = fill(EDGES * W_SEGMENTS * LANES, 3);
    let y = reorder_edge_rows(&canonical_y, edge_order, Y_SEGMENTS);
    let w = reorder_edge_rows(&canonical_w, edge_order, W_SEGMENTS * LANES);
    let cotangent = fill(NODES * H_SEGMENTS * LANES, 4);
    Inputs { x, y, w, cotangent }
}

/// Build a deterministic tangent direction `(dx, dY, dW)` ordered according to
/// `edge_order` so directional derivatives are invariant under edge reordering.
pub fn tangent(edge_order: &[usize]) -> Tangent {
    assert_eq!(edge_order.len(), EDGES);
    let x = fill(NODES * X_SEGMENTS * LANES, 5);
    let canonical_y = fill(EDGES * Y_SEGMENTS, 6);
    let canonical_w = fill(EDGES * W_SEGMENTS * LANES, 7);
    let y = reorder_edge_rows(&canonical_y, edge_order, Y_SEGMENTS);
    let w = reorder_edge_rows(&canonical_w, edge_order, W_SEGMENTS * LANES);
    Tangent { x, y, w }
}

/// Independent scalar reference implementing the forward message, scalar loss
/// `L = sum(g * h)`, and analytic gradients `(grad_x, grad_y, grad_w)`.
pub fn reference(graph: &Graph, inputs: &Inputs) -> Outputs {
    let edges = graph.senders.len();
    assert_eq!(graph.receivers.len(), edges);
    let mut outputs = Outputs::zeros(NODES, edges);
    for (edge, (&sender, &receiver)) in graph.senders.iter().zip(&graph.receivers).enumerate() {
        let src = sender as usize;
        let recv = receiver as usize;
        for path in &PATHS {
            for lane in 0..LANES {
                let x_idx = node_or_edge_offset(src, path.x, X_SEGMENTS, lane);
                let y_idx = angular_offset(edge, path.y);
                let w_idx = node_or_edge_offset(edge, path.w, W_SEGMENTS, lane);
                let h_idx = node_or_edge_offset(recv, path.out, H_SEGMENTS, lane);

                let x = inputs.x[x_idx];
                let y = inputs.y[y_idx];
                let w = inputs.w[w_idx];
                let g = inputs.cotangent[h_idx];
                let c = path.coefficient;

                outputs.h[h_idx] += c * x * y * w;
                outputs.grad_x[x_idx] += c * y * w * g;
                outputs.grad_y[y_idx] += c * x * w * g;
                outputs.grad_w[w_idx] += c * x * y * g;
            }
        }
    }
    outputs.loss = dot(&outputs.h, &inputs.cotangent);
    outputs
}

/// Independent scalar forward loss `sum(g * h)` for finite-difference checks.
pub fn reference_loss(graph: &Graph, inputs: &Inputs) -> f64 {
    reference(graph, inputs).loss
}

/// Gather `[LANES, segments, NODES]` along axis 2 using `[EDGES, 1]` indices
/// to produce `[LANES, segments, EDGES]`.
pub fn gather_nodes_config(segments: usize) -> GatherConfig {
    GatherConfig {
        offset_dims: vec![0, 1],
        collapsed_slice_dims: vec![2],
        start_index_map: vec![2],
        index_vector_dim: 1,
        slice_sizes: vec![LANES, segments, 1],
    }
}

/// Scatter-add `[LANES, segments, EDGES]` updates into `[LANES, segments, NODES]`
/// along axis 2 using `[EDGES, 1]` indices.
pub fn scatter_nodes_config() -> ScatterConfig {
    ScatterConfig {
        update_window_dims: vec![0, 1],
        inserted_window_dims: vec![2],
        scatter_dims_to_operand_dims: vec![2],
        index_vector_dim: 1,
    }
}

/// Dot product of two equal-length `f64` slices.
pub fn dot(lhs: &[f64], rhs: &[f64]) -> f64 {
    assert_eq!(lhs.len(), rhs.len());
    lhs.iter().zip(rhs).map(|(a, b)| a * b).sum()
}

/// Edges grouped by sender node index.
pub fn sender_edges(graph: &Graph) -> Vec<Vec<usize>> {
    (0..NODES)
        .map(|node| {
            graph
                .senders
                .iter()
                .enumerate()
                .filter_map(|(edge, &src)| (src as usize == node).then_some(edge))
                .collect()
        })
        .collect()
}

/// Edges grouped by receiver node index.
pub fn receiver_edges(graph: &Graph) -> Vec<Vec<usize>> {
    (0..NODES)
        .map(|node| {
            graph
                .receivers
                .iter()
                .enumerate()
                .filter_map(|(edge, &recv)| (recv as usize == node).then_some(edge))
                .collect()
        })
        .collect()
}
