//! Explicit forward message and explicit reverse pass built directly from
//! reusable public `tenferro_runtime::CoreOps` operations on `CpuEngine`.
//!
//! No AD graph or `TraceContext` is recorded here: the caller drives the
//! forward pass and the analytic pullback directly using `gather`, `slice`,
//! `broadcast_in_dim`, `mul`, `scale_real`, `add`, `reduce_sum`, `concatenate`,
//! and additive `scatter`.

use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::{SliceConfig, Tensor};

use crate::{
    fixture::{
        gather_nodes_config, scatter_nodes_config, Graph, Inputs, Outputs, TensorInputs,
        H_SEGMENTS, LANES, NODES, PATHS, W_SEGMENTS, X_SEGMENTS, Y_SEGMENTS,
    },
    Result,
};

/// Direct concrete-tensor evaluator for the MACE message-passing contractions
/// and explicit reverse pass.
pub struct ExplicitRunner {
    engine: CpuEngine,
}

impl ExplicitRunner {
    pub fn new() -> Self {
        let engine = CpuEngine::serial();
        assert_eq!(engine.num_threads(), 1);
        Self { engine }
    }

    /// Run only the explicit forward pass and return `(h, loss)`.
    pub fn forward(&mut self, graph: &Graph, inputs: &Inputs) -> Result<(Vec<f64>, f64)> {
        let tensors = TensorInputs::from_fixture(graph, inputs)?;
        let edges = graph.senders.len();
        let (_, h_tensor, loss_tensor) = self.forward_tensors(&tensors, edges)?;
        let h = h_tensor.as_slice::<f64>()?.to_vec();
        let loss = loss_tensor.as_slice::<f64>()?[0];
        Ok((h, loss))
    }

    /// Run the explicit forward pass followed by the explicit reverse pass
    /// (VJP) for `x`, `Y`, and `W`, reusing the gathered sender tensor `x_src`.
    pub fn forward_and_vjp(&mut self, graph: &Graph, inputs: &Inputs) -> Result<Outputs> {
        let tensors = TensorInputs::from_fixture(graph, inputs)?;
        let edges = graph.senders.len();
        let (x_src, h_tensor, loss_tensor) = self.forward_tensors(&tensors, edges)?;

        // Explicit reverse pass:
        // 1. Pull receiver cotangent `g` back onto edges (adjoint of scatter-add).
        let g_edge = tensors.g.gather(
            &tensors.receivers,
            gather_nodes_config(H_SEGMENTS),
            &mut self.engine,
        )?;

        // 2. Accumulate per-segment edge cotangents across every coupling path.
        let mut grad_x_segs: Vec<Option<Tensor>> = (0..X_SEGMENTS).map(|_| None).collect();
        let mut grad_y_segs: Vec<Option<Tensor>> = (0..Y_SEGMENTS).map(|_| None).collect();
        let mut grad_w_segs: Vec<Option<Tensor>> = (0..W_SEGMENTS).map(|_| None).collect();

        for path in &PATHS {
            let x_seg = slice_3d_segment(&x_src, path.x, edges, &mut self.engine)?;
            let y_seg = slice_2d_segment(&tensors.y, path.y, edges, &mut self.engine)?
                .broadcast_in_dim(&[LANES, 1, edges], &[1, 2], &mut self.engine)?;
            let w_seg = slice_3d_segment(&tensors.w, path.w, edges, &mut self.engine)?;
            let g_seg = slice_3d_segment(&g_edge, path.out, edges, &mut self.engine)?;
            let scaled_g = g_seg.scale_real(path.coefficient, &mut self.engine)?;

            // dL/dx_src[lane, x_seg, e] += c * Y[y_seg, e] * W[lane, w_seg, e] * g[lane, out, recv(e)]
            let dx_term = scaled_g
                .mul(&y_seg, &mut self.engine)?
                .mul(&w_seg, &mut self.engine)?;
            accumulate(&mut grad_x_segs[path.x], dx_term, &mut self.engine)?;

            // dL/dY[y_seg, e] += sum_lane c * x[lane, x_seg, src(e)] * W[lane, w_seg, e] * g[lane, out, recv(e)]
            let dy_term = scaled_g
                .mul(&x_seg, &mut self.engine)?
                .mul(&w_seg, &mut self.engine)?
                .reduce_sum(Some(&[0]), &mut self.engine)?;
            accumulate(&mut grad_y_segs[path.y], dy_term, &mut self.engine)?;

            // dL/dW[lane, w_seg, e] += c * x[lane, x_seg, src(e)] * Y[y_seg, e] * g[lane, out, recv(e)]
            let dw_term = scaled_g
                .mul(&x_seg, &mut self.engine)?
                .mul(&y_seg, &mut self.engine)?;
            accumulate(&mut grad_w_segs[path.w], dw_term, &mut self.engine)?;
        }

        let zero_3d_edge =
            Tensor::from_vec_col_major(vec![LANES, 1, edges], vec![0.0_f64; LANES * edges])?;
        let zero_2d_edge = Tensor::from_vec_col_major(vec![1, edges], vec![0.0_f64; edges])?;

        let grad_x_edge = concat_segments(grad_x_segs, &zero_3d_edge, 1, &mut self.engine)?;
        let grad_y = concat_segments(grad_y_segs, &zero_2d_edge, 0, &mut self.engine)?;
        let grad_w = concat_segments(grad_w_segs, &zero_3d_edge, 1, &mut self.engine)?;

        // 3. Scatter-add per-edge sender cotangents into shared sender atoms
        //    (adjoint of sender gather; contributions to repeated senders sum).
        let zeros_x = tensors.x.zeros_like(&mut self.engine)?;
        let grad_x = zeros_x.scatter(
            &tensors.senders,
            &grad_x_edge,
            scatter_nodes_config(),
            &mut self.engine,
        )?;

        Ok(Outputs {
            h: h_tensor.as_slice::<f64>()?.to_vec(),
            loss: loss_tensor.as_slice::<f64>()?[0],
            grad_x: grad_x.as_slice::<f64>()?.to_vec(),
            grad_y: grad_y.as_slice::<f64>()?.to_vec(),
            grad_w: grad_w.as_slice::<f64>()?.to_vec(),
        })
    }

    fn forward_tensors(
        &mut self,
        tensors: &TensorInputs,
        edges: usize,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let x_src = tensors.x.gather(
            &tensors.senders,
            gather_nodes_config(X_SEGMENTS),
            &mut self.engine,
        )?;

        let mut out_segs: Vec<Option<Tensor>> = (0..H_SEGMENTS).map(|_| None).collect();
        for path in &PATHS {
            let x_seg = slice_3d_segment(&x_src, path.x, edges, &mut self.engine)?;
            let y_seg = slice_2d_segment(&tensors.y, path.y, edges, &mut self.engine)?
                .broadcast_in_dim(&[LANES, 1, edges], &[1, 2], &mut self.engine)?;
            let w_seg = slice_3d_segment(&tensors.w, path.w, edges, &mut self.engine)?;
            let term = x_seg
                .mul(&y_seg, &mut self.engine)?
                .mul(&w_seg, &mut self.engine)?
                .scale_real(path.coefficient, &mut self.engine)?;
            accumulate(&mut out_segs[path.out], term, &mut self.engine)?;
        }

        let zero_3d_edge =
            Tensor::from_vec_col_major(vec![LANES, 1, edges], vec![0.0_f64; LANES * edges])?;
        let edge_messages = concat_segments(out_segs, &zero_3d_edge, 1, &mut self.engine)?;

        let zeros_h = Tensor::from_vec_col_major(
            vec![LANES, H_SEGMENTS, NODES],
            vec![0.0_f64; LANES * H_SEGMENTS * NODES],
        )?;
        let h = zeros_h.scatter(
            &tensors.receivers,
            &edge_messages,
            scatter_nodes_config(),
            &mut self.engine,
        )?;
        let loss = h
            .mul(&tensors.g, &mut self.engine)?
            .reduce_sum(None, &mut self.engine)?;
        Ok((x_src, h, loss))
    }
}

fn slice_3d_segment(
    tensor: &Tensor,
    segment: usize,
    edges: usize,
    engine: &mut CpuEngine,
) -> Result<Tensor> {
    Ok(tensor.slice(
        SliceConfig {
            starts: vec![0, segment, 0],
            limits: vec![LANES, segment + 1, edges],
            strides: vec![1, 1, 1],
        },
        engine,
    )?)
}

fn slice_2d_segment(
    tensor: &Tensor,
    segment: usize,
    edges: usize,
    engine: &mut CpuEngine,
) -> Result<Tensor> {
    Ok(tensor.slice(
        SliceConfig {
            starts: vec![segment, 0],
            limits: vec![segment + 1, edges],
            strides: vec![1, 1],
        },
        engine,
    )?)
}

fn accumulate(slot: &mut Option<Tensor>, term: Tensor, engine: &mut CpuEngine) -> Result<()> {
    *slot = Some(match slot.take() {
        Some(acc) => acc.add(&term, engine)?,
        None => term,
    });
    Ok(())
}

fn concat_segments(
    segments: Vec<Option<Tensor>>,
    zero_fallback: &Tensor,
    axis: isize,
    engine: &mut CpuEngine,
) -> Result<Tensor> {
    let owned: Vec<Tensor> = segments
        .into_iter()
        .map(|seg| match seg {
            Some(t) => Ok(t),
            None => zero_fallback.duplicate(),
        })
        .collect::<tenferro_tensor::Result<_>>()?;
    let refs: Vec<&Tensor> = owned.iter().collect();
    Ok(Tensor::concatenate(&refs, axis, engine)?)
}
