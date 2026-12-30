//! Traced forward pass and reverse-mode AD reference built from public
//! `tenferro-runtime` and `tenferro-ad` operations.
//!
//! One compiled and prepared CPU program takes `(x, Y, W, g, senders, receivers)`
//! and returns `(h, loss, grad_x, grad_Y, grad_W)` in a single execution, so
//! both edge orderings reuse the exact same prepared program.

use tenferro_ad::TracedTensorAdExt;
use tenferro_cpu::{runtime_engine_registration, CpuEngine};
use tenferro_runtime::{
    CompiledGraph, DType, ExecutionEngine, GraphCompiler, Prepared, Runtime, TensorRead,
    TraceContext, TracedTensor,
};

use crate::{
    fixture::{
        gather_nodes_config, scatter_nodes_config, Graph, Inputs, Outputs, TensorInputs,
        H_SEGMENTS, LANES, NODES, PATHS, W_SEGMENTS, X_SEGMENTS, Y_SEGMENTS,
    },
    Result,
};

/// Logical input slot order matching the declared traced placeholders.
#[derive(Clone, Copy, Debug)]
enum InputSlot {
    X,
    Y,
    W,
    G,
    Senders,
    Receivers,
}

/// Reusable compiled & prepared traced AD runner for a fixed `(NODES, edges)`
/// graph shape.
pub struct TracedAdRunner {
    runtime: Runtime,
    engine: CpuEngine,
    slots: Vec<InputSlot>,
    prepared: Prepared,
    program_operations: usize,
    prepared_commands: usize,
}

impl TracedAdRunner {
    /// Trace, differentiate via `value_and_grad`, compile, and prepare the
    /// single-program forward + reverse-mode AD graph for the MACE layer.
    pub fn new(edges: usize, template_graph: &Graph, template_inputs: &Inputs) -> Result<Self> {
        let engine = CpuEngine::serial();
        assert_eq!(engine.num_threads(), 1);
        let mut builder = Runtime::builder();
        builder.register_engine(runtime_engine_registration(&engine)?)?;
        let runtime = builder.build()?;

        let trace = TraceContext::new();
        let x = trace.input_concrete_shape(DType::F64, &[LANES, X_SEGMENTS, NODES])?;
        let y = trace.input_concrete_shape(DType::F64, &[Y_SEGMENTS, edges])?;
        let w = trace.input_concrete_shape(DType::F64, &[LANES, W_SEGMENTS, edges])?;
        let g = trace.input_concrete_shape(DType::F64, &[LANES, H_SEGMENTS, NODES])?;
        let senders = trace.input_concrete_shape(DType::I64, &[edges, 1])?;
        let receivers = trace.input_concrete_shape(DType::I64, &[edges, 1])?;

        // Forward message:
        // 1. Gather sender features onto edges: [LANES, X_SEGMENTS, edges].
        let x_src = x.gather(&senders, gather_nodes_config(X_SEGMENTS))?;

        // 2. Accumulate each coupling path into its output segment.
        let zero_edge_seg = trace
            .from_vec_col_major(vec![], vec![0.0_f64])?
            .broadcast_in_dim(&[LANES, 1, edges], &[])?;
        let mut out_segments: Vec<Option<TracedTensor>> = vec![None; H_SEGMENTS];
        for path in &PATHS {
            let x_seg = x_src.slice_axis(1, path.x..path.x + 1)?;
            let y_seg = y
                .slice_axis(0, path.y..path.y + 1)?
                .broadcast_in_dim(&[LANES, 1, edges], &[1, 2])?;
            let w_seg = w.slice_axis(1, path.w..path.w + 1)?;
            let term = x_seg
                .mul(&y_seg)?
                .mul(&w_seg)?
                .scale_real(path.coefficient)?;
            out_segments[path.out] = Some(match out_segments[path.out].take() {
                Some(acc) => acc.add(&term)?,
                None => term,
            });
        }
        let materialized: Vec<TracedTensor> = out_segments
            .into_iter()
            .map(|seg| seg.unwrap_or_else(|| zero_edge_seg.clone()))
            .collect();
        let out_refs: Vec<&TracedTensor> = materialized.iter().collect();
        let edge_messages = TracedTensor::concatenate(&out_refs, 1)?;

        // 3. Scatter-add edge messages into receiver atoms: [LANES, H_SEGMENTS, NODES].
        let zeros_h = trace
            .from_vec_col_major(vec![], vec![0.0_f64])?
            .broadcast_in_dim(&[LANES, H_SEGMENTS, NODES], &[])?;
        let h = zeros_h.scatter(&receivers, &edge_messages, scatter_nodes_config())?;

        // 4. Scalar loss L = sum(g * h) and single-pass reverse-mode AD.
        let loss = h.mul(&g)?.reduce_sum(None)?;
        let (loss_value, grads) = loss.value_and_grad(&[&x, &y, &w])?;
        let grad_x = grads[0]
            .as_ref()
            .ok_or("sender feature x is disconnected from loss")?;
        let grad_y = grads[1]
            .as_ref()
            .ok_or("angular feature Y is disconnected from loss")?;
        let grad_w = grads[2]
            .as_ref()
            .ok_or("radial weight W is disconnected from loss")?;

        let program =
            GraphCompiler::new().compile(&[&h, &loss_value, grad_x, grad_y, grad_w], &[])?;
        let slots = resolve_slots(&program, &[&x, &y, &w, &g, &senders, &receivers])?;

        let tensors = TensorInputs::from_fixture(template_graph, template_inputs)?;
        let reads = build_reads(&slots, &tensors);
        let prepared = runtime.prepare(&program, &reads, &[engine.target()])?;
        let program_operations = program.program().operations().len();
        let prepared_commands = prepared.execution_command_count();

        Ok(Self {
            runtime,
            engine,
            slots,
            prepared,
            program_operations,
            prepared_commands,
        })
    }

    /// Number of operations in the compiled traced AD program.
    pub fn program_operations(&self) -> usize {
        self.program_operations
    }

    /// Number of prepared execution commands in the CPU plan.
    pub fn prepared_commands(&self) -> usize {
        self.prepared_commands
    }

    /// Execute the prepared traced AD program for any graph of the prepared
    /// edge count and return `(h, loss, grad_x, grad_Y, grad_W)`.
    pub fn run(&mut self, graph: &Graph, inputs: &Inputs) -> Result<Outputs> {
        let tensors = TensorInputs::from_fixture(graph, inputs)?;
        let reads = build_reads(&self.slots, &tensors);
        let raw = self
            .runtime
            .run(&mut [&mut self.engine], &self.prepared, &reads)?;
        let mut iter = raw.into_iter().map(|out| out.into_tensor(&mut self.engine));
        let h = iter.next().ok_or("missing h")??.as_slice::<f64>()?.to_vec();
        let loss = iter.next().ok_or("missing loss")??.as_slice::<f64>()?[0];
        let grad_x = iter
            .next()
            .ok_or("missing grad_x")??
            .as_slice::<f64>()?
            .to_vec();
        let grad_y = iter
            .next()
            .ok_or("missing grad_y")??
            .as_slice::<f64>()?
            .to_vec();
        let grad_w = iter
            .next()
            .ok_or("missing grad_w")??
            .as_slice::<f64>()?
            .to_vec();
        Ok(Outputs {
            h,
            loss,
            grad_x,
            grad_y,
            grad_w,
        })
    }
}

fn resolve_slots(program: &CompiledGraph, handles: &[&TracedTensor; 6]) -> Result<Vec<InputSlot>> {
    let mapping = [
        InputSlot::X,
        InputSlot::Y,
        InputSlot::W,
        InputSlot::G,
        InputSlot::Senders,
        InputSlot::Receivers,
    ];
    let mut ordered = Vec::with_capacity(handles.len());
    for (&handle, slot) in handles.iter().zip(mapping) {
        let key = handle
            .input_key()
            .ok_or("declared traced placeholder has no input key")?;
        let index = program
            .input_key_index(&key)
            .ok_or("declared traced placeholder missing from compiled program")?;
        ordered.push((index, slot));
    }
    ordered.sort_unstable_by_key(|&(index, _)| index);
    Ok(ordered.into_iter().map(|(_, slot)| slot).collect())
}

fn build_reads<'a>(slots: &[InputSlot], tensors: &'a TensorInputs) -> Vec<TensorRead<'a>> {
    slots
        .iter()
        .map(|slot| {
            let tensor = match slot {
                InputSlot::X => &tensors.x,
                InputSlot::Y => &tensors.y,
                InputSlot::W => &tensors.w,
                InputSlot::G => &tensors.g,
                InputSlot::Senders => &tensors.senders,
                InputSlot::Receivers => &tensors.receivers,
            };
            TensorRead::from_tensor(tensor)
        })
        .collect()
}
