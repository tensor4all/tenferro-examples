//! The bra and ket share each site variable. Seeding the complex scalar by
//! 1 + 0i gives d Re(E)/dx + i d Re(E)/dy in both reverse passes.

use serde::Serialize;
use std::{sync::Arc, time::Instant};
use tenferro_ad::{EagerRuntime, EagerTensor, TracedTensorAdExt};
use tenferro_cpu::{runtime_engine_registration, CpuEngine};
use tenferro_runtime::{
    CompiledGraph, DType, ExecutionEngine, GraphCompiler, Prepared, Runtime, TensorRead,
    TraceContext, TracedTensor,
};
use tenferro_tensor::{Complex64 as C, Tensor};

use crate::{
    model::{axes, ones, Fixture},
    Result,
};

pub(crate) struct Evaluation {
    pub(crate) energy: C,
    pub(crate) norm: C,
    pub(crate) gradient: Vec<Tensor>,
}

#[derive(Serialize)]
pub(crate) struct Phases {
    pub(crate) program_operations: usize,
    pub(crate) prepared_commands: usize,
    pub(crate) trace_ns: u128,
    pub(crate) ad_ns: u128,
    pub(crate) compile_ns: u128,
    pub(crate) prepare_ns: u128,
    pub(crate) first_run_ns: u128,
    pub(crate) time_to_first_grad_ns: u128,
}

fn bind_order(program: &CompiledGraph, inputs: &[&TracedTensor]) -> Result<Vec<usize>> {
    let mut slots = Vec::with_capacity(inputs.len());
    for (i, a) in inputs.iter().enumerate() {
        let key = a.input_key().ok_or("site placeholder has no key")?;
        let slot = program.input_key_index(&key).ok_or("missing site input")?;
        slots.push((slot, i));
    }
    slots.sort_unstable();
    Ok(slots.into_iter().map(|(_, i)| i).collect())
}

fn reads<'a>(sites: &'a [Tensor], order: &[usize]) -> Vec<TensorRead<'a>> {
    order
        .iter()
        .map(|&i| TensorRead::from_tensor(&sites[i]))
        .collect()
}

pub(crate) struct Traced {
    runtime: Runtime,
    engine: CpuEngine,
    order: Vec<usize>,
    prepared: Prepared,
}

impl Traced {
    pub(crate) fn new(f: &Fixture, mpo: &[Tensor]) -> Result<(Self, Evaluation, Phases)> {
        Self::build(f, mpo, TracedTensor::conj)
    }

    // The negative control substitutes the identity for the bra operation.
    pub(super) fn build(
        f: &Fixture,
        mpo: &[Tensor],
        bra: fn(&TracedTensor) -> tenferro_runtime::Result<TracedTensor>,
    ) -> Result<(Self, Evaluation, Phases)> {
        assert_eq!(f.sites.len(), mpo.len());
        let engine = CpuEngine::serial();
        assert_eq!(engine.num_threads(), 1);
        let mut builder = Runtime::builder();
        builder.register_engine(runtime_engine_registration(&engine)?)?;
        let runtime = builder.build()?;
        let start = Instant::now();
        let trace = TraceContext::new();
        let sites = f
            .sites
            .iter()
            .map(|a| trace.input_concrete_shape(DType::C64, a.shape()))
            .collect::<tenferro_runtime::Result<Vec<_>>>()?;
        let mut n = trace.from_tensor_concrete_shape(ones(2)?)?;
        let mut e = trace.from_tensor_concrete_shape(ones(3)?)?;
        for (a, w) in sites.iter().zip(mpo) {
            let w = trace.from_tensor_concrete_shape(w.duplicate()?)?;
            let bar = bra(a)?;
            // [a',a] -> [a',s,b] -> [b',b].
            let t = n.dot_general(a, axes(&[1], &[0]))?;
            n = bar.dot_general(&t, axes(&[0, 1], &[0, 1]))?;
            // [a',a,w] -> [a',w,s,b] -> [a',b,s',w'] -> [b',b,w'].
            let u = e.dot_general(a, axes(&[1], &[0]))?;
            let v = u.dot_general(&w, axes(&[1, 2], &[0, 2]))?;
            e = bar.dot_general(&v, axes(&[0, 1], &[0, 2]))?;
        }
        let den = n.reshape([])?;
        let energy = e.reshape([])?.div(&den)?;
        let placeholders: Vec<_> = sites.iter().collect();
        let traced = Instant::now();
        let (value, grads) = energy.value_and_grad(&placeholders)?;
        let differentiated = Instant::now();
        let mut outputs = vec![&value, &den];
        for grad in &grads {
            outputs.push(grad.as_ref().ok_or("site disconnected from energy")?);
        }
        let program = GraphCompiler::new().compile(&outputs, &[])?;
        let order = bind_order(&program, &placeholders)?;
        let inputs = reads(&f.sites, &order);
        let targets = [engine.target()];
        let compiled = Instant::now();
        let prepared = runtime.prepare(&program, &inputs, &targets)?;
        let ready = Instant::now();
        let mut runner = Self {
            runtime,
            engine,
            order,
            prepared,
        };
        let first = runner.run_prepared(&f.sites)?;
        let done = Instant::now();
        let program_operations = program.program().operations().len();
        let prepared_commands = runner.prepared.execution_command_count();
        Ok((
            runner,
            first,
            Phases {
                program_operations,
                prepared_commands,
                trace_ns: (traced - start).as_nanos(),
                ad_ns: (differentiated - traced).as_nanos(),
                compile_ns: (compiled - differentiated).as_nanos(),
                prepare_ns: (ready - compiled).as_nanos(),
                first_run_ns: (done - ready).as_nanos(),
                time_to_first_grad_ns: (done - start).as_nanos(),
            },
        ))
    }

    pub(crate) fn run_prepared(&mut self, sites: &[Tensor]) -> Result<Evaluation> {
        assert_eq!(self.order.len(), sites.len());
        let outputs = self.runtime.run(
            &mut [&mut self.engine],
            &self.prepared,
            &reads(sites, &self.order),
        )?;
        let mut values = outputs.into_iter().map(|x| x.into_tensor(&mut self.engine));
        let energy = values.next().ok_or("missing energy")??.as_slice::<C>()?[0];
        let norm = values.next().ok_or("missing norm")??.as_slice::<C>()?[0];
        let gradient = values.collect::<std::result::Result<_, _>>()?;
        Ok(Evaluation {
            energy,
            norm,
            gradient,
        })
    }
}

pub(crate) struct Eager {
    runtime: Arc<EagerRuntime>,
    engine: CpuEngine,
    mpo: Vec<EagerTensor>,
}

impl Eager {
    pub(crate) fn new(mpo: &[Tensor]) -> Result<Self> {
        let runtime = EagerRuntime::new()?;
        let engine = CpuEngine::serial();
        assert_eq!(engine.num_threads(), 1);
        let mut constants = Vec::with_capacity(mpo.len());
        for w in mpo {
            constants.push(runtime.constant_from(w.duplicate()?)?);
        }
        Ok(Self {
            runtime,
            engine,
            mpo: constants,
        })
    }

    pub(crate) fn run(&mut self, sites: &[Tensor]) -> Result<Evaluation> {
        assert_eq!(self.mpo.len(), sites.len());
        // Fresh leaves for every backward call prevent gradient accumulation.
        let (energy, norm, grads) =
            self.runtime
                .with_eager_session(&mut self.engine, |s| -> Result<_> {
                    let mut vars = Vec::with_capacity(sites.len());
                    let mut n = s.constant_from(ones(2)?)?;
                    let mut e = s.constant_from(ones(3)?)?;
                    for (site, w) in sites.iter().zip(&self.mpo) {
                        let a = s.variable_from(site.duplicate()?)?;
                        let bar = s.conj(&a)?;
                        let t = s.dot_general(&n, &a, axes(&[1], &[0]))?;
                        n = s.dot_general(&bar, &t, axes(&[0, 1], &[0, 1]))?;
                        let u = s.dot_general(&e, &a, axes(&[1], &[0]))?;
                        let v = s.dot_general(&u, w, axes(&[1, 2], &[0, 2]))?;
                        e = s.dot_general(&bar, &v, axes(&[0, 1], &[0, 2]))?;
                        vars.push(a);
                    }
                    let num = s.reshape(&e, [])?;
                    let den = s.reshape(&n, [])?;
                    let energy = s.div(&num, &den)?;
                    s.backward(&energy)?;
                    let mut grads = Vec::with_capacity(vars.len());
                    for a in vars {
                        grads.push(a.grad()?.ok_or("missing eager gradient")?);
                    }
                    let value = energy.value()?.as_slice::<C>()?[0];
                    let norm = den.value()?.as_slice::<C>()?[0];
                    Ok((value, norm, grads))
                })?;
        let gradient = grads
            .iter()
            .map(|g| g.to_tensor(&mut self.engine))
            .collect::<tenferro_ad::Result<_>>()?;
        Ok(Evaluation {
            energy,
            norm,
            gradient,
        })
    }
}
