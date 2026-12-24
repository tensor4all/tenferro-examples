//! One fresh graph and one eager runtime per case. Timers include input
//! binding and extraction of owned gradients. Validation and Adam are outside.
use serde::Serialize;
use std::{
    hint::{black_box, spin_loop},
    time::{Duration, Instant},
};
use tenferro_tensor::Complex64 as C;

use crate::{
    graph::{Eager, Evaluation, Phases, Traced},
    model::{Fixture, Model},
    verify::{check_ed, compare, optimize, orthogonality, validate, Training},
    Result,
};

#[derive(Serialize)]
struct Output {
    energy: [f64; 2],
    norm: [f64; 2],
    gradient: Vec<Vec<[f64; 2]>>,
}

impl Output {
    fn new(out: &Evaluation) -> Result<Self> {
        let mut gradient = Vec::with_capacity(out.gradient.len());
        for g in &out.gradient {
            gradient.push(g.as_slice::<C>()?.iter().map(|z| [z.re, z.im]).collect());
        }
        Ok(Self {
            energy: [out.energy.re, out.energy.im],
            norm: [out.norm.re, out.norm.im],
            gradient,
        })
    }
}

#[derive(Serialize)]
struct Iterations {
    median: f64,
    min: u128,
    max: u128,
    samples: Vec<u128>,
}

fn measure(
    f: &Fixture,
    first: &Evaluation,
    repeats: usize,
    mut run: impl FnMut(&Fixture) -> Result<Evaluation>,
) -> Result<Iterations> {
    let warmup = run(f)?;
    validate(f, &warmup)?;
    compare(first, &warmup)?;
    let mut samples = Vec::with_capacity(repeats);
    for _ in 0..repeats {
        let start = Instant::now();
        let out = black_box(run(black_box(f))?);
        samples.push(start.elapsed().as_nanos());
        validate(f, &out)?;
        compare(first, &out)?;
    }
    let mut sorted = samples.clone();
    sorted.sort_unstable();
    let median = (sorted[(repeats - 1) / 2] + sorted[repeats / 2]) as f64 / 2.;
    Ok(Iterations {
        median,
        min: sorted[0],
        max: sorted[repeats - 1],
        samples,
    })
}

#[derive(Serialize)]
struct Measurement<T> {
    #[serde(flatten)]
    setup: T,
    iter_ns: Iterations,
    first: Output,
}

#[derive(Serialize)]
struct FirstGrad {
    time_to_first_grad_ns: u128,
}

#[derive(Serialize)]
struct Measurements {
    tenferro_traced: Measurement<Phases>,
    tenferro_eager: Measurement<FirstGrad>,
}

#[derive(Serialize)]
pub(crate) struct Report {
    sites: usize,
    chi: usize,
    model: Model,
    shapes: Vec<Vec<usize>>,
    fixture_sha256: Option<String>,
    engine_threads: usize,
    warmup_iterations: usize,
    repeats: usize,
    ground_energy: Option<f64>,
    ed_error: Option<f64>,
    max_overlap: f64,
    max_gradient_error: f64,
    measurements: Measurements,
    training: Option<Training>,
}

// Fixed time per route, independent of chain length. Both first calls are cold
// with respect to their own runtime. They share one process and its CPU libraries.
fn prime() {
    let start = Instant::now();
    while start.elapsed() < Duration::from_millis(30) {
        spin_loop();
    }
}

pub(crate) fn benchmark(
    mut f: Fixture,
    digest: Option<String>,
    repeats: usize,
    steps: usize,
) -> Result<Report> {
    let sites = f.sites.len();
    let mpo = f.model.mpo(sites)?;
    prime();
    let (mut graph, traced, phases) = Traced::new(&f, &mpo)?;
    validate(&f, &traced)?;
    let traced_times = measure(&f, &traced, repeats, |f| graph.run_prepared(&f.sites))?;

    prime();
    let start = Instant::now();
    let mut eager = Eager::new(&mpo)?;
    let other = eager.run(&f.sites)?;
    let time_to_first_grad_ns = start.elapsed().as_nanos();
    validate(&f, &other)?;
    let max_gradient_error = compare(&traced, &other)?;
    let eager_times = measure(&f, &other, repeats, |f| eager.run(&f.sites))?;

    let max_overlap = orthogonality(&f, &traced)?
        .into_iter()
        .reduce(f64::max)
        .ok_or("empty MPS")?;
    let (ed_error, ground_energy) = if sites <= 8 {
        let (error, ground) = check_ed(&f, &traced)?;
        (Some(error), Some(ground))
    } else {
        (None, None)
    };
    let measurements = Measurements {
        tenferro_traced: Measurement {
            setup: phases,
            iter_ns: traced_times,
            first: Output::new(&traced)?,
        },
        tenferro_eager: Measurement {
            setup: FirstGrad {
                time_to_first_grad_ns,
            },
            iter_ns: eager_times,
            first: Output::new(&other)?,
        },
    };
    let training = (steps > 0)
        .then(|| optimize(&mut f, &mut graph, steps))
        .transpose()?;
    Ok(Report {
        sites,
        chi: f.chi,
        model: f.model,
        shapes: f.sites.iter().map(|a| a.shape().to_vec()).collect(),
        fixture_sha256: digest,
        engine_threads: 1,
        warmup_iterations: 1,
        repeats,
        ground_energy,
        ed_error,
        max_overlap,
        max_gradient_error,
        measurements,
        training,
    })
}

fn ms(ns: u128) -> f64 {
    ns as f64 / 1e6
}

pub(crate) fn table(rows: &[Report]) {
    println!(
        "tenferro_traced · {:?} · serial CPU · {} samples after one warmup\n",
        rows[0].model, rows[0].repeats
    );
    println!("| L | chi | trace_ms | ad_ms | compile_ms | prepare_ms | first_run_ms | ttfg_ms | steady_iter_ms | min_ms | max_ms |");
    println!("|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|");
    for r in rows {
        let t = &r.measurements.tenferro_traced;
        let p = &t.setup;
        let i = &t.iter_ns;
        println!(
            "| {} | {} | {:.6} | {:.6} | {:.6} | {:.6} | {:.6} | {:.6} | {:.6} | {:.6} | {:.6} |",
            r.sites,
            r.chi,
            ms(p.trace_ns),
            ms(p.ad_ns),
            ms(p.compile_ns),
            ms(p.prepare_ns),
            ms(p.first_run_ns),
            ms(p.time_to_first_grad_ns),
            i.median / 1e6,
            ms(i.min),
            ms(i.max)
        );
    }
    println!("\ntenferro_eager · same library and inputs · maximum absolute differences against traced\n");
    println!("| L | chi | first_grad_ms | steady_iter_ms | min_ms | max_ms | energy | norm error | max Δg | max overlap |");
    println!("|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|");
    for r in rows {
        let t = &r.measurements.tenferro_eager;
        let i = &t.iter_ns;
        let [re, im] = t.first.norm;
        println!(
            "| {} | {} | {:.6} | {:.6} | {:.6} | {:.6} | {:.12} | {:.4e} | {:.4e} | {:.4e} |",
            r.sites,
            r.chi,
            ms(t.setup.time_to_first_grad_ns),
            i.median / 1e6,
            ms(i.min),
            ms(i.max),
            t.first.energy[0],
            (re - 1.).hypot(im),
            r.max_gradient_error,
            r.max_overlap
        );
    }
    if rows.len() == 1 {
        let r = &rows[0];
        if let Some(hash) = &r.fixture_sha256 {
            println!("\nfixture SHA-256 {hash}");
        }
        if let (Some(ground), Some(err)) = (r.ground_energy, r.ed_error) {
            println!("\nED ground={ground} initial energy error={err:e}");
        }
        if let Some(t) = &r.training {
            let n = t.energies.len() - 1;
            println!(
                "\nAdam steps={n} initial={} final={} max_norm_err={:e} max_imag={:e}",
                t.energies[0], t.energies[n], t.max_norm_error, t.max_imag
            );
        }
    }
}
