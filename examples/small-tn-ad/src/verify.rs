//! Numerical checks shared by the short run, the unit tests and the sweep.

use sciml_kit::optim::Adam;
use serde::Serialize;
use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::Complex64 as C;

use crate::{
    graph::{Eager, Evaluation, Traced},
    model::{axes, exact, normalize, Fixture, Model},
    Result,
};

pub(crate) const SEED: u64 = 42;

// SPEC §2. This is a check on the normalized state, never an adjustment to it.
pub(crate) fn validate(f: &Fixture, out: &Evaluation) -> Result<()> {
    let len = f.sites.len();
    if !out.energy.is_finite() || out.energy.im.abs() >= 1e-14 {
        return Err(format!("L={len} invalid Hermitian energy {}", out.energy).into());
    }
    if !out.norm.is_finite() || (out.norm - C::ONE).norm() >= 1e-12 {
        return Err(format!("L={len} wavefunction norm {}", out.norm).into());
    }
    assert_eq!(out.gradient.len(), len);
    for (i, (site, grad)) in f.sites.iter().zip(&out.gradient).enumerate() {
        assert_eq!(site.shape(), grad.shape(), "gradient at site {i}");
        if !grad.as_slice::<C>()?.iter().all(|z| z.is_finite()) {
            return Err(format!("L={len} non-finite gradient at site {i}").into());
        }
    }
    Ok(())
}

fn gradient_error(a: &Evaluation, b: &Evaluation) -> Result<f64> {
    assert_eq!(a.gradient.len(), b.gradient.len());
    let mut worst = 0.0_f64;
    for (x, y) in a.gradient.iter().zip(&b.gradient) {
        assert_eq!(x.shape(), y.shape());
        for (u, v) in x.as_slice::<C>()?.iter().zip(y.as_slice::<C>()?) {
            let err = (u - v).norm();
            if !err.is_finite() {
                return Err(format!("invalid gradient difference {u} vs {v}").into());
            }
            worst = worst.max(err);
        }
    }
    Ok(worst)
}

pub(crate) fn compare(a: &Evaluation, b: &Evaluation) -> Result<f64> {
    let de = (a.energy - b.energy).norm();
    let dg = gradient_error(a, b)?;
    if !(de < 1e-12 && dg < 1e-12) {
        return Err(format!("route mismatch: |ΔE|={de:e}, max |Δg|={dg:e}").into());
    }
    Ok(dg)
}

pub(crate) fn orthogonality(f: &Fixture, out: &Evaluation) -> Result<Vec<f64>> {
    let mut engine = CpuEngine::serial();
    let limit = 1e-12 * (1. + out.energy.norm());
    let mut errors = Vec::new();
    for (i, (a, g)) in f.sites.iter().zip(&out.gradient).enumerate() {
        let inner =
            a.conj(&mut engine)?
                .dot_general(g, axes(&[0, 1, 2], &[0, 1, 2]), &mut engine)?;
        let error = inner.as_slice::<C>()?[0].norm();
        if !error.is_finite() || error >= limit {
            return Err(format!("site {i} |<A,g>|={error:e}, limit {limit:e}").into());
        }
        errors.push(error);
    }
    Ok(errors)
}

pub(crate) fn check_ed(f: &Fixture, out: &Evaluation) -> Result<(f64, f64)> {
    let (reference, ground) = exact(f)?;
    let err = (out.energy - reference).norm();
    if !err.is_finite() || err >= 1e-13 || out.energy.re < ground {
        return Err(format!(
            "MPO={}, ED={reference}, E0={ground}, |ΔE|={err:e}",
            out.energy
        )
        .into());
    }
    Ok((err, ground))
}

pub(crate) fn algebraic_checks(detailed: bool) -> Result<()> {
    // Ground energies rounded to 12 decimals in the independent ED table.
    let reference = [
        [
            -0.750000000000,
            -1.616025403784,
            -2.493577133888,
            -3.374932598688,
        ],
        [
            -0.722979654645,
            -1.562508156692,
            -2.417155700646,
            -3.278768842374,
        ],
    ];
    if !detailed {
        println!("| model | L | E0 | abs Im E | ED error | max overlap | max Δg |");
        println!("|:--|--:|--:|--:|--:|--:|--:|");
    }
    for (model, expected) in Model::ALL.into_iter().zip(reference) {
        for (len, e0) in [2, 4, 6, 8].into_iter().zip(expected) {
            let f = Fixture::new(len, 4, model, SEED)?;
            let w = model.mpo(len)?;
            let (_, out, _) = Traced::new(&f, &w)?;
            validate(&f, &out)?;
            let (ed, ground) = check_ed(&f, &out)?;
            let e0err = (ground - e0).abs();
            assert!(
                e0err < 1e-12,
                "{model:?} L={len} E0={ground} reference={e0}"
            );
            let overlaps = orthogonality(&f, &out)?;
            let mut eager = Eager::new(&w)?;
            let other = eager.run(&f.sites)?;
            validate(&f, &other)?;
            let dg = compare(&out, &other)?;
            let de = (out.energy - other.energy).norm();
            let again = eager.run(&f.sites)?;
            validate(&f, &again)?;
            let repeated = compare(&out, &again)?;
            let im = out.energy.im.abs();
            if detailed {
                let energy = out.energy.re;
                let norm_error = (out.norm - C::ONE).norm();
                println!(
                    "{model:?} L={len} E={energy} abs_im={im:e} norm_err={norm_error:e} \
                          ED_err={ed:e} E0={ground} E0_err={e0err:e} abs_Ag={overlaps:?} \
                          eager_dE={de:e} eager_dg={dg:e} repeated_dg={repeated:e}"
                );
            } else {
                let max = overlaps.into_iter().reduce(f64::max).ok_or("empty MPS")?;
                println!("| {model:?} | {len} | {ground:.12} | {im:.3e} | {ed:.3e} | {max:.3e} | {dg:.3e} |");
            }
        }
    }
    Ok(())
}

pub(crate) fn missing_conj_check() -> Result<()> {
    let f = Fixture::new(4, 4, Model::Heisenberg, SEED)?;
    let mpo = f.model.mpo(4)?;
    let (_, good, _) = Traced::new(&f, &mpo)?;
    let (_, bad, _) = Traced::build(&f, &mpo, |a| Ok(a.clone()))?;
    let dg = gradient_error(&good, &bad)?;
    let im = bad.energy.im.abs();
    println!("anti-conj L=4 abs_im={im:e} max_abs_dg={dg:e}");
    assert!(
        im > 0.1 && dg > 0.1,
        "missing conjugate: |Im|={im:e}, |Δg|={dg:e}"
    );
    Ok(())
}

pub(crate) fn finite_difference(model: Model) -> Result<()> {
    let mut f = Fixture::new(4, 4, model, SEED)?;
    let mpo = model.mpo(4)?;
    let (mut runner, base, _) = Traced::new(&f, &mpo)?;
    validate(&f, &base)?;
    // Two coarser probes resolve the truncation regime before f64 cancellation
    // dominates the prescribed 1e-6 and 1e-7 probes.
    let steps = [1e-3, 1e-4, 1e-5, 1e-6, 1e-7];
    let mut errors = [0.0_f64; 5];
    let mut entries = 0;
    for (i, g) in base.gradient.iter().enumerate() {
        for (k, &ad) in g.as_slice::<C>()?.iter().enumerate() {
            entries += 1;
            let orig = f.sites[i].as_slice::<C>()?[k];
            let mut energy = |delta: C| -> Result<f64> {
                f.sites[i].as_slice_mut::<C>()?[k] = orig + delta;
                let e = runner.run_prepared(&f.sites)?.energy;
                if !e.is_finite() || e.im.abs() >= 1e-14 {
                    return Err(format!("invalid FD energy {e} at site {i}, entry {k}").into());
                }
                Ok(e.re)
            };
            for (h, worst) in steps.into_iter().zip(&mut errors) {
                let x = C::new(h, 0.);
                let y = C::new(0., h);
                let fd = C::new(energy(x)? - energy(-x)?, energy(y)? - energy(-y)?) / (2. * h);
                let err = (ad - fd).norm();
                if !err.is_finite() || (h == 1e-6 && err >= 1e-8) {
                    return Err(format!(
                        "{model:?} site {i} entry {k}: h={h:e} AD={ad} FD={fd} |Δ|={err:e}"
                    )
                    .into());
                }
                *worst = worst.max(err);
            }
            f.sites[i].as_slice_mut::<C>()?[k] = orig;
        }
    }
    assert_eq!(entries, 40);
    let order = (errors[0] / errors[1]).log10();
    let near_order = (errors[1] / errors[2]).log10();
    println!(
        "FD {model:?} L=4 chi=4 entries={entries} h={steps:?} max_abs={errors:?} orders=[{order:.8}, {near_order:.8}]"
    );
    if !(1.95..=2.05).contains(&order) || !(1.9..=2.1).contains(&near_order) {
        return Err(format!("expected second-order central differences, got {errors:?}").into());
    }
    Ok(())
}

#[derive(Debug, Serialize)]
pub(crate) struct Training {
    pub(crate) energies: Vec<f64>,
    pub(crate) max_norm_error: f64,
    pub(crate) max_imag: f64,
}

pub(crate) fn optimize(f: &mut Fixture, graph: &mut Traced, steps: usize) -> Result<Training> {
    let mut engine = CpuEngine::serial();
    let mut out = graph.run_prepared(&f.sites)?;
    validate(f, &out)?;
    let mut history = Training {
        energies: vec![out.energy.re],
        max_norm_error: (out.norm - C::ONE).norm(),
        max_imag: out.energy.im.abs(),
    };
    // SPEC-PARAM: §2 Tier 2, Adam's built-in moments and epsilon.
    const RATE: f64 = 0.05;
    let mut adam = Adam::new(RATE);
    for step in 0..steps {
        adam.set_lr(RATE / (1. + step as f64 / 100.));
        adam.step(&mut f.sites, &out.gradient);
        normalize(&mut f.sites, &mut engine)?;
        out = graph.run_prepared(&f.sites)?;
        validate(f, &out)?;
        history.energies.push(out.energy.re);
        history.max_norm_error = history.max_norm_error.max((out.norm - C::ONE).norm());
        history.max_imag = history.max_imag.max(out.energy.im.abs());
    }
    Ok(history)
}

pub(crate) fn adam_check(steps: usize) -> Result<()> {
    let mut f = Fixture::new(6, 4, Model::Heisenberg, SEED)?;
    let (mut runner, initial, _) = Traced::new(&f, &f.model.mpo(6)?)?;
    let (_, ground) = check_ed(&f, &initial)?;
    assert!((ground + 2.493_577_133_888).abs() < 1e-12, "ED E0={ground}");
    let history = optimize(&mut f, &mut runner, steps)?;
    let energies = &history.energies;
    let relative = (energies[steps] - ground).abs() / ground.abs();
    let min_drop = energies
        .windows(2)
        .map(|p| p[0] - p[1])
        .reduce(f64::min)
        .ok_or("no Adam step")?;
    let (ed_err, _) = check_ed(&f, &runner.run_prepared(&f.sites)?)?;
    println!("Adam L=6 chi=4 steps={steps} initial={} final={} E0={ground} rel={relative:e} min_drop={min_drop:e} max_norm_err={:e} max_imag={:e} final_ED_err={ed_err:e}",
        energies[0], energies[steps], history.max_norm_error, history.max_imag);
    if min_drop <= 0. || (steps == 300 && relative >= 1e-3) {
        return Err(format!("Adam minimum drop {min_drop:e}, relative error {relative:e}").into());
    }
    Ok(())
}
