//! Real spatial-orbital CCSD, based on Hirata et al., JCP 120, 2581 (2004),
//! Eqs. 35–45. Index conventions checked against PySCF cc/rccsd.py and
//! cc/rintermediates.py. The oracle uses cc/ccsd.py update_amps and energy.
//! We share spin-adapted integrals and singles products between equations,
//! and contract the dressed virtual ladder without forming a dressed v^4 block.

use tenferro_cpu::CpuEngine;
use tenferro_einsum::{EinsumOps, EinsumOptions};
use tenferro_runtime::CoreOps;
use tenferro_tensor::{Dest, SliceConfig, Tensor};

use crate::contraction::{contract_w_vvvv_dense, contract_w_vvvv_tiled, ContractionSchedule};
use crate::fixture::{Amplitudes, Fixture, NO, NV};
use crate::Result;

// Accumulate a signed term directly into a numerator or intermediate.
fn add<const N: usize>(
    engine: &mut CpuEngine,
    out: &mut Tensor,
    factor: f64,
    spec: &str,
    inputs: [&Tensor; N],
) -> Result<()> {
    inputs.einsum_into(
        spec,
        &EinsumOptions::default(),
        engine,
        Dest::scaled(out, factor, 1.0),
    )?;
    Ok(())
}

fn fock_block(
    engine: &mut CpuEngine,
    fock: &Tensor,
    starts: [usize; 2],
    limits: [usize; 2],
) -> Result<Tensor> {
    Ok(fock.slice(
        SliceConfig {
            starts: starts.into(),
            limits: limits.into(),
            strides: vec![1, 1],
        },
        engine,
    )?)
}

fn occupied_virtual(engine: &mut CpuEngine, f: &Fixture) -> Result<Tensor> {
    fock_block(engine, &f.fock, [0, NO], [NO, NO + NV])
}

pub(crate) fn tau(engine: &mut CpuEngine, t: &Amplitudes) -> Result<Tensor> {
    let mut tau = t.t2.duplicate()?;
    add(engine, &mut tau, 1.0, "ia,jb->ijab", [&t.t1, &t.t1])?;
    Ok(tau)
}

pub(crate) fn correlation_energy(
    engine: &mut CpuEngine,
    f: &Fixture,
    t: &Amplitudes,
) -> Result<f64> {
    let tau = tau(engine, t)?;
    let f_ov = occupied_virtual(engine, f)?;
    let singles = [&f_ov, &t.t1].einsum("ia,ia->", engine)?;
    let direct = [&tau, &f.ovvo].einsum("ijab,iabj->", engine)?;
    let exchange = [&tau, &f.ovvo].einsum("jiab,iabj->", engine)?;
    Ok(
        2.0 * (singles.as_slice::<f64>()?[0] + direct.as_slice::<f64>()?[0])
            - exchange.as_slice::<f64>()?[0],
    )
}

pub(crate) fn one_step_update(
    engine: &mut CpuEngine,
    f: &Fixture,
    t: &Amplitudes,
    schedule: ContractionSchedule,
) -> Result<Amplitudes> {
    let Amplitudes { t1, t2 } = t;
    let singles_pair = [t1, t1].einsum("ia,jb->ijab", engine)?;
    let tau = t2.add(&singles_pair, engine)?;
    let ladder = match schedule {
        ContractionSchedule::DenseEinsum => {
            contract_w_vvvv_dense(engine, &tau, &f.vvvv_s8, NV, NO)?
        }
        ContractionSchedule::TiledTcontract { tile_size } => {
            contract_w_vvvv_tiled(tau.as_slice()?, &f.vvvv_s8, NV, NO, tile_size)?.0
        }
    };

    // G(kc,ld) = 2(kc|ld) - (kd|lc), used in all three F intermediates.
    let mut g = f.ovov.add(&f.ovov, engine)?;
    add(engine, &mut g, -1.0, "kdlc->kcld", [&f.ovov])?;
    let bare_ov = occupied_virtual(engine, f)?;
    let mut f_ov = bare_ov.duplicate()?;
    let mut f_oo = fock_block(engine, &f.fock, [0, 0], [NO, NO])?;
    let mut f_vv = fock_block(engine, &f.fock, [NO, NO], [NO + NV, NO + NV])?;
    let eo = [&f_oo].einsum("ii->i", engine)?;
    let ev = [&f_vv].einsum("aa->a", engine)?;
    add(engine, &mut f_oo, -1.0, "i->ii", [&eo])?;
    add(engine, &mut f_vv, -1.0, "a->aa", [&ev])?;
    add(engine, &mut f_oo, 1.0, "kcld,ilcd->ki", [&g, &tau])?;
    add(engine, &mut f_vv, -1.0, "kcld,klad->ac", [&g, &tau])?;
    add(engine, &mut f_ov, 1.0, "kcld,ld->kc", [&g, t1])?;

    // Singles numerator. Combine the disconnected T1 products with T2
    // wherever the same integral multiplies both.
    let mut r1 = bare_ov.duplicate()?;
    add(engine, &mut r1, 1.0, "ac,ic->ia", [&f_vv, t1])?;
    add(engine, &mut r1, -1.0, "ki,ka->ia", [&f_oo, t1])?;
    add(engine, &mut r1, 2.0, "kc,kica->ia", [&f_ov, t2])?;
    add(engine, &mut r1, -1.0, "kc,ikca->ia", [&f_ov, t2])?;
    add(engine, &mut r1, 1.0, "kc,ikca->ia", [&f_ov, &singles_pair])?;
    add(
        engine,
        &mut r1,
        -2.0,
        "kc,ikca->ia",
        [&bare_ov, &singles_pair],
    )?;
    add(engine, &mut r1, 2.0, "kcai,kc->ia", [&f.ovvo, t1])?;
    add(engine, &mut r1, -1.0, "kiac,kc->ia", [&f.oovv, t1])?;
    add(engine, &mut r1, 2.0, "kdac,ikcd->ia", [&f.ovvv, &tau])?;
    add(engine, &mut r1, -1.0, "kcad,ikcd->ia", [&f.ovvv, &tau])?;
    add(engine, &mut r1, -2.0, "lcki,klac->ia", [&f.ovoo, &tau])?;
    add(engine, &mut r1, 1.0, "kcli,klac->ia", [&f.ovoo, &tau])?;

    // Dress Foo and Fvv into Loo and Lvv for the doubles equation.
    let (mut loo, mut lvv) = (f_oo, f_vv);
    add(engine, &mut loo, 1.0, "kc,ic->ki", [&bare_ov, t1])?;
    add(engine, &mut loo, 2.0, "lcki,lc->ki", [&f.ovoo, t1])?;
    add(engine, &mut loo, -1.0, "kcli,lc->ki", [&f.ovoo, t1])?;
    add(engine, &mut lvv, -1.0, "kc,ka->ac", [&bare_ov, t1])?;
    add(engine, &mut lvv, 2.0, "kdac,kd->ac", [&f.ovvv, t1])?;
    add(engine, &mut lvv, -1.0, "kcad,kd->ac", [&f.ovvv, t1])?;

    let mut woooo = [&f.oooo].einsum("kilj->klij", engine)?;
    add(engine, &mut woooo, 1.0, "kcld,ijcd->klij", [&f.ovov, &tau])?;
    add(engine, &mut woooo, 1.0, "lcki,jc->klij", [&f.ovoo, t1])?;
    add(engine, &mut woooo, 1.0, "kclj,ic->klij", [&f.ovoo, t1])?;

    let mut half = singles_pair.duplicate()?;
    add(engine, &mut half, 0.5, "ijab->ijab", [t2])?;
    let mut wovvo = [&f.ovvo].einsum("kcai->kaci", engine)?;
    add(engine, &mut wovvo, 1.0, "kcad,id->kaci", [&f.ovvv, t1])?;
    add(engine, &mut wovvo, -1.0, "kcli,la->kaci", [&f.ovoo, t1])?;
    add(
        engine,
        &mut wovvo,
        -1.0,
        "ldkc,ilda->kaci",
        [&f.ovov, &half],
    )?;
    add(engine, &mut wovvo, 0.5, "ldkc,ilad->kaci", [&g, t2])?;
    let mut wovov = [&f.oovv].einsum("kiac->kaic", engine)?;
    add(engine, &mut wovov, 1.0, "kdac,id->kaic", [&f.ovvv, t1])?;
    add(engine, &mut wovov, -1.0, "lcki,la->kaic", [&f.ovoo, t1])?;
    add(
        engine,
        &mut wovov,
        -1.0,
        "lckd,ilda->kaic",
        [&f.ovov, &half],
    )?;

    // Terms already invariant under (i,a) <-> (j,b).
    let mut r2 = Tensor::from_vec_col_major([NO, NO, NV, NV], ladder)?;
    add(engine, &mut r2, 1.0, "iajb->ijab", [&f.ovov])?;
    add(engine, &mut r2, 1.0, "klij,klab->ijab", [&woooo, &tau])?;

    // One side of the exchange pair. Contract tau first for the ovvv
    // correction to the virtual ladder so the temporary has shape ijkb.
    let correction = [&tau, &f.ovvv].einsum("ijcd,kcbd->ijkb", engine)?;
    let mut side = [&lvv, t2].einsum("ac,ijcb->ijab", engine)?;
    add(engine, &mut side, -1.0, "ijkb,ka->ijab", [&correction, t1])?;
    add(engine, &mut side, -1.0, "ki,kjab->ijab", [&loo, t2])?;
    add(engine, &mut side, 1.0, "iacb,jc->ijab", [&f.ovvv, t1])?;
    add(engine, &mut side, -1.0, "iajk,kb->ijab", [&f.ovoo, t1])?;
    add(
        engine,
        &mut side,
        -1.0,
        "kibc,kjac->ijab",
        [&f.oovv, &singles_pair],
    )?;
    add(
        engine,
        &mut side,
        -1.0,
        "kcai,jkcb->ijab",
        [&f.ovvo, &singles_pair],
    )?;
    add(engine, &mut side, 2.0, "kaci,kjcb->ijab", [&wovvo, t2])?;
    add(engine, &mut side, -1.0, "kaci,kjbc->ijab", [&wovvo, t2])?;
    add(engine, &mut side, -1.0, "kaic,kjcb->ijab", [&wovov, t2])?;
    add(engine, &mut side, -1.0, "kbic,kjac->ijab", [&wovov, t2])?;
    add(engine, &mut r2, 1.0, "ijab->ijab", [&side])?;
    add(engine, &mut r2, 1.0, "jiba->ijab", [&side])?;

    divide_denominators(&mut r1, &mut r2, eo.as_slice()?, ev.as_slice()?)?;
    Ok(Amplitudes { t1: r1, t2: r2 })
}

fn divide_denominators(r1: &mut Tensor, r2: &mut Tensor, eo: &[f64], ev: &[f64]) -> Result<()> {
    // CONTRACTION-LOOP-OK: orbital energy differences in column-major ia order.
    let gaps: Vec<_> = ev
        .iter()
        .flat_map(|a| eo.iter().map(move |i| i - a))
        .collect();
    if !gaps.iter().all(|&x| x.is_finite() && x < 0.0) {
        return Err("expected occupied energies below virtual energies".into());
    }
    // CONTRACTION-LOOP-OK: elementwise division by the singles denominators.
    for (x, gap) in r1.as_slice_mut::<f64>()?.iter_mut().zip(&gaps) {
        *x /= gap;
    }
    // CONTRACTION-LOOP-OK: generate doubles denominators in ijab storage order.
    let denominators = gaps.as_chunks::<NO>().0.iter().flat_map(|b| {
        gaps.as_chunks::<NO>()
            .0
            .iter()
            .flat_map(move |a| b.iter().flat_map(move |jb| a.iter().map(move |ia| ia + jb)))
    });
    // CONTRACTION-LOOP-OK: elementwise doubles division.
    for (x, gap) in r2.as_slice_mut::<f64>()?.iter_mut().zip(denominators) {
        *x /= gap;
    }
    Ok(())
}

pub(crate) fn t2_symmetry_residual(engine: &mut CpuEngine, t2: &Tensor) -> Result<f64> {
    let exchanged = [t2].einsum("jiba->ijab", engine)?;
    crate::max_diff(t2.as_slice()?, exchanged.as_slice()?)
}

#[cfg(test)]
mod tests;
