//! Four-virtual ladder using the streamed c tiles of tcontract-rs #289
//! (streamed_tiles.rs), with a concrete tenferro einsum as a reference.

use tcontract::api::{CSpec, DType, Labels, LayoutSpec, Op, OperandSpec, Problem};
use tcontract::{Plan, PlanConfig, SliceAccumulationSource};
use tcontract_exec::Exec;
use tenferro_cpu::CpuEngine;
use tenferro_einsum::EinsumOps;
use tenferro_tensor::Tensor;

use crate::packing::{idx8, unpack_c_tile, unpack_full_vvvv};
use crate::Result;

#[derive(Clone, Copy, Debug)]
pub(crate) enum ContractionSchedule {
    DenseEinsum,
    TiledTcontract { tile_size: usize },
}

#[derive(Debug)]
pub(crate) struct WvvvvReport {
    pub full_tiles: usize,
    pub full_plan_reuses: usize,
    pub remainder_tiles: usize,
    pub tile_scratch_bytes: usize,
    pub full_dense_bytes: usize,
}

fn validate(tau: &[f64], packed: &[f64], nv: usize, no: usize) -> Result<()> {
    if nv == 0
        || no == 0
        || tau.len() != no * no * nv * nv
        || packed.len() != idx8(nv - 1, nv - 1, nv - 1, nv - 1) + 1
    {
        return Err("invalid tau or s8 dimensions".into());
    }
    Ok(())
}

pub(crate) fn contract_w_vvvv_dense(
    engine: &mut CpuEngine,
    tau: &Tensor,
    vvvv_s8: &[f64],
    nv: usize,
    no: usize,
) -> Result<Vec<f64>> {
    validate(tau.as_slice()?, vvvv_s8, nv, no)?;
    let vvvv = Tensor::from_vec_col_major([nv; 4], unpack_full_vvvv(vvvv_s8, nv))?;
    let w = [tau, &vvvv].einsum("ijcd,acbd->ijab", engine)?;
    Ok(w.into_vec_col_major()?.1)
}

fn tile_plan(nv: usize, no: usize, width: usize, a_strides: &[isize; 4]) -> Result<Plan<f64>> {
    let a = LayoutSpec::new(&[no, no, width, nv], a_strides, 0)?;
    let b = LayoutSpec::new(
        &[nv, width, nv, nv],
        &[1, nv, nv * width, nv * width * nv].map(|x| x as isize),
        0,
    )?;
    let out = LayoutSpec::new(&[no, no, nv, nv], a_strides, 0)?;
    // Labels i,j,c,d,a,b = 0,1,2,3,4,5.
    let problem = Problem::from_labels(
        DType::F64,
        OperandSpec::new(a),
        OperandSpec::new(b),
        CSpec::Output(Op::Identity),
        OperandSpec::new(out),
        &Labels::new(&[0, 1, 2, 3], &[4, 2, 5, 3], &[0, 1, 4, 5]),
    )?;
    Ok(Plan::new(&problem, &PlanConfig::default())?)
}

pub(crate) fn contract_w_vvvv_tiled(
    tau: &[f64],
    vvvv_s8: &[f64],
    nv: usize,
    no: usize,
    tile_size: usize,
) -> Result<(Vec<f64>, WvvvvReport)> {
    if tile_size == 0 {
        return Err("tile size must be positive".into());
    }
    validate(tau, vvvv_s8, nv, no)?;
    let full_tiles = nv / tile_size;
    let remainder = nv % tile_size;
    let a_strides = [1, no, no * no, no * no * nv].map(|x| x as isize);
    let scratch_len = nv.pow(3) * tile_size.min(nv);
    let mut b_tile = Vec::with_capacity(scratch_len);
    let mut w = vec![f64::NAN; tau.len()];
    let mut exec = Exec::serial();

    let mut execute = |plan: &Plan<f64>, c0: usize, width: usize| -> Result<()> {
        unpack_c_tile(vvvv_s8, nv, c0, width, &mut b_tile);
        let a_origin = c0 as isize * a_strides[2];
        let (beta, source) = if c0 == 0 {
            (0.0, SliceAccumulationSource::Absent)
        } else {
            (1.0, SliceAccumulationSource::Output)
        };
        plan.execute_slices_accum(
            &mut exec,
            1.0,
            (tau, a_origin),
            (&b_tile, 0),
            beta,
            source,
            (&mut w, 0),
        )?;
        Ok(())
    };
    if full_tiles != 0 {
        let full_plan = tile_plan(nv, no, tile_size, &a_strides)?;
        // CONTRACTION-LOOP-OK: schedule calls only. tcontract performs all sums.
        for tile in 0..full_tiles {
            execute(&full_plan, tile * tile_size, tile_size)?;
        }
    }
    if remainder != 0 {
        let remainder_plan = tile_plan(nv, no, remainder, &a_strides)?;
        execute(&remainder_plan, nv - remainder, remainder)?;
    }
    if !w.iter().all(|x| x.is_finite()) {
        return Err("non-finite tiled ladder or surviving NaN sentinel".into());
    }
    Ok((
        w,
        WvvvvReport {
            full_tiles,
            full_plan_reuses: full_tiles.saturating_sub(1),
            remainder_tiles: usize::from(remainder != 0),
            tile_scratch_bytes: scratch_len * size_of::<f64>(),
            full_dense_bytes: nv.pow(4) * size_of::<f64>(),
        },
    ))
}

#[cfg(test)]
mod tests;
