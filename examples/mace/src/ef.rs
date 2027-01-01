//! Two-interaction smoke example with explicit energy-to-force derivatives.

use crate::geometry::{Edge, Geometry, Vec3};
use crate::interaction::Layer;
use crate::product::{Basis, Product, Shape};
use crate::{radial, replay, Result};
use num_traits::Float;
use serde::Deserialize;
use serde_json::json;
use strided_multilinear::SegPolyElem;

const POSITIONS: [Vec3; 4] = [[0., 0., 0.], [1., 0.5, 0.], [0., 1., 1.], [5., 9., 3.]];
const CELL: [Vec3; 3] = [[4., 0., 0.], [0., 20., 0.], [0., 0., 20.]];
const PBC: [bool; 3] = [true, false, false];
const EDGES: [Edge; 6] = [
    (0, 1, [0; 3]),
    (1, 0, [0; 3]),
    (0, 1, [-1, 0, 0]),
    (1, 0, [1, 0, 0]),
    (0, 2, [0; 3]),
    (2, 0, [0; 3]),
];
const SPECIES: [u32; 4] = [8, 14, 14, 8];
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Parameters {
    pub(crate) species: Vec<u32>,
    pub(crate) embedding: Vec<f64>,
    pub(crate) selector: Vec<f64>,
    pub(crate) atomic_energy: Vec<f64>,
    pub(crate) product: [[Vec<f64>; 3]; 2],
    pub(crate) radial: [[f64; 3]; 2],
    pub(crate) angular: [f64; 2],
    pub(crate) residual: f64,
    pub(crate) readout: [f64; 3],
    pub(crate) pair: f64,
    pub(crate) scale: f64,
    pub(crate) shift: f64,
}

fn fixture() -> Parameters {
    Parameters {
        species: vec![8, 14],
        embedding: vec![0.6, 0.9],
        selector: vec![0.8, 1.1],
        atomic_energy: vec![-0.12, -0.18],
        product: std::array::from_fn(|_| [vec![0.7, 0.8], vec![0.2, 0.3], vec![-0.05, 0.06]]),
        radial: [[0.8, 0.1, 0.1], [0.6, 0.2, 0.2]],
        angular: [0.35; 2],
        residual: 0.25,
        readout: [0.4, 0.7, 0.3],
        pair: 0.12,
        scale: 1.2,
        shift: 0.02,
    }
}

#[cfg(test)]
fn evaluate(positions: &[Vec3], cell: &[Vec3; 3], edges: &[Edge]) -> Result<(f64, Vec<Vec3>)> {
    replay::<f64>(&fixture(), positions, cell, &SPECIES, edges)
}

pub(crate) fn replay<T: Float + SegPolyElem>(
    p: &Parameters,
    positions: &[Vec3],
    cell: &[Vec3; 3],
    atoms: &[u32],
    edges: &[Edge],
) -> Result<(f64, Vec<Vec3>)> {
    let geo = edges
        .iter()
        .map(|&e| Geometry::new(positions, cell, e))
        .collect::<Result<Vec<_>>>()?;
    let rows = atoms.len();
    let shape = Shape {
        species: p.species.len(),
        rows,
        inputs: 1,
        outputs: 1,
        channels: 1,
    };
    let prepare = |i: usize| {
        let basis: [_; 3] = std::array::from_fn(|d| Basis {
            degree: (d + 1) as u32,
            outputs: 1,
            params: 1,
            u: &[1.],
            weights: &p.product[i][d],
        });
        Product::<T>::prepare(shape, &p.species, atoms, &[&basis])
    };
    let cast = T::from_coefficient;
    let types = atoms
        .iter()
        .map(|z| {
            p.species
                .iter()
                .position(|s| s == z)
                .ok_or_else(|| format!("unknown atomic number {z}"))
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let selector: Vec<_> = types.iter().map(|&i| cast(p.selector[i])).collect();
    let input: Vec<_> = types.iter().map(|&i| cast(p.embedding[i])).collect();
    let products = [prepare(0)?, prepare(1)?];
    let [l0, l1]: [_; 2] = std::array::from_fn(|i| Layer {
        product: &products[i],
        selector: &selector,
        edges,
        geo: &geo,
        radial: p.radial[i],
        angular: cast(p.angular[i]),
        residual: cast(if i == 1 { p.residual } else { 0. }),
    });
    let mut scratch = vec![T::zero(); products[0].scratch_len().max(products[1].scratch_len())];
    let h0 = l0.forward(&input, &mut scratch)?;
    let h1 = l1.forward(&h0.output, &mut scratch)?;
    let mut edge_grad = vec![(T::zero(), [T::zero(); 3]); edges.len()];
    let mut node_pair = vec![T::zero(); rows];
    let scale = cast(p.scale);
    for (i, &(src, _, _)) in edges.iter().enumerate() {
        let (pair, slope) = radial::pair(geo[i].r, p.pair);
        node_pair[src] = node_pair[src] + cast(0.5 * pair);
        edge_grad[i].0 = scale * cast(0.5 * slope);
    }
    let [r0, r1, r2] = p.readout.map(cast);
    let mut energy = 0.;
    let mut correction = 0.;
    let mut seed1 = vec![T::zero(); rows];
    for i in 0..rows {
        let t = (r1 * h1.output[i]).tanh();
        let node = cast(p.atomic_energy[types[i]])
            + scale * (node_pair[i] + r0 * h0.output[i] + r2 * t)
            + cast(p.shift);
        let y = node.to_f64().unwrap_or(f64::NAN) - correction;
        let sum = energy + y;
        correction = (sum - energy) - y;
        energy = sum;
        seed1[i] = scale * r1 * r2 * (T::one() - t * t);
    }
    let mut seed0 = l1.reverse(&h1, &h0.output, &seed1, &mut edge_grad, &mut scratch)?;
    seed0.iter_mut().for_each(|g| *g = *g + scale * r0);
    l0.reverse(&h0, &input, &seed0, &mut edge_grad, &mut scratch)?;
    let mut forces = vec![[0.; 3]; rows];
    for (i, &(src, dst, _)) in edges.iter().enumerate() {
        let (gr, gu) = edge_grad[i];
        let as_f64 = |x: T| x.to_f64().unwrap_or(f64::NAN);
        for (k, g) in geo[i]
            .reverse(as_f64(gr), gu.map(as_f64))
            .into_iter()
            .enumerate()
        {
            forces[src][k] += g;
            forces[dst][k] -= g;
        }
    }
    if !energy.is_finite() || forces.iter().flatten().any(|f| !f.is_finite()) {
        return Err("nonfinite energy or force".into());
    }
    Ok((energy, forces))
}

pub(crate) fn smoke() -> Result<()> {
    let (energy, forces) = replay::<f64>(&fixture(), &POSITIONS, &CELL, &SPECIES, &EDGES)?;
    let subset_sha256 = replay::structure_sha256(&POSITIONS, &CELL, &SPECIES, PBC);
    println!(
        "{}",
        json!({"subset_sha256": subset_sha256, "energy": energy, "forces": forces})
    );
    Ok(())
}

#[cfg(test)]
mod tests;
