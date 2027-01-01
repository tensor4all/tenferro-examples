//! Two-interaction smoke example with explicit energy-to-force derivatives.

use crate::geometry::{Edge, Geometry, Vec3};
use crate::interaction::Interaction;
use crate::product::{Basis, Product, Shape};
use crate::{radial, Result};

const POSITIONS: [Vec3; 4] = [[0., 0., 0.], [1., 0.5, 0.], [0., 1., 1.], [5., 9., 3.]];
const CELL: [Vec3; 3] = [[4., 0., 0.], [0., 20., 0.], [0., 0., 20.]];
const EDGES: [Edge; 6] = [
    (0, 1, [0; 3]),
    (1, 0, [0; 3]),
    (0, 1, [-1, 0, 0]),
    (1, 0, [1, 0, 0]),
    (0, 2, [0; 3]),
    (2, 0, [0; 3]),
];
const SPECIES: [u32; 4] = [8, 14, 14, 8];
const SCALE: f64 = 1.2;

fn evaluate(
    positions: &[[f64; 3]; 4],
    cell: &[Vec3; 3],
    edges: &[Edge],
) -> Result<(f64, Vec<Vec3>)> {
    let geo = edges
        .iter()
        .map(|&e| Geometry::new(positions, cell, e))
        .collect::<Result<Vec<_>>>()?;
    let shape = Shape {
        species: 2,
        rows: 4,
        inputs: 1,
        outputs: 1,
        channels: 1,
    };
    let basis = [
        Basis {
            degree: 1,
            outputs: 1,
            params: 1,
            u: &[1.],
            weights: &[0.7, 0.8],
        },
        Basis {
            degree: 2,
            outputs: 1,
            params: 1,
            u: &[1.],
            weights: &[0.2, 0.3],
        },
        Basis {
            degree: 3,
            outputs: 1,
            params: 1,
            u: &[1.],
            weights: &[-0.05, 0.06],
        },
    ];
    let product = Product::prepare(shape, &[8, 14], &SPECIES, &[&basis])?;
    let mut scratch = vec![0.; product.scratch_len()];
    let input = [0.6, 0.9, 0.9, 0.6];
    let selector = [0.8, 1.1, 1.1, 0.8];
    let h0 = Interaction::forward((0, &product), &input, &selector, edges, &geo, &mut scratch)?;
    let h1 = Interaction::forward(
        (1, &product),
        &h0.output,
        &selector,
        edges,
        &geo,
        &mut scratch,
    )?;
    let mut edge_grad = vec![(0., [0.; 3]); edges.len()];
    let mut node_pair = [0.; 4];
    for (i, &(src, _, _)) in edges.iter().enumerate() {
        let (pair, slope) = radial::pair(geo[i].r);
        node_pair[src] += 0.5 * pair;
        edge_grad[i].0 = 0.5 * SCALE * slope;
    }
    let mut energy = 0.;
    let mut correction = 0.;
    let mut seed1 = [0.; 4];
    for i in 0..4 {
        let t = (0.7 * h1.output[i]).tanh();
        let node = -0.2 * input[i] + SCALE * (node_pair[i] + 0.4 * h0.output[i] + 0.3 * t) + 0.02;
        let y = node - correction;
        let sum = energy + y;
        correction = (sum - energy) - y;
        energy = sum;
        seed1[i] = SCALE * 0.21 * (1. - t * t);
    }
    let mut seed0 = h1.reverse(
        (1, &product),
        (&h0.output, &seed1, &selector),
        (edges, &geo),
        &mut edge_grad,
        &mut scratch,
    )?;
    seed0.iter_mut().for_each(|g| *g += SCALE * 0.4);
    h0.reverse(
        (0, &product),
        (&input, &seed0, &selector),
        (edges, &geo),
        &mut edge_grad,
        &mut scratch,
    )?;
    let mut forces = vec![[0.; 3]; 4];
    for (i, &(src, dst, _)) in edges.iter().enumerate() {
        let (gr, gu) = edge_grad[i];
        for (k, g) in geo[i].reverse(gr, gu).into_iter().enumerate() {
            forces[src][k] += g;
            forces[dst][k] -= g;
        }
    }
    if !energy.is_finite() || forces.iter().flatten().any(|f| !f.is_finite()) {
        return Err("nonfinite smoke energy or force".into());
    }
    Ok((energy, forces))
}

pub(crate) fn smoke() -> Result<()> {
    let (energy, forces) = evaluate(&POSITIONS, &CELL, &EDGES)?;
    // Hash of the UTF-8 fixture descriptor (without a trailing newline), documented in README.md.
    println!("{{\"subset_sha256\":\"a1a936f8957165f7274ac31d7a2d302539c032e5922d56810c1d2792004637b2\",\"energy\":{energy},\"forces\":{forces:?}}}");
    Ok(())
}

#[cfg(test)]
mod tests;
