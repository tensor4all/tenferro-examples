//! Scalar and vector messages for the generated EF fixture.

use crate::geometry::{dot, Edge, Geometry, Vec3};
use crate::product::Product;
use crate::radial::Radial;
use crate::Result;

pub(crate) struct Interaction {
    pub(crate) output: Vec<f64>,
    density: Vec<f64>,
    scalar: Vec<f64>,
    vector: Vec<Vec3>,
    selected: Vec<f64>,
    radial: Vec<Radial>,
}

pub(crate) const ANGULAR: f64 = 0.35;
pub(crate) const RESIDUAL: f64 = 0.25;

impl Interaction {
    pub(crate) fn forward(
        (layer, product): (usize, &Product<f64>),
        input: &[f64],
        selector: &[f64],
        edges: &[Edge],
        geo: &[Geometry],
        scratch: &mut [f64],
    ) -> Result<Self> {
        let n = input.len();
        let mut s = Self {
            output: vec![0.0; n],
            density: vec![1.0; n],
            scalar: vec![0.0; n],
            vector: vec![[0.0; 3]; n],
            selected: vec![0.0; n],
            radial: geo.iter().map(|g| Radial::at(g.r, layer)).collect(),
        };
        for ((&(src, dst, _), g), r) in edges.iter().zip(geo).zip(&s.radial) {
            let m = input[src] * r.w;
            s.density[dst] += r.rho;
            s.scalar[dst] += m;
            for (v, u) in s.vector[dst].iter_mut().zip(g.unit) {
                *v += m * u;
            }
        }
        for (i, &select) in selector.iter().enumerate() {
            let (a, v, rho) = (s.scalar[i], s.vector[i], s.density[i]);
            s.selected[i] = select * (a / rho + ANGULAR * dot(v, v) / (rho * rho));
        }
        product.replay(&s.selected, None, &mut s.output, scratch)?;
        if layer == 1 {
            for (h, x) in s.output.iter_mut().zip(input) {
                *h += RESIDUAL * x;
            }
        }
        Ok(s)
    }

    pub(crate) fn reverse(
        &self,
        (layer, product): (usize, &Product<f64>),
        (input, seed, selector): (&[f64], &[f64], &[f64]),
        (edges, geo): (&[Edge], &[Geometry]),
        edge_grad: &mut [(f64, Vec3)],
        scratch: &mut [f64],
    ) -> Result<Vec<f64>> {
        let mut selected_bar = vec![0.0; input.len()];
        product.replay(&self.selected, Some(seed), &mut selected_bar, scratch)?;
        let mut x_bar: Vec<_> = seed
            .iter()
            .map(|s| if layer == 1 { RESIDUAL * s } else { 0.0 })
            .collect();
        for (i, &(src, dst, _)) in edges.iter().enumerate() {
            let rho = self.density[dst];
            let v = self.vector[dst];
            let b = selected_bar[dst] * selector[dst] / rho;
            let v_bar = v.map(|x| 2.0 * ANGULAR * b * x / rho);
            let rho_bar = -(b * self.scalar[dst] + dot(v_bar, v)) / rho;
            let m_bar = b + dot(v_bar, geo[i].unit);
            let r = &self.radial[i];
            x_bar[src] += m_bar * r.w;
            edge_grad[i].0 += m_bar * input[src] * r.dw + rho_bar * r.drho;
            for (u_bar, v_bar) in edge_grad[i].1.iter_mut().zip(v_bar) {
                *u_bar += v_bar * input[src] * r.w;
            }
        }
        Ok(x_bar)
    }
}
