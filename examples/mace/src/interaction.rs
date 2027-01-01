//! Scalar and vector messages for the example replay model.
use num_traits::Float;
use strided_multilinear::SegPolyElem;

use crate::geometry::{Edge, Geometry};
use crate::product::Product;
use crate::radial::Radial;
use crate::Result;

pub(crate) struct Interaction<T> {
    pub(crate) output: Vec<T>,
    density: Vec<T>,
    scalar: Vec<T>,
    vector: Vec<[T; 3]>,
    selected: Vec<T>,
    radial: Vec<Radial>,
}

fn dot<T: Float>(a: [T; 3], b: [T; 3]) -> T {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub(crate) struct Layer<'a, T> {
    pub(crate) product: &'a Product<T>,
    pub(crate) selector: &'a [T],
    pub(crate) edges: &'a [Edge],
    pub(crate) geo: &'a [Geometry],
    pub(crate) radial: [f64; 3],
    pub(crate) angular: T,
    pub(crate) residual: T,
}

impl<T: Float + SegPolyElem> Layer<'_, T> {
    pub(crate) fn forward(&self, input: &[T], scratch: &mut [T]) -> Result<Interaction<T>> {
        let n = input.len();
        let z = T::zero();
        let cast = T::from_coefficient;
        let mut s = Interaction {
            output: vec![z; n],
            density: vec![T::one(); n],
            scalar: vec![z; n],
            vector: vec![[z; 3]; n],
            selected: vec![z; n],
            radial: self
                .geo
                .iter()
                .map(|g| Radial::at(g.r, self.radial))
                .collect(),
        };
        for ((&(src, dst, _), g), r) in self.edges.iter().zip(self.geo).zip(&s.radial) {
            let m = input[src] * cast(r.w);
            s.density[dst] = s.density[dst] + cast(r.rho);
            s.scalar[dst] = s.scalar[dst] + m;
            for (v, u) in s.vector[dst].iter_mut().zip(g.unit) {
                *v = *v + m * cast(u);
            }
        }
        for (i, &select) in self.selector.iter().enumerate() {
            let (a, v, rho) = (s.scalar[i], s.vector[i], s.density[i]);
            s.selected[i] = select * (a / rho + self.angular * dot(v, v) / (rho * rho));
        }
        self.product
            .replay(&s.selected, None, &mut s.output, scratch)?;
        for (h, &x) in s.output.iter_mut().zip(input) {
            *h = *h + self.residual * x;
        }
        Ok(s)
    }

    pub(crate) fn reverse(
        &self,
        saved: &Interaction<T>,
        input: &[T],
        seed: &[T],
        edge_grad: &mut [(T, [T; 3])],
        scratch: &mut [T],
    ) -> Result<Vec<T>> {
        let cast = T::from_coefficient;
        let mut selected_bar = vec![T::zero(); input.len()];
        self.product
            .replay(&saved.selected, Some(seed), &mut selected_bar, scratch)?;
        let mut x_bar: Vec<_> = seed.iter().map(|&s| self.residual * s).collect();
        for (i, &(src, dst, _)) in self.edges.iter().enumerate() {
            let rho = saved.density[dst];
            let v = saved.vector[dst];
            let b = selected_bar[dst] * self.selector[dst] / rho;
            let v_bar = v.map(|x| cast(2.) * self.angular * b * x / rho);
            let rho_bar = -(b * saved.scalar[dst] + dot(v_bar, v)) / rho;
            let m_bar = b + dot(v_bar, self.geo[i].unit.map(cast));
            let r = &saved.radial[i];
            x_bar[src] = x_bar[src] + m_bar * cast(r.w);
            edge_grad[i].0 =
                edge_grad[i].0 + m_bar * input[src] * cast(r.dw) + rho_bar * cast(r.drho);
            for (u_bar, v_bar) in edge_grad[i].1.iter_mut().zip(v_bar) {
                *u_bar = *u_bar + v_bar * input[src] * cast(r.w);
            }
        }
        Ok(x_bar)
    }
}
