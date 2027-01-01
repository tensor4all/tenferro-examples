//! Fixed directed edges, including the periodic image, for the EF fixture.

use crate::Result;

pub(crate) type Vec3 = [f64; 3];
pub(crate) type Edge = (usize, usize, [i32; 3]);

pub(crate) fn dot(a: Vec3, b: Vec3) -> f64 {
    a.into_iter().zip(b).map(|(a, b)| a * b).sum()
}

pub(crate) struct Geometry {
    pub(crate) r: f64,
    pub(crate) unit: Vec3,
}

impl Geometry {
    pub(crate) fn new(
        positions: &[Vec3],
        cell: &[Vec3; 3],
        (src, dst, image): Edge,
    ) -> Result<Self> {
        let d = std::array::from_fn(|k| {
            positions[dst][k] - positions[src][k] + dot(image.map(f64::from), cell.map(|a| a[k]))
        });
        let r = dot(d, d).sqrt();
        if !r.is_finite() || r <= 1e-12 {
            return Err(format!("invalid distance on edge {src}->{dst}, image {image:?}").into());
        }
        Ok(Self {
            r,
            unit: d.map(|x| x / r),
        })
    }

    // J(d/|d|)^T g = (g - u(u·g))/|d|.
    pub(crate) fn reverse(&self, gr: f64, gu: Vec3) -> Vec3 {
        let parallel = dot(self.unit, gu);
        std::array::from_fn(|k| self.unit[k] * gr + (gu[k] - self.unit[k] * parallel) / self.r)
    }
}
