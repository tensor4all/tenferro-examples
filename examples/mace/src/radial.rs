//! Analytic distance functions for the generated fixture, not MP-0b3 weights.

pub(crate) const CUTOFF: f64 = 6.0;

// A smooth raw-distance cutoff, with its derivative.
pub(crate) fn envelope(r: f64) -> (f64, f64) {
    if r >= CUTOFF {
        return (0.0, 0.0);
    }
    let t = 1.0 - r / CUTOFF;
    (t * t, -2.0 * t / CUTOFF)
}

pub(crate) struct Radial {
    pub(crate) w: f64,
    pub(crate) dw: f64,
    pub(crate) rho: f64,
    pub(crate) drho: f64,
}

impl Radial {
    pub(crate) fn at(r: f64, layer: usize) -> Self {
        let (c, dc) = envelope(r);
        let [a, b] = [[0.8, 0.1], [0.6, 0.2]][layer];
        Self {
            w: c * (a + b * r),
            dw: dc * (a + b * r) + c * b,
            rho: c * b,
            drho: dc * b,
        }
    }
}

pub(crate) fn pair(r: f64) -> (f64, f64) {
    let (c, dc) = envelope(r);
    let f = 0.12 * (-r).exp();
    (c * f, (dc - c) * f)
}
