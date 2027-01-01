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
    pub(crate) fn at(r: f64, [a, b, density]: [f64; 3]) -> Self {
        let (c, dc) = envelope(r);
        Self {
            w: c * (a + b * r),
            dw: dc * (a + b * r) + c * b,
            rho: c * density,
            drho: dc * density,
        }
    }
}

pub(crate) fn pair(r: f64, amplitude: f64) -> (f64, f64) {
    let (c, dc) = envelope(r);
    let f = amplitude * (-r).exp();
    (c * f, (dc - c) * f)
}
