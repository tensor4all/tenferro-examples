use super::*;

// Scalar reference expands the angular norm into pairwise direction dots and
// evaluates the polynomials directly, without the product plan or reverse.
fn reference(p: &[Vec3; 4]) -> f64 {
    let edges: Vec<_> = EDGES
        .iter()
        .map(|&(src, dst, image)| {
            let d: Vec3 =
                std::array::from_fn(|k| p[dst][k] - p[src][k] + f64::from(image[0]) * CELL[0][k]);
            let r = d.iter().map(|x| x * x).sum::<f64>().sqrt();
            (src, dst, d.map(|x| x / r), r, (1. - r / 6.).max(0.).powi(2))
        })
        .collect();
    let x = [0.6, 0.9, 0.9, 0.6];
    let layer = |x: [f64; 4], a: f64, b: f64| {
        std::array::from_fn(|i| {
            let incoming: Vec<_> = edges.iter().filter(|e| e.1 == i).collect();
            let rho = 1. + b * incoming.iter().map(|e| e.4).sum::<f64>();
            let msg = |e: &(usize, usize, Vec3, f64, f64)| x[e.0] * e.4 * (a + b * e.3) / rho;
            let mut s = 0.;
            for e in &incoming {
                s += msg(e);
                for f in &incoming {
                    s += 0.35 * msg(e) * msg(f) * (0..3).map(|k| e.2[k] * f.2[k]).sum::<f64>();
                }
            }
            let (s, c) = if SPECIES[i] == 8 {
                (0.8 * s, [0.7, 0.2, -0.05])
            } else {
                (1.1 * s, [0.8, 0.3, 0.06])
            };
            c[0] * s + c[1] * s.powi(2) + c[2] * s.powi(3)
        })
    };
    let h0 = layer(x, 0.8, 0.1);
    let h1 = layer(h0, 0.6, 0.2);
    let pair = edges.iter().map(|e| 0.06 * (-e.3).exp() * e.4).sum::<f64>();
    1.2 * pair
        + (0..4)
            .map(|i| {
                0.02 - 0.2 * x[i]
                    + 1.2 * (0.4 * h0[i] + 0.3 * (0.7 * (h1[i] + 0.25 * h0[i])).tanh())
            })
            .sum::<f64>()
}

#[test]
fn reference_and_force_sweep() -> Result<()> {
    let (energy, force) = evaluate(&POSITIONS, &CELL, &EDGES)?;
    assert!((energy - reference(&POSITIONS)).abs() < 1e-11);
    for (i, f) in force.iter().enumerate() {
        for (k, &component) in f.iter().enumerate() {
            let close = [1e-4, 1e-5, 1e-6].map(|h| {
                let mut p = POSITIONS;
                p[i][k] += h;
                let plus = reference(&p);
                p[i][k] -= 2. * h;
                let fd = (reference(&p) - plus) / (2. * h);
                (fd - component).abs() < 1e-7 * (1. + fd.abs())
            });
            assert!(close[1] && (close[0] || close[2]), "atom {i}, axis {k}");
        }
    }
    Ok(())
}

#[test]
fn rigid_motion_and_edge_order() -> Result<()> {
    let rotate = |[x, y, z]: Vec3| [-y, x, z];
    let p = POSITIONS.map(|v| {
        let [x, y, z] = rotate(v);
        [x + 1., y - 3., z + 4.]
    });
    let mut edges = EDGES;
    edges.reverse();
    let (energy, force) = evaluate(&POSITIONS, &CELL, &EDGES)?;
    let (other, rotated) = evaluate(&p, &CELL.map(rotate), &edges)?;
    assert!((other - energy).abs() < 1e-12);
    assert_eq!(force[3], [0.; 3]);
    for (f, r) in force.iter().zip(rotated) {
        for (x, y) in rotate(*f).into_iter().zip(r) {
            assert!((x - y).abs() < 1e-12);
        }
    }
    for k in 0..3 {
        assert!(force.iter().map(|f| f[k]).sum::<f64>().abs() < 1e-12);
    }
    Ok(())
}

#[test]
fn distance_boundaries() {
    for r in [6., 6. + 1e-5] {
        assert_eq!(radial::envelope(r), (0., 0.));
    }
    assert!(radial::envelope(6. - 1e-5).1 < 0.);
    let mut p = POSITIONS;
    p[1] = [1e-14, 0., 0.];
    assert!(evaluate(&p, &CELL, &EDGES)
        .unwrap_err()
        .to_string()
        .contains("invalid distance"));
}
