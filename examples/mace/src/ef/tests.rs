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
    let scale = 1.2;
    (0..4)
        .map(|i| {
            // Pair energy per node (0.5 * 0.12 = 0.06 per directed outgoing edge), scaled by `scale`
            // per the energy-assembly contract `atomic_energy + scale * (pair + r0 + r1) + shift`.
            let node_pair: f64 = edges
                .iter()
                .filter(|e| e.0 == i)
                .map(|e| 0.5 * 0.12 * (-e.3).exp() * e.4)
                .sum();
            let readout0 = 0.4 * h0[i];
            let readout1 = 0.3 * (0.7 * (h1[i] + 0.25 * h0[i])).tanh();
            let atomic_energy = -0.2 * x[i];
            atomic_energy + scale * (node_pair + readout0 + readout1) + 0.02
        })
        .sum::<f64>()
}

fn check_fd_sweep(
    params: &Parameters,
    positions: &[Vec3],
    cell: &[Vec3; 3],
    species: &[u32],
    edges: &[Edge],
) -> Result<(f64, Vec<Vec3>)> {
    let (energy, force) = replay::<f64>(params, positions, cell, species, edges)?;
    for (i, f) in force.iter().enumerate() {
        for (k, &component) in f.iter().enumerate() {
            let close = [1e-4, 1e-5, 1e-6].map(|h| {
                let mut p = positions.to_vec();
                p[i][k] += h;
                let (plus, _) = replay::<f64>(params, &p, cell, species, edges).unwrap();
                p[i][k] -= 2. * h;
                let (minus, _) = replay::<f64>(params, &p, cell, species, edges).unwrap();
                // F = -dE/dr = (E(-h) - E(+h)) / (2h)
                let fd = (minus - plus) / (2. * h);
                (fd - component).abs() < 1e-7 * (1. + fd.abs())
            });
            assert!(close[1] && (close[0] || close[2]), "atom {i}, axis {k}");
        }
    }
    Ok((energy, force))
}

fn zero_params() -> Parameters {
    Parameters {
        species: vec![8, 14],
        embedding: vec![0.6, 0.9],
        selector: vec![0.8, 1.1],
        atomic_energy: vec![0.0, 0.0],
        product: std::array::from_fn(|_| [vec![0.0, 0.0], vec![0.0, 0.0], vec![0.0, 0.0]]),
        radial: [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        angular: [0.0, 0.0],
        residual: 0.0,
        readout: [0.0, 0.0, 0.0],
        pair: 0.0,
        scale: 1.2,
        shift: 0.0,
    }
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
fn isolated_pair_force_sign_and_direction() -> Result<()> {
    // Two atoms along +x: r0 = (0,0,0), r1 = (1.5,0,0).
    let positions = [[0., 0., 0.], [1.5, 0., 0.]];
    let cell = [[20., 0., 0.], [0., 20., 0.], [0., 0., 20.]];
    let species = [8, 14];
    let edges = [(0, 1, [0, 0, 0]), (1, 0, [0, 0, 0])];

    // Repulsive pair (pair > 0 => dE/dr < 0): atoms must be pushed apart (F0 < 0, F1 > 0).
    let mut repulsive = zero_params();
    repulsive.pair = 0.5;
    let (_, f_rep) = check_fd_sweep(&repulsive, &positions, &cell, &species, &edges)?;
    assert!(f_rep[0][0] < -1e-3 && f_rep[1][0] > 1e-3);
    assert!((f_rep[0][0] + f_rep[1][0]).abs() < 1e-12);

    // Attractive pair (pair < 0 => dE/dr > 0): atoms must be pulled together (F0 > 0, F1 < 0).
    let mut attractive = zero_params();
    attractive.pair = -0.5;
    let (_, f_att) = check_fd_sweep(&attractive, &positions, &cell, &species, &edges)?;
    assert!(f_att[0][0] > 1e-3 && f_att[1][0] < -1e-3);
    assert!((f_att[0][0] + f_att[1][0]).abs() < 1e-12);
    Ok(())
}

#[test]
fn contributions_in_isolation_and_together() -> Result<()> {
    let base = fixture();

    // 1. Pair alone.
    let mut p_pair = zero_params();
    p_pair.pair = base.pair;
    let (e_pair, f_pair) = check_fd_sweep(&p_pair, &POSITIONS, &CELL, &SPECIES, &EDGES)?;
    assert!(e_pair.abs() > 1e-4 && f_pair[0][0].abs() > 1e-4);

    // 2. Radial-only layer 0 + readout 0 (no angular, no density, no residual, no pair, no readout 1).
    let mut p_rad0 = zero_params();
    p_rad0.radial[0] = [base.radial[0][0], base.radial[0][1], 0.0];
    p_rad0.product[0] = base.product[0].clone();
    p_rad0.readout[0] = base.readout[0];
    let (e_rad0, f_rad0) = check_fd_sweep(&p_rad0, &POSITIONS, &CELL, &SPECIES, &EDGES)?;
    assert!(e_rad0.abs() > 1e-4 && f_rad0[0][0].abs() > 1e-4);

    // 3. Angular contribution on top of layer 0 radial.
    let mut p_ang = zero_params();
    p_ang.radial[0] = [base.radial[0][0], base.radial[0][1], 0.0];
    p_ang.angular[0] = base.angular[0];
    p_ang.product[0] = base.product[0].clone();
    p_ang.readout[0] = base.readout[0];
    let (e_ang, _) = check_fd_sweep(&p_ang, &POSITIONS, &CELL, &SPECIES, &EDGES)?;
    assert!((e_ang - e_rad0).abs() > 1e-4);

    // 4. Density normalization contribution on top of layer 0 radial.
    let mut p_den = zero_params();
    p_den.radial[0] = base.radial[0];
    p_den.product[0] = base.product[0].clone();
    p_den.readout[0] = base.readout[0];
    let (e_den, _) = check_fd_sweep(&p_den, &POSITIONS, &CELL, &SPECIES, &EDGES)?;
    assert!((e_den - e_rad0).abs() > 1e-4);

    // 5. Residual + readout 1 alone (layer 1 product weights zeroed, readout 0 zeroed).
    let mut p_res = zero_params();
    p_res.radial[0] = base.radial[0];
    p_res.angular[0] = base.angular[0];
    p_res.product[0] = base.product[0].clone();
    p_res.residual = base.residual;
    p_res.readout = [0.0, base.readout[1], base.readout[2]];
    let (e_res, f_res) = check_fd_sweep(&p_res, &POSITIONS, &CELL, &SPECIES, &EDGES)?;
    assert!(e_res.abs() > 1e-4 && f_res[0][0].abs() > 1e-4);

    // 6. Layer 1 interaction + readout 1 without residual or readout 0.
    let mut p_r1 = zero_params();
    p_r1.radial = base.radial;
    p_r1.angular = base.angular;
    p_r1.product = base.product.clone();
    p_r1.readout = [0.0, base.readout[1], base.readout[2]];
    let (e_r1, f_r1) = check_fd_sweep(&p_r1, &POSITIONS, &CELL, &SPECIES, &EDGES)?;
    assert!(e_r1.abs() > 1e-4 && f_r1[0][0].abs() > 1e-4);

    // 7. All contributions together differ from dropping any term.
    let (e_all, _) = check_fd_sweep(&base, &POSITIONS, &CELL, &SPECIES, &EDGES)?;
    assert!((e_all - e_pair).abs() > 1e-3 && (e_all - e_r1).abs() > 1e-3);
    Ok(())
}

fn general_so3_rotation() -> [[f64; 3]; 3] {
    // Rodrigues rotation by theta = 0.73 rad around normalized axis [1, 2, -3].
    let norm = (1.0_f64 + 4.0 + 9.0).sqrt();
    let [ux, uy, uz] = [1.0 / norm, 2.0 / norm, -3.0 / norm];
    let theta = 0.73_f64;
    let (s, c) = theta.sin_cos();
    let t = 1.0 - c;
    let r = [
        [c + ux * ux * t, ux * uy * t - uz * s, ux * uz * t + uy * s],
        [uy * ux * t + uz * s, c + uy * uy * t, uy * uz * t - ux * s],
        [uz * ux * t - uy * s, uz * uy * t + ux * s, c + uz * uz * t],
    ];
    // Verify orthogonality (R^T R = I) and det(R) = +1.
    for i in 0..3 {
        for j in 0..3 {
            let dot = r[0][i] * r[0][j] + r[1][i] * r[1][j] + r[2][i] * r[2][j];
            let expected = if i == j { 1.0 } else { 0.0 };
            assert!((dot - expected).abs() < 1e-14);
        }
    }
    let det = r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
        - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
        + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0]);
    assert!((det - 1.0).abs() < 1e-14);
    r
}

fn mat_vec(r: &[[f64; 3]; 3], v: Vec3) -> Vec3 {
    std::array::from_fn(|i| r[i][0] * v[0] + r[i][1] * v[1] + r[i][2] * v[2])
}

#[test]
fn rigid_motion_edge_order_and_atom_permutation() -> Result<()> {
    let rot = general_so3_rotation();
    let shift = [1.3, -2.7, 4.1];
    let p_rot = POSITIONS.map(|v| {
        let rv = mat_vec(&rot, v);
        [rv[0] + shift[0], rv[1] + shift[1], rv[2] + shift[2]]
    });
    let cell_rot = CELL.map(|v| mat_vec(&rot, v));
    let mut edges_rev = EDGES;
    edges_rev.reverse();

    let (energy, force) = evaluate(&POSITIONS, &CELL, &EDGES)?;
    let (e_rot, f_rot) = evaluate(&p_rot, &cell_rot, &edges_rev)?;
    assert!((e_rot - energy).abs() < 1e-12);
    assert_eq!(force[3], [0.; 3]);
    for (f, r) in force.iter().zip(f_rot) {
        for (x, y) in mat_vec(&rot, *f).into_iter().zip(r) {
            assert!((x - y).abs() < 1e-12);
        }
    }
    for k in 0..3 {
        assert!(force.iter().map(|f| f[k]).sum::<f64>().abs() < 1e-12);
    }

    // Atom-index permutation invariance/equivariance: new index i holds old atom perm[i].
    let perm = [2usize, 0, 3, 1];
    let mut inv = [0usize; 4];
    for (new_idx, &old_idx) in perm.iter().enumerate() {
        inv[old_idx] = new_idx;
    }
    let p_perm: Vec<Vec3> = perm.iter().map(|&old| POSITIONS[old]).collect();
    let s_perm: Vec<u32> = perm.iter().map(|&old| SPECIES[old]).collect();
    let e_perm: Vec<Edge> = EDGES
        .iter()
        .map(|&(src, dst, img)| (inv[src], inv[dst], img))
        .collect();
    let (energy_perm, force_perm) = replay::<f64>(&fixture(), &p_perm, &CELL, &s_perm, &e_perm)?;
    assert!((energy_perm - energy).abs() < 1e-12);
    for (new_idx, &old_idx) in perm.iter().enumerate() {
        for k in 0..3 {
            assert!((force_perm[new_idx][k] - force[old_idx][k]).abs() < 1e-12);
        }
    }
    Ok(())
}

#[test]
fn distance_and_end_to_end_cutoff_boundaries() -> Result<()> {
    // Direct envelope checks.
    for r in [6., 6. + 1e-5] {
        assert_eq!(radial::envelope(r), (0., 0.));
    }
    assert!(radial::envelope(6. - 1e-5).1 < 0.);

    // End-to-end replay checks at, below, and above the 6 Å cutoff.
    let params = fixture();
    let cell = [[30., 0., 0.], [0., 30., 0.], [0., 0., 30.]];
    let species = [8, 14];
    let edges = [(0, 1, [0, 0, 0]), (1, 0, [0, 0, 0])];
    let (e_isolated, f_isolated) = replay::<f64>(
        &params,
        &[[0., 0., 0.], [10., 0., 0.]],
        &cell,
        &species,
        &[],
    )?;
    assert_eq!(f_isolated, vec![[0.; 3]; 2]);

    // At r = 6.0 and r = 6.0 + 1e-3, edge contributes zero energy and zero force.
    for r in [6.0, 6.0 + 1e-3] {
        let (e, f) = replay::<f64>(
            &params,
            &[[0., 0., 0.], [r, 0., 0.]],
            &cell,
            &species,
            &edges,
        )?;
        assert!((e - e_isolated).abs() < 1e-14, "r={r}: {e} vs {e_isolated}");
        assert_eq!(f, vec![[0.; 3]; 2], "r={r}: nonzero force at/above cutoff");
    }

    // Just below cutoff (r = 5.5 and r = 5.95): active with smooth FD-verified forces.
    for r in [5.5, 5.95] {
        let (e, f) = check_fd_sweep(
            &params,
            &[[0., 0., 0.], [r, 0., 0.]],
            &cell,
            &species,
            &edges,
        )?;
        assert!(
            (e - e_isolated).abs() > 1e-7,
            "r={r}: expected nonzero energy change"
        );
        assert!(
            f[0][0].abs() > 1e-7,
            "r={r}: expected nonzero force below cutoff"
        );
    }

    // Coincident atoms rejected.
    let mut p = POSITIONS;
    p[1] = [1e-14, 0., 0.];
    assert!(evaluate(&p, &CELL, &EDGES)
        .unwrap_err()
        .to_string()
        .contains("invalid distance"));
    Ok(())
}
