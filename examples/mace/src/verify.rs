//! Cross-validation between traced AD, explicit reverse-mode `CoreOps`,
//! independent scalar reference, edge-order permutation invariance, and
//! directional central finite differences.

use crate::{
    explicit::ExplicitRunner,
    fixture::{
        angular_offset, dot, graph, inputs, node_or_edge_offset, receiver_edges, reference,
        reference_loss, reorder_edge_rows, sender_edges, tangent, Graph, Inputs, Outputs, Tangent,
        EDGES, EDGE_ORDER_A, EDGE_ORDER_B, FINITE_DIFFERENCE_EPSILON, FINITE_DIFFERENCE_TOLERANCE,
        H_SEGMENTS, LANES, TOLERANCE, W_SEGMENTS, X_SEGMENTS, Y_SEGMENTS,
    },
    traced_ad::TracedAdRunner,
    Result,
};

/// Maximum absolute errors for `(h, loss, grad_x, grad_y, grad_w)`.
#[derive(Clone, Copy, Debug)]
pub struct MaxErrors {
    pub h: f64,
    pub loss: f64,
    pub grad_x: f64,
    pub grad_y: f64,
    pub grad_w: f64,
}

/// One directional central finite-difference comparison.
#[derive(Clone, Copy, Debug)]
pub struct DirectionalFdCheck {
    pub label: &'static str,
    pub finite_difference: f64,
    pub analytic: f64,
    pub abs_error: f64,
}

/// Complete verification summary printed by the CLI and asserted in tests.
#[derive(Clone, Debug)]
pub struct VerificationReport {
    pub program_operations: usize,
    pub prepared_commands: usize,
    pub canonical_reference: Outputs,
    pub sender_edges: Vec<Vec<usize>>,
    pub receiver_edges: Vec<Vec<usize>>,
    pub comparisons: Vec<(&'static str, MaxErrors)>,
    pub fd_checks_a: Vec<DirectionalFdCheck>,
    pub fd_checks_b: Vec<DirectionalFdCheck>,
    pub fd_joint_convergence_order: f64,
}

/// Run the full verification contract on Graph A (`EDGE_ORDER_A`) and Graph B
/// (`EDGE_ORDER_B`).
pub fn verify_all() -> Result<VerificationReport> {
    let graph_a = graph(&EDGE_ORDER_A);
    let inputs_a = inputs(&EDGE_ORDER_A);
    let tangent_a = tangent(&EDGE_ORDER_A);

    let graph_b = graph(&EDGE_ORDER_B);
    let inputs_b = inputs(&EDGE_ORDER_B);
    let tangent_b = tangent(&EDGE_ORDER_B);

    let senders_a = sender_edges(&graph_a);
    let receivers_a = receiver_edges(&graph_a);
    if !senders_a.iter().any(|edges| edges.len() > 1) {
        return Err("fixture graph must contain a sender used by multiple edges".into());
    }
    if !receivers_a.iter().any(|edges| edges.len() > 1) {
        return Err("fixture graph must contain a receiver with multiple incoming edges".into());
    }

    // One compiled & prepared traced AD program serves both edge orderings.
    let mut traced = TracedAdRunner::new(EDGES, &graph_a, &inputs_a)?;
    let mut explicit = ExplicitRunner::new();

    let ref_a = reference(&graph_a, &inputs_a);
    let traced_a = traced.run(&graph_a, &inputs_a)?;
    let explicit_a = explicit.forward_and_vjp(&graph_a, &inputs_a)?;

    for (route, out) in [
        ("Graph A scalar ref", &ref_a),
        ("Graph A traced AD", &traced_a),
        ("Graph A explicit", &explicit_a),
    ] {
        check_canonical_samples(route, out)?;
    }

    let ref_b = reference(&graph_b, &inputs_b);
    let traced_b = traced.run(&graph_b, &inputs_b)?;
    let explicit_b = explicit.forward_and_vjp(&graph_b, &inputs_b)?;

    let mut comparisons = Vec::with_capacity(8);
    for (label, actual, expected) in [
        ("Graph A traced AD vs scalar ref", &traced_a, &ref_a),
        ("Graph A explicit  vs scalar ref", &explicit_a, &ref_a),
        ("Graph A traced AD vs explicit  ", &traced_a, &explicit_a),
        ("Graph B traced AD vs scalar ref", &traced_b, &ref_b),
        ("Graph B explicit  vs scalar ref", &explicit_b, &ref_b),
        ("Graph B traced AD vs explicit  ", &traced_b, &explicit_b),
    ] {
        comparisons.push((label, check_outputs(label.trim(), actual, expected)?));
    }
    for (label, reordered, canonical) in [
        ("Reorder (B vs A) traced AD     ", &traced_b, &traced_a),
        ("Reorder (B vs A) explicit      ", &explicit_b, &explicit_a),
    ] {
        comparisons.push((
            label,
            check_edge_permutation(label.trim(), reordered, canonical, &EDGE_ORDER_B)?,
        ));
    }

    // Independently check directional central finite differences of L = sum(g * h)
    // along each individual input (x, Y, W) and jointly along (x, Y, W), using
    // the independent scalar forward evaluation AND confirming against the
    // explicit tenferro forward loss.
    let fd_checks_a = check_all_directional_fd(
        "graph A",
        &graph_a,
        &inputs_a,
        &traced_a,
        &tangent_a,
        &mut explicit,
    )?;
    let fd_checks_b = check_all_directional_fd(
        "graph B",
        &graph_b,
        &inputs_b,
        &explicit_b,
        &tangent_b,
        &mut explicit,
    )?;
    // Because the tangent is permuted alongside Y and W, Graph B's directional
    // derivative must match Graph A's directional derivative.
    for (a, b) in fd_checks_a.iter().zip(&fd_checks_b) {
        check_scalar(
            &format!("reordered directional derivative ({})", a.label),
            b.analytic,
            a.analytic,
        )?;
    }

    // Joint (x, Y, W) perturbation is cubic in epsilon, so central FD has O(eps^2)
    // truncation error. Verify ~2.00 convergence order between 1e-2 and 1e-3.
    let fd_joint_convergence_order =
        check_joint_fd_order(&graph_a, &inputs_a, &traced_a, &tangent_a)?;

    Ok(VerificationReport {
        program_operations: traced.program_operations(),
        prepared_commands: traced.prepared_commands(),
        canonical_reference: ref_a,
        sender_edges: senders_a,
        receiver_edges: receivers_a,
        comparisons,
        fd_checks_a,
        fd_checks_b,
        fd_joint_convergence_order,
    })
}

/// Compare every element of `actual` against `expected` under `TOLERANCE`,
/// rejecting any non-finite value.
pub fn check_vector(name: &str, actual: &[f64], expected: &[f64]) -> Result<f64> {
    if actual.len() != expected.len() {
        return Err(format!(
            "{name}: length {} does not match expected length {}",
            actual.len(),
            expected.len()
        )
        .into());
    }
    let mut max_abs = 0.0_f64;
    for (index, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        let abs_err = (a - e).abs();
        if !a.is_finite()
            || !e.is_finite()
            || !abs_err.is_finite()
            || abs_err > TOLERANCE * e.abs().max(1.0)
        {
            return Err(format!(
                "{name}[{index}]: actual {a:e} vs expected {e:e} (error {abs_err:e}, tol {TOLERANCE:e})"
            )
            .into());
        }
        max_abs = max_abs.max(abs_err);
    }
    Ok(max_abs)
}

pub fn check_scalar(name: &str, actual: f64, expected: f64) -> Result<f64> {
    check_vector(name, &[actual], &[expected])
}

pub fn check_outputs(label: &str, actual: &Outputs, expected: &Outputs) -> Result<MaxErrors> {
    Ok(MaxErrors {
        h: check_vector(&format!("{label} h"), &actual.h, &expected.h)?,
        loss: check_scalar(&format!("{label} loss"), actual.loss, expected.loss)?,
        grad_x: check_vector(&format!("{label} grad_x"), &actual.grad_x, &expected.grad_x)?,
        grad_y: check_vector(&format!("{label} grad_y"), &actual.grad_y, &expected.grad_y)?,
        grad_w: check_vector(&format!("{label} grad_w"), &actual.grad_w, &expected.grad_w)?,
    })
}

/// Verify that reordering edges by `edge_order` preserves atom outputs `h`,
/// scalar `loss`, and sender gradients `grad_x`, while permuting `grad_y` and
/// `grad_w` edge-for-edge.
pub fn check_edge_permutation(
    label: &str,
    reordered: &Outputs,
    canonical: &Outputs,
    edge_order: &[usize],
) -> Result<MaxErrors> {
    let expected = Outputs {
        h: canonical.h.clone(),
        loss: canonical.loss,
        grad_x: canonical.grad_x.clone(),
        grad_y: reorder_edge_rows(&canonical.grad_y, edge_order, Y_SEGMENTS),
        grad_w: reorder_edge_rows(&canonical.grad_w, edge_order, W_SEGMENTS * LANES),
    };
    check_outputs(label, reordered, &expected)
}

fn add_scaled(target: &mut [f64], direction: &[f64], scale: f64) {
    assert_eq!(target.len(), direction.len());
    for (value, &delta) in target.iter_mut().zip(direction) {
        *value += scale * delta;
    }
}

pub fn perturbed(
    inputs: &Inputs,
    tangent: &Tangent,
    scale: f64,
    mask: (bool, bool, bool),
) -> Inputs {
    let mut out = inputs.clone();
    if mask.0 {
        add_scaled(&mut out.x, &tangent.x, scale);
    }
    if mask.1 {
        add_scaled(&mut out.y, &tangent.y, scale);
    }
    if mask.2 {
        add_scaled(&mut out.w, &tangent.w, scale);
    }
    out
}

pub fn directional_central_fd(
    graph: &Graph,
    inputs: &Inputs,
    tangent: &Tangent,
    eps: f64,
    mask: (bool, bool, bool),
) -> f64 {
    let lp = reference_loss(graph, &perturbed(inputs, tangent, eps, mask));
    let lm = reference_loss(graph, &perturbed(inputs, tangent, -eps, mask));
    (lp - lm) / (2.0 * eps)
}

pub fn directional_analytic(outputs: &Outputs, tangent: &Tangent, mask: (bool, bool, bool)) -> f64 {
    (if mask.0 {
        dot(&outputs.grad_x, &tangent.x)
    } else {
        0.0
    }) + (if mask.1 {
        dot(&outputs.grad_y, &tangent.y)
    } else {
        0.0
    }) + (if mask.2 {
        dot(&outputs.grad_w, &tangent.w)
    } else {
        0.0
    })
}

fn check_all_directional_fd(
    graph_label: &str,
    graph: &Graph,
    inputs: &Inputs,
    outputs: &Outputs,
    tangent: &Tangent,
    explicit: &mut ExplicitRunner,
) -> Result<Vec<DirectionalFdCheck>> {
    let cases: [(&'static str, (bool, bool, bool)); 4] = [
        ("x", (true, false, false)),
        ("Y", (false, true, false)),
        ("W", (false, false, true)),
        ("joint (x, Y, W)", (true, true, true)),
    ];
    let eps = FINITE_DIFFERENCE_EPSILON;
    let mut checks = Vec::with_capacity(cases.len());

    for (label, mask) in cases {
        let analytic = directional_analytic(outputs, tangent, mask);

        let plus_inputs = perturbed(inputs, tangent, eps, mask);
        let minus_inputs = perturbed(inputs, tangent, -eps, mask);

        let loss_plus_ref = reference_loss(graph, &plus_inputs);
        let loss_minus_ref = reference_loss(graph, &minus_inputs);
        let fd_ref = (loss_plus_ref - loss_minus_ref) / (2.0 * eps);

        // Cross-check the perturbed forward evaluations with explicit tenferro CoreOps too.
        let (_, loss_plus_exp) = explicit.forward(graph, &plus_inputs)?;
        let (_, loss_minus_exp) = explicit.forward(graph, &minus_inputs)?;
        check_scalar(
            &format!("{graph_label} FD+ ({label})"),
            loss_plus_exp,
            loss_plus_ref,
        )?;
        check_scalar(
            &format!("{graph_label} FD- ({label})"),
            loss_minus_exp,
            loss_minus_ref,
        )?;

        let abs_error = (fd_ref - analytic).abs();
        let limit = FINITE_DIFFERENCE_TOLERANCE * analytic.abs().max(1.0);
        if !fd_ref.is_finite() || !abs_error.is_finite() || abs_error > limit {
            return Err(format!(
                "{graph_label} directional FD ({label}): fd={fd_ref:e} vs analytic={analytic:e} \
                 (error {abs_error:e} exceeds limit {limit:e})"
            )
            .into());
        }
        checks.push(DirectionalFdCheck {
            label,
            finite_difference: fd_ref,
            analytic,
            abs_error,
        });
    }

    Ok(checks)
}

fn check_joint_fd_order(
    graph: &Graph,
    inputs: &Inputs,
    outputs: &Outputs,
    tangent: &Tangent,
) -> Result<f64> {
    let mask = (true, true, true);
    let analytic = directional_analytic(outputs, tangent, mask);
    let err_at =
        |eps: f64| (directional_central_fd(graph, inputs, tangent, eps, mask) - analytic).abs();
    let e_coarse = err_at(1e-2);
    let e_fine = err_at(1e-3);
    if !e_coarse.is_finite() || !e_fine.is_finite() || e_fine == 0.0 {
        return Err(
            format!("invalid joint FD errors: coarse={e_coarse:e}, fine={e_fine:e}").into(),
        );
    }
    let order = (e_coarse / e_fine).log10();
    if !(1.95..=2.05).contains(&order) {
        return Err(format!(
            "expected second-order joint central FD convergence, got order {order:.6} \
             (err(1e-2)={e_coarse:e}, err(1e-3)={e_fine:e})"
        )
        .into());
    }
    Ok(order)
}

/// Representative `(label, actual, expected)` tuples from the canonical
/// fixture, paired with their exact dyadic rational values.
pub fn canonical_samples(outputs: &Outputs) -> [(&'static str, f64, f64); 7] {
    [
        (
            "h[atom=1, out=0, lane=0]",
            outputs.h[node_or_edge_offset(1, 0, H_SEGMENTS, 0)],
            373.0 / 2048.0,
        ),
        (
            "h[atom=2, out=1, lane=2]",
            outputs.h[node_or_edge_offset(2, 1, H_SEGMENTS, 2)],
            675.0 / 8192.0,
        ),
        ("loss = sum(g * h)", outputs.loss, 518_547.0 / 262_144.0),
        (
            "grad_x[atom=0, seg=0, lane=0]",
            outputs.grad_x[node_or_edge_offset(0, 0, X_SEGMENTS, 0)],
            3069.0 / 16_384.0,
        ),
        (
            "grad_x[atom=2, seg=1, lane=1]",
            outputs.grad_x[node_or_edge_offset(2, 1, X_SEGMENTS, 1)],
            -3231.0 / 16_384.0,
        ),
        (
            "grad_Y[edge=0, seg=0]",
            outputs.grad_y[angular_offset(0, 0)],
            709.0 / 2048.0,
        ),
        (
            "grad_W[edge=0, seg=0, lane=0]",
            outputs.grad_w[node_or_edge_offset(0, 0, W_SEGMENTS, 0)],
            -35.0 / 256.0,
        ),
    ]
}

/// Assert that all representative canonical outputs match their exact dyadic
/// reference values.
pub fn check_canonical_samples(route: &str, outputs: &Outputs) -> Result<()> {
    for (label, actual, expected) in canonical_samples(outputs) {
        check_scalar(&format!("{route} {label}"), actual, expected)?;
    }
    Ok(())
}
