use crate::{
    explicit::ExplicitRunner,
    fixture::{
        dot, graph, inputs, node_or_edge_offset, receiver_edges, reference, reference_loss,
        sender_edges, Graph, Inputs, EDGES, EDGE_ORDER_A, EDGE_ORDER_B, FINITE_DIFFERENCE_EPSILON,
        FINITE_DIFFERENCE_TOLERANCE, H_SEGMENTS, LANES, NODES, TOLERANCE, W_SEGMENTS, X_SEGMENTS,
        Y_SEGMENTS,
    },
    parse_args,
    traced_ad::TracedAdRunner,
    verify::{
        check_edge_permutation, check_outputs, check_scalar, check_vector, sample_values,
        verify_all,
    },
    Command,
};

fn single_edge_subgraph(full_graph: &Graph, full_inputs: &Inputs, edge: usize) -> (Graph, Inputs) {
    let w_stride = W_SEGMENTS * LANES;
    let sub_graph = Graph {
        senders: vec![full_graph.senders[edge]],
        receivers: vec![full_graph.receivers[edge]],
    };
    let sub_inputs = Inputs {
        x: full_inputs.x.clone(),
        y: full_inputs.y[edge * Y_SEGMENTS..(edge + 1) * Y_SEGMENTS].to_vec(),
        w: full_inputs.w[edge * w_stride..(edge + 1) * w_stride].to_vec(),
        cotangent: full_inputs.cotangent.clone(),
    };
    (sub_graph, sub_inputs)
}

#[test]
fn full_verification_passes() {
    let report = verify_all().expect("full MACE verification must pass");
    assert!(report.program_operations > 0);
    assert!(report.prepared_commands > 0);
    assert!(report.traced_vs_ref_a.h <= TOLERANCE);
    assert!(report.traced_vs_ref_a.grad_x <= TOLERANCE);
    assert!(report.traced_vs_ref_a.grad_y <= TOLERANCE);
    assert!(report.traced_vs_ref_a.grad_w <= TOLERANCE);
    assert!(report.explicit_vs_ref_a.grad_x <= TOLERANCE);
    assert!(report.reorder_traced.h <= TOLERANCE);
    assert!(report.reorder_traced.grad_x <= TOLERANCE);
    assert!(report.reorder_explicit.grad_y <= TOLERANCE);
    assert!(report.reorder_explicit.grad_w <= TOLERANCE);
    assert_eq!(report.fd_checks_a.len(), 4);
    assert_eq!(report.fd_checks_b.len(), 4);
    assert!((1.95..=2.05).contains(&report.fd_joint_convergence_order));
}

#[test]
fn shared_sender_contributions_sum_additively() {
    let full_graph = graph(&EDGE_ORDER_A);
    let full_inputs = inputs(&EDGE_ORDER_A);

    let mut full_traced =
        TracedAdRunner::new(EDGES, &full_graph, &full_inputs).expect("build full traced runner");
    let mut full_explicit = ExplicitRunner::new();
    let traced_full = full_traced
        .run(&full_graph, &full_inputs)
        .expect("run full traced");
    let explicit_full = full_explicit
        .forward_and_vjp(&full_graph, &full_inputs)
        .expect("run full explicit");

    let (edge0_graph, edge0_inputs) = single_edge_subgraph(&full_graph, &full_inputs, 0);
    let mut single_traced = TracedAdRunner::new(1, &edge0_graph, &edge0_inputs)
        .expect("build single-edge traced runner");

    let by_sender = sender_edges(&full_graph);
    let shared_senders: Vec<usize> = by_sender
        .iter()
        .enumerate()
        .filter_map(|(node, edges)| (edges.len() > 1).then_some(node))
        .collect();
    assert!(
        !shared_senders.is_empty(),
        "fixture must include at least one sender used by multiple edges"
    );

    let mut sum_traced_grad_x = vec![0.0; LANES * X_SEGMENTS * NODES];
    let mut sum_explicit_grad_x = vec![0.0; LANES * X_SEGMENTS * NODES];
    let mut per_edge_grad_x = Vec::with_capacity(EDGES);

    for edge in 0..EDGES {
        let (sub_graph, sub_inputs) = single_edge_subgraph(&full_graph, &full_inputs, edge);
        let t_out = single_traced
            .run(&sub_graph, &sub_inputs)
            .expect("single-edge traced run");
        let e_out = full_explicit
            .forward_and_vjp(&sub_graph, &sub_inputs)
            .expect("single-edge explicit run");
        check_outputs("single-edge traced vs explicit", &t_out, &e_out)
            .expect("single-edge traced and explicit must agree");

        for (acc, &val) in sum_traced_grad_x.iter_mut().zip(&t_out.grad_x) {
            *acc += val;
        }
        for (acc, &val) in sum_explicit_grad_x.iter_mut().zip(&e_out.grad_x) {
            *acc += val;
        }
        per_edge_grad_x.push(e_out.grad_x);
    }

    check_vector(
        "summed single-edge traced grad_x",
        &sum_traced_grad_x,
        &traced_full.grad_x,
    )
    .expect("full traced grad_x must equal sum over edges");
    check_vector(
        "summed single-edge explicit grad_x",
        &sum_explicit_grad_x,
        &explicit_full.grad_x,
    )
    .expect("full explicit grad_x must equal sum over edges");

    // Verify that overwriting instead of summing on shared senders would fail loudly.
    for node in shared_senders {
        let node_start = node_or_edge_offset(node, 0, X_SEGMENTS, 0);
        let node_end = node_start + X_SEGMENTS * LANES;
        let full_slice = &explicit_full.grad_x[node_start..node_end];
        for &edge in &by_sender[node] {
            let single_slice = &per_edge_grad_x[edge][node_start..node_end];
            let max_diff = full_slice
                .iter()
                .zip(single_slice)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                max_diff > 1e-3,
                "shared sender {node} grad_x must differ from single edge {edge} (max_diff={max_diff:e})"
            );
        }
    }
}

#[test]
fn repeated_receiver_messages_sum_additively() {
    let full_graph = graph(&EDGE_ORDER_A);
    let full_inputs = inputs(&EDGE_ORDER_A);

    let mut full_explicit = ExplicitRunner::new();
    let full_out = full_explicit
        .forward_and_vjp(&full_graph, &full_inputs)
        .expect("run full explicit");

    let by_receiver = receiver_edges(&full_graph);
    let multi_receivers: Vec<usize> = by_receiver
        .iter()
        .enumerate()
        .filter_map(|(node, edges)| (edges.len() > 1).then_some(node))
        .collect();
    assert!(
        !multi_receivers.is_empty(),
        "fixture must include at least one receiver with multiple incoming edges"
    );

    let mut sum_h = vec![0.0; LANES * H_SEGMENTS * NODES];
    let mut per_edge_h = Vec::with_capacity(EDGES);
    for edge in 0..EDGES {
        let (sub_graph, sub_inputs) = single_edge_subgraph(&full_graph, &full_inputs, edge);
        let (h_edge, _) = full_explicit
            .forward(&sub_graph, &sub_inputs)
            .expect("single-edge forward");
        for (acc, &val) in sum_h.iter_mut().zip(&h_edge) {
            *acc += val;
        }
        per_edge_h.push(h_edge);
    }

    check_vector("summed single-edge h", &sum_h, &full_out.h)
        .expect("receiver message must equal sum of incoming edge messages");

    for node in multi_receivers {
        let node_start = node_or_edge_offset(node, 0, H_SEGMENTS, 0);
        let node_end = node_start + H_SEGMENTS * LANES;
        let full_slice = &full_out.h[node_start..node_end];
        for &edge in &by_receiver[node] {
            let single_slice = &per_edge_h[edge][node_start..node_end];
            let max_diff = full_slice
                .iter()
                .zip(single_slice)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                max_diff > 1e-3,
                "multi-edge receiver {node} message must differ from single edge {edge} (max_diff={max_diff:e})"
            );
        }
    }
}

#[test]
fn additional_edge_permutations_preserve_outputs_and_permute_edge_gradients() {
    let graph_a = graph(&EDGE_ORDER_A);
    let inputs_a = inputs(&EDGE_ORDER_A);
    let ref_a = reference(&graph_a, &inputs_a);

    let mut traced = TracedAdRunner::new(EDGES, &graph_a, &inputs_a).expect("build traced runner");
    let mut explicit = ExplicitRunner::new();

    let extra_orders: [(&str, [usize; EDGES]); 2] = [
        ("reversed", [8, 7, 6, 5, 4, 3, 2, 1, 0]),
        ("cyclic_shift_2", [2, 3, 4, 5, 6, 7, 8, 0, 1]),
    ];

    for (name, order) in extra_orders {
        let g = graph(&order);
        let inp = inputs(&order);
        let t_out = traced.run(&g, &inp).expect("traced run on permuted order");
        let e_out = explicit
            .forward_and_vjp(&g, &inp)
            .expect("explicit run on permuted order");
        check_outputs(&format!("{name} traced vs explicit"), &t_out, &e_out)
            .expect("traced and explicit must match on extra permutation");
        check_edge_permutation(&format!("{name} traced"), &t_out, &ref_a, &order)
            .expect("traced outputs must satisfy permutation contract");
        check_edge_permutation(&format!("{name} explicit"), &e_out, &ref_a, &order)
            .expect("explicit outputs must satisfy permutation contract");
    }
}

#[test]
fn check_vector_rejects_non_finite_and_out_of_tolerance_values() {
    assert!(check_vector("nan", &[f64::NAN], &[0.0]).is_err());
    assert!(check_vector("inf", &[f64::INFINITY], &[0.0]).is_err());
    assert!(check_vector("neg_inf", &[f64::NEG_INFINITY], &[0.0]).is_err());
    assert!(check_vector("expected_nan", &[0.0], &[f64::NAN]).is_err());
    assert!(check_vector("length_mismatch", &[0.0], &[0.0, 0.0]).is_err());
    assert!(check_vector("too_large", &[1.0 + 1e-11], &[1.0]).is_err());
    assert!(check_vector("within_tol", &[1.0 + 1e-13], &[1.0]).is_ok());
}

#[test]
fn canonical_expected_values_match_exact_dyadic_fixture() {
    let graph_a = graph(&EDGE_ORDER_A);
    let inputs_a = inputs(&EDGE_ORDER_A);

    let mut traced = TracedAdRunner::new(EDGES, &graph_a, &inputs_a).expect("build traced runner");
    let mut explicit = ExplicitRunner::new();

    for (route, outputs) in [
        ("scalar ref", reference(&graph_a, &inputs_a)),
        (
            "traced AD",
            traced.run(&graph_a, &inputs_a).expect("run traced"),
        ),
        (
            "explicit",
            explicit
                .forward_and_vjp(&graph_a, &inputs_a)
                .expect("run explicit"),
        ),
    ] {
        let s = sample_values(&outputs);
        check_scalar(
            &format!("{route} h[1,0,0]"),
            s.h_atom1_out0_lane0,
            373.0 / 2048.0,
        )
        .unwrap();
        check_scalar(
            &format!("{route} h[2,1,2]"),
            s.h_atom2_out1_lane2,
            675.0 / 8192.0,
        )
        .unwrap();
        check_scalar(&format!("{route} loss"), s.loss, 518_547.0 / 262_144.0).unwrap();
        check_scalar(
            &format!("{route} grad_x[0,0,0]"),
            s.grad_x_sender0_seg0_lane0,
            3069.0 / 16_384.0,
        )
        .unwrap();
        check_scalar(
            &format!("{route} grad_x[2,1,1]"),
            s.grad_x_sender2_seg1_lane1,
            -3231.0 / 16_384.0,
        )
        .unwrap();
        check_scalar(
            &format!("{route} grad_Y[0,0]"),
            s.grad_y_edge0_seg0,
            709.0 / 2048.0,
        )
        .unwrap();
        check_scalar(
            &format!("{route} grad_W[0,0,0]"),
            s.grad_w_edge0_seg0_lane0,
            -35.0 / 256.0,
        )
        .unwrap();
    }
}

#[test]
fn non_dyadic_inputs_match_across_routes_and_permutations() {
    let make_non_dyadic = |len: usize, phase: f64| -> Vec<f64> {
        (0..len)
            .map(|i| ((i as f64 + 1.0) * 0.37 + phase).sin() * 0.85)
            .collect()
    };
    let permute_rows = |canonical: &[f64], order: &[usize], row_len: usize| -> Vec<f64> {
        let mut out = vec![0.0; order.len() * row_len];
        for (new_edge, &old_edge) in order.iter().enumerate() {
            out[new_edge * row_len..(new_edge + 1) * row_len]
                .copy_from_slice(&canonical[old_edge * row_len..(old_edge + 1) * row_len]);
        }
        out
    };

    let x = make_non_dyadic(NODES * X_SEGMENTS * LANES, 0.13);
    let y_a = make_non_dyadic(EDGES * Y_SEGMENTS, 1.17);
    let w_a = make_non_dyadic(EDGES * W_SEGMENTS * LANES, 2.29);
    let g = make_non_dyadic(NODES * H_SEGMENTS * LANES, 3.41);

    let graph_a = graph(&EDGE_ORDER_A);
    let graph_b = graph(&EDGE_ORDER_B);
    let inputs_a = Inputs {
        x: x.clone(),
        y: y_a.clone(),
        w: w_a.clone(),
        cotangent: g.clone(),
    };
    let inputs_b = Inputs {
        x,
        y: permute_rows(&y_a, &EDGE_ORDER_B, Y_SEGMENTS),
        w: permute_rows(&w_a, &EDGE_ORDER_B, W_SEGMENTS * LANES),
        cotangent: g,
    };

    let mut traced = TracedAdRunner::new(EDGES, &graph_a, &inputs_a).expect("build traced runner");
    let mut explicit = ExplicitRunner::new();

    let ref_a = reference(&graph_a, &inputs_a);
    let traced_a = traced.run(&graph_a, &inputs_a).expect("run traced A");
    let explicit_a = explicit
        .forward_and_vjp(&graph_a, &inputs_a)
        .expect("run explicit A");
    let traced_b = traced.run(&graph_b, &inputs_b).expect("run traced B");
    let explicit_b = explicit
        .forward_and_vjp(&graph_b, &inputs_b)
        .expect("run explicit B");

    check_outputs("non-dyadic traced A vs ref", &traced_a, &ref_a).unwrap();
    check_outputs("non-dyadic explicit A vs ref", &explicit_a, &ref_a).unwrap();
    check_edge_permutation(
        "non-dyadic traced B vs A",
        &traced_b,
        &traced_a,
        &EDGE_ORDER_B,
    )
    .unwrap();
    check_edge_permutation(
        "non-dyadic explicit B vs A",
        &explicit_b,
        &explicit_a,
        &EDGE_ORDER_B,
    )
    .unwrap();

    // Directional central FD along a non-dyadic joint tangent direction.
    let dx = make_non_dyadic(NODES * X_SEGMENTS * LANES, 4.53);
    let dy = make_non_dyadic(EDGES * Y_SEGMENTS, 5.67);
    let dw = make_non_dyadic(EDGES * W_SEGMENTS * LANES, 6.79);
    let eps = FINITE_DIFFERENCE_EPSILON;
    let shift = |s: f64| Inputs {
        x: inputs_a.x.iter().zip(&dx).map(|(v, d)| v + s * d).collect(),
        y: inputs_a.y.iter().zip(&dy).map(|(v, d)| v + s * d).collect(),
        w: inputs_a.w.iter().zip(&dw).map(|(v, d)| v + s * d).collect(),
        cotangent: inputs_a.cotangent.clone(),
    };
    let fd = (reference_loss(&graph_a, &shift(eps)) - reference_loss(&graph_a, &shift(-eps)))
        / (2.0 * eps);
    let analytic =
        dot(&traced_a.grad_x, &dx) + dot(&traced_a.grad_y, &dy) + dot(&traced_a.grad_w, &dw);
    assert!(
        (fd - analytic).abs() <= FINITE_DIFFERENCE_TOLERANCE * analytic.abs().max(1.0),
        "non-dyadic FD mismatch: fd={fd:e}, analytic={analytic:e}"
    );
}

#[test]
fn cli_arg_parsing() {
    assert_eq!(parse_args(Vec::<String>::new()).unwrap(), Command::Run);
    assert_eq!(
        parse_args(vec!["--quick".to_string()]).unwrap(),
        Command::Run
    );
    assert_eq!(
        parse_args(vec!["--help".to_string()]).unwrap(),
        Command::Help
    );
    assert_eq!(parse_args(vec!["-h".to_string()]).unwrap(), Command::Help);
    assert!(parse_args(vec!["--quick".to_string(), "--quick".to_string()]).is_err());
    assert!(parse_args(vec!["--bogus".to_string()]).is_err());
}
