use crate::{
    explicit::ExplicitRunner,
    fixture::{
        graph, inputs, node_or_edge_offset, receiver_edges, reference, reorder_edge_rows,
        sender_edges, Graph, Inputs, Tangent, EDGES, EDGE_ORDER_A, EDGE_ORDER_B,
        FINITE_DIFFERENCE_EPSILON, FINITE_DIFFERENCE_TOLERANCE, H_SEGMENTS, LANES, NODES,
        TOLERANCE, W_SEGMENTS, X_SEGMENTS, Y_SEGMENTS,
    },
    parse_args,
    traced_ad::TracedAdRunner,
    verify::{
        check_canonical_samples, check_edge_permutation, check_outputs, check_vector,
        directional_analytic, directional_central_fd, verify_all,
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

fn accumulate_slice(acc: &mut [f64], vals: &[f64]) {
    for (dst, &val) in acc.iter_mut().zip(vals) {
        *dst += val;
    }
}

fn assert_additive_not_overwrite(
    kind: &str,
    groups: &[Vec<usize>],
    segments: usize,
    full: &[f64],
    per_edge: &[Vec<f64>],
) {
    let shared: Vec<usize> = groups
        .iter()
        .enumerate()
        .filter_map(|(node, edges)| (edges.len() > 1).then_some(node))
        .collect();
    assert!(
        !shared.is_empty(),
        "fixture must include at least one {kind} with multiple edges"
    );
    for node in shared {
        let start = node_or_edge_offset(node, 0, segments, 0);
        let end = start + segments * LANES;
        let full_slice = &full[start..end];
        for &edge in &groups[node] {
            let max_diff = full_slice
                .iter()
                .zip(&per_edge[edge][start..end])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                max_diff > 1e-3,
                "{kind} {node} must differ from single edge {edge} (max_diff={max_diff:e})"
            );
        }
    }
}

#[test]
fn full_verification_passes() {
    let report = verify_all().expect("full MACE verification must pass");
    assert!(report.program_operations > 0);
    assert!(report.prepared_commands > 0);
    assert_eq!(report.comparisons.len(), 8);
    for &(label, err) in &report.comparisons {
        assert!(err.h <= TOLERANCE, "{label} h={:e}", err.h);
        assert!(err.loss <= TOLERANCE, "{label} loss={:e}", err.loss);
        assert!(err.grad_x <= TOLERANCE, "{label} grad_x={:e}", err.grad_x);
        assert!(err.grad_y <= TOLERANCE, "{label} grad_y={:e}", err.grad_y);
        assert!(err.grad_w <= TOLERANCE, "{label} grad_w={:e}", err.grad_w);
    }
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

        accumulate_slice(&mut sum_traced_grad_x, &t_out.grad_x);
        accumulate_slice(&mut sum_explicit_grad_x, &e_out.grad_x);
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
    assert_additive_not_overwrite(
        "shared sender",
        &sender_edges(&full_graph),
        X_SEGMENTS,
        &explicit_full.grad_x,
        &per_edge_grad_x,
    );
}

#[test]
fn repeated_receiver_messages_sum_additively() {
    let full_graph = graph(&EDGE_ORDER_A);
    let full_inputs = inputs(&EDGE_ORDER_A);

    let mut full_explicit = ExplicitRunner::new();
    let full_out = full_explicit
        .forward_and_vjp(&full_graph, &full_inputs)
        .expect("run full explicit");

    let mut sum_h = vec![0.0; LANES * H_SEGMENTS * NODES];
    let mut per_edge_h = Vec::with_capacity(EDGES);
    for edge in 0..EDGES {
        let (sub_graph, sub_inputs) = single_edge_subgraph(&full_graph, &full_inputs, edge);
        let (h_edge, _) = full_explicit
            .forward(&sub_graph, &sub_inputs)
            .expect("single-edge forward");
        accumulate_slice(&mut sum_h, &h_edge);
        per_edge_h.push(h_edge);
    }

    check_vector("summed single-edge h", &sum_h, &full_out.h)
        .expect("receiver message must equal sum of incoming edge messages");

    assert_additive_not_overwrite(
        "multi-edge receiver",
        &receiver_edges(&full_graph),
        H_SEGMENTS,
        &full_out.h,
        &per_edge_h,
    );
}

#[test]
fn additional_edge_permutations_preserve_outputs_and_permute_edge_gradients() {
    let graph_a = graph(&EDGE_ORDER_A);
    let inputs_a = inputs(&EDGE_ORDER_A);
    let ref_a = reference(&graph_a, &inputs_a);

    let mut traced = TracedAdRunner::new(EDGES, &graph_a, &inputs_a).expect("build traced runner");
    let mut explicit = ExplicitRunner::new();

    for (name, order) in [
        ("reversed", [8, 7, 6, 5, 4, 3, 2, 1, 0]),
        ("cyclic_shift_2", [2, 3, 4, 5, 6, 7, 8, 0, 1]),
    ] {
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
        check_canonical_samples(route, &outputs).unwrap();
    }
}

#[test]
fn non_dyadic_inputs_match_across_routes_and_permutations() {
    let make_non_dyadic = |len: usize, phase: f64| -> Vec<f64> {
        (0..len)
            .map(|i| ((i as f64 + 1.0) * 0.37 + phase).sin() * 0.85)
            .collect()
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
        y: reorder_edge_rows(&y_a, &EDGE_ORDER_B, Y_SEGMENTS),
        w: reorder_edge_rows(&w_a, &EDGE_ORDER_B, W_SEGMENTS * LANES),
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
    let dir = Tangent {
        x: make_non_dyadic(NODES * X_SEGMENTS * LANES, 4.53),
        y: make_non_dyadic(EDGES * Y_SEGMENTS, 5.67),
        w: make_non_dyadic(EDGES * W_SEGMENTS * LANES, 6.79),
    };
    let mask = (true, true, true);
    let fd = directional_central_fd(&graph_a, &inputs_a, &dir, FINITE_DIFFERENCE_EPSILON, mask);
    let analytic = directional_analytic(&traced_a, &dir, mask);
    assert!(
        (fd - analytic).abs() <= FINITE_DIFFERENCE_TOLERANCE * analytic.abs().max(1.0),
        "non-dyadic FD mismatch: fd={fd:e}, analytic={analytic:e}"
    );
}

#[test]
fn cli_arg_parsing() {
    use crate::replay::Dtype;
    use std::path::PathBuf;

    assert_eq!(parse_args(Vec::<String>::new()).unwrap(), Command::Run);
    assert_eq!(
        parse_args(vec!["--help".to_string()]).unwrap(),
        Command::Help
    );
    assert_eq!(parse_args(vec!["-h".to_string()]).unwrap(), Command::Help);
    assert_eq!(
        parse_args(vec!["--ef-smoke".to_string()]).unwrap(),
        Command::EfSmoke
    );
    let expected_f64 =
        Command::EfModel(PathBuf::from("m.json"), PathBuf::from("f.json"), Dtype::F64);
    let expected_f32 =
        Command::EfModel(PathBuf::from("m.json"), PathBuf::from("f.json"), Dtype::F32);
    // Standard and reordered --ef-model flags.
    assert_eq!(
        parse_args(
            [
                "--ef-model",
                "m.json",
                "--frames",
                "f.json",
                "--dtype",
                "f64"
            ]
            .map(String::from)
        )
        .unwrap(),
        expected_f64
    );
    assert_eq!(
        parse_args(
            [
                "--dtype",
                "f32",
                "--frames",
                "f.json",
                "--ef-model",
                "m.json"
            ]
            .map(String::from)
        )
        .unwrap(),
        expected_f32
    );
    assert_eq!(
        parse_args(
            [
                "--frames",
                "f.json",
                "--ef-model",
                "m.json",
                "--dtype",
                "f64"
            ]
            .map(String::from)
        )
        .unwrap(),
        expected_f64
    );

    // Invalid and incompatible modes.
    for bad in [
        vec!["--quick"],
        vec!["--help", "--bogus"],
        vec!["--help", "--ef-smoke"],
        vec!["--ef-smoke", "--frames", "f.json"],
        vec!["--ef-model", "m.json"],
        vec!["--ef-model", "m.json", "--frames", "f.json"],
        vec![
            "--ef-model",
            "m.json",
            "--frames",
            "f.json",
            "--dtype",
            "f16",
        ],
        vec!["--ef-model", "--frames", "f.json", "--dtype", "f64"],
        vec![
            "--ef-model",
            "m.json",
            "--ef-model",
            "m2.json",
            "--frames",
            "f.json",
            "--dtype",
            "f64",
        ],
        vec!["--bogus"],
    ] {
        assert!(
            parse_args(bad.iter().map(|s| (*s).to_string())).is_err(),
            "expected error for args {bad:?}"
        );
    }
}
