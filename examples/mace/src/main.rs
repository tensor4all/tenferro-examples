//! MACE first step: verify one sparse Clebsch–Gordan message-passing layer
//! and its explicit reverse pass against tenferro traced AD, an independent
//! scalar reference, edge-order permutations, and directional finite differences.

mod explicit;
mod fixture;
mod traced_ad;
mod verify;

use std::{env, io};

use fixture::{
    EDGES, FINITE_DIFFERENCE_EPSILON, FINITE_DIFFERENCE_TOLERANCE, H_SEGMENTS, LANES, NODES, PATHS,
    TOLERANCE, W_SEGMENTS, X_SEGMENTS, Y_SEGMENTS,
};
use verify::{sample_values, verify_all, MaxErrors};

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const USAGE: &str = "Usage: mace [--quick | --help]
Runs the CPU verification of one MACE message-passing layer and its explicit
reverse pass against tenferro traced AD, scalar reference, edge reordering,
and directional finite differences.";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Command {
    Run,
    Help,
}

fn parse_args<I>(args: I) -> Result<Command>
where
    I: IntoIterator<Item = String>,
{
    let mut saw_quick = false;
    for arg in args {
        match arg.as_str() {
            "--help" | "-h" => return Ok(Command::Help),
            "--quick" => {
                if saw_quick {
                    return Err(invalid_input("duplicate option --quick"));
                }
                saw_quick = true;
            }
            other => {
                return Err(invalid_input(format!(
                    "unknown argument '{other}'\n{USAGE}"
                )));
            }
        }
    }
    Ok(Command::Run)
}

fn invalid_input(message: impl Into<String>) -> Box<dyn std::error::Error> {
    Box::new(io::Error::new(io::ErrorKind::InvalidInput, message.into()))
}

fn format_errors(errors: MaxErrors) -> String {
    format!(
        "h={:.3e}, loss={:.3e}, grad_x={:.3e}, grad_Y={:.3e}, grad_W={:.3e}",
        errors.h, errors.loss, errors.grad_x, errors.grad_y, errors.grad_w
    )
}

fn main() -> Result<()> {
    match parse_args(env::args().skip(1))? {
        Command::Help => {
            println!("{USAGE}");
            return Ok(());
        }
        Command::Run => {}
    }

    let report = verify_all()?;
    let samples = sample_values(&report.canonical_reference);

    println!("MACE first-step message-passing verification: ALL CHECKS PASSED");
    println!(
        "  fixture: nodes={NODES}, edges={EDGES}, paths={}, lanes={LANES}, \
         segments=(x:{X_SEGMENTS}, Y:{Y_SEGMENTS}, W:{W_SEGMENTS}, h:{H_SEGMENTS})",
        PATHS.len()
    );
    println!(
        "  traced AD program: {} operations, {} prepared CPU commands (reused across Graph A & B)",
        report.program_operations, report.prepared_commands
    );
    println!("  sender edge lists (repeated senders sum in grad_x):");
    for (node, edges) in report.sender_edges.iter().enumerate() {
        let note = if edges.len() > 1 {
            " [shared sender]"
        } else {
            ""
        };
        println!("    atom {node}: edges {edges:?}{note}");
    }
    println!("  receiver edge lists (repeated receivers sum in h):");
    for (node, edges) in report.receiver_edges.iter().enumerate() {
        let note = if edges.len() > 1 {
            " [multi-edge receiver]"
        } else {
            ""
        };
        println!("    atom {node}: edges {edges:?}{note}");
    }
    println!("  canonical expected sample values:");
    println!(
        "    h[atom=1, out=0, lane=0]      = {:.12}",
        samples.h_atom1_out0_lane0
    );
    println!(
        "    h[atom=2, out=1, lane=2]      = {:.12}",
        samples.h_atom2_out1_lane2
    );
    println!("    loss = sum(g * h)             = {:.12}", samples.loss);
    println!(
        "    grad_x[atom=0, seg=0, lane=0] = {:.12}",
        samples.grad_x_sender0_seg0_lane0
    );
    println!(
        "    grad_x[atom=2, seg=1, lane=1] = {:.12}",
        samples.grad_x_sender2_seg1_lane1
    );
    println!(
        "    grad_Y[edge=0, seg=0]         = {:.12}",
        samples.grad_y_edge0_seg0
    );
    println!(
        "    grad_W[edge=0, seg=0, lane=0] = {:.12}",
        samples.grad_w_edge0_seg0_lane0
    );
    println!("  max absolute errors (scale-relative tolerance {TOLERANCE:.0e}):");
    println!(
        "    Graph A traced AD vs scalar ref : {}",
        format_errors(report.traced_vs_ref_a)
    );
    println!(
        "    Graph A explicit  vs scalar ref : {}",
        format_errors(report.explicit_vs_ref_a)
    );
    println!(
        "    Graph A traced AD vs explicit   : {}",
        format_errors(report.traced_vs_explicit_a)
    );
    println!(
        "    Graph B traced AD vs scalar ref : {}",
        format_errors(report.traced_vs_ref_b)
    );
    println!(
        "    Graph B explicit  vs scalar ref : {}",
        format_errors(report.explicit_vs_ref_b)
    );
    println!(
        "    Graph B traced AD vs explicit   : {}",
        format_errors(report.traced_vs_explicit_b)
    );
    println!(
        "    Reorder (B vs A) traced AD      : {}",
        format_errors(report.reorder_traced)
    );
    println!(
        "    Reorder (B vs A) explicit       : {}",
        format_errors(report.reorder_explicit)
    );
    println!(
        "  directional central finite differences (eps={FINITE_DIFFERENCE_EPSILON:.0e}, \
         scale-relative tolerance {FINITE_DIFFERENCE_TOLERANCE:.0e}):"
    );
    for check in &report.fd_checks_a {
        println!(
            "    Graph A {:<15}: fd={:+.12}, analytic={:+.12}, |err|={:.3e}",
            check.label, check.finite_difference, check.analytic, check.abs_error
        );
    }
    for check in &report.fd_checks_b {
        println!(
            "    Graph B {:<15}: fd={:+.12}, analytic={:+.12}, |err|={:.3e}",
            check.label, check.finite_difference, check.analytic, check.abs_error
        );
    }
    println!(
        "    joint central-FD convergence order (1e-2 -> 1e-3): {:.4}",
        report.fd_joint_convergence_order
    );
    Ok(())
}

#[cfg(test)]
mod tests;
