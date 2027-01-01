//! Verify the tensor contractions of one MACE message-passing layer (with
//! placeholder coefficients) and its explicit reverse pass against tenferro
//! traced AD, an independent scalar reference, edge-order permutations, and
//! directional finite differences.

mod ef;
mod explicit;
mod fixture;
mod geometry;
mod interaction;
mod product;
mod radial;
mod replay;
mod traced_ad;
mod verify;

use replay::Dtype;
use std::{env, io, path::PathBuf};

use fixture::{
    EDGES, FINITE_DIFFERENCE_EPSILON, FINITE_DIFFERENCE_TOLERANCE, H_SEGMENTS, LANES, NODES, PATHS,
    TOLERANCE, W_SEGMENTS, X_SEGMENTS, Y_SEGMENTS,
};
use verify::{canonical_samples, verify_all, MaxErrors};

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const USAGE: &str =
    "Usage: mace [--help | --ef-smoke | --ef-model MODEL --frames FRAMES --dtype f32|f64]
Runs the CPU verification of the tensor contractions of one MACE
message-passing layer (with placeholder coefficients) and its explicit reverse
pass against tenferro traced AD, scalar reference, edge reordering, and
directional finite differences.
Use --ef-smoke for the offline two-interaction energy and force fixture.";

#[derive(Debug, PartialEq, Eq)]
enum Command {
    Run,
    Help,
    EfSmoke,
    EfModel(PathBuf, PathBuf, Dtype),
}

fn parse_args<I>(args: I) -> Result<Command>
where
    I: IntoIterator<Item = String>,
{
    let mut iter = args.into_iter();
    match iter.next().as_deref() {
        None => Ok(Command::Run),
        Some("--help" | "-h") => match iter.next() {
            None => Ok(Command::Help),
            Some(extra) => Err(invalid_arg(&extra)),
        },
        Some("--ef-smoke") => match iter.next() {
            None => Ok(Command::EfSmoke),
            Some(extra) => Err(invalid_arg(&extra)),
        },
        Some("--ef-model") => {
            let rest: Vec<_> = iter.collect();
            match rest.as_slice() {
                [model, frames_flag, frames, dtype_flag, dtype]
                    if frames_flag == "--frames"
                        && dtype_flag == "--dtype"
                        && !model.starts_with("--")
                        && !frames.starts_with("--") =>
                {
                    let dtype = match dtype.as_str() {
                        "f32" => Dtype::F32,
                        "f64" => Dtype::F64,
                        _ => {
                            return Err(
                                format!("invalid dtype {dtype:?}; expected f32 or f64").into()
                            )
                        }
                    };
                    Ok(Command::EfModel(model.into(), frames.into(), dtype))
                }
                _ => Err(format!(
                    "expected --ef-model MODEL --frames FRAMES --dtype f32|f64\n{USAGE}"
                )
                .into()),
            }
        }
        Some(other) => Err(invalid_arg(other)),
    }
}

fn invalid_arg(arg: &str) -> Box<dyn std::error::Error> {
    Box::new(io::Error::new(
        io::ErrorKind::InvalidInput,
        format!("unknown argument '{arg}'\n{USAGE}"),
    ))
}

fn format_errors(errors: MaxErrors) -> String {
    format!(
        "h={:.3e}, loss={:.3e}, grad_x={:.3e}, grad_Y={:.3e}, grad_W={:.3e}",
        errors.h, errors.loss, errors.grad_x, errors.grad_y, errors.grad_w
    )
}

fn print_edge_groups(header: &str, groups: &[Vec<usize>], multi_tag: &str) {
    println!("  {header}:");
    for (node, edges) in groups.iter().enumerate() {
        let note = if edges.len() > 1 { multi_tag } else { "" };
        println!("    atom {node}: edges {edges:?}{note}");
    }
}

fn main() -> Result<()> {
    match parse_args(env::args().skip(1))? {
        Command::Help => {
            println!("{USAGE}");
            return Ok(());
        }
        Command::EfSmoke => return ef::smoke(),
        Command::EfModel(model, frames, dtype) => return replay::run(&model, &frames, dtype),
        Command::Run => {}
    }

    let report = verify_all()?;

    println!("MACE message-passing contractions verification: ALL CHECKS PASSED");
    println!(
        "  fixture: nodes={NODES}, edges={EDGES}, paths={}, lanes={LANES}, \
         segments=(x:{X_SEGMENTS}, Y:{Y_SEGMENTS}, W:{W_SEGMENTS}, h:{H_SEGMENTS})",
        PATHS.len()
    );
    println!(
        "  traced AD program: {} operations, {} prepared CPU commands (reused across Graph A & B)",
        report.program_operations, report.prepared_commands
    );
    print_edge_groups(
        "sender edge lists (repeated senders sum in grad_x)",
        &report.sender_edges,
        " [shared sender]",
    );
    print_edge_groups(
        "receiver edge lists (repeated receivers sum in h)",
        &report.receiver_edges,
        " [multi-edge receiver]",
    );
    println!("  canonical expected sample values:");
    for (label, actual, _) in canonical_samples(&report.canonical_reference) {
        println!("    {label:<29} = {actual:.12}");
    }
    println!("  max absolute errors (scale-relative tolerance {TOLERANCE:.0e}):");
    for &(label, errors) in &report.comparisons {
        println!("    {label} : {}", format_errors(errors));
    }
    println!(
        "  directional central finite differences (eps={FINITE_DIFFERENCE_EPSILON:.0e}, \
         scale-relative tolerance {FINITE_DIFFERENCE_TOLERANCE:.0e}):"
    );
    for (graph_label, checks) in [
        ("Graph A", &report.fd_checks_a),
        ("Graph B", &report.fd_checks_b),
    ] {
        for check in checks {
            println!(
                "    {graph_label} {:<15}: fd={:+.12}, analytic={:+.12}, |err|={:.3e}",
                check.label, check.finite_difference, check.analytic, check.abs_error
            );
        }
    }
    println!(
        "    joint central-FD convergence order (1e-2 -> 1e-3): {:.4}",
        report.fd_joint_convergence_order
    );
    Ok(())
}

#[cfg(test)]
mod tests;
