//! Verify the tensor contractions of one MACE message-passing layer (with
//! placeholder coefficients) and its explicit reverse pass against tenferro
//! traced AD, an independent scalar reference, edge-order permutations, and
//! directional finite differences.

mod ef;
mod explicit;
mod fixture;
mod geometry;
mod interaction;
mod mp0b;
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
    let args: Vec<String> = args.into_iter().collect();
    if args.is_empty() {
        return Ok(Command::Run);
    }
    if args.len() == 1 {
        return match args[0].as_str() {
            "--help" | "-h" => Ok(Command::Help),
            "--ef-smoke" => Ok(Command::EfSmoke),
            "--ef-model" | "--frames" | "--dtype" => Err(format!(
                "expected --ef-model MODEL --frames FRAMES --dtype f32|f64\n{USAGE}"
            )
            .into()),
            other => Err(invalid_arg(other)),
        };
    }

    // Reject mixing standalone flags with any other arguments.
    if args
        .iter()
        .any(|a| matches!(a.as_str(), "--help" | "-h" | "--ef-smoke"))
    {
        let offending = args
            .iter()
            .find(|a| !matches!(a.as_str(), "--help" | "-h" | "--ef-smoke"))
            .map(String::as_str)
            .unwrap_or(args[1].as_str());
        return Err(invalid_arg(offending));
    }

    // Accept --ef-model MODEL, --frames FRAMES, --dtype f32|f64 in any order.
    let mut model: Option<PathBuf> = None;
    let mut frames: Option<PathBuf> = None;
    let mut dtype: Option<Dtype> = None;
    let mut iter = args.iter();
    while let Some(flag) = iter.next() {
        match flag.as_str() {
            "--ef-model" => {
                if model.is_some() {
                    return Err("duplicate --ef-model argument".into());
                }
                let val = iter
                    .next()
                    .filter(|v| !v.starts_with("--"))
                    .ok_or_else(|| {
                        format!(
                            "expected --ef-model MODEL --frames FRAMES --dtype f32|f64\n{USAGE}"
                        )
                    })?;
                model = Some(val.into());
            }
            "--frames" => {
                if frames.is_some() {
                    return Err("duplicate --frames argument".into());
                }
                let val = iter
                    .next()
                    .filter(|v| !v.starts_with("--"))
                    .ok_or_else(|| {
                        format!(
                            "expected --ef-model MODEL --frames FRAMES --dtype f32|f64\n{USAGE}"
                        )
                    })?;
                frames = Some(val.into());
            }
            "--dtype" => {
                if dtype.is_some() {
                    return Err("duplicate --dtype argument".into());
                }
                let val = iter.next().ok_or_else(|| {
                    format!("expected --ef-model MODEL --frames FRAMES --dtype f32|f64\n{USAGE}")
                })?;
                dtype = Some(match val.as_str() {
                    "f32" => Dtype::F32,
                    "f64" => Dtype::F64,
                    _ => return Err(format!("invalid dtype {val:?}; expected f32 or f64").into()),
                });
            }
            other => return Err(invalid_arg(other)),
        }
    }

    match (model, frames, dtype) {
        (Some(m), Some(f), Some(d)) => Ok(Command::EfModel(m, f, d)),
        _ => Err(
            format!("expected --ef-model MODEL --frames FRAMES --dtype f32|f64\n{USAGE}").into(),
        ),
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
