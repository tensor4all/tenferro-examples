//! Time one complex Rayleigh quotient and all site gradients on a serial CPU.
//! See --help for the short checks, scaling grid and shared fixture modes.

mod bench;
mod graph;
mod model;
mod verify;

use bench::{benchmark, table};
use model::{Fixture, Model};
use std::{env, path::PathBuf};
use verify::{adam_check, finite_difference, SEED};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const USAGE: &str = "small_tn_ad --quick
small_tn_ad --sweep [--repeats R]
small_tn_ad [--sites L] [--chi CHI] [--model heisenberg|complex-dm] [--seed K]
            [--write-fixture NEW_PATH] [--repeats R] [--steps S] [--json]
small_tn_ad --input PATH --fixture-sha256 HEX [--repeats R] [--steps S] [--json]
Defaults: L=6, chi=4, heisenberg, seed=42, repeats=11, steps=0.";

fn main() -> Result<()> {
    let mut args = env::args().skip(1);
    let (mut quick, mut sweep, mut json) = (false, false, false);
    let (mut sites, mut chi, mut model, mut seed) = (6, 4, Model::Heisenberg, SEED);
    let (mut repeats, mut steps) = (11, 0);
    let (mut input, mut output, mut digest) = (None, None, None);
    let mut generated = false;
    let mut seen = std::collections::HashSet::new();
    while let Some(arg) = args.next() {
        if !seen.insert(arg.clone()) {
            return Err(format!("duplicate option {arg}").into());
        }
        let mut value = || {
            args.next()
                .ok_or_else(|| format!("expected value for {arg}"))
        };
        generated |= matches!(
            arg.as_str(),
            "--sites" | "--chi" | "--model" | "--seed" | "--write-fixture"
        );
        match arg.as_str() {
            "--help" | "-h" => {
                println!("{USAGE}");
                return Ok(());
            }
            "--quick" => quick = true,
            "--sweep" => sweep = true,
            "--json" => json = true,
            "--sites" => sites = value()?.parse()?,
            "--chi" => chi = value()?.parse()?,
            "--model" => {
                model = match value()?.as_str() {
                    "heisenberg" => Model::Heisenberg,
                    "complex-dm" => Model::ComplexDm,
                    other => return Err(format!("unknown model {other}").into()),
                }
            }
            "--seed" => seed = value()?.parse()?,
            "--repeats" => repeats = value()?.parse()?,
            "--steps" => steps = value()?.parse()?,
            "--input" => input = Some(PathBuf::from(value()?)),
            "--fixture-sha256" => digest = Some(value()?.to_ascii_lowercase()),
            "--write-fixture" => output = Some(PathBuf::from(value()?)),
            _ => return Err(format!("unknown option {arg}\n{USAGE}").into()),
        }
    }
    if repeats == 0 || input.is_some() != digest.is_some() || (generated && input.is_some()) {
        return Err(format!("invalid fixture options or zero repeats\n{USAGE}").into());
    }
    if quick || sweep {
        if (quick && seen.len() != 1)
            || generated
            || input.is_some()
            || json
            || seen.contains("--steps")
        {
            return Err(format!("invalid scaling options\n{USAGE}").into());
        }
        let (lengths, bonds): (&[usize], &[usize]) = if quick {
            verify::algebraic_checks(false)?;
            println!();
            for preset in Model::ALL {
                finite_difference(preset)?;
            }
            verify::missing_conj_check()?;
            adam_check(30)?;
            repeats = 3;
            (&[4, 8, 12], &[4])
        } else {
            (&[4, 8, 12, 16, 20], &[2, 4, 8])
        };
        let mut rows = Vec::new();
        for &len in lengths {
            for &bond in bonds {
                let f = Fixture::new(len, bond, model, seed)?;
                rows.push(benchmark(f, None, repeats, 0)?);
            }
        }
        // Optionally retain the raw ns samples alongside the Markdown tables.
        if let Some(path) = env::var_os("SMALL_TN_AD_REPORT") {
            use std::io::{BufWriter, Write};
            let mut output = BufWriter::new(std::fs::File::create_new(path)?);
            serde_json::to_writer(&mut output, &rows)?;
            output.flush()?;
        }
        println!();
        table(&rows);
        return Ok(());
    }
    let fixture = match (&input, &digest) {
        (Some(path), Some(hash)) => Fixture::read(path, hash)?,
        (None, None) => Fixture::new(sites, chi, model, seed)?,
        _ => return Err("input requires a SHA-256 digest".into()),
    };
    if let Some(path) = output {
        digest = Some(fixture.write(&path)?);
    }
    let report = benchmark(fixture, digest, repeats, steps)?;
    if json {
        serde_json::to_writer(std::io::stdout().lock(), &report)?;
        println!();
    } else {
        table(&[report]);
    }
    Ok(())
}

#[cfg(test)]
mod tests;
