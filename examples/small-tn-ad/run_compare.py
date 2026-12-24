"""Run each requested CPU arm in a fresh process on identical spin chains."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time

import numpy as np

from fixture import GRID, SMOKE, metadata, numpy_exact_oracle, write_fixtures

HERE = Path(__file__).resolve().parent
DEFAULT = "rust,pytorch_eager,pytorch_compile,julia_zygote_loops"
ARMS = DEFAULT.split(",") + ["julia_zygote_omeinsum", "julia_enzyme", "jax_jit"]
RUST = ("tenferro_traced", "tenferro_eager")
PHASES = ("trace_ns", "ad_ns", "compile_ns", "prepare_ns", "first_run_ns")


def complex_array(values, shape, field):
    a = np.asarray(values)
    if a.shape != (*shape, 2) or a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError(f"invalid {field}, expected finite pairs of shape {shape}")
    return a[..., 0] + 1j * a[..., 1]


def decode_first(first, shapes, route):
    energy = complex_array(first["energy"], (), f"{route} energy")
    norm = complex_array(first["norm"], (), f"{route} norm")
    if abs(energy.imag) >= 1e-14 or abs(norm - 1) >= 1e-12:
        raise ValueError(f"{route} violates Hermiticity or normalization, E={energy}, norm={norm}")
    if len(first["gradient"]) != len(shapes):
        raise ValueError(f"{route} incomplete gradient")
    gradient = [complex_array(g, (math.prod(s),), f"{route} gradient[{i}]")
                for i, (g, s) in enumerate(zip(first["gradient"], shapes))]
    return dict(energy=energy, norm=norm, gradient=gradient)


def compare(actual, ref, route):
    de = abs(actual["energy"] - ref["energy"])
    if not de <= 1e-12 * (1 + abs(ref["energy"])):
        raise ValueError(f"{route} energy error {de}")
    maximum = 0.
    for i, (x, y) in enumerate(zip(actual["gradient"], ref["gradient"])):
        error = np.abs(x - y)
        bad = np.flatnonzero(~(error <= 1e-11 * (1 + np.abs(y))))
        if bad.size:
            j = bad[0]
            raise ValueError(f"{route} gradient[{i}][{j}] error {error[j]}")
        maximum = max(maximum, float(error.max()))
    return float(de), maximum


def check_timing(row, route, repeats):
    stats = row["iter_ns"]
    samples = stats["samples"]
    cold = row["time_to_first_grad_ns"]
    if not isinstance(samples, list) or len(samples) != repeats or repeats <= 0:
        raise ValueError(f"{route} expected {repeats} samples")
    if any(type(t) is not int or t <= 0 for t in [cold, *samples]):
        raise ValueError(f"{route} invalid nanosecond duration")
    if (stats["min"], stats["median"], stats["max"]) != (
            min(samples), statistics.median(samples), max(samples)):
        raise ValueError(f"{route} inconsistent timing summary")
    if route == "tenferro_traced":
        for key in ("program_operations", "prepared_commands"):
            value = row.get(key)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{route} expected positive integer {key}, got {value!r}")
        phases = [row[key] for key in PHASES]
        if any(type(t) is not int or t < 0 for t in phases) or sum(phases) != cold:
            raise ValueError("traced phase sum mismatch")


def check_reports(reports, digest, meta, repeats):
    """Require every requested route and compare complex entries to Rust traced."""
    arms = meta["arms"]
    expected = metadata(meta["sites"], meta["chi"], meta["model"])
    if (len(reports) != len(arms) or len(set(arms)) != len(arms) or "rust" not in arms
            or any(arm not in ARMS for arm in arms) or meta["shapes"] != expected["shapes"]):
        raise ValueError("missing arm or invalid case")
    values = {}
    for report, arm in zip(reports, arms):
        if report.get("fixture_sha256") != digest or any(report.get(k) != v for k, v in expected.items()):
            raise ValueError(f"{arm} fixture or shape mismatch")
        if (report.get("warmup_iterations") != 1 or report.get("engine_threads") != 1
                or report.get("repeats") != repeats):
            raise ValueError(f"{arm} invalid execution protocol")
        rows = report["measurements"]
        if set(rows) != set(RUST if arm == "rust" else [arm]):
            raise ValueError(f"{arm} missing or unexpected route")
        for route, row in rows.items():
            check_timing(row, route, repeats)
            values[route] = decode_first(row["first"], expected["shapes"], route)
    ref = values["tenferro_traced"]
    errors = [compare(value, ref, name) for name, value in values.items()]
    return max(x for x, _ in errors), max(y for _, y in errors)


def reference_args(modes):
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--fixture-sha256", required=True)
    parser.add_argument("--repeats", type=int, default=11)
    if modes:
        parser.add_argument("--mode", required=True, choices=modes)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    return args


def measure_reference(args, meta, route, environment, build, to_numpy):
    """Python arms synchronize in step(). Convert and validate outside each timer."""
    def encode(result):
        e, n, gradients = result

        def pair(z):
            return [float(z.real), float(z.imag)]

        tensors = [to_numpy(g) for g in gradients]
        if [list(g.shape) for g in tensors] != meta["shapes"]:
            raise ValueError(f"{route} wrong gradient shapes")
        return dict(energy=pair(to_numpy(e).item()), norm=pair(to_numpy(n).item()),
                    gradient=[[pair(z) for z in g.ravel(order="F")] for g in tensors])

    until = time.perf_counter_ns() + 30_000_000
    while time.perf_counter_ns() < until:
        pass
    start = time.perf_counter_ns()
    step = build()
    result = step()
    cold = time.perf_counter_ns() - start
    first = encode(result)
    ref = decode_first(first, meta["shapes"], route)
    samples = []
    for i in range(args.repeats + 1):
        start = time.perf_counter_ns()
        result = step()
        elapsed = time.perf_counter_ns() - start
        if i:
            samples.append(elapsed)
        compare(decode_first(encode(result), meta["shapes"], route), ref, route)
    stats = dict(samples=samples, min=min(samples), median=statistics.median(samples),
                 max=max(samples))
    row = dict(first=first, iter_ns=stats, time_to_first_grad_ns=cold)
    environment.update(python=sys.version.split()[0], python_executable=sys.executable,
                       numpy=np.__version__, affinity=affinity())
    report = dict(**meta, fixture_sha256=args.fixture_sha256, engine_threads=1,
                  repeats=args.repeats, warmup_iterations=1, environment=environment,
                  measurements={route: row})
    print(json.dumps(report, allow_nan=False, separators=(",", ":")))


def affinity():
    return sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None


def rust_binary():
    output = subprocess.check_output(
        ["cargo", "build", "--locked", "--release", "-p", "small_tn_ad", "--message-format=json"],
        cwd=HERE, text=True)
    return next(item["executable"] for item in map(json.loads, output.splitlines())
                if item.get("executable") and item["target"]["name"] == "small_tn_ad")


def command(arm, binary):
    if arm == "rust":
        return [binary, "--json"]
    framework, mode = arm.split("_", 1)
    if framework == "julia":
        return ["julia", "--startup-file=no", "--threads=1", HERE / "julia_compare.jl", "--mode", mode]
    cmd = [sys.executable, "-B", HERE / f"{framework}_compare.py"]
    return cmd if arm == "jax_jit" else cmd + ["--mode", mode]


def tables(results):
    for label in ("time_to_first_grad_ms", "steady_iter_ms"):
        print(f"\n**{label}**\n")
        print("| Model | L | chi | " + " | ".join(results[0][1]) + " |")
        print("|:---|---:|---:|" + "---:|" * len(results[0][1]))
        for (length, chi, model), rows in results:
            times = [row["time_to_first_grad_ns"] if label.startswith("time")
                     else row["iter_ns"]["median"] for row in rows.values()]
            print(f"| {model} | {length} | {chi} | " + " | ".join(f"{t / 1e6:.6f}" for t in times) + " |")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", help="new directory for fixtures and JSON")
    parser.add_argument("--arms", default=DEFAULT, help="comma-separated, include rust: " + ",".join(ARMS))
    parser.add_argument("--allow-unpinned", action="store_true", help="allow unpinned diagnostics")
    parser.add_argument("--smoke", action="store_true", help="both models, one timed repeat by default")
    parser.add_argument("--repeats", type=int)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    arms = args.arms.split(",")
    if "rust" not in arms or len(set(arms)) != len(arms) or not set(arms) <= set(ARMS):
        parser.error("select unique supported arms including rust")
    cpus = affinity()
    pinned = cpus is not None and len(cpus) == 1
    if not pinned and not args.allow_unpinned:
        parser.error("pin to one CPU with taskset -c CPU or explicitly use --allow-unpinned")
    repeats = args.repeats if args.repeats is not None else (1 if args.smoke else 11)
    if repeats < 1:
        parser.error("repeats must be positive")
    cases = SMOKE if args.smoke else GRID
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               VECLIB_MAXIMUM_THREADS="1", RAYON_NUM_THREADS="1", JULIA_NUM_THREADS="1")
    binary = rust_binary()
    if args.directory is None:
        out = Path(tempfile.mkdtemp(prefix="small-tn-ad-"))
    else:
        out = args.directory.resolve()
        out.mkdir(parents=True)
    print(f"Diagnostic, {'pinned' if pinned else 'unpinned'}. Raw reports in {out}", flush=True)
    hashes = write_fixtures(out / "inputs", cases, args.seed)
    results = []
    for case in cases:
        length, chi, model = case
        name = f"{model}-L{length}-chi{chi}.bin"
        digest = hashes[name]
        path = out / "inputs" / name
        meta = dict(**metadata(*case), arms=arms)
        reports = []
        for arm in arms:
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError(f"fixture changed before {arm}")
            cmd = command(arm, binary) + ["--input", path, "--fixture-sha256", digest,
                                          "--repeats", str(repeats)]
            raw = subprocess.check_output(cmd, env=env)
            (out / f"{path.stem}-{arm}.json").write_bytes(raw)
            reports.append(json.loads(raw))
        de, dg = check_reports(reports, digest, meta, repeats)
        rows = {r: v for report in reports for r, v in report["measurements"].items()}
        print(f"{path.stem} vs traced, max |ΔE| {de:.3e}, max |Δg| {dg:.3e}")
        if meta["sites"] <= 8:
            oracle = numpy_exact_oracle(path.read_bytes())
            for name, row in rows.items():
                value = decode_first(row["first"], meta["shapes"], name)
                de, dg = compare(value, oracle, name)
                dn = abs(value["norm"] - oracle["norm"])
                if name in RUST and max(de, dg, dn) >= 1e-13:
                    raise ValueError(f"{name} dense oracle mismatch {de}, {dg}, {dn}")
                print(f"  {name} vs NumPy ED, |ΔE| {de:.3e}, max |Δg| {dg:.3e}, |ΔN| {dn:.3e}")
        results.append((case, rows))
    tables(results)


if __name__ == "__main__":
    main()
