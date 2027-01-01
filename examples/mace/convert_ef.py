#!/usr/bin/env python3
"""Validate a local MACE EF export (mace-mp0b-runtime-plan-v1 or mace-ef-example-v1)
and emit replay metadata + flat weights.

Supplies only validated metadata, constants, and flat weight arrays — never computed
messages, distances, derivatives, or forces.
"""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import struct
import sys
import tomllib


def _safe_rel_file(folder: Path, rel_str: str, label: str) -> Path:
    rel = Path(rel_str)
    if rel.is_absolute():
        raise ValueError(f"{label}: absolute path {rel_str!r} is forbidden")
    path = (folder / rel).resolve(strict=True)
    if not path.is_relative_to(folder) or not path.is_file():
        raise ValueError(f"{label}: path {rel_str!r} escapes export directory or is not a file")
    return path


def _validate_and_read_tensor(folder: Path, entry: dict) -> tuple[str, list[int], str, bytes]:
    name = entry["name"]
    shape = entry["shape"]
    if not isinstance(shape, list) or any(type(d) is not int or d < 0 for d in shape):
        raise ValueError(f"{name}: invalid shape {shape!r}")
    dtype = entry["dtype"]
    code = {"f32": "f", "f64": "d"}.get(dtype)
    if code is None:
        raise ValueError(f"{name}: unknown dtype {dtype!r}")
    layout_str = entry.get("layout", "row-major")
    if layout_str != "row-major":
        raise ValueError(f"{name}: unsupported layout {layout_str!r}")
    path = _safe_rel_file(folder, entry["path"], name)
    layout = struct.Struct(f"<{math.prod(shape)}{code}")
    if path.stat().st_size != layout.size:
        raise ValueError(
            f"{name}: invalid tensor byte length {path.stat().st_size} != expected {layout.size}"
        )
    raw = path.read_bytes()
    actual_sha = hashlib.sha256(raw).hexdigest()
    expected_sha = entry.get("sha256")
    if not expected_sha or actual_sha != expected_sha.lower():
        raise ValueError(f"{name}: checksum mismatch")
    values = layout.unpack(raw)
    if not all(map(math.isfinite, values)):
        raise ValueError(f"{name}: nonfinite tensor value")
    return name, shape, dtype, raw


def convert_example(folder: Path, manifest: dict) -> dict:
    if manifest["normalization"] != "density-plus-one":
        raise ValueError("unknown normalization")
    species = manifest["species"]
    if (
        not species
        or any(type(z) is not int or not 0 < z <= 0xFFFFFFFF for z in species)
        or len(set(species)) != len(species)
    ):
        raise ValueError("invalid species map")
    n = len(species)
    shapes = dict(
        embedding=[n],
        selector=[n],
        atomic_energy=[n],
        product=[2, 3, n],
        radial=[2, 3],
        angular=[2],
        residual=[],
        readout=[3],
        pair=[],
        scale=[],
        shift=[],
    )
    weights = {"species": species}
    for tensor in manifest["tensors"]:
        name, shape, dtype, raw = _validate_and_read_tensor(folder, tensor)
        if name not in shapes or name in weights:
            raise ValueError(f"unexpected or duplicate tensor {name}")
        if shape != shapes[name]:
            raise ValueError(f"invalid {name} dimensions: expected {shapes[name]}, got {shape}")
        code = "f" if dtype == "f32" else "d"
        values = struct.unpack(f"<{math.prod(shape)}{code}", raw)
        if name == "radial" and min(values[2], values[5]) < 0:
            raise ValueError("negative density coefficient")
        entries = iter(values)

        def reshape(extents):
            if not extents:
                return next(entries)
            if len(extents) == 1:
                return list(itertools.islice(entries, extents[0]))
            return [reshape(extents[1:]) for _ in range(extents[0])]

        weights[name] = reshape(shape)
    if missing := shapes.keys() - weights.keys():
        raise ValueError(f"missing tensors: {', '.join(sorted(missing))}")
    return dict(
        schema=manifest["schema"],
        normalization=manifest["normalization"],
        parameters=weights,
    )


def _extract_contraction_blocks(layer_spec: dict, layer_idx: int) -> list[dict]:
    sc = layer_spec["product"]["symmetric_contraction"]
    if sc.get("irrep_normalization") != "component":
        raise ValueError(f"layer {layer_idx}: irrep_normalization must be 'component'")
    if sc.get("path_normalization") != "element":
        raise ValueError(f"layer {layer_idx}: path_normalization must be 'element'")
    if sc.get("use_reduced_cg", False):
        raise ValueError(f"layer {layer_idx}: use_reduced_cg must be false")
    contractions = sc.get("contractions") or []
    if not contractions:
        return [
            {
                "kind": "scalar",
                "outputs": 1,
                "u_tensors": list(sc["u_tensors"]),
                "weight_tensors": list(sc["weight_tensors"]),
            }
        ]
    blocks = []
    for c in contractions:
        kind = c["kind"]
        if kind == "scalar":
            outputs = 1
        elif kind == "vector":
            outputs = int(c.get("num_equivariance", 3))
        else:
            raise ValueError(f"layer {layer_idx}: unsupported contraction kind {kind!r}")
        blocks.append(
            {
                "kind": kind,
                "outputs": outputs,
                "u_tensors": list(c["u_tensors"]),
                "weight_tensors": list(c["weight_tensors"]),
            }
        )
    return blocks


def convert_mp0b(folder: Path, manifest: dict, out_dir: Path) -> Path:
    if manifest.get("architecture") != "mace-lite-v1":
        raise ValueError(f"unsupported architecture {manifest.get('architecture')!r}")
    if manifest.get("length_unit") != "angstrom" or manifest.get("energy_unit") != "eV":
        raise ValueError("unsupported physical units; expected angstrom and eV")
    geom = manifest["geometry"]
    if geom.get("edge_vector") not in ("R_j + shift - R_i", "dst_minus_src") or not geom.get(
        "directed_edges", False
    ):
        raise ValueError(
            "geometry must declare edge_vector='R_j + shift - R_i' (or 'dst_minus_src') and directed_edges=true"
        )
    sh = manifest["spherical_harmonics"]
    if (
        sh.get("l_max") != 3
        or not sh.get("normalize_input", False)
        or sh.get("normalization") != "component"
    ):
        raise ValueError("spherical_harmonics must be l_max=3, normalize_input=true, component")

    model_rel = manifest["mace_lite"]["model"]
    model_path = _safe_rel_file(folder, model_rel, "mace_lite.model")
    model_spec = json.loads(model_path.read_text())
    if model_spec.get("schema_version") != "mace-lite-model-v1":
        raise ValueError(f"unsupported model schema_version {model_spec.get('schema_version')!r}")
    plan = model_spec.get("mp0b_runtime_plan")
    if not isinstance(plan, dict) or plan.get("schema_version") != "mace-mp0b-runtime-plan-v1":
        raise ValueError("missing or unsupported mp0b_runtime_plan (expected mace-mp0b-runtime-plan-v1)")

    cutoff = float(model_spec["cutoff"])
    if abs(cutoff - float(geom["cutoff"])) > 1e-12:
        raise ValueError("manifest geometry.cutoff and model.json cutoff disagree")
    radial = model_spec["radial"]
    if radial.get("type") != "bessel":
        raise ValueError(f"unsupported radial type {radial.get('type')!r}")
    if abs(float(radial["r_max"]) - cutoff) > 1e-12:
        raise ValueError("radial.r_max must match cutoff")

    atomic_numbers = model_spec["atomic_numbers"]
    if (
        not atomic_numbers
        or any(type(z) is not int or not 0 < z <= 0xFFFFFFFF for z in atomic_numbers)
        or len(set(atomic_numbers)) != len(atomic_numbers)
    ):
        raise ValueError("invalid atomic_numbers species map")
    type_names = model_spec["type_names"]
    if len(type_names) != len(atomic_numbers):
        raise ValueError("type_names length mismatch")

    layers = model_spec["layers"]
    if len(layers) != 2:
        raise ValueError(f"expected 2 layers, got {len(layers)}")
    product0_blocks = _extract_contraction_blocks(layers[0], 0)
    product1_blocks = _extract_contraction_blocks(layers[1], 1)

    # Validate every tensor file, checksum, shape, and finiteness; pack flat f64 weights.bin.
    out_dir.mkdir(parents=True, exist_ok=True)
    weights_buf = bytearray()
    tensor_entries = []
    seen = set()
    for entry in manifest["tensors"]:
        name, shape, dtype, raw = _validate_and_read_tensor(folder, entry)
        if name in seen:
            raise ValueError(f"duplicate tensor {name}")
        seen.add(name)
        if dtype == "f32":
            vals = struct.unpack(f"<{math.prod(shape)}f", raw)
            raw_f64 = struct.pack(f"<{len(vals)}d", *vals)
        else:
            raw_f64 = raw
        offset = len(weights_buf)
        weights_buf.extend(raw_f64)
        tensor_entries.append(
            {
                "name": name,
                "shape": shape,
                "dtype": "f64",
                "byte_offset": offset,
                "byte_len": len(raw_f64),
                "sha256": hashlib.sha256(raw_f64).hexdigest(),
            }
        )

    weights_path = out_dir / "weights.bin"
    weights_path.write_bytes(weights_buf)
    weights_sha = hashlib.sha256(weights_buf).hexdigest()

    # Infer readout1 hidden dim from readouts.1.linear_2.weight shape.
    tensor_shapes = {t["name"]: t["shape"] for t in tensor_entries}
    if "readouts.1.linear_2.weight" not in tensor_shapes:
        raise ValueError("missing readouts.1.linear_2.weight tensor")
    readout1_hidden = tensor_shapes["readouts.1.linear_2.weight"][0]

    strict_production = (
        len(atomic_numbers) == 89
        and int(plan["num_features"]) == 128
        and int(plan["num_bessel"]) == 10
        and abs(cutoff - 6.0) <= 1e-12
    )
    replay_meta = {
        "schema": "mace-mp0b-runtime-plan-v1",
        "strict_production": strict_production,
        "atomic_numbers": atomic_numbers,
        "type_names": type_names,
        "cutoff": cutoff,
        "l_max": int(plan["l_max"]),
        "num_bessel": int(plan["num_bessel"]),
        "polynomial_cutoff_p": int(radial["polynomial_cutoff_p"]),
        "distance_transform": radial.get("distance_transform") or "None",
        "pair_repulsion": model_spec.get("pair_repulsion"),
        "num_features": int(plan["num_features"]),
        "mlp_hidden": int(plan["layers"][0]["conv_tp_weight_mlp_hidden_dim"]),
        "readout1_hidden": int(readout1_hidden),
        "sh_normalization": sh["normalization"],
        "conv_tp_plans": model_spec["conv_tp_plans"],
        "product0_blocks": product0_blocks,
        "product1_blocks": product1_blocks,
        "weights_file": "weights.bin",
        "weights_sha256": weights_sha,
        "tensors": tensor_entries,
    }
    meta_path = out_dir / "model.json"
    meta_path.write_text(json.dumps(replay_meta, allow_nan=False, indent=2) + "\n")
    return meta_path


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        description="Validate a local MACE EF export and emit replay metadata and flat weights."
    )
    parser.add_argument("export_dir", type=Path, help="Path to local export directory with manifest.toml")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output directory for mace-mp0b-runtime-plan-v1 model.json + weights.bin",
    )
    args = parser.parse_args(argv)
    try:
        folder = args.export_dir.resolve(strict=True)
        manifest = tomllib.loads((folder / "manifest.toml").read_text())
        if manifest.get("schema") == "mace-ef-example-v1":
            result = convert_example(folder, manifest)
            text = json.dumps(result, allow_nan=False)
            if args.out is not None:
                args.out.mkdir(parents=True, exist_ok=True)
                (args.out / "model.json").write_text(text + "\n")
            else:
                print(text)
            return 0
        if manifest.get("architecture") == "mace-lite-v1":
            if args.out is None:
                raise ValueError(
                    "mace-mp0b-runtime-plan-v1 export requires --out OUT_DIR to emit model.json and weights.bin"
                )
            meta_path = convert_mp0b(folder, manifest, args.out)
            print(meta_path)
            return 0
        raise ValueError(
            "unsupported manifest: expected architecture='mace-lite-v1' (mace-mp0b-runtime-plan-v1) "
            "or schema='mace-ef-example-v1'"
        )
    except (OSError, ValueError, KeyError, TypeError, struct.error, json.JSONDecodeError) as error:
        print(f"{args.export_dir}: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
