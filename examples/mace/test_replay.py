#!/usr/bin/env python3
"""Offline check of manifest -> converter -> binary replay for both the synthetic
mace-ef-example-v1 fixture and a full-dimension mace-mp0b-runtime-plan-v1 .e3rs bundle."""
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


def frame_sha256(positions, cell, species, pbc) -> str:
    h = hashlib.sha256(b"mace-frame-v1\0")
    h.update(bytes(int(flag) for flag in pbc))
    for vec in cell:
        h.update(struct.pack("<3d", *(0.0 if v == 0.0 else float(v) for v in vec)))
    h.update(struct.pack("<Q", len(positions)))
    h.update(struct.pack(f"<{len(species)}I", *species))
    for pos in positions:
        h.update(struct.pack("<3d", *(0.0 if v == 0.0 else float(v) for v in pos)))
    return h.hexdigest()


def run_cmd(*args, error=None):
    result = subprocess.run(args, capture_output=True, text=True)
    if error is not None:
        assert result.returncode != 0 and error in result.stderr, result
    else:
        assert result.returncode == 0, result
    return result.stdout


def check_synthetic(binary: str, converter: Path, root: Path):
    model = root / "model.json"
    frames = root / "frames.json"
    manifest = root / "manifest.toml"
    weights = {
        "embedding": ([2], [0.6, 0.9]),
        "selector": ([2], [0.8, 1.1]),
        "atomic_energy": ([2], [-0.12, -0.18]),
        "product": ([2, 3, 2], [0.7, 0.8, 0.2, 0.3, -0.05, 0.06] * 2),
        "radial": ([2, 3], [0.8, 0.1, 0.1, 0.6, 0.2, 0.2]),
        "angular": ([2], [0.35, 0.35]),
        "residual": ([], [0.25]),
        "readout": ([3], [0.4, 0.7, 0.3]),
        "pair": ([], [0.12]),
        "scale": ([], [1.2]),
        "shift": ([], [0.02]),
    }
    text = 'schema = "mace-ef-example-v1"\nnormalization = "density-plus-one"\nspecies = [8, 14]\n'
    for name, (shape, data) in weights.items():
        raw = struct.pack(f"<{len(data)}d", *data)
        (root / name).write_bytes(raw)
        text += (
            f'\n[[tensors]]\nname = "{name}"\npath = "{name}"\ndtype = "f64"\n'
            f'shape = {shape}\nsha256 = "{hashlib.sha256(raw).hexdigest()}"\n'
        )
    manifest.write_text(text)

    converted = run_cmd(sys.executable, converter, root)
    model.write_text(converted)
    (root / "embedding").write_bytes(bytes(16))
    run_cmd(sys.executable, converter, root, error="checksum mismatch")

    positions = [[0.0, 0.0, 0.0], [1.0, 0.5, 0.0], [0.0, 1.0, 1.0], [5.0, 9.0, 3.0]]
    cell = [[4.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 20.0]]
    species = [8, 14, 14, 8]
    pbc = [True, False, False]
    digest = frame_sha256(positions, cell, species, pbc)
    frame = dict(
        positions=positions,
        cell=cell,
        species=species,
        pbc=pbc,
        subset_sha256=digest,
        edges=[
            [0, 1, [0, 0, 0]],
            [1, 0, [0, 0, 0]],
            [0, 1, [-1, 0, 0]],
            [1, 0, [1, 0, 0]],
            [0, 2, [0, 0, 0]],
            [2, 0, [0, 0, 0]],
        ],
    )
    frames.write_text(json.dumps([frame, frame]))

    def local(dtype="f64", error=None):
        return run_cmd(binary, "--ef-model", model, "--frames", frames, "--dtype", dtype, error=error)

    assert "--ef-model" in run_cmd(binary, "--help")
    assert "ALL CHECKS PASSED" in run_cmd(binary)
    expected = json.loads(run_cmd(binary, "--ef-smoke"))
    for dtype, tol in [("f64", 1e-12), ("f32", 1e-6)]:
        results = list(map(json.loads, local(dtype).splitlines()))
        assert len(results) == 2
        for row in results:
            assert row["subset_sha256"] == digest == expected["subset_sha256"]
            assert abs(row["energy"] - expected["energy"]) < tol
            assert len(row["forces"]) == len(expected["forces"])
            assert all(
                abs(x - y) < tol for a, b in zip(row["forces"], expected["forces"]) for x, y in zip(a, b)
            )
    # Reordered CLI flags must work identically.
    reordered = run_cmd(binary, "--dtype", "f64", "--frames", frames, "--ef-model", model)
    assert len(reordered.splitlines()) == 2

    local("f16", error="invalid dtype")
    run_cmd(binary, "--ef-smoke", "--frames", frames, error="unknown argument")
    run_cmd(binary, "--ef-model", model, error="expected --ef-model")
    frames.write_text(json.dumps([dict(frame, subset_sha256="0" * 64)]))
    local(error="structure hash mismatch")
    bad_species = dict(frame, species=[99, 14, 14, 8])
    del bad_species["subset_sha256"]
    frames.write_text(json.dumps([bad_species]))
    local(error="unknown atomic number 99")
    model.write_text(converted.replace("density-plus-one", "other"))
    local(error="unknown normalization")
    invalid = json.loads(converted)
    invalid["parameters"]["embedding"] = []
    model.write_text(json.dumps(invalid))
    local(error="invalid embedding dimensions")


def _det_vals(n: int, seed: float, amp: float = 0.2) -> list[float]:
    return [math.sin((i + 1) * 0.13 + seed) * amp for i in range(n)]


def check_mp0b_export(binary: str, converter: Path, root: Path):
    """Build a full-production-dimension mace-mp0b-runtime-plan-v1 .e3rs export
    (89 species, 128 features, l_max=3, 10 Bessel, 64 MLP hidden, 16 readout1 hidden,
    6 Å cutoff, Agnesi, ZBL, 512/1280 conv_tp plans), convert it, and run f64 + f32 replay."""
    export_dir = root / "mp0b_export"
    out_dir = root / "mp0b_converted"
    tensors_dir = export_dir / "tensors"
    tensors_dir.mkdir(parents=True)

    E, F, H, R1 = 89, 128, 64, 16
    species = list(range(1, E + 1))
    type_names = [f"Z{z}" for z in species]

    # Build Layer 0 (512 instructions, 16 CG) and Layer 1 (1280 instructions, 86 CG) conv_tp plans.
    l0_ci, l0_cj, l0_ck, l0_cv = [], [], [], []
    l0_i1, l0_i2, l0_os, l0_co, l0_cl, l0_wo, l0_pw = [], [], [], [], [], [], []
    for l, dim in enumerate([1, 3, 5, 7]):
        off = len(l0_cv)
        for m in range(dim):
            l0_ci.append(0)
            l0_cj.append(m)
            l0_ck.append(m)
            l0_cv.append(1.0)
        for c in range(F):
            l0_i1.append(c)
            l0_i2.append(l)
            l0_os.append(l * F + c)
            l0_co.append(off)
            l0_cl.append(dim)
            l0_wo.append(l * F + c)
            l0_pw.append(math.sqrt(dim))

    l1_ci, l1_cj, l1_ck, l1_cv = [], [], [], []
    p_off, p_len = [], []
    block_counts = [1, 3, 3, 3, 11, 5, 11, 21, 7, 21]  # sums to 86
    in1_dims = [1, 3, 1, 3, 3, 1, 3, 3, 1, 3]
    in2_dims = [1, 3, 3, 1, 5, 5, 3, 7, 7, 5]
    out_dims = [1, 1, 3, 3, 3, 5, 5, 5, 7, 7]
    for b, cnt in enumerate(block_counts):
        p_off.append(len(l1_cv))
        p_len.append(cnt)
        for n in range(cnt):
            l1_ci.append(n % in1_dims[b])
            l1_cj.append(n % in2_dims[b])
            l1_ck.append(n % out_dims[b])
            l1_cv.append(0.25 if cnt > 7 else 1.0 / math.sqrt(in1_dims[b]))
    assert len(l1_cv) == 86
    path_meta = [(0, 0, 0), (1, 1, 0), (0, 1, 1), (1, 0, 1), (1, 2, 1),
                 (0, 2, 2), (1, 1, 2), (1, 3, 2), (0, 3, 3), (1, 2, 3)]
    l1_i1, l1_i2, l1_os, l1_co, l1_cl, l1_wo, l1_pw = [], [], [], [], [], [], []
    for b, (in1_blk, in2_l, out_l) in enumerate(path_meta):
        for c in range(F):
            l1_i1.append(in1_blk * F + c)
            l1_i2.append(in2_l)
            l1_os.append(b * F + c)
            l1_co.append(p_off[b])
            l1_cl.append(p_len[b])
            l1_wo.append(b * F + c)
            l1_pw.append(math.sqrt(2 * out_l + 1))

    tensors = {
        "node_embedding.linear.weight": ([E * F], _det_vals(E * F, 0.1)),
        "node_embedding.linear.output_mask": ([F], [1.0] * F),
        "atomic_energies_fn.atomic_energies": ([E], _det_vals(E, 0.2, 1.0)),
        "scale_shift.scale": ([], [1.1]),
        "scale_shift.shift": ([], [-0.05]),
        "radial_embedding.distance_transform.q": ([], [0.9183]),
        "radial_embedding.distance_transform.p": ([], [4.5791]),
        "radial_embedding.distance_transform.a": ([], [1.0805]),
        "pair_repulsion_fn.c": ([4], [0.1818, 0.5099, 0.2802, 0.02817]),
        "pair_repulsion_fn.a_exp": ([], [0.300]),
        "pair_repulsion_fn.a_prefactor": ([], [0.4543]),
        "interactions.0.linear_up.weight": ([F * F], _det_vals(F * F, 0.3)),
        "interactions.0.linear_up.output_mask": ([F], [1.0] * F),
        "interactions.0.conv_tp.output_mask": ([16 * F], [1.0] * (16 * F)),
        "interactions.0.conv_tp_weights.layer0.weight": ([10, H], _det_vals(10 * H, 0.4)),
        "interactions.0.conv_tp_weights.layer1.weight": ([H, H], _det_vals(H * H, 0.5)),
        "interactions.0.conv_tp_weights.layer2.weight": ([H, H], _det_vals(H * H, 0.6)),
        "interactions.0.conv_tp_weights.layer3.weight": ([H, 4 * F], _det_vals(H * 4 * F, 0.7)),
        "interactions.0.density_fn.layer0.weight": ([10, 1], _det_vals(10, 0.8)),
        "interactions.0.linear.weight": ([4 * F * F], _det_vals(4 * F * F, 0.9)),
        "interactions.0.linear.output_mask": ([16 * F], [1.0] * (16 * F)),
        "interactions.0.skip_tp.weight": ([4 * F * E * F], [0.01] * (4 * F * E * F)),
        "interactions.0.skip_tp.output_mask": ([16 * F], [1.0] * (16 * F)),
        "products.0.linear.weight": ([2 * F * F], _det_vals(2 * F * F, 1.1)),
        "products.0.linear.output_mask": ([4 * F], [1.0] * (4 * F)),
        "interactions.1.linear_up.weight": ([2 * F * F], _det_vals(2 * F * F, 1.2)),
        "interactions.1.linear_up.output_mask": ([4 * F], [1.0] * (4 * F)),
        "interactions.1.conv_tp.output_mask": ([40 * F], [1.0] * (40 * F)),
        "interactions.1.conv_tp_weights.layer0.weight": ([10, H], _det_vals(10 * H, 1.3)),
        "interactions.1.conv_tp_weights.layer1.weight": ([H, H], _det_vals(H * H, 1.4)),
        "interactions.1.conv_tp_weights.layer2.weight": ([H, H], _det_vals(H * H, 1.5)),
        "interactions.1.conv_tp_weights.layer3.weight": ([H, 10 * F], _det_vals(H * 10 * F, 1.6)),
        "interactions.1.density_fn.layer0.weight": ([10, 1], _det_vals(10, 1.7)),
        "interactions.1.linear.weight": ([10 * F * F], _det_vals(10 * F * F, 1.8)),
        "interactions.1.linear.output_mask": ([16 * F], [1.0] * (16 * F)),
        "interactions.1.skip_tp.weight": ([F * E * F], [0.01] * (F * E * F)),
        "interactions.1.skip_tp.output_mask": ([F], [1.0] * F),
        "products.1.linear.weight": ([F * F], _det_vals(F * F, 2.0)),
        "products.1.linear.output_mask": ([F], [1.0] * F),
        "readouts.0.linear.weight": ([F], _det_vals(F, 2.1)),
        "readouts.0.linear.output_mask": ([1], [1.0]),
        "readouts.1.linear_1.weight": ([F * R1], _det_vals(F * R1, 2.2)),
        "readouts.1.linear_1.output_mask": ([R1], [1.0] * R1),
        "readouts.1.linear_2.weight": ([R1], _det_vals(R1, 2.3)),
        "readouts.1.linear_2.output_mask": ([1], [1.0]),
    }

    for prefix, is_vec, seed in [
        ("products.0.symmetric_contractions.contractions.0", False, 3.1),
        ("products.0.symmetric_contractions.contractions.1", True, 3.4),
        ("products.1.symmetric_contractions.contractions.0", False, 3.7),
    ]:
        if not is_vec:
            u1 = [1.0] + [0.0] * 15
            u2 = [0.0] * 256
            u2[0] = 1.0
            u3 = [0.0] * 4096
            u3[0] = 0.5
            tensors[f"{prefix}.U_matrix_1"] = ([16, 1], u1)
            tensors[f"{prefix}.U_matrix_2"] = ([16, 16, 1], u2)
            tensors[f"{prefix}.U_matrix_3"] = ([16, 16, 16, 1], u3)
        else:
            u1 = [0.0] * (3 * 16)
            for m in range(3):
                u1[m * 16 + (1 + m)] = 1.0
            u2 = [0.0] * (3 * 256)
            for m in range(3):
                u2[m * 256 + (1 + m)] = 0.5
            u3 = [0.0] * (3 * 4096)
            for m in range(3):
                u3[m * 4096 + (1 + m)] = 0.25
            tensors[f"{prefix}.U_matrix_1"] = ([3, 16, 1], u1)
            tensors[f"{prefix}.U_matrix_2"] = ([3, 16, 16, 1], u2)
            tensors[f"{prefix}.U_matrix_3"] = ([3, 16, 16, 16, 1], u3)
        tensors[f"{prefix}.weights.0"] = ([E, 1, F], _det_vals(E * F, seed))
        tensors[f"{prefix}.weights.1"] = ([E, 1, F], _det_vals(E * F, seed + 0.1))
        tensors[f"{prefix}.weights_max"] = ([E, 1, F], _det_vals(E * F, seed + 0.2))

    def cblock(prefix, kind, num_eq=None):
        d = {
            "kind": kind,
            "u_tensors": [f"{prefix}.U_matrix_1", f"{prefix}.U_matrix_2", f"{prefix}.U_matrix_3"],
            "weight_tensors": [f"{prefix}.weights.0", f"{prefix}.weights.1", f"{prefix}.weights_max"],
        }
        if num_eq is not None:
            d["num_equivariance"] = num_eq
        return d

    model_json = {
        "schema_version": "mace-lite-model-v1",
        "name": "mace_mp0b_runtime",
        "type_names": type_names,
        "atomic_numbers": species,
        "cutoff": 6.0,
        "l_max": 3,
        "heads": ["Default"],
        "radial": {"type": "bessel", "num_bessel": 10, "polynomial_cutoff_p": 5, "r_max": 6.0, "distance_transform": "Agnesi"},
        "pair_repulsion": {"type": "zbl", "polynomial_cutoff_p": 5},
        "layers": [
            {
                "interaction": "RealAgnosticDensityInteractionBlock",
                "avg_num_neighbors_norm": 1.0,
                "product": {
                    "correlation": 3,
                    "symmetric_contraction": {
                        "irreps_in": "128x0e+128x1o+128x2e+128x3o",
                        "irreps_out": "128x0e+128x1o",
                        "num_elements": E,
                        "irrep_normalization": "component",
                        "path_normalization": "element",
                        "use_reduced_cg": False,
                        "contractions": [
                            cblock("products.0.symmetric_contractions.contractions.0", "scalar"),
                            cblock("products.0.symmetric_contractions.contractions.1", "vector", 3),
                        ],
                    },
                },
            },
            {
                "interaction": "RealAgnosticDensityResidualInteractionBlock",
                "avg_num_neighbors_norm": 1.0,
                "product": {
                    "correlation": 3,
                    "symmetric_contraction": {
                        "irreps_in": "128x0e+128x1o+128x2e+128x3o",
                        "irreps_out": "128x0e",
                        "num_elements": E,
                        "irrep_normalization": "component",
                        "path_normalization": "element",
                        "use_reduced_cg": False,
                        "contractions": [
                            cblock("products.1.symmetric_contractions.contractions.0", "scalar"),
                        ],
                    },
                },
            },
        ],
        "readouts": [{"kind": "linear"}, {"kind": "nonlinear"}],
        "mp0b_runtime_plan": {
            "schema_version": "mace-mp0b-runtime-plan-v1",
            "num_elements": E,
            "num_features": F,
            "l_max": 3,
            "sh_dim": 16,
            "num_bessel": 10,
            "hidden_row_len": 2048,
            "product0_row_len": 512,
            "product1_row_len": 128,
            "node_embedding": {"input_row_len": E, "in_features": E, "out_features": F, "path_weight": 1.0 / math.sqrt(E)},
            "layers": [
                {
                    "layer": 0, "interaction": "RealAgnosticDensityInteractionBlock",
                    "linear_up_input_dim": 128, "linear_up_output_dim": 128,
                    "conv_tp_weight_numel": 512, "conv_tp_output_dim": 2048,
                    "conv_tp_weight_mlp_hidden_dim": 64, "density_input_dim": 10, "density_output_dim": 1,
                    "linear_message_output_dim": 2048, "skip_output_dim": 2048, "skip_kind": "message_selector",
                    "product_output_dim": 512, "product_kind": "scalar_vector",
                },
                {
                    "layer": 1, "interaction": "RealAgnosticDensityResidualInteractionBlock",
                    "linear_up_input_dim": 512, "linear_up_output_dim": 512,
                    "conv_tp_weight_numel": 1280, "conv_tp_output_dim": 5120,
                    "conv_tp_weight_mlp_hidden_dim": 64, "density_input_dim": 10, "density_output_dim": 1,
                    "linear_message_output_dim": 2048, "skip_output_dim": 128, "skip_kind": "residual_add",
                    "product_output_dim": 128, "product_kind": "scalar",
                },
            ],
            "readouts": [
                {"layer": 0, "kind": "linear", "input_dim": 512},
                {"layer": 1, "kind": "nonlinear", "input_dim": 128},
            ],
        },
        "conv_tp_plans": [
            {
                "layer": 0, "irreps_in1": "128x0e", "irreps_in2": "1x0e+1x1o+1x2e+1x3o",
                "irreps_out": "128x0e+128x1o+128x2e+128x3o", "weight_numel": 512,
                "instruction_in1_segment": l0_i1, "instruction_in2_segment": l0_i2,
                "instruction_out_segment": l0_os, "instruction_cg_offset": l0_co,
                "instruction_cg_len": l0_cl, "instruction_weight_offset": l0_wo,
                "instruction_path_weight": l0_pw, "cg_i_m": l0_ci, "cg_j_m": l0_cj,
                "cg_k_m": l0_ck, "cg_value": l0_cv,
            },
            {
                "layer": 1, "irreps_in1": "128x0e+128x1o", "irreps_in2": "1x0e+1x1o+1x2e+1x3o",
                "irreps_out": "128x0e+128x0e+128x1o+128x1o+128x1o+128x2e+128x2e+128x2e+128x3o+128x3o",
                "weight_numel": 1280, "instruction_in1_segment": l1_i1, "instruction_in2_segment": l1_i2,
                "instruction_out_segment": l1_os, "instruction_cg_offset": l1_co,
                "instruction_cg_len": l1_cl, "instruction_weight_offset": l1_wo,
                "instruction_path_weight": l1_pw, "cg_i_m": l1_ci, "cg_j_m": l1_cj,
                "cg_k_m": l1_ck, "cg_value": l1_cv,
            },
        ],
        "state_dict_format": "manifest-f64-tensors-v1",
    }
    (export_dir / "model.json").write_text(json.dumps(model_json))

    manifest_lines = [
        'format_version = "0.1"',
        'architecture = "mace-lite-v1"',
        'dtype = "f64"',
        'length_unit = "angstrom"',
        'energy_unit = "eV"',
        'force_unit = "eV/angstrom"',
        "",
        "[species]",
        f"symbols = {json.dumps(type_names)}",
        "",
        "[geometry]",
        "cutoff = 6.0",
        'edge_vector = "R_j + shift - R_i"',
        "directed_edges = true",
        "",
        "[spherical_harmonics]",
        "l_max = 3",
        "normalize_input = true",
        'normalization = "component"',
        'reference_convention = "e3nn-0.4.4"',
        "",
        "[mace_lite]",
        'model = "model.json"',
    ]
    for idx, (name, (shape, data)) in enumerate(tensors.items()):
        raw = struct.pack(f"<{len(data)}d", *data)
        rel = f"tensors/t{idx:03d}.bin"
        (export_dir / rel).write_bytes(raw)
        sha = hashlib.sha256(raw).hexdigest()
        manifest_lines.extend([
            "",
            "[[tensors]]",
            f'name = "{name}"',
            'dtype = "f64"',
            f"shape = {shape}",
            'layout = "row-major"',
            f'path = "{rel}"',
            f'sha256 = "{sha}"',
        ])
    (export_dir / "manifest.toml").write_text("\n".join(manifest_lines) + "\n")

    # Convert .e3rs export -> replay metadata + flat weights.bin.
    run_cmd(sys.executable, converter, export_dir, "--out", out_dir)
    converted_model = out_dir / "model.json"
    assert converted_model.is_file() and (out_dir / "weights.bin").is_file()

    # Frame with no precomputed `edges` (Rust builds multi-image periodic neighbor list).
    positions = [[0.0, 0.0, 0.0], [1.4, 0.5, -0.2]]
    cell = [[5.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 20.0]]
    pbc = [True, False, False]
    atoms = [14, 8]
    digest = frame_sha256(positions, cell, atoms, pbc)
    frames = root / "mp0b_frames.json"
    frames.write_text(json.dumps([{"positions": positions, "cell": cell, "species": atoms, "pbc": pbc}]))

    row64 = json.loads(
        run_cmd(binary, "--ef-model", converted_model, "--frames", frames, "--dtype", "f64").strip()
    )
    row32 = json.loads(
        run_cmd(binary, "--ef-model", converted_model, "--frames", frames, "--dtype", "f32").strip()
    )
    assert row64["subset_sha256"] == digest == row32["subset_sha256"]
    assert math.isfinite(row64["energy"]) and math.isfinite(row32["energy"])
    assert abs(row64["energy"] - row32["energy"]) < 1e-3 * (1.0 + abs(row64["energy"]))
    for a, b in zip(row64["forces"], row32["forces"]):
        for x, y in zip(a, b):
            assert abs(x - y) < 1e-3 * (1.0 + abs(x))
    # Net force == 0.
    for k in range(3):
        assert abs(row64["forces"][0][k] + row64["forces"][1][k]) < 1e-10

    # Also verify direct .extxyz input with standard chemical symbols (even though model
    # type_names uses "Z1".."Z89") and non-default Properties column order (`charge:R:1` before `pos`).
    extxyz = root / "mp0b_frames.extxyz"
    extxyz.write_text(
        '2\nLattice="5.0 0.0 0.0 0.0 20.0 0.0 0.0 0.0 20.0" Properties=species:S:1:pos:R:3 pbc="T F F"\n'
        "Si 0.0 0.0 0.0\nO 1.4 0.5 -0.2\n"
    )
    row_xyz = json.loads(
        run_cmd(binary, "--ef-model", converted_model, "--frames", extxyz, "--dtype", "f64").strip()
    )
    assert row_xyz["subset_sha256"] == digest
    assert abs(row_xyz["energy"] - row64["energy"]) < 1e-14

    extxyz_charge = root / "mp0b_frames_charge.extxyz"
    extxyz_charge.write_text(
        '2\nLattice="5.0 0.0 0.0 0.0 20.0 0.0 0.0 0.0 20.0" Properties=species:S:1:charge:R:1:pos:R:3 pbc="T F F"\n'
        "Si 0.0 0.0 0.0 0.0\nO 0.0 1.4 0.5 -0.2\n"
    )
    row_charge = json.loads(
        run_cmd(binary, "--ef-model", converted_model, "--frames", extxyz_charge, "--dtype", "f64").strip()
    )
    assert row_charge["subset_sha256"] == digest
    assert abs(row_charge["energy"] - row64["energy"]) < 1e-14
    assert row_charge["forces"] == row_xyz["forces"]

    # Missing Lattice for periodic pbc="T T T" must be rejected.
    bad_pbc_xyz = root / "mp0b_missing_lattice.extxyz"
    bad_pbc_xyz.write_text('1\nProperties=species:S:1:pos:R:3 pbc="T T T"\nSi 0.0 0.0 0.0\n')
    run_cmd(
        binary,
        "--ef-model",
        converted_model,
        "--frames",
        bad_pbc_xyz,
        "--dtype",
        "f64",
        error="missing Lattice",
    )

    # Tampered tensor checksum caught by converter.
    (export_dir / "tensors/t000.bin").write_bytes(bytes(8))
    run_cmd(sys.executable, converter, export_dir, "--out", root / "mp0b_bad", error="invalid tensor byte length")


if __name__ == "__main__":
    converter_path = Path(__file__).with_name("convert_ef.py")
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        syn = root / "synthetic"
        syn.mkdir()
        check_synthetic(sys.argv[1], converter_path, syn)
        check_mp0b_export(sys.argv[1], converter_path, root)
    print("synthetic + production-dim mace-mp0b-runtime-plan-v1 converter, f32/f64 replay and invalid inputs: passed")
