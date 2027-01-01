#!/usr/bin/env python3
"""Offline check of the manifest -> JSON -> binary path; no model assets."""
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


def check(binary, root):
    converter = Path(__file__).with_name("convert_ef.py")
    model = root / "model.json"
    frames = root / "frames.json"
    manifest = root / "manifest.toml"
    weights = {
        "embedding": ([2], [0.6, 0.9]), "selector": ([2], [0.8, 1.1]),
        "atomic_energy": ([2], [-0.12, -0.18]),
        "product": ([2, 3, 2], [0.7, 0.8, 0.2, 0.3, -0.05, 0.06] * 2),
        "radial": ([2, 3], [0.8, 0.1, 0.1, 0.6, 0.2, 0.2]), "angular": ([2], [0.35, 0.35]),
        "residual": ([], [0.25]), "readout": ([3], [0.4, 0.7, 0.3]),
        "pair": ([], [0.12]), "scale": ([], [1.2]), "shift": ([], [0.02]),
    }
    text = 'schema = "mace-ef-example-v1"\nnormalization = "density-plus-one"\nspecies = [8, 14]\n'
    for name, (shape, data) in weights.items():
        raw = struct.pack(f"<{len(data)}d", *data)
        (root / name).write_bytes(raw)
        text += f'\n[[tensors]]\nname = "{name}"\npath = "{name}"\ndtype = "f64"\nshape = {shape}\nsha256 = "{hashlib.sha256(raw).hexdigest()}"\n'
    manifest.write_text(text)

    def run(*args, error=None):
        result = subprocess.run(args, capture_output=True, text=True)
        if error is not None:
            assert result.returncode != 0 and error in result.stderr, result
        else:
            result.check_returncode()
        return result.stdout

    converted = run(sys.executable, converter, root)
    model.write_text(converted)
    (root / "embedding").write_bytes(bytes(16))
    run(sys.executable, converter, root, error="checksum mismatch")
    positions = [[0.0, 0.0, 0.0], [1.0, 0.5, 0.0], [0.0, 1.0, 1.0], [5.0, 9.0, 3.0]]
    cell = [[4.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 20.0]]
    species = [8, 14, 14, 8]
    pbc = [True, False, False]
    h = hashlib.sha256(b"mace-frame-v1\0")
    h.update(bytes(int(flag) for flag in pbc))
    for vec in cell:
        h.update(struct.pack("<3d", *(0.0 if v == 0.0 else v for v in vec)))
    h.update(struct.pack("<Q", len(positions)))
    h.update(struct.pack(f"<{len(species)}I", *species))
    for pos in positions:
        h.update(struct.pack("<3d", *(0.0 if v == 0.0 else v for v in pos)))
    digest = h.hexdigest()
    frame = dict(positions=positions, cell=cell, species=species, pbc=pbc, subset_sha256=digest, edges=[
        [0, 1, [0, 0, 0]], [1, 0, [0, 0, 0]], [0, 1, [-1, 0, 0]], [1, 0, [1, 0, 0]],
        [0, 2, [0, 0, 0]], [2, 0, [0, 0, 0]],
    ])
    frames.write_text(json.dumps([frame, frame]))

    def local(dtype="f64", error=None):
        return run(binary, "--ef-model", model, "--frames", frames, "--dtype", dtype, error=error)

    assert "--ef-model" in run(binary, "--help")
    assert "ALL CHECKS PASSED" in run(binary)
    expected = json.loads(run(binary, "--ef-smoke"))
    for dtype, tol in [("f64", 1e-12), ("f32", 1e-6)]:
        results = list(map(json.loads, local(dtype).splitlines()))
        assert len(results) == 2
        for row in results:
            assert row["subset_sha256"] == digest == expected["subset_sha256"]
            assert abs(row["energy"] - expected["energy"]) < tol
            assert len(row["forces"]) == len(expected["forces"])
            assert all(abs(x-y) < tol for a,b in zip(row["forces"], expected["forces"]) for x,y in zip(a,b))
    local("f16", error="invalid dtype")
    run(binary, "--ef-smoke", "--frames", frames, error="unknown argument")
    run(binary, "--ef-model", model, error="expected --ef-model")
    frame_bad_hash = dict(frame, subset_sha256="0" * 64)
    frames.write_text(json.dumps([frame_bad_hash]))
    local(error="structure hash mismatch")
    frame_bad_species = dict(frame, species=[99, 14, 14, 8])
    del frame_bad_species["subset_sha256"]
    frames.write_text(json.dumps([frame_bad_species]))
    local(error="unknown atomic number 99")
    model.write_text(converted.replace("density-plus-one", "other"))
    local(error="unknown normalization")
    invalid = json.loads(converted)
    invalid["parameters"]["embedding"] = []
    model.write_text(json.dumps(invalid))
    local(error="invalid embedding dimensions")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        check(sys.argv[1], Path(directory))
    print("synthetic export, converter, f32/f64 replay and invalid inputs: passed")
