#!/usr/bin/env python3
"""Validate a local example replay export and emit flat JSON weight arrays."""
import hashlib
import itertools
import json
import math
from pathlib import Path
import struct
import sys
import tomllib


def convert(folder):
    folder = folder.resolve(strict=True)
    manifest = tomllib.loads((folder / "manifest.toml").read_text())
    if manifest["schema"] != "mace-ef-example-v1":
        raise ValueError("unsupported schema (this converter does not lower MP-0b3)")
    if manifest["normalization"] != "density-plus-one":
        raise ValueError("unknown normalization")
    species = manifest["species"]
    if not species or any(type(z) is not int or not 0 < z <= 0xffffffff for z in species) or len(set(species)) != len(species):
        raise ValueError("invalid species map")
    n = len(species)
    shapes = dict(embedding=[n], selector=[n], atomic_energy=[n], product=[2, 3, n],
                  radial=[2, 3], angular=[2], residual=[], readout=[3], pair=[], scale=[], shift=[])
    weights = {"species": species}
    for tensor in manifest["tensors"]:
        name = tensor["name"]
        if name not in shapes or name in weights:
            raise ValueError(f"unexpected or duplicate tensor {name}")
        shape = shapes[name]
        if tensor["shape"] != shape:
            raise ValueError(f"invalid {name} dimensions: expected {shape}")
        path = (folder / tensor["path"]).resolve(strict=True)
        if not path.is_relative_to(folder) or Path(tensor["path"]).is_absolute() or not path.is_file():
            raise ValueError(f"{name}: invalid tensor path")
        code = {"f32": "f", "f64": "d"}.get(tensor["dtype"])
        if code is None:
            raise ValueError(f"{name}: unknown dtype")
        layout = struct.Struct(f"<{math.prod(shape)}{code}")
        if path.stat().st_size != layout.size:
            raise ValueError(f"{name}: invalid tensor byte length")
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != tensor["sha256"]:
            raise ValueError(f"{name}: checksum mismatch")
        values = layout.unpack(raw)
        if not all(map(math.isfinite, values)):
            raise ValueError(f"{name}: nonfinite tensor value")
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
    return dict(schema=manifest["schema"], normalization=manifest["normalization"], parameters=weights)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: convert_ef.py EXPORT_DIRECTORY > MODEL.json")
    try:
        print(json.dumps(convert(Path(sys.argv[1])), allow_nan=False))
    except (OSError, ValueError, KeyError, TypeError, struct.error) as error:
        sys.exit(f"{sys.argv[1]}: {error}")
