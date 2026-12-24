"""Fixture and report checks using only NumPy and the release Rust example."""

from contextlib import contextmanager
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from fixture import HEADER, SMOKE, decode_fixture, fixture_bytes, metadata, numpy_exact_oracle
from run_compare import HERE, RUST, check_reports, decode_first, rust_binary


class ComparisonChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.binary = rust_binary()
        cls.meta = dict(**metadata(5, 3, "complex-dm"), arms=["rust"])
        raw = fixture_bytes(5, 3, "complex-dm")
        cls.digest = hashlib.sha256(raw).hexdigest()
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "input.bin"
            path.write_bytes(raw)
            cls.report = json.loads(subprocess.check_output([
                cls.binary, "--json", "--input", path, "--fixture-sha256", cls.digest,
                "--repeats", "2"]))
        check_reports([cls.report], cls.digest, cls.meta, 2)

    def test_bitwise_fixture_sha256(self):
        for length, chi, model, seed in [(4, 4, "heisenberg", 42),
                                         (5, 3, "complex-dm", 42),
                                         (5, 3, "complex-dm", 2026)]:
            with self.subTest(model=model, seed=seed), TemporaryDirectory() as tmp:
                path = Path(tmp) / "rust.bin"
                report = json.loads(subprocess.check_output([
                    self.binary, "--json", "--write-fixture", path, "--sites", str(length),
                    "--chi", str(chi), "--model", model, "--seed", str(seed), "--repeats", "1"]))
                expected = fixture_bytes(length, chi, model, seed)
                actual = path.read_bytes()
                self.assertEqual(actual, expected)
                self.assertEqual(report["fixture_sha256"], hashlib.sha256(expected).hexdigest())

    def test_numpy_exact_oracle(self):
        for model in ("heisenberg", "complex-dm"):
            for length, chi in ((4, 4), (5, 3)):
                with self.subTest(model=model, length=length):
                    oracle = numpy_exact_oracle(fixture_bytes(length, chi, model))
                    report = json.loads(subprocess.check_output([
                        self.binary, "--json", "--sites", str(length), "--chi", str(chi),
                        "--model", model, "--seed", "42", "--repeats", "1"]))
                    self.assertLess(abs(report["ground_energy"] - oracle["ground_energy"]), 1e-12)
                    shapes = metadata(length, chi, model)["shapes"]
                    self.assertEqual(report["shapes"], shapes)
                    for route in RUST:
                        with self.subTest(route=route):
                            first = report["measurements"][route]["first"]
                            result = decode_first(first, shapes, route)
                            self.assertLess(abs(result["energy"] - oracle["energy"]), 1e-13)
                            self.assertLess(abs(result["norm"] - oracle["norm"]), 1e-13)
                            delta = np.concatenate(result["gradient"]) - np.concatenate(oracle["gradient"])
                            self.assertLess(np.max(np.abs(delta)), 1e-13)

    def test_rust_smoke(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "results"
            run = subprocess.run([sys.executable, "-B", HERE / "run_compare.py", out,
                                  "--arms", "rust", "--smoke", "--allow-unpinned", "--repeats", "2"],
                                 capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            for length, chi, model in SMOKE:
                stem = f"{model}-L{length}-chi{chi}"
                raw = (out / "inputs" / f"{stem}.bin").read_bytes()
                digest = hashlib.sha256(raw).hexdigest()
                report = json.loads((out / f"{stem}-rust.json").read_bytes())
                meta = dict(**metadata(length, chi, model), arms=["rust"])
                check_reports([report], digest, meta, 2)

    @contextmanager
    def rejected(self, reason):
        # Mutate one field of a known good complex-DM report per control.
        report = deepcopy(self.report)
        yield report
        with self.assertRaisesRegex(ValueError, reason):
            check_reports([report], self.digest, self.meta, 2)

    def test_wrong_digest_or_routes(self):
        with self.rejected("fixture") as report:
            report["fixture_sha256"] = "0" * 64
        with self.rejected("route") as report:
            del report["measurements"]["tenferro_eager"]
        with self.rejected("route") as report:
            report["measurements"]["extra"] = report["measurements"]["tenferro_eager"]

    def test_execution_protocol(self):
        for field in ("engine_threads", "warmup_iterations"):
            with self.subTest(field=field), self.rejected("execution protocol") as report:
                report[field] = 2

    def test_hermiticity_and_norm_boundaries(self):
        with self.rejected("Hermiticity") as report:
            report["measurements"]["tenferro_traced"]["first"]["energy"][1] = 1e-14
        with self.rejected("normalization") as report:
            report["measurements"]["tenferro_traced"]["first"]["norm"] = [1., 1e-12]

    def test_wrong_energy_and_site_order(self):
        with self.rejected("energy error") as report:
            report["measurements"]["tenferro_eager"]["first"]["energy"][0] += 1.
        with self.rejected("gradient") as report:
            gradient = report["measurements"]["tenferro_eager"]["first"]["gradient"]
            shape = self.meta["shapes"][1]
            offsets = np.arange(len(gradient[1])).reshape(shape, order="F").ravel(order="C")
            gradient[1] = [gradient[1][i] for i in offsets]

    def test_gradient_error_and_conjugation(self):
        with self.rejected("gradient") as report:
            report["measurements"]["tenferro_eager"]["first"]["gradient"][-1][-1][0] += 1.
        with self.rejected("gradient") as report:
            gradient = report["measurements"]["tenferro_eager"]["first"]["gradient"]
            for site in gradient:
                for pair in site:
                    pair[1] = -pair[1]

    def test_nonfinite_values(self):
        for value in (float("nan"), float("inf")):
            with self.subTest(value=value), self.rejected("invalid .* energy") as report:
                report["measurements"]["tenferro_eager"]["first"]["energy"][0] = value
            with self.subTest(value=value), self.rejected("invalid .* gradient") as report:
                report["measurements"]["tenferro_eager"]["first"]["gradient"][0][0][1] = value

    def test_traced_phases_and_counts(self):
        with self.rejected("phase sum") as report:
            report["measurements"]["tenferro_traced"]["prepare_ns"] += 1
        for key in ("program_operations", "prepared_commands"):
            for value in (0, -1, True, 1.0):
                with self.subTest(key=key, value=value), self.rejected(key) as report:
                    report["measurements"]["tenferro_traced"][key] = value
            with self.rejected(key) as report:
                del report["measurements"]["tenferro_traced"][key]

    def test_timing_summary(self):
        with self.rejected("samples") as report:
            report["measurements"]["tenferro_eager"]["iter_ns"]["samples"] = []
        for key in ("min", "median", "max"):
            with self.subTest(key=key), self.rejected("timing summary") as report:
                report["measurements"]["tenferro_eager"]["iter_ns"][key] += 1

    def test_malformed_fixtures(self):
        raw = fixture_bytes(5, 3, "complex-dm")
        bad = bytearray(raw)
        struct.pack_into("<d", bad, HEADER.size, float("nan"))
        for case, data in (("header", raw[:HEADER.size - 1]), ("payload", raw[:-1]),
                           ("trailer", raw + b"\x00"), ("NaN", bad)):
            with self.subTest(case=case), self.assertRaises(ValueError):
                decode_fixture(data)


if __name__ == "__main__":
    unittest.main()
