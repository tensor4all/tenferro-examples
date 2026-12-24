# Complex MPS gradients on a spin chain

Run `cargo run --release -p small_tn_ad -- --quick` from the workspace root.
The short run checks dense energies, scale and phase invariance, both real
coordinates of every complex gradient, and 30 Adam steps. It then times
three chain lengths. Use `--sweep` for the 15 combinations of 4, 8, 12, 16
and 20 sites with bond caps 2, 4 and 8. Use `--help` for all options.

## State and Hamiltonian

The complex open-boundary MPS has physical states up (0) and down (1).
Each site has shape `[D_i, 2, D_(i+1)]` with
`D_i = min(chi, 2^min(i,L-i))`. The spin operators have eigenvalues ±1/2
along their respective axes. Each bond contributes
`(J+i Dz) S+ S- / 2 + (J-i Dz) S- S+ / 2 + Jz Sz Sz`.
Each site contributes `-hx Sx - hz Sz`. The MPO uses axes
`[left, bra, ket, right]`.

| Model | J | Jz | Dz | hx | hz |
|---|---:|---:|---:|---:|---:|
| heisenberg | 1 | 1 | 0 | 0 | 0 |
| complex-dm | 1 | 0.8 | 0.3 | 0.2 | 0.1 |

Both routes differentiate the Rayleigh quotient with seed 1 + 0i.
For an entry x + iy the gradient is dE/dx + i dE/dy. The dense check for
L ≤ 8 acts directly on basis states with site zero in the low bit.

To train, run `cargo run --release -p small_tn_ad -- --sites 6 --chi 4 --steps 300 --seed 42`.
Adam uses a rate of `0.05 / (1 + step/100)` starting at step zero.
After each step every tensor is multiplied by the same real factor
`<ψ|ψ>^(-1/(2L))` outside AD. The monotone descent check concerns the
fixed six-site Heisenberg run. Other model and seed choices can oscillate.

## Shared input and JSON

Use `--sites 5 --chi 3 --model complex-dm --seed 2026 --write-fixture state.bin --json`
to create a new file. Pass its reported digest with
`--input state.bin --fixture-sha256 HEX --repeats 11 --json` for replay.
The Rust binary computes SHA-256 in-process in pure Rust over the entire
file. Replay checks the norm without rescaling.

* Bytes 0–55 encode `L, chi, J, Jz, Dz, hx, hz` in Python struct format
  `<QQ5d`. There is no padding or trailer.
* Each site in order contains little-endian f64 pairs (real, imaginary).
  The complex offset within a site is `a + D_i * (s + 2*b)`.
  For NumPy, read `<c16` and reshape to the reported site shape with
  `order="F"` before copying. Julia can reshape the same logical flat array.
* In `measurements.tenferro_traced.first` and `measurements.tenferro_eager.first`,
  `energy` and `norm` are real/imaginary pairs. `gradient[site][offset]` uses
  the same pair and site order. These are the starting values even when
  `training.energies` also records subsequent steps.

## Cross-language checks

Run these commands from the workspace root with Python 3, NumPy and Cargo.
`run_compare.py` builds the locked release binary, uses `fixture.py` to
generate shared inputs, then starts a fresh process per arm and case.
It prints the results directory, verifies digests, and checks energies and
complex gradients against traced Rust. Chains of up to eight sites also
get an independent NumPy dense check. `--smoke` runs both models. The
unpinned option is for diagnostics on hosts such as macOS.

```sh
python3 -B examples/small-tn-ad/run_compare.py --arms rust --smoke --allow-unpinned
python3 -B -m unittest discover -s examples/small-tn-ad -v
```

`test_run_compare.py` checks fixture bytes, the dense oracle, end-to-end
replay and rejection of malformed reports. These two commands need no
optional frameworks. On Linux, pin the process to an available CPU for
comparisons. With all dependencies installed and CPU 0 available, run

```sh
taskset -c 0 python3 -B examples/small-tn-ad/run_compare.py results --smoke --repeats 11 \
  --arms rust,pytorch_eager,pytorch_compile,jax_jit,julia_zygote_loops,julia_zygote_omeinsum,julia_enzyme
```

Choose a new output directory each time. Omit `--smoke` for the Heisenberg
scaling grid. Keep `rust` in `--arms` and select only installed backends.
`pytorch_compare.py` isolates eager and Inductor runs. `jax_compare.py` uses
CPU JIT with x64 enabled. `julia_compare.jl` loads Zygote for the matrix
and OMEinsum routes, OMEinsum only for the latter, and Enzyme alone for
the Enzyme route. A failed arm aborts the comparison.

The reported conjugate Wirtinger gradient is `dE/dx + i dE/dy` for
`A = x + iy`. PyTorch and Zygote return this directly, as does tenferro.
JAX and Enzyme apply `conj` inside the timed step. JAX returns
`dE/dx - i dE/dy`. The Enzyme arm differentiates in bra coordinates `B = conj(A)`,
so conjugating its Euclidean gradient converts it back to ket coordinates.

## Timing boundaries

Each case uses one serial CPU worker. Input generation, MPO construction,
the 30 ms CPU priming interval per route, checks, serialization and optimization
are outside the timers. The traced route registers the CPU engine once per
case before timing. `trace_ns` starts at `TraceContext::new()`, compilation
includes input ordering, and `prepare_ns` wraps only `Runtime::prepare`.
Eager timing starts at runtime creation. Timed calls return owned gradients.
Steady iterations reuse the prepared program or the eager runtime and its
constant MPO, with fresh eager variables for each backward pass.

After one additional warmup, the Rust tables show median, minimum and
maximum. The comparison tables show first-gradient latency and the steady
median. The two Rust routes share a process. First-gradient timings include
JIT compilation where applicable and exclude process startup and initial imports.
Timings are informational. Set `SMALL_TN_AD_REPORT` to a new file path for `--quick`
or `--sweep` to save the per-case JSON reports and raw nanosecond samples.

## Diagnostic Apple Silicon snapshot

Unpinned serial-CPU diagnostic run (`--allow-unpinned`, `repeats = 11`,
`seed = 42`, `macOS-26.6.2-arm64`, `rustc 1.99.0`, pinned `tenferro 0.14.0`,
`Python 3.12.15`, `NumPy 2.5.5`, `PyTorch 2.16.0`, `JAX 0.12.2`,
`Julia 1.13.5`, `Zygote 0.7.23`, `OMEinsum 0.9.4`; `julia_enzyme` omitted):

* **Numerical agreement**: Across all 15 Heisenberg `(L, chi)` points,
  all six grid routes agree with `tenferro_traced` to `max |ΔE| = 3.35e-16`
  and `max |Δg| = 7.95e-16` (`|ΔE| <= 2.50e-16`, `max |Δg| <= 5.80e-16`
  against the independent NumPy dense oracle for `L <= 8`). On `--smoke`
  (`heisenberg L=4, chi=4` and `complex-dm L=5, chi=3`), adding
  `pytorch_compile` gives `max |ΔE| <= 2.23e-16` and `max |Δg| <= 5.55e-16`.
* **`pytorch_compile` note**: `torch 2.16.0` Inductor runs `fullgraph=True`
  without graph breaks but emits `Torchinductor does not support code generation
  for complex operators. Performance may be worse than eager` (`--smoke` cold
  first gradient `15.8 s` / `14.9 s`, steady median `2.17 ms` / `2.59 ms`).

Representative `chi = 8` Heisenberg slice (informational, milliseconds):

| L | Metric | `tenferro_traced` (`0.14.0`) | `tenferro_eager` (`0.14.0`) | `pytorch_eager` | `julia_zygote_loops` | `julia_zygote_omeinsum` | `jax_jit` |
|---:|:---|---:|---:|---:|---:|---:|---:|
| 4 | first grad | 5.27 | 2.04 | 17.84 | 4,330.40 | 7,982.64 | 163.33 |
| 8 | first grad | 18.52 | 3.24 | 19.66 | 4,450.01 | 8,156.43 | 301.66 |
| 12 | first grad | 59.53 | 7.40 | 20.51 | 4,414.64 | 8,015.59 | 390.00 |
| 16 | first grad | 115.75 | 3.85 | 20.69 | 4,497.59 | 8,125.65 | 351.22 |
| 20 | first grad | 213.27 | 4.03 | 22.40 | 4,341.33 | 7,968.98 | 361.40 |
| 4 | steady median | 0.477 | 0.301 | 0.551 | 0.061 | 0.638 | 0.120 |
| 8 | steady median | 2.576 | 0.765 | 1.300 | 0.192 | 1.483 | 0.228 |
| 12 | steady median | 8.790 | 1.136 | 2.147 | 0.392 | 2.337 | 0.354 |
| 16 | steady median | 16.730 | 1.482 | 3.052 | 0.589 | 3.256 | 0.531 |
| 20 | steady median | 27.753 | 1.844 | 3.578 | 0.771 | 4.287 | 0.679 |

## Upstream scaling follow-up

On the pinned `tenferro 0.14.0` release (and `tenferro-rs` `main` prior to
[tensor4all/tenferro-rs#3347](https://github.com/tensor4all/tenferro-rs/pull/3347)),
`tenferro_traced` scales quadratically in chain length `L` because
`conj_sinking` clones shared complex `DotGeneral` prefixes across reverse-mode
VJP branches (`6,069` prepared commands at `L = 20` vs `789` semantic ops).
This example keeps the workspace `0.14.0` pin; once the upstream fix lands in
a release and the workspace bumps to it, `tenferro_traced` drops to linear
command count (`26*L + 8 = 528` at `L = 20`) and outperforms `tenferro_eager`
in steady state (`1.37 ms` at `L = 20, chi = 8`, `7.70 ms` first gradient).
