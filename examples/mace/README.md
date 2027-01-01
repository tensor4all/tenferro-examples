# MACE message-passing contractions and derivatives

Verify the tensor contractions of one MACE message-passing layer, with
placeholder coefficients, and its derivatives on a tiny directed graph. Real
Clebsch–Gordan coefficients and a rotation-equivariance test are left for a
follow-up PR.

From the workspace root, run the verification binary or its unit tests:

```sh
cargo run --locked --release -p mace
cargo test --locked --release -p mace
```

## Calculation

Given a directed graph with `NODES = 5` atoms and `EDGES = 9` edges
(`src(e) -> recv(e)`), sender features `x`, angular edge features `Y`, radial
edge weights `W`, and fixed output cotangent `g`, each coupling path
`p = (x_p, y_p, w_p, out_p, c_p)` with placeholder coefficient `c_p`
contributes to the receiver message:

```text
h[lane, out_p, recv(e)] += c_p * x[lane, x_p, src(e)] * Y[y_p, e] * W[lane, w_p, e]
```

Evaluating the scalar contraction `L = sum(g * h)` gives the vector–Jacobian
product (the same derivative building block that propagates gradients back
through a message-passing layer for atomic forces):

```text
grad_x[lane, x_p, src(e)] += c_p * Y[y_p, e] * W[lane, w_p, e] * g[lane, out_p, recv(e)]
grad_Y[y_p, e]            += sum_lane c_p * x[lane, x_p, src(e)] * W[lane, w_p, e] * g[lane, out_p, recv(e)]
grad_W[lane, w_p, e]      += c_p * x[lane, x_p, src(e)] * Y[y_p, e] * g[lane, out_p, recv(e)]
```

Atoms with multiple incoming edges accumulate additively in `h`, and sender
atoms used by multiple edges accumulate additively in `grad_x`.

## Fixture and index conventions

The graph topology, coupling paths, deterministic dyadic `f64` input generator,
edge permutations, and tolerances match the companion kernel fixture in
`tensor4all/strided-rs` (`strided-multilinear/examples/sparse_message_vjp/fixture.rs`,
issue `#626`) so the application-level `tenferro` check and kernel-level
`strided-multilinear` check share the same numerical contract.

`tenferro::Tensor` uses column-major storage (axis 0 has unit stride). Placing
the channel (`LANES`) axis on axis 0 reproduces the exact flat element offsets
of the row-major `[batch, segments, lanes]` layout without transposes:

| Tensor | Column-major shape | Flat offset |
| --- | --- | --- |
| `x`, `grad_x` | `[LANES=3, X_SEGMENTS=2, NODES=5]` | `lane + 3 * (seg + 2 * node)` |
| `Y`, `grad_Y` | `[Y_SEGMENTS=3, EDGES=9]` | `seg + 3 * edge` |
| `W`, `grad_W` | `[LANES=3, W_SEGMENTS=2, EDGES=9]` | `lane + 3 * (seg + 2 * edge)` |
| `h`, `g` | `[LANES=3, H_SEGMENTS=2, NODES=5]` | `lane + 3 * (seg + 2 * node)` |
| `senders`, `receivers` | `[EDGES=9, 1]` (`i64`) | `edge` |

- **Graph topology (canonical order A)**:
  - `senders   = [0, 0, 1, 2, 2, 2, 3, 4, 0]` (shared senders: atom `0` on edges `[0, 1, 8]`, atom `2` on edges `[3, 4, 5]`)
  - `receivers = [1, 2, 0, 1, 2, 3, 4, 0, 3]` (multi-edge receivers: atoms `0, 1, 2, 3` each receive two edges)
- **Reordered edge list (order B)**: `[8, 3, 0, 5, 1, 7, 2, 4, 6]`, applied
  consistently to `senders`, `receivers`, `Y`, and `W`.
- **Coupling paths (placeholder coefficients)**:
  `(x=0, y=0, w=0 -> out=0, c=1.0)`, `(x=1, y=1, w=1 -> out=1, c=-0.5)`,
  `(x=0, y=2, w=1 -> out=0, c=0.25)`, and `(x=1, y=0, w=0 -> out=1, c=0.75)`.
- **Deterministic inputs**: `(((index * 19 + phase * 31) % 37) - 18) / 16.0`
  with phases `1, 2, 3, 4` for `x, Y, W, g` and `5, 6, 7` for the directional
  finite-difference tangent `(dx, dY, dW)`.

Representative exact expected values on the canonical fixture (Graph A):

| Quantity | Exact rational | `f64` value |
| --- | ---: | ---: |
| `h[atom=1, out=0, lane=0]` | `373 / 2048` | `0.182128906250` |
| `h[atom=2, out=1, lane=2]` | `675 / 8192` | `0.082397460938` |
| `loss = sum(g * h)` | `518547 / 262144` | `1.978099822998` |
| `grad_x[atom=0, seg=0, lane=0]` | `3069 / 16384` | `0.187316894531` |
| `grad_x[atom=2, seg=1, lane=1]` | `-3231 / 16384` | `-0.197204589844` |
| `grad_Y[edge=0, seg=0]` | `709 / 2048` | `0.346191406250` |
| `grad_W[edge=0, seg=0, lane=0]` | `-35 / 256` | `-0.136718750000` |

## Routes and code layout

- [`src/fixture.rs`](src/fixture.rs): fixture constants, graph permutations,
  `TensorInputs` construction, `GatherConfig`/`ScatterConfig` helpers, and the
  independent scalar reference (`reference`).
- [`src/traced_ad.rs`](src/traced_ad.rs): `TracedAdRunner` builds one
  `TraceContext` forward graph with `gather`, `slice_axis`, `broadcast_in_dim`,
  `mul`, `scale_real`, `add`, `concatenate`, and additive `scatter`, calls
  `TracedTensorAdExt::value_and_grad(&[&x, &y, &w])`, compiles once, prepares
  one serial `CpuEngine` program, and reuses it across edge permutations.
- [`src/explicit.rs`](src/explicit.rs): `ExplicitRunner` runs the forward pass
  and explicit reverse pass directly on concrete `Tensor` values via
  `tenferro_runtime::CoreOps` on `CpuEngine::serial()` without tracing an AD
  graph.
- [`src/verify.rs`](src/verify.rs): checks canonical expected values, compares
  traced AD, explicit `CoreOps`, and the scalar reference on Graph A and
  Graph B (`TOLERANCE = 1e-12` scale-relative), checks edge-permutation
  invariance (`h`, `loss`, `grad_x` invariant; `grad_Y`, `grad_W` permuted
  edge-for-edge), checks directional central finite differences along `x`, `Y`,
  `W`, and jointly along `(x, Y, W)` at `eps = 1e-6`
  (`FINITE_DIFFERENCE_TOLERANCE = 1e-6` scale-relative, cross-checked against
  both the scalar and explicit `tenferro` forward evaluations), and verifies
  second-order convergence of the joint central finite difference between
  `1e-2` and `1e-3`.
- [`src/main.rs`](src/main.rs): CLI entry point supporting `--help` (running
  without flags executes the full verification).
- [`src/tests.rs`](src/tests.rs): unit tests covering full verification, pinned
  exact dyadic sample values, single-edge additive decomposition for shared
  senders and multi-edge receivers (confirming overwrite fails), extra edge
  permutations, non-dyadic `f64` inputs, non-finite/tolerance rejection, and
  CLI argument parsing.

## Species-weighted symmetric product

`src/product.rs` prepares one coefficient table per output block and degree.
To adapt a local export, pass its `atomic_numbers` in export order and the frame's
atomic numbers in node order. For each output block, supply its declared pairs
of U and weight tensors as `Basis` entries. The flat order is
`U[output, input_1, ..., input_d, basis]` and
`weights[export_species, basis, channel]`, with the last dimension contiguous.
Use `weights_max` for degree 3; resolve lower degrees from the export's tensor
mapping, not from filenames guessed from the degree. Preserve the declared
component and channel order across degrees. Any scalar normalization belongs
in U or the weights, not in both. Output blocks are concatenated in the order
supplied. The adapter expects already decoded contiguous f64 slices.

Equivalent input slots are sorted before folding in f64. Replay gathers the
compact active-species row, not the atomic number; f32 rounds each folded
coefficient once. The forward and input-adjoint plans take contiguous
`[node, component, channel]` slices without an example-side pack. The adjoint
uses the upstream gradient and emits a contribution for each input slot,
including repeats. No forward values or Jacobian are required.

For T structural terms across blocks and degrees and C channels, coefficient
storage per active species is `T * C * sizeof(scalar)` bytes. Preparation scans
U once per table and does one multiply-add per nonzero U entry, active species,
and channel. This is separate from frame replay. Peak caller kernel scratch for
serial replay is `Product::scratch_len() * sizeof(scalar)` bytes, reused for
both directions. The current adapter prepares for a fixed node/species order.

Run the offline product regression with `cargo test --locked --release -p mace`.
It compares folded f64 execution with the unsorted U-based sum, checks the
adjoint by directional central differences, and checks f32 against f64. This
fixture does not establish accuracy or angular covariance on a real export.
The default binary and tiny traced-AD check are unchanged.

## Upstream API notes

All operations required for these contractions (`gather`, additive `scatter`,
`slice`/`slice_axis`, `broadcast_in_dim`, `concatenate`, `reduce_sum`, `mul`,
`scale_real`, `add`, and `value_and_grad`) are available in the workspace
`tenferro` crates, and traced AD agrees with both the explicit reverse pass and
the scalar reference within the `1e-12` tolerance (exact to machine precision
on the dyadic fixture).

Two minor API ergonomics notes from building both routes:
1. `CompiledGraph::input_key_index` is still required to map declared traced
   placeholders back to compiled input slots when bound constants are present
   (the same pattern used by `kdv-pinn` and `small-tn-ad`).
2. `TracedTensor` exposes `slice_axis(axis, range)`, whereas concrete `CoreOps`
   requires a full `SliceConfig { starts, limits, strides }`.

Real Clebsch–Gordan coefficients with a rotation-equivariance test, as well as
comparing against a fused `strided-multilinear` sparse message-passing kernel
on the same fixture, are left for follow-up PRs.

## Offline two-interaction energy and forces

```sh
cargo run --locked --release -p mace -- --ef-smoke
```

This serial f64 fixture needs no checkpoint or network. It exercises vector
messages, distance-dependent density, species-weighted degree 1–3 products,
a residual, two readouts and a smooth pair term. The reverse path is explicit
and does not use the traced AD demonstration. The JSON line contains
`subset_sha256`, `energy` (eV), and atom-ordered `forces` (eV/Å).
`subset_sha256` is the SHA-256 of the canonical little-endian binary frame
descriptor (`b"mace-frame-v1\0" || pbc[3] || cell[3][3] (f64 LE) || natoms (u64 LE) || species[N] (u32 LE) || positions[N][3] (f64 LE)`,
with `-0.0` normalized to `+0.0`).

The fixture is not a MACE-MP-0b3 model or a performance comparison.

## Local export replay

```sh
python3.11 examples/mace/convert_ef.py /path/to/export > model.json
cargo run --locked --release -p mace -- --ef-model model.json --frames frames.json --dtype f64
python3.11 examples/mace/test_replay.py target/release/mace
```

The converter accepts `manifest.toml` with `schema = "mace-ef-example-v1"`,
`normalization = "density-plus-one"`, an ordered atomic-number `species` array,
and `[[tensors]]` records (`name`, `path`, `shape`, `dtype`, `sha256`). Tensor
files are flat row-major little-endian floats (`f32` or `f64`). The end-to-end
check generates a complete example export and frame set in a temporary directory.
For N species, `embedding`, `selector` and `atomic_energy` have shape `[N]`;
`product` has shape `[2,3,N]` (layer, degree, species); `radial` has shape `[2,3]`
(layer, coefficients a, b and density); `angular` has shape `[2]`; `readout`
has shape `[3]` (linear, tanh input, tanh output); `residual`, `pair`, `scale`
and `shift` are scalars. No activations or derivatives enter the converter.

`frames.json` is a nonempty array of frame objects with `positions`, `cell`,
`species`, `pbc`, an optional `subset_sha256` (verified against the canonical
frame descriptor when supplied; computed in Rust otherwise), and a fixed
`edges` array of `[sender, receiver, [ix, iy, iz]]`. Edges are zero-based and
must include the reverse with the opposite image. Distances and directions
are recomputed in Rust. Evaluation is serial; `f32` and `f64` select the
interaction, edge-gradient accumulation, and per-node energy-assembly precision,
while geometry, radial function sampling, `Geometry::reverse`, force-buffer
accumulation, and Kahan total-energy summation use `f64`.
Output is one JSON line per frame in the same units as the smoke command.

This adapter evaluates the example architecture only. It does not accept
`mace-mp0b-runtime-plan-v1`; no production correctness or performance results
are available.
