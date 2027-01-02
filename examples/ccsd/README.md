# One closed-shell RHF CCSD update for water

Run `cargo run --locked --release -p ccsd` from the workspace. The example
loads a checked-in PySCF fixture, compares two ways of computing the
four-virtual ladder, then checks one complete CCSD update and its correlation
energy. It needs only Rust at runtime and in CI.

Use `--tile-size N` to select a positive tile width (default 3). Use
`--fixture-dir PATH` to read both fixture files from another directory.
For example, from the workspace root run
`cargo run --locked --release -p ccsd -- --tile-size 2 --fixture-dir examples/ccsd/fixtures`.
Without an override the directory is relative to the crate manifest.
Every invocation also checks widths 1, 2, 3, 4 and 8. A failed check exits
with a nonzero status.

## Reference calculation

The input is distorted H₂O in the 6-31G basis with symmetry disabled (C1).
The coordinates in Å are O (0, 0, 0), H (0, 0.757, 0.587) and
H (0, −0.812, 0.531). After closed-shell RHF with `conv_tol=1e-12`,
freezing the oxygen 1s core (`frozen=1`) leaves 4 occupied and 8 virtual
orbitals. The RHF energy is −75.98478542157561 hartree.

Starting from zero singles and MP2 doubles, the generator runs one PySCF
`update_amps` to get nonzero input amplitudes. The Rust step predicts the
**second** update. The initial and next PySCF correlation energies are
−0.13047251823442252 and −0.13332889739898368 hartree. This example stops
there, without DIIS or a convergence loop.

[ccsd.rs](src/ccsd.rs) uses real spatial orbitals and chemist's notation
$(pq|rs)$. With occupied indices $i,j$ and virtual indices $a,b,c,d$, define
$\tau_{ijab}=t_{ijab}+t_{ia}t_{jb}$. The expensive bare ladder term is

$$W^{vvvv}_{ijab}=\sum_{cd}\tau_{ijcd}(ac|bd).$$

The other terms use concrete `tenferro_einsum::EinsumOps` on one serial
`CpuEngine`. The singles correction to the virtual ladder contracts
$\tau$ with `ovvv` first to keep the temporary at shape `[i,j,k,b]`.
The update uses the full active Fock matrix, moving its diagonal into the
singles and doubles denominators.

## Two schedules for `ijcd,acbd->ijab`

[contraction.rs](src/contraction.rs) switches only this term. The storage
figures count the unpacked integral buffer, excluding the common inputs,
output and backend workspace.

| Schedule | Expanded shape | Bytes |
| --- | --- | ---: |
| `DenseEinsum` | 8 × 8 × 8 × 8 | 32,768 |
| `TiledTcontract`, width 3 | 8 × 3 × 8 × 8 | 12,288 |

The tiled path reads $\tau$ in place at the starting offset of each
`c` tile. It reuses one buffer and one full-width plan for widths 3 and 3,
then uses a second plan for the final width 2. The first call to
`Plan::execute_slices_accum` overwrites the NaN sentinel with β = 0 and
an absent source. Later calls accumulate from the output with β = 1.
Scratch is $8 n_v^3 \min(N,n_v)$ bytes, reaching the dense size for $N\ge n_v$.

## Fixture format and regeneration

[fixture.rs](src/fixture.rs) checks the SHA-256 digest and byte length of
`fixtures/h2o_631g_frozen1.bin` against its JSON sidecar. Each descriptor
gives the tensor name, shape, offset and length. Offsets and lengths count
little-endian `f64` elements. Arrays use column-major order (first index
fastest), with no gaps. PySCF's packed `ovvv` is expanded with `get_ovvv()`.

[packing.rs](src/packing.rs) stores the four-virtual integrals in 666
values (5,328 bytes). With zero-based indices, set $m=\max(p,q)$ and
$P(p,q)=m(m+1)/2+\min(p,q)$. The `s8` index for $(ac|bd)$ is
$P(P(a,c),P(b,d))$. This identifies swaps within either pair and exchanges
of the two pairs.

Regenerate from the workspace root with
`/tmp/ccsd-pyscf-venv/bin/python examples/ccsd/generate_fixture.py`
using PySCF 2.15.0 and NumPy 2.6.0. The in-core PySCF `s4` matrix has two
independently rounded triangles. Their maximum difference here is
`2.609024107869118e-15`. The generator packs the lower triangle and checks
the unpacked data bit-for-bit against PySCF's canonical `s8` restoration.
The NumPy ladder and PySCF updates retain the original `s4` data so that
the residuals include this rounding difference.

## Verification

Run `cargo test --locked --release -p ccsd` for fixture corruption,
packing, schedule, symmetry and oracle tests. The CLI reports maximum
absolute differences for each comparison.

These are the observed residuals for the checked-in fixture on a local
release run, rounded to four significant figures. The limits are absolute.

| Comparison | Dense | Tiled (3) | Limit |
| --- | ---: | ---: | ---: |
| Ladder vs NumPy | 2.992e-17 | 2.992e-17 | 1e-13 |
| Singles vs PySCF | 1.640e-17 | 1.640e-17 | 1e-12 |
| Doubles vs PySCF | 2.429e-17 | 2.082e-17 | 1e-12 |
| Initial correlation energy vs PySCF | 8.327e-17 | 8.327e-17 | 1e-12 |
| Next correlation energy vs PySCF | 8.327e-17 | 8.327e-17 | 1e-12 |
| Doubles exchange, `ijab` vs `jiba` | 3.532e-17 | 3.532e-17 | 1e-14 |

Across all five widths the largest differences from dense were
`1.735e-17` for the ladder and `2.776e-17` over the amplitudes and next
energy. Both checks enforce `1e-13`.
