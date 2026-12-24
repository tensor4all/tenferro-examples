"""One CPU JAX complex128 JIT process with synchronized gradient timings."""

import os

os.environ.update(JAX_PLATFORMS="cpu", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                  MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1",
                  TF_NUM_INTRAOP_THREADS="1", TF_NUM_INTEROP_THREADS="1",
                  XLA_FLAGS="--xla_cpu_multi_thread_eigen=false --xla_force_host_platform_device_count=1")

import jax
import jax.numpy as jnp
import numpy as np

from fixture import mpo, read_fixture
from run_compare import measure_reference, reference_args


def energy_fn(sites, operators):
    n = jnp.ones((1, 1), dtype=jnp.complex128)
    e = jnp.ones((1, 1, 1), dtype=jnp.complex128)
    for a, w in zip(sites, operators):
        bar = jnp.conj(a)
        t = jnp.tensordot(n, a, axes=([1], [0]))
        n = jnp.tensordot(bar, t, axes=([0, 1], [0, 1]))
        u = jnp.tensordot(e, a, axes=([1], [0]))
        v = jnp.tensordot(u, w, axes=([1, 2], [0, 2]))
        e = jnp.tensordot(bar, v, axes=([0, 1], [0, 2]))
    energy = e.reshape(()) / n.reshape(())
    return energy.real, (energy, n.reshape(()))


def main():
    args = reference_args(None)
    jax.config.update("jax_enable_x64", True)
    jax.config.update("jax_enable_compilation_cache", False)
    if jax.config.jax_disable_jit or jax.default_backend() != "cpu":
        raise RuntimeError("jax_jit requires enabled JIT on CPU")
    meta, arrays = read_fixture(args.input, args.fixture_sha256)
    sites = tuple(jnp.asarray(a) for a in arrays)
    operators = tuple(jnp.asarray(w) for w in mpo(meta["sites"], meta["model"]))
    jax.block_until_ready((sites, operators))

    def build():
        evaluate = jax.jit(jax.value_and_grad(energy_fn, has_aux=True))

        def step():
            (_, (e, n)), grad = evaluate(sites, operators)
            # JAX returns dE/dx - i dE/dy. Include conversion and all waits.
            return jax.block_until_ready((e, n, tuple(jnp.conj(g) for g in grad)))

        return step

    env = dict(jax=jax.__version__, jax_file=jax.__file__, backend=jax.default_backend(),
               x64=jax.config.jax_enable_x64, xla_flags=os.environ["XLA_FLAGS"])
    measure_reference(args, meta, "jax_jit", env, build, np.asarray)


if __name__ == "__main__":
    main()
