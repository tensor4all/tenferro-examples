"""One CPU PyTorch complex128 route per invocation."""

import os
import tempfile

# Inductor can read its configuration during import. Keep this cache private
# to the process through the last backward call.
cache = tempfile.TemporaryDirectory(prefix="small-tn-inductor-")
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                  VECLIB_MAXIMUM_THREADS="1", TORCHINDUCTOR_CACHE_DIR=cache.name,
                  TORCHINDUCTOR_COMPILE_THREADS="1", TORCHINDUCTOR_FX_GRAPH_CACHE="0")

import torch

from fixture import mpo, read_fixture
from run_compare import measure_reference, reference_args


def energy_fn(sites, operators):
    n = sites[0].new_ones((1, 1))
    e = sites[0].new_ones((1, 1, 1))
    for a, w in zip(sites, operators):
        bar = a.conj()
        t = torch.tensordot(n, a, dims=([1], [0]))
        n = torch.tensordot(bar, t, dims=([0, 1], [0, 1]))
        u = torch.tensordot(e, a, dims=([1], [0]))
        v = torch.tensordot(u, w, dims=([1, 2], [0, 2]))
        e = torch.tensordot(bar, v, dims=([0, 1], [0, 2]))
    return e.reshape(()) / n.reshape(()), n.reshape(())


def main():
    args = reference_args(("eager", "compile"))
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if torch.get_num_threads() != 1 or torch.get_num_interop_threads() != 1:
        raise RuntimeError("PyTorch did not honor the single-thread budget")
    meta, arrays = read_fixture(args.input, args.fixture_sha256)
    sites = tuple(torch.from_numpy(a).requires_grad_() for a in arrays)
    operators = tuple(torch.from_numpy(w) for w in mpo(meta["sites"], meta["model"]))

    def build():
        if args.mode == "compile":
            # A graph break or unsupported complex backward must abort this arm.
            from torch._inductor import config as inductor_config

            inductor_config.compile_threads = 1
            inductor_config.fx_graph_cache = False
            torch._dynamo.config.suppress_errors = False
            if torch._dynamo.config.disable:
                raise RuntimeError("torch.compile disabled by configuration")
            evaluate = torch.compile(energy_fn, backend="inductor", fullgraph=True)
        else:
            evaluate = energy_fn

        def step():
            e, n = evaluate(sites, operators)
            return e, n, torch.autograd.grad(e.real, sites)

        return step

    env = dict(pytorch=torch.__version__, pytorch_file=torch.__file__,
               intraop_threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads(),
               parallel_info=torch.__config__.parallel_info(), device="cpu")
    measure_reference(args, meta, "pytorch_" + args.mode, env, build,
                      lambda t: t.detach().resolve_conj().numpy())


if __name__ == "__main__":
    with cache:
        main()
