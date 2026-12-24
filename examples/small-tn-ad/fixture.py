"""Create normalized spin-chain fixtures and check small chains independently."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import tempfile

import numpy as np

HEADER = struct.Struct("<QQ5d")
MODELS = {"heisenberg": (1., 1., 0., 0., 0.), "complex-dm": (1., .8, .3, .2, .1)}
SMOKE = [(4, 4, "heisenberg"), (5, 3, "complex-dm")]
GRID = [(l, c, "heisenberg") for l in (4, 8, 12, 16, 20) for c in (2, 4, 8)]
MASK = (1 << 64) - 1


def metadata(sites, chi, model):
    if sites < 2 or chi < 1 or model not in MODELS:
        raise ValueError(f"invalid L={sites}, chi={chi}, model={model}")
    bonds = [min(chi, 1 << min(i, sites - i)) for i in range(sites + 1)]
    return dict(sites=sites, chi=chi, model=model,
                shapes=[[a, 2, b] for a, b in zip(bonds, bonds[1:])])


def splitmix64(seed):
    if not 0 <= seed <= MASK:
        raise ValueError("seed must be an unsigned 64-bit integer")
    while True:
        seed = (seed + 0x9e3779b97f4a7c15) & MASK
        z = seed
        z = ((z ^ (z >> 30)) * 0xbf58476d1ce4e5b9) & MASK
        z = ((z ^ (z >> 27)) * 0x94d049bb133111eb) & MASK
        yield ((z ^ (z >> 31)) >> 11) / (1 << 52) - 1.


def ordered_product(x, y):
    """Use the same k order as model.rs, independent of BLAS reduction trees."""
    # Separate real products keep complex multiplication independent of FMA.
    total = np.zeros((x.shape[0], y.shape[1]), dtype=np.complex128)
    for i in range(x.shape[1]):
        a, b = x[:, i:i+1], y[i:i+1, :]
        total.real += a.real * b.real - a.imag * b.imag
        total.imag += a.real * b.imag + a.imag * b.real
    return total


def fixture_bytes(sites, chi, model, seed=42):
    stream = splitmix64(seed)
    tensors = []
    n = np.ones((1, 1), dtype=np.complex128)
    for left, _, right in metadata(sites, chi, model)["shapes"]:
        values = np.fromiter(stream, dtype=np.float64, count=4 * left * right)
        values *= 1. / math.sqrt(4. * right)
        a = values.view(np.complex128)
        tensors.append(values)
        t = ordered_product(n, a.reshape(left, 2 * right, order="F"))
        n = ordered_product(a.reshape(2 * left, right, order="F").conj().T,
                            t.reshape(2 * left, right, order="F"))
    den = n.item()
    if not np.isfinite(den) or den.real <= 0 or abs(den.imag) >= 1e-14 * den.real:
        raise ValueError(f"invalid unnormalized norm {den}")
    factor = math.pow(den.real, -0.5 / sites)
    header = HEADER.pack(sites, chi, *MODELS[model])
    return header + b"".join((a * factor).astype("<f8", copy=False).tobytes() for a in tensors)


def decode_fixture(raw):
    if len(raw) < HEADER.size:
        raise ValueError("truncated fixture header")
    sites, chi, *params = HEADER.unpack_from(raw)
    model = next((k for k, v in MODELS.items() if v == tuple(params)), None)
    if sites > (len(raw) - HEADER.size) // 32:
        raise ValueError("incomplete site data")
    meta = metadata(sites, chi, model)
    offset = HEADER.size
    arrays = []
    for shape in meta["shapes"]:
        data = np.frombuffer(raw, dtype="<c16", count=math.prod(shape), offset=offset)
        if not np.isfinite(data).all():
            raise ValueError(f"non-finite site {len(arrays)}")
        arrays.append(data.reshape(shape, order="F").copy().astype(np.complex128, copy=False))
        offset += data.nbytes
    if offset != len(raw):
        raise ValueError("trailing fixture bytes")
    return meta, arrays


def read_fixture(path, digest):
    raw = Path(path).read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if actual != digest:
        raise ValueError(f"SHA-256 mismatch, expected {digest}, got {actual}")
    return decode_fixture(raw)


def mpo(sites, model):
    """W[left, bra, ket, right], with the two open ends sliced before AD."""
    j, jz, dz, hx, hz = MODELS[model]
    plus = np.array([[0., 1.], [0., 0.]])
    z = np.diag([.5, -.5])
    w = np.zeros((5, 2, 2, 5), dtype=np.complex128)
    w[0, :, :, 0] = w[4, :, :, 4] = np.eye(2)
    w[1, :, :, 0], w[2, :, :, 0], w[3, :, :, 0] = plus, plus.T, z
    w[4, :, :, 0] = -hz * z - hx * (plus + plus.T) / 2
    w[4, :, :, 1] = (j - 1j * dz) * plus.T / 2
    w[4, :, :, 2] = (j + 1j * dz) * plus / 2
    w[4, :, :, 3] = jz * z
    return [w[4:5].copy()] + [w.copy() for _ in range(sites - 2)] + [w[:, :, :, :1].copy()]


def numpy_exact_oracle(raw_bytes):
    """Dense Hamiltonian and exact site Jacobians, independent of MPO and AD."""
    meta, tensors = decode_fixture(raw_bytes)
    length = meta["sites"]
    if length > 8:
        raise ValueError("dense ED requires L <= 8")
    j, jz, dz, hx, hz = MODELS[meta["model"]]
    x = np.array([[0, 1], [1, 0]]) / 2
    y = np.array([[0, -1j], [1j, 0]]) / 2
    z = np.diag([.5, -.5])
    # Site zero is the low bit, so the right Kronecker factor is the earlier site.
    bond = (j * (np.kron(x, x) + np.kron(y, y)) + jz * np.kron(z, z)
            + dz * (np.kron(y, x) - np.kron(x, y)))
    h = np.zeros((2**length, 2**length), dtype=np.complex128)
    for width, block in [(1, -hx * x - hz * z), (2, bond)]:
        for i in range(length - width + 1):
            h += np.kron(np.eye(2**(length - i - width)), np.kron(block, np.eye(2**i)))
    if not np.array_equal(h, h.conj().T):
        raise ValueError("dense Hamiltonian is not Hermitian")

    left = [np.ones((1, 1))]
    for a in tensors:
        t = np.tensordot(left[-1], a, axes=([1], [0]))
        left.append(t.reshape(-1, a.shape[2], order="F"))
    psi = left[-1][:, 0]
    norm = np.vdot(psi, psi)
    if not abs(norm - 1) < 1e-12:
        raise ValueError(f"invalid dense norm {norm}")
    hpsi = h @ psi
    energy = np.vdot(psi, hpsi) / norm
    if not np.isfinite(energy) or abs(energy.imag) >= 1e-14:
        raise ValueError(f"invalid dense energy {energy}")
    residual = 2 * (hpsi - energy.real * psi) / norm.real
    right = np.ones((1, 1))
    gradient = []
    for i in range(length - 1, -1, -1):
        # J_i[p s q, a t b] = left[p,a] delta[s,t] right[b,q].
        r = residual.reshape(2**i, 2, -1, order="F")
        g = np.einsum("pa,psq,bq->asb", left[i].conj(), r, right.conj())
        gradient.append(g.ravel(order="F"))
        a = tensors[i]
        right = np.tensordot(a, right, axes=([2], [0])).reshape(a.shape[0], -1, order="F")
    return dict(energy=energy, norm=norm, gradient=gradient[::-1],
                ground_energy=np.linalg.eigvalsh(h)[0])


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_fixtures(destination, cases, seed=42):
    """Publish the set atomically, retaining interrupted .incomplete siblings."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if os.path.lexists(destination):
        raise FileExistsError(destination)
    tmp = Path(tempfile.mkdtemp(prefix=f".{destination.name}.", suffix=".incomplete",
                                dir=destination.parent))
    hashes = {}
    for length, chi, model in cases:
        raw = fixture_bytes(length, chi, model, seed)
        name = f"{model}-L{length}-chi{chi}.bin"
        with (tmp / name).open("xb") as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        hashes[name] = hashlib.sha256(raw).hexdigest()
    sync_directory(tmp)
    if os.path.lexists(destination):
        raise FileExistsError(destination)
    os.replace(tmp, destination)
    sync_directory(destination.parent)
    return hashes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sites", type=int)
    parser.add_argument("--chi", type=int)
    parser.add_argument("--model", choices=MODELS)
    args = parser.parse_args()
    if (args.sites is None) != (args.chi is None):
        parser.error("specify --sites and --chi together")
    grid = GRID if args.sites is None else [(args.sites, args.chi, None)]
    cases = [(l, c, model) for l, c, _ in grid for model in ([args.model] if args.model else MODELS)]
    print(json.dumps(write_fixtures(args.directory, cases, args.seed), sort_keys=True))
