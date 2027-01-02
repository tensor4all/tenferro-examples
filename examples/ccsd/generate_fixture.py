"""Generate the Rust oracle with PySCF's pyscf/cc/ccsd.py _ChemistsERIs API."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pyscf
from pyscf import ao2mo, cc, gto, scf

GEOMETRY = "O 0.0 0.0 0.0; H 0.0 0.757 0.587; H 0.0 -0.812 0.531"
BASIS = "6-31G"
FROZEN = 1
STEM = Path(__file__).resolve().parent / "fixtures" / "h2o_631g_frozen1"


def pair(p, q):
    m = np.maximum(p, q)
    return m * (m + 1) // 2 + np.minimum(p, q)


def pack_vvvv(eris, nv):
    # In-core AO-to-MO transformation computes both triangles independently.
    # Keep the original s4 integrals for every PySCF and NumPy reference.
    raw = eris.vvvv
    assert raw.shape == (36, 36)
    dense = ao2mo.restore(1, eris.vvvv, nv)
    packed = raw[np.tril_indices(36)]
    assert packed.shape == (666,)
    np.testing.assert_array_equal(packed, ao2mo.restore(8, raw, nv))

    a, c, b, d = np.ogrid[:nv, :nv, :nv, :nv]
    ac, bd = pair(a, c), pair(b, d)
    unpacked = packed[pair(ac, bd)]
    canonical = ao2mo.restore(1, ao2mo.restore(8, raw, nv), nv)
    assert np.max(np.abs(unpacked - canonical)) == 0.0
    assert unpacked.tobytes() == canonical.tobytes()
    # Every stored entry must also agree exactly with the original s4 data.
    lower = ac >= bd
    assert unpacked[lower].tobytes() == dense[lower].tobytes()
    discrepancy = float(np.max(np.abs(unpacked - dense)))
    assert discrepancy == np.max(np.abs(raw - raw.T))
    return packed, dense, discrepancy


def main():
    mol = gto.M(atom=GEOMETRY, unit="Angstrom", basis=BASIS, symmetry=False)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    assert mf.converged
    mycc = cc.CCSD(mf, frozen=FROZEN)
    eris = mycc.ao2mo()
    no, nv = int(mycc.nocc), int(mycc.nmo - mycc.nocc)
    assert (no, nv) == (4, 8)
    assert eris.fock.shape == (12, 12)
    np.testing.assert_array_equal(eris.mo_energy, eris.fock.diagonal())
    assert eris.ovvv.shape == (no, nv, 36)
    packed, dense, discrepancy = pack_vvvv(eris, nv)

    # init_amps also supplies small off-diagonal Fock singles. Start at zero.
    _, _, mp2 = mycc.init_amps(eris)
    t1, t2 = mycc.update_amps(np.zeros((no, nv)), mp2, eris)
    assert np.max(np.abs(t1)) > 1e-3
    assert np.max(np.abs(t2)) > 1e-2
    tau = t2 + np.einsum("ia,jb->ijab", t1, t1)
    w = np.einsum("ijcd,acbd->ijab", tau, dense)
    t1_ref, t2_ref = mycc.update_amps(t1, t2, eris)

    tensors = {"fock": eris.fock}
    # CONTRACTION-LOOP-OK: validate the chemist blocks and expand ovvv's last pair.
    for axes in ("oooo", "ovoo", "oovv", "ovvo", "ovov", "ovvv"):
        arr = eris.get_ovvv() if axes == "ovvv" else getattr(eris, axes)
        assert arr.shape == tuple(no if x == "o" else nv for x in axes)
        tensors[f"eris_{axes}"] = arr
    tensors.update(
        eris_vvvv_s8=packed,
        t1_init=t1,
        t2_init=t2,
        t1_ref=t1_ref,
        t2_ref=t2_ref,
        w_vvvv_ref=w,
        e_corr_init=np.array([mycc.energy(t1, t2, eris)]),
        e_corr_ref=np.array([mycc.energy(t1_ref, t2_ref, eris)]),
        e_rhf=np.array([mf.e_tot]),
    )

    payload = bytearray()
    descriptors = []
    # CONTRACTION-LOOP-OK: serialize contiguous little-endian f64 blocks.
    for name, arr in tensors.items():
        assert np.isfinite(arr).all()
        descriptors.append(
            dict(name=name, shape=arr.shape, offset_elems=len(payload) // 8, len_elems=arr.size)
        )
        payload.extend(np.asfortranarray(arr, dtype="<f8").tobytes(order="F"))
    metadata = dict(
        pyscf_version=pyscf.__version__,
        numpy_version=np.__version__,
        geometry_angstrom=GEOMETRY,
        basis=BASIS,
        frozen=FROZEN,
        n_occ=no,
        n_vir=nv,
        layout="column-major",
        integral_notation="chemist (pq|rs)",
        s8_packing="pair(pair(a,c),pair(b,d)), pair(p,q)=max(p,q)*(max(p,q)+1)//2+min(p,q)",
        raw_s4_max_abs_diff=discrepancy,
        regeneration_command="/tmp/ccsd-pyscf-venv/bin/python examples/ccsd/generate_fixture.py",
        bin_sha256=hashlib.sha256(payload).hexdigest(),
        bin_bytes=len(payload),
        tensors=descriptors,
    )
    STEM.parent.mkdir(exist_ok=True)
    STEM.with_suffix(".bin").write_bytes(payload)
    STEM.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(metadata["bin_sha256"], len(payload), "bytes, s4 discrepancy", discrepancy)


if __name__ == "__main__":
    main()
