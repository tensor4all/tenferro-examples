//! Fixed active-space contract for PySCF's real _ChemistsERIs (cc/ccsd.py).

use crate::Result;
use serde::Deserialize;
use std::{fs, path::Path};
use tenferro_tensor::Tensor;

pub(crate) const NO: usize = 4;
pub(crate) const NV: usize = 8;
const NMO: usize = NO + NV;

#[derive(Deserialize)]
struct Metadata {
    n_occ: usize,
    n_vir: usize,
    basis: String,
    frozen: usize,
    layout: String,
    integral_notation: String,
    s8_packing: String,
    bin_sha256: String,
    bin_bytes: usize,
    tensors: Vec<Descriptor>,
}

#[derive(Deserialize)]
struct Descriptor {
    name: String,
    shape: Vec<usize>,
    offset_elems: usize,
    len_elems: usize,
}

pub(crate) struct Amplitudes {
    pub t1: Tensor,
    pub t2: Tensor,
}

pub(crate) struct Fixture {
    pub fock: Tensor,
    pub oooo: Tensor,
    pub ovoo: Tensor,
    pub oovv: Tensor,
    pub ovvo: Tensor,
    pub ovov: Tensor,
    pub ovvv: Tensor,
    pub vvvv_s8: Vec<f64>,
    pub initial: Amplitudes,
    pub reference: Amplitudes,
    pub w_ref: Tensor,
    pub e_init: f64,
    pub e_ref: f64,
    pub e_rhf: f64,
}

impl Fixture {
    pub fn load(directory: Option<&Path>) -> Result<Self> {
        let dir = directory.unwrap_or(Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/fixtures")));
        let stem = dir.join("h2o_631g_frozen1");
        let metadata = serde_json::from_slice(&fs::read(stem.with_extension("json"))?)?;
        Self::decode(metadata, &fs::read(stem.with_extension("bin"))?)
    }

    fn decode(meta: Metadata, bytes: &[u8]) -> Result<Self> {
        if meta.layout != "column-major"
            || meta.integral_notation != "chemist (pq|rs)"
            || meta.s8_packing
                != "pair(pair(a,c),pair(b,d)), pair(p,q)=max(p,q)*(max(p,q)+1)//2+min(p,q)"
            || (meta.n_occ, meta.n_vir) != (NO, NV)
            || meta.frozen != 1
            || meta.basis != "6-31G"
        {
            return Err("unexpected active space, layout or integral convention".into());
        }
        if meta.bin_bytes != bytes.len() {
            return Err("fixture byte count mismatch".into());
        }
        if sha256(bytes) != meta.bin_sha256 {
            return Err("fixture SHA-256 mismatch".into());
        }
        let mut descriptors = meta.tensors.into_iter();
        let mut offset = 0;
        let mut take = |name: &str, shape: &[usize]| -> Result<Tensor> {
            let desc = descriptors
                .next()
                .ok_or_else(|| format!("missing {name}"))?;
            let len = shape.iter().product::<usize>();
            if desc.name != name
                || desc.shape != shape
                || desc.offset_elems != offset
                || desc.len_elems != len
            {
                return Err(format!("bad fixture descriptor for {name}").into());
            }
            let block = bytes
                .get(offset * 8..(offset + len) * 8)
                .ok_or_else(|| format!("truncated {name}"))?;
            offset += len;
            // CONTRACTION-LOOP-OK: decode each little-endian f64 once.
            let data: Vec<_> = block
                .as_chunks::<8>()
                .0
                .iter()
                .map(|word| f64::from_le_bytes(*word))
                .collect();
            if !data.iter().all(|x| x.is_finite()) {
                return Err(format!("non-finite {name}").into());
            }
            Ok(Tensor::from_vec_col_major(shape, data)?)
        };
        let fixture = Self {
            fock: take("fock", &[NMO, NMO])?,
            oooo: take("eris_oooo", &[NO; 4])?,
            ovoo: take("eris_ovoo", &[NO, NV, NO, NO])?,
            oovv: take("eris_oovv", &[NO, NO, NV, NV])?,
            ovvo: take("eris_ovvo", &[NO, NV, NV, NO])?,
            ovov: take("eris_ovov", &[NO, NV, NO, NV])?,
            ovvv: take("eris_ovvv", &[NO, NV, NV, NV])?,
            vvvv_s8: take("eris_vvvv_s8", &[666])?.into_vec_col_major()?.1,
            initial: Amplitudes {
                t1: take("t1_init", &[NO, NV])?,
                t2: take("t2_init", &[NO, NO, NV, NV])?,
            },
            reference: Amplitudes {
                t1: take("t1_ref", &[NO, NV])?,
                t2: take("t2_ref", &[NO, NO, NV, NV])?,
            },
            w_ref: take("w_vvvv_ref", &[NO, NO, NV, NV])?,
            e_init: take("e_corr_init", &[1])?.as_slice::<f64>()?[0],
            e_ref: take("e_corr_ref", &[1])?.as_slice::<f64>()?[0],
            e_rhf: take("e_rhf", &[1])?.as_slice::<f64>()?[0],
        };
        if descriptors.next().is_some() || offset * 8 != bytes.len() {
            return Err("trailing fixture descriptors or data".into());
        }
        Ok(fixture)
    }
}

// FIPS 180-4 §§4.2.2, 5 and 6.2. One-shot checksum for the small fixture.
fn sha256(bytes: &[u8]) -> String {
    #[rustfmt::skip]
    const K: [u32;64] = [
        0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
        0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
        0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
        0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
        0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
        0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
        0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
        0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2,
    ];
    let mut state: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let mut padded = bytes.to_vec();
    padded.push(0x80);
    padded.resize((padded.len() + 8).next_multiple_of(64) - 8, 0);
    padded.extend_from_slice(&((bytes.len() as u64) * 8).to_be_bytes());
    // CONTRACTION-LOOP-OK: hash 512-bit message blocks.
    for block in padded.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        // CONTRACTION-LOOP-OK: read initial schedule words.
        for (word, chunk) in w.iter_mut().zip(block.as_chunks::<4>().0) {
            *word = u32::from_be_bytes(*chunk);
        }
        // CONTRACTION-LOOP-OK: expand SHA-256 message schedule.
        for t in 16..64 {
            let x = w[t - 15];
            let y = w[t - 2];
            let s0 = x.rotate_right(7) ^ x.rotate_right(18) ^ (x >> 3);
            let s1 = y.rotate_right(17) ^ y.rotate_right(19) ^ (y >> 10);
            w[t] = w[t - 16]
                .wrapping_add(s0)
                .wrapping_add(w[t - 7])
                .wrapping_add(s1);
        }
        let mut work = state;
        // CONTRACTION-LOOP-OK: SHA-256 compression rounds.
        for (k, word) in K.into_iter().zip(w) {
            let [a, b, c, d, e, f, g, h] = work;
            let sum1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let sum0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let choose = (e & f) ^ (!e & g);
            let majority = (a & b) ^ (a & c) ^ (b & c);
            let t1 = h
                .wrapping_add(sum1)
                .wrapping_add(choose)
                .wrapping_add(k)
                .wrapping_add(word);
            let t2 = sum0.wrapping_add(majority);
            work = [t1.wrapping_add(t2), a, b, c, d.wrapping_add(t1), e, f, g];
        }
        // CONTRACTION-LOOP-OK: fold the working words into the digest.
        for (s, x) in state.iter_mut().zip(work) {
            *s = s.wrapping_add(x);
        }
    }
    use std::fmt::Write;
    let mut hex = String::with_capacity(64);
    // CONTRACTION-LOOP-OK: hexadecimal digest encoding.
    for word in state {
        write!(hex, "{word:08x}").expect("writing to String");
    }
    hex
}

#[cfg(test)]
mod tests;
