//! Open spin-1/2 chain. The first physical index is the least significant bit
//! of a dense basis state. All buffers have the leftmost axis contiguous.

use serde::Serialize;
use std::{fs, io::Write, path::Path};
use tenferro_cpu::CpuEngine;
use tenferro_linalg::LinalgOps;
use tenferro_runtime::{CoreOps, DotGeneralConfig};
use tenferro_tensor::{Complex64 as C, SliceConfig, Tensor};

use crate::Result;

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub(crate) enum Model {
    Heisenberg,
    ComplexDm,
}

impl Model {
    pub(crate) const ALL: [Self; 2] = [Self::Heisenberg, Self::ComplexDm];

    // J, Jz, Dz, hx, hz in fixture order.
    fn parameters(self) -> [f64; 5] {
        match self {
            Self::Heisenberg => [1., 1., 0., 0., 0.],
            Self::ComplexDm => [1., 0.8, 0.3, 0.2, 0.1],
        }
    }

    pub(crate) fn mpo(self, len: usize) -> Result<Vec<Tensor>> {
        let [j, jz, dz, hx, hz] = self.parameters();
        let zero = C::ZERO;
        let half = C::new(0.5, 0.);
        // Each block is [bra, ket], stored by columns: (00, 10, 01, 11).
        let id = [C::ONE, zero, zero, C::ONE];
        let plus = [zero, zero, C::ONE, zero];
        let minus = [zero, C::ONE, zero, zero];
        let z = [half, zero, zero, -half];
        let field = [-hz * half, -hx * half, -hx * half, hz * half];
        let blocks = [
            (0, 0, id),
            (1, 0, plus),
            (2, 0, minus),
            (3, 0, z),
            (4, 0, field),
            (4, 1, minus.map(|x| x * C::new(j, -dz) / 2.)),
            (4, 2, plus.map(|x| x * C::new(j, dz) / 2.)),
            (4, 3, z.map(|x| x * jz)),
            (4, 4, id),
        ];
        let mut mpo = Vec::with_capacity(len);
        for site in 0..len {
            let start = if site == 0 { 4 } else { 0 };
            let left = 5 - start;
            let right = if site + 1 == len { 1 } else { 5 };
            let mut data = vec![zero; left * 4 * right];
            for (w, v, block) in blocks {
                if w >= start && v < right {
                    for (pair, value) in block.into_iter().enumerate() {
                        data[w - start + left * (pair + 4 * v)] = value;
                    }
                }
            }
            mpo.push(Tensor::from_vec_col_major(vec![left, 2, 2, right], data)?);
        }
        Ok(mpo)
    }
}

pub(crate) fn axes(lhs: &[usize], rhs: &[usize]) -> DotGeneralConfig {
    DotGeneralConfig {
        lhs_contracting_dims: lhs.into(),
        rhs_contracting_dims: rhs.into(),
        lhs_batch_dims: Default::default(),
        rhs_batch_dims: Default::default(),
    }
}

fn shapes(len: usize, chi: usize) -> Result<impl Iterator<Item = [usize; 3]>> {
    if len < 2 || chi == 0 {
        return Err(format!("require L >= 2 and chi >= 1, got L={len}, chi={chi}").into());
    }
    let bond = move |i: usize| {
        let k = i.min(len - i);
        if k >= usize::BITS as usize {
            chi
        } else {
            chi.min(1 << k)
        }
    };
    Ok((0..len).map(move |i| [bond(i), 2, bond(i + 1)]))
}

fn count([a, _, b]: [usize; 3]) -> Result<usize> {
    a.checked_mul(2)
        .and_then(|n| n.checked_mul(b))
        .ok_or_else(|| format!("site size overflow [{a},2,{b}]").into())
}

fn splitmix64(state: &mut u64) -> f64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    let bits = (z ^ (z >> 31)) >> 11;
    bits as f64 / (1_u64 << 52) as f64 - 1.
}

pub(crate) fn ones(rank: usize) -> Result<Tensor> {
    Ok(Tensor::from_vec_col_major(vec![1; rank], vec![C::ONE])?)
}

fn norm_squared(sites: &[Tensor], engine: &mut CpuEngine) -> Result<C> {
    let mut n = ones(2)?;
    for a in sites {
        let t = n.dot_general(a, axes(&[1], &[0]), engine)?;
        n = a
            .conj(engine)?
            .dot_general(&t, axes(&[0, 1], &[0, 1]), engine)?;
    }
    checked_norm(&n, sites.len())
}

fn checked_norm(n: &Tensor, len: usize) -> Result<C> {
    let den = n.as_slice::<C>()?[0];
    if !den.is_finite() || den.re <= 0. || den.im.abs() >= 1e-14 * den.re {
        return Err(format!("invalid norm for L={len}: {den}").into());
    }
    Ok(den)
}

// Only fixture generation needs a reproducible reduction tree. Different
// GEMM kernels can move the final scale by one ulp. Sum tensor outer products
// in increasing column-major k order, exactly as in fixture.py. The timed
// graphs and Adam continue to use full dot_general contractions.
fn ordered_product(x: &Tensor, y: &Tensor, engine: &mut CpuEngine) -> Result<Tensor> {
    let (m, k, n) = (x.shape()[0], x.shape()[1], y.shape()[1]);
    assert_eq!(y.shape()[0], k);
    let term = |i, engine: &mut CpuEngine| -> Result<Tensor> {
        let col = x.slice(
            SliceConfig {
                starts: vec![0, i],
                limits: vec![m, i + 1],
                strides: vec![1, 1],
            },
            engine,
        )?;
        let row = y.slice(
            SliceConfig {
                starts: vec![i, 0],
                limits: vec![i + 1, n],
                strides: vec![1, 1],
            },
            engine,
        )?;
        Ok(col.mul(&row, engine)?)
    };
    let mut sum = term(0, engine)?;
    for i in 1..k {
        sum = sum.add(&term(i, engine)?, engine)?;
    }
    Ok(sum)
}

fn initial_norm(sites: &[Tensor], engine: &mut CpuEngine) -> Result<C> {
    let mut n = ones(2)?;
    for a in sites {
        let (l, r) = (a.shape()[0], a.shape()[2]);
        let ket = a.reshape(&[l, 2 * r], engine)?;
        let t = ordered_product(&n, &ket, engine)?.reshape(&[2 * l, r], engine)?;
        let bra = a
            .conj(engine)?
            .reshape(&[2 * l, r], engine)?
            .transpose(&[1, 0], engine)?;
        n = ordered_product(&bra, &t, engine)?;
    }
    checked_norm(&n, sites.len())
}

/// Rescale all sites by the same real number outside the differentiation tape.
pub(crate) fn normalize(sites: &mut [Tensor], engine: &mut CpuEngine) -> Result<()> {
    let den = norm_squared(sites, engine)?;
    rescale(sites, den)
}

fn rescale(sites: &mut [Tensor], den: C) -> Result<()> {
    let factor = den.re.powf(-0.5 / sites.len() as f64);
    for a in sites {
        for z in a.as_slice_mut::<C>()? {
            *z *= factor;
        }
    }
    Ok(())
}

pub(crate) struct Fixture {
    pub(crate) model: Model,
    pub(crate) chi: usize,
    pub(crate) sites: Vec<Tensor>,
}

impl Fixture {
    pub(crate) fn new(len: usize, chi: usize, model: Model, mut seed: u64) -> Result<Self> {
        let mut sites = Vec::new();
        for shape in shapes(len, chi)? {
            let scale = (4. * shape[2] as f64).sqrt().recip();
            let data = (0..count(shape)?)
                .map(|_| C::new(splitmix64(&mut seed), splitmix64(&mut seed)) * scale)
                .collect();
            sites.push(Tensor::from_vec_col_major(shape.to_vec(), data)?);
        }
        let mut engine = CpuEngine::serial();
        let den = initial_norm(&sites, &mut engine)?;
        rescale(&mut sites, den)?;
        Ok(Self { model, chi, sites })
    }

    /// Header `<QQ5d` (L, chi, J, Jz, Dz, hx, hz), followed by L arrays of
    /// `<dd` pairs (re, im), offset `a + D_l * (s + 2*b)` within each site.
    pub(crate) fn write(&self, path: &Path) -> Result<String> {
        let mut bytes = Vec::new();
        bytes.extend((self.sites.len() as u64).to_le_bytes());
        bytes.extend((self.chi as u64).to_le_bytes());
        for value in self.model.parameters() {
            bytes.extend(value.to_le_bytes());
        }
        for a in &self.sites {
            for z in a.as_slice::<C>()? {
                bytes.extend(z.re.to_le_bytes());
                bytes.extend(z.im.to_le_bytes());
            }
        }
        let hash = sha256(&bytes);
        fs::File::create_new(path)?.write_all(&bytes)?;
        Ok(hash)
    }

    pub(crate) fn read(path: &Path, expected: &str) -> Result<Self> {
        let bytes = fs::read(path)?;
        let actual = sha256(&bytes);
        if !actual.eq_ignore_ascii_case(expected) {
            return Err(format!("SHA-256 mismatch: expected {expected}, computed {actual}").into());
        }
        Self::decode(&bytes)
    }

    pub(super) fn decode(bytes: &[u8]) -> Result<Self> {
        let (words, tail) = bytes.as_chunks::<8>();
        if words.len() < 7 || !tail.is_empty() {
            return Err("truncated fixture header or incomplete f64".into());
        }
        let len = usize::try_from(u64::from_le_bytes(words[0]))?;
        let chi = usize::try_from(u64::from_le_bytes(words[1]))?;
        let params: [f64; 5] = std::array::from_fn(|i| f64::from_le_bytes(words[i + 2]));
        let model = Model::ALL
            .into_iter()
            .find(|m| m.parameters() == params)
            .ok_or_else(|| format!("unknown Hamiltonian {params:?}"))?;
        let mut rest = &words[7..];
        let mut sites = Vec::new();
        for shape in shapes(len, chi)? {
            let n = count(shape)?;
            if n > rest.len() / 2 {
                return Err(format!("incomplete site {} with shape {shape:?}", sites.len()).into());
            }
            let (site, remaining) = rest.split_at(2 * n);
            rest = remaining;
            let data: Vec<_> = site
                .as_chunks::<2>()
                .0
                .iter()
                .map(|p| C::new(f64::from_le_bytes(p[0]), f64::from_le_bytes(p[1])))
                .collect();
            if data.iter().any(|z| !z.is_finite()) {
                return Err(format!("non-finite site {}", sites.len()).into());
            }
            sites.push(Tensor::from_vec_col_major(shape.to_vec(), data)?);
        }
        if !rest.is_empty() {
            return Err(format!("{} trailing fixture bytes", rest.len() * 8).into());
        }
        // A shared fixture is immutable. Reject a bad norm before dividing by it.
        let mut engine = CpuEngine::serial();
        let den = norm_squared(&sites, &mut engine)?;
        if (den - C::ONE).norm() >= 1e-12 {
            return Err(format!("input fixture is not normalized: {den}").into());
        }
        Ok(Self { model, chi, sites })
    }
}

/// FIPS 180-4 §§4–6, SHA-256 over the exact fixture bytes.
pub(super) fn sha256(bytes: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut state: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let (blocks, tail) = bytes.as_chunks::<64>();
    let mut padding = [0_u8; 128];
    let end = if tail.len() < 56 { 64 } else { 128 };
    padding[..tail.len()].copy_from_slice(tail);
    padding[tail.len()] = 0x80;
    let bits = (bytes.len() as u64)
        .checked_mul(8)
        .expect("SHA-256 input exceeds 2^64-1 bits");
    padding[end - 8..end].copy_from_slice(&bits.to_be_bytes());

    for block in blocks.iter().chain(padding[..end].as_chunks::<64>().0) {
        let mut w = [0_u32; 64];
        for (word, chunk) in w.iter_mut().zip(block.as_chunks::<4>().0) {
            *word = u32::from_be_bytes(*chunk);
        }
        for i in 16..64 {
            let (x, y) = (w[i - 15], w[i - 2]);
            let s0 = x.rotate_right(7) ^ x.rotate_right(18) ^ (x >> 3);
            let s1 = y.rotate_right(17) ^ y.rotate_right(19) ^ (y >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let mut v = state;
        for (k, word) in K.into_iter().zip(w) {
            let [a, b, c, d, e, f, g, h] = v;
            let ch = (e & f) ^ (!e & g);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(k)
                .wrapping_add(word);
            let t2 = s0.wrapping_add(maj);
            v = [t1.wrapping_add(t2), a, b, c, d.wrapping_add(t1), e, f, g];
        }
        for (h, x) in state.iter_mut().zip(v) {
            *h = h.wrapping_add(x);
        }
    }
    state.map(|h| format!("{h:08x}")).concat()
}

/// Build H directly by acting on basis kets, independently of the MPO blocks.
pub(crate) fn exact(f: &Fixture) -> Result<(C, f64)> {
    let len = f.sites.len();
    if !(2..=8).contains(&len) {
        return Err(format!("ED requires 2 <= L <= 8, got {len}").into());
    }
    let dim = 1 << len;
    let [j, jz, dz, hx, hz] = f.model.parameters();
    let mut h = vec![C::ZERO; dim * dim];
    for (ket, col) in h.chunks_exact_mut(dim).enumerate() {
        let spin = |i: usize| if ket & (1 << i) == 0 { 0.5 } else { -0.5 };
        for i in 0..len {
            col[ket].re -= hz * spin(i);
            col[ket ^ (1 << i)].re -= 0.5 * hx;
        }
        for i in 0..len - 1 {
            col[ket].re += jz * spin(i) * spin(i + 1);
            if spin(i) != spin(i + 1) {
                // Down-up -> up-down is S+ S- with +i Dz/2.
                col[ket ^ (3 << i)] = C::new(j / 2., -dz * spin(i));
            }
        }
    }
    let mut engine = CpuEngine::serial();
    let h = Tensor::from_vec_col_major(vec![dim, dim], h)?;
    let mut psi = ones(2)?;
    for (i, a) in f.sites.iter().enumerate() {
        psi = psi
            .dot_general(a, axes(&[1], &[0]), &mut engine)?
            .reshape(&[2 << i, a.shape()[2]], &mut engine)?;
    }
    let hpsi = h.dot_general(&psi, axes(&[1], &[0]), &mut engine)?;
    let bra = psi.conj(&mut engine)?;
    let mut overlap = |x: &Tensor| -> Result<C> {
        Ok(bra
            .dot_general(x, axes(&[0, 1], &[0, 1]), &mut engine)?
            .as_slice::<C>()?[0])
    };
    let energy = overlap(&hpsi)? / overlap(&psi)?;
    let spectrum = h.eigvalsh(&mut engine)?;
    let values = spectrum.as_slice::<f64>()?;
    if !energy.is_finite() || !values.iter().all(|x| x.is_finite()) {
        return Err(format!("non-finite ED result for L={len}").into());
    }
    let ground = values
        .iter()
        .copied()
        .min_by(f64::total_cmp)
        .ok_or("empty ED spectrum")?;
    Ok((energy, ground))
}
