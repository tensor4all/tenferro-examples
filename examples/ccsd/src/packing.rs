//! Zero-based triangular storage for real chemist integrals (ac|bd).

pub(crate) fn pair_index(p: usize, q: usize) -> usize {
    let m = p.max(q);
    m * (m + 1) / 2 + p.min(q)
}

pub(crate) fn idx8(a: usize, c: usize, b: usize, d: usize) -> usize {
    pair_index(pair_index(a, c), pair_index(b, d))
}

/// Fill [a, local_c, b, d] in column-major order, retaining the allocation.
pub(crate) fn unpack_c_tile(
    packed: &[f64],
    nv: usize,
    c0: usize,
    width: usize,
    tile: &mut Vec<f64>,
) {
    tile.clear();
    // CONTRACTION-LOOP-OK: decode the s8 indices, with a contiguous in memory.
    for d in 0..nv {
        // CONTRACTION-LOOP-OK: second pair of the packed integral.
        for b in 0..nv {
            // CONTRACTION-LOOP-OK: expand only the requested c range.
            for c in c0..c0 + width {
                tile.extend((0..nv).map(|a| packed[idx8(a, c, b, d)]));
            }
        }
    }
}

pub(crate) fn unpack_full_vvvv(packed: &[f64], nv: usize) -> Vec<f64> {
    let mut dense = Vec::with_capacity(nv.pow(4));
    unpack_c_tile(packed, nv, 0, nv, &mut dense);
    dense
}

#[cfg(test)]
mod tests;
