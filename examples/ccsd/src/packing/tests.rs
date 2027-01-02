use super::*;

#[test]
fn pair_order_and_eightfold_symmetry() {
    assert_eq!(pair_index(7, 7), 35);
    assert_eq!(idx8(7, 7, 7, 7), 665);
    assert_eq!(idx8(2, 1, 3, 0), 25);
    let n = idx8(2, 1, 3, 0);
    assert_eq!(
        [
            idx8(1, 2, 3, 0),
            idx8(2, 1, 0, 3),
            idx8(1, 2, 0, 3),
            idx8(3, 0, 2, 1),
            idx8(0, 3, 2, 1),
            idx8(3, 0, 1, 2),
            idx8(0, 3, 1, 2)
        ],
        [n; 7]
    );
}

#[test]
fn short_tile_reuses_storage_and_has_compact_strides() {
    let packed: Vec<_> = (0..666).map(f64::from).collect();
    let dense = unpack_full_vvvv(&packed, 8);
    let mut tile = Vec::with_capacity(8 * 3 * 8 * 8);
    let allocation = tile.as_ptr();
    unpack_c_tile(&packed, 8, 0, 3, &mut tile);
    unpack_c_tile(&packed, 8, 6, 2, &mut tile);
    assert_eq!(tile.as_ptr(), allocation);
    assert_eq!(tile.len(), 8 * 2 * 8 * 8);
    // CONTRACTION-LOOP-OK: compare the last two c columns for each (b,d).
    for (tail, all) in tile
        .as_chunks::<16>()
        .0
        .iter()
        .zip(dense.as_chunks::<64>().0)
    {
        assert_eq!(tail, &all[48..]);
    }
}
