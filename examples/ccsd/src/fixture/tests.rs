use super::*;

const BIN: &[u8] = include_bytes!("../../fixtures/h2o_631g_frozen1.bin");

fn metadata() -> Metadata {
    serde_json::from_str(include_str!("../../fixtures/h2o_631g_frozen1.json")).unwrap()
}

#[test]
fn fips_sha256_vectors() {
    assert_eq!(
        sha256(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(
        sha256(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
    );
}

#[test]
fn reject_corruption_and_truncation() {
    let mut damaged = BIN.to_vec();
    damaged[17] ^= 1;
    assert!(Fixture::decode(metadata(), &damaged)
        .err()
        .unwrap()
        .to_string()
        .contains("SHA-256"));
    assert!(Fixture::decode(metadata(), &BIN[8..])
        .err()
        .unwrap()
        .to_string()
        .contains("byte count"));
    let mut meta = metadata();
    meta.bin_sha256.clear();
    assert!(Fixture::decode(meta, BIN).is_err());
}

#[test]
fn reject_invalid_layout_and_descriptors() {
    let mut meta = metadata();
    meta.layout = "row-major".into();
    assert!(Fixture::decode(meta, BIN).is_err());
    let mut meta = metadata();
    meta.tensors[2].shape.swap(0, 1);
    assert!(Fixture::decode(meta, BIN).is_err());
    let mut meta = metadata();
    meta.tensors[5].offset_elems += 1;
    assert!(Fixture::decode(meta, BIN).is_err());
    let mut meta = metadata();
    meta.tensors[7].len_elems -= 1;
    assert!(Fixture::decode(meta, BIN).is_err());
    let mut meta = metadata();
    meta.tensors.pop();
    assert!(Fixture::decode(meta, BIN).is_err());
}

#[test]
fn amplitudes_exercise_both_ranks() -> Result<()> {
    let f = Fixture::load(None)?;
    assert_eq!(f.vvvv_s8.len(), 666);
    assert!(f
        .initial
        .t1
        .as_slice::<f64>()?
        .iter()
        .any(|x| x.abs() > 1e-3));
    assert!(f
        .initial
        .t2
        .as_slice::<f64>()?
        .iter()
        .any(|x| x.abs() > 1e-2));
    Ok(())
}
