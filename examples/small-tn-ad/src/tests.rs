use super::*;
use crate::verify::*;
use std::fs;
use tenferro_tensor::Complex64 as C;

#[test]
fn tier0_ed_phase_scale_and_eager() -> Result<()> {
    algebraic_checks(true)
}

#[test]
fn tier0_missing_conj_breaks_energy_and_gradient() -> Result<()> {
    missing_conj_check()
}

#[test]
fn tier1_all_complex_coordinates() -> Result<()> {
    for model in Model::ALL {
        finite_difference(model)?;
    }
    Ok(())
}

#[test]
fn tier2_variational_adam() -> Result<()> {
    adam_check(30)?;
    adam_check(300)
}

#[test]
fn sha256_standard_vectors() {
    assert_eq!(
        model::sha256(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        model::sha256(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    // Exactly 56 bytes require two blocks after padding.
    assert_eq!(
        model::sha256(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
    );
}

#[test]
fn fixture_layout_integrity_and_invalid_data() -> Result<()> {
    let f = Fixture::new(5, 3, Model::ComplexDm, SEED)?;
    let dims = [1, 2, 3, 3, 2, 1];
    let path = std::env::temp_dir().join(format!("small-tn-{}.bin", std::process::id()));
    let digest = f.write(&path)?;
    let decoded = Fixture::read(&path, &digest)?;
    let mut bytes = fs::read(&path)?;
    assert!(Fixture::read(&path, &"0".repeat(64)).is_err());
    fs::remove_file(&path)?;
    assert_eq!(decoded.model, f.model);
    assert_eq!((decoded.sites.len(), decoded.chi), (5, 3));
    let mut offset = 56;
    for (i, (a, b)) in f.sites.iter().zip(&decoded.sites).enumerate() {
        assert_eq!(a.shape(), &[dims[i], 2, dims[i + 1]]);
        assert_eq!(a.shape(), b.shape());
        assert_eq!(a.as_slice::<C>()?, b.as_slice::<C>()?);
        offset += a.as_slice::<C>()?.len() * 16;
    }
    assert_eq!(offset, bytes.len());
    // Site one follows four complex entries. (a,s,b)=(1,0,2) has F offset 9.
    let pos = 56 + (4 + 9) * 16;
    let word = |start| f64::from_le_bytes(bytes[start..start + 8].try_into().unwrap());
    let entry = C::new(word(pos), word(pos + 8));
    assert_eq!(entry, decoded.sites[1].as_slice::<C>()?[9]);
    assert!(Fixture::decode(&bytes[..offset - 1]).is_err());
    assert!(Fixture::decode(&bytes[..offset - 16]).is_err());
    bytes[56..64].copy_from_slice(&f64::NAN.to_le_bytes());
    assert!(Fixture::decode(&bytes).is_err());
    assert!(Fixture::new(1, 4, f.model, SEED).is_err());
    assert!(Fixture::new(2, 0, f.model, SEED).is_err());
    println!("fixture L=5 chi=3 bytes={offset} SHA-256={digest} roundtrip=bitwise");
    Ok(())
}

#[test]
fn known_product_state_and_json_telemetry() -> Result<()> {
    // Independently packed with Python struct "<QQ5d8d" for i |up down>.
    let path = std::env::temp_dir().join(format!("small-tn-product-{}.bin", std::process::id()));
    let tensor = |a, b| tenferro_tensor::Tensor::from_vec_col_major(vec![1, 2, 1], vec![a, b]);
    let f = Fixture {
        model: Model::Heisenberg,
        chi: 1,
        sites: vec![tensor(C::ONE, C::ZERO)?, tensor(C::ZERO, C::I)?],
    };
    let hash = f.write(&path)?;
    let mut bytes = fs::read(&path)?;
    fs::remove_file(&path)?;
    assert_eq!(
        hash,
        "b6ec51f490087059b433c4dc1cbd4eae0de2d28283bb666dde53aec395b47f07"
    );
    let f = Fixture::decode(&bytes)?;
    bytes[56..64].copy_from_slice(&0_f64.to_le_bytes());
    assert!(Fixture::decode(&bytes).is_err());
    let report = serde_json::to_value(benchmark(f, Some(hash), 4, 0)?)?;
    let routes = &report["measurements"];
    let traced = &routes["tenferro_traced"];
    let total: u64 = [
        "trace_ns",
        "ad_ns",
        "compile_ns",
        "prepare_ns",
        "first_run_ns",
    ]
    .map(|phase| traced[phase].as_u64().unwrap())
    .iter()
    .sum();
    assert_eq!(total, traced["time_to_first_grad_ns"]);
    for route in [traced, &routes["tenferro_eager"]] {
        let first = &route["first"];
        assert_eq!(first["energy"], serde_json::json!([-0.25, 0.0]));
        assert_eq!(first["norm"], serde_json::json!([1.0, 0.0]));
        assert_eq!(
            first["gradient"],
            serde_json::json!([[[0.0, 0.0], [0.0, 0.0]], [[0.0, 0.0], [0.0, 0.0]]])
        );
        let stats = &route["iter_ns"];
        let mut samples: Vec<u64> = serde_json::from_value(stats["samples"].clone())?;
        samples.sort_unstable();
        assert_eq!(samples.len(), 4);
        assert_eq!(stats["min"], samples[0]);
        assert_eq!(stats["median"], (samples[1] + samples[2]) as f64 / 2.);
        assert_eq!(stats["max"], samples[3]);
    }
    println!(
        "product chi=1 energy=-0.25 norm=1 max_abs_g=0 SHA-256={} timing_sum_err_ns=0",
        report["fixture_sha256"]
    );
    Ok(())
}
