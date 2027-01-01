//! File adapter for the local replay models and frame sets.
use std::{collections::HashSet, fs::File, io::BufReader, path::Path};

use serde::Deserialize;
use serde_json::json;

use crate::{
    ef::{self, Parameters},
    geometry::{Edge, Vec3},
    Result,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Dtype {
    F32,
    F64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Model {
    schema: String,
    normalization: String,
    parameters: Parameters,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Frame {
    #[serde(default)]
    subset_sha256: Option<String>,
    species: Vec<u32>,
    positions: Vec<Vec3>,
    cell: [Vec3; 3],
    pbc: [bool; 3],
    edges: Vec<Edge>,
}

/// Deterministic SHA-256 of the canonical little-endian frame descriptor:
/// `b"mace-frame-v1\0" || pbc[3] || cell[3][3] (f64 LE) || natoms (u64 LE) || species[N] (u32 LE) || positions[N][3] (f64 LE)`.
/// Negative zero (`-0.0`) is canonicalized to `+0.0`.
pub(crate) fn structure_sha256(
    positions: &[Vec3],
    cell: &[Vec3; 3],
    species: &[u32],
    pbc: [bool; 3],
) -> String {
    let mut bytes =
        Vec::with_capacity(14 + 3 + 9 * 8 + 8 + species.len() * 4 + positions.len() * 24);
    bytes.extend_from_slice(b"mace-frame-v1\0");
    for flag in pbc {
        bytes.push(u8::from(flag));
    }
    let push_f64 = |buf: &mut Vec<u8>, v: f64| {
        let canon = if v == 0.0 { 0.0 } else { v };
        buf.extend_from_slice(&canon.to_le_bytes());
    };
    for vec in cell {
        for &v in vec {
            push_f64(&mut bytes, v);
        }
    }
    bytes.extend_from_slice(&(positions.len() as u64).to_le_bytes());
    for &z in species {
        bytes.extend_from_slice(&z.to_le_bytes());
    }
    for pos in positions {
        for &v in pos {
            push_f64(&mut bytes, v);
        }
    }
    sha256_hex(&bytes)
}

/// Minimal FIPS 180-4 SHA-256 returning lowercase 64-char hex (no external crate).
pub(crate) fn sha256_hex(input: &[u8]) -> String {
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
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let bit_len = (input.len() as u64).wrapping_mul(8);
    let mut msg = Vec::with_capacity((input.len() + 9).div_ceil(64) * 64);
    msg.extend_from_slice(input);
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    let mut w = [0u32; 64];
    for chunk in msg.as_chunks::<64>().0 {
        for (i, &word) in chunk.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes(word);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        for (acc, v) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *acc = acc.wrapping_add(v);
        }
    }
    let mut out = String::with_capacity(64);
    for word in h {
        use std::fmt::Write;
        let _ = write!(&mut out, "{word:08x}");
    }
    out
}

fn load<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T> {
    let read = || -> Result<T> { Ok(serde_json::from_reader(BufReader::new(File::open(path)?))?) };
    read().map_err(|e| format!("{}: {e}", path.display()).into())
}

impl Model {
    fn validate(&self) -> Result<()> {
        if self.schema != "mace-ef-example-v1" {
            return Err(format!(
                "unsupported model schema {:?}; expected mace-ef-example-v1",
                self.schema
            )
            .into());
        }
        if self.normalization != "density-plus-one" {
            return Err(format!("unknown normalization {:?}", self.normalization).into());
        }
        let p = &self.parameters;
        let n = p.species.len();
        if n == 0 || p.species.contains(&0) || p.species.iter().collect::<HashSet<_>>().len() != n {
            return Err("invalid model species map".into());
        }
        for (name, values) in [
            ("embedding", &p.embedding),
            ("selector", &p.selector),
            ("atomic_energy", &p.atomic_energy),
        ]
        .into_iter()
        .chain(p.product.iter().flatten().map(|w| ("product weights", w)))
        {
            if values.len() != n {
                return Err(format!(
                    "invalid {name} dimensions: expected {n}, got {}",
                    values.len()
                )
                .into());
            }
            if values.iter().any(|v| !v.is_finite()) {
                return Err(format!("nonfinite parameter in {name}").into());
            }
        }
        if p.radial.iter().flatten().any(|v| !v.is_finite())
            || p.angular.iter().any(|v| !v.is_finite())
            || !p.residual.is_finite()
            || p.readout.iter().any(|v| !v.is_finite())
            || !p.pair.is_finite()
            || !p.scale.is_finite()
            || !p.shift.is_finite()
        {
            return Err("nonfinite scalar or radial model parameter".into());
        }
        if p.radial.iter().any(|r| r[2] < 0.) {
            return Err("negative density coefficient".into());
        }
        Ok(())
    }
}

impl Frame {
    fn validate(&self) -> Result<String> {
        let n = self.positions.len();
        if n == 0 || self.species.len() != n {
            return Err("invalid positions/species dimensions".into());
        }
        if self.positions.iter().flatten().any(|v| !v.is_finite())
            || self.cell.iter().flatten().any(|v| !v.is_finite())
        {
            return Err("nonfinite position or cell value".into());
        }
        let computed = structure_sha256(&self.positions, &self.cell, &self.species, self.pbc);
        if let Some(given) = &self.subset_sha256 {
            if given.len() != 64 || !given.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err("invalid structure hash".into());
            }
            if !given.eq_ignore_ascii_case(&computed) {
                return Err(format!(
                    "structure hash mismatch: declared {given}, computed {computed}"
                )
                .into());
            }
        }
        let mut unique = HashSet::new();
        for (i, &(src, dst, image)) in self.edges.iter().enumerate() {
            if src >= n
                || dst >= n
                || (src == dst && image == [0; 3])
                || image
                    .into_iter()
                    .zip(self.pbc)
                    .any(|(s, periodic)| !periodic && s != 0)
            {
                return Err(format!("invalid edge {i}: {src}->{dst}, image {image:?}").into());
            }
            if !unique.insert((src, dst, image)) {
                return Err(format!("duplicate edge {i}").into());
            }
        }
        for &(src, dst, image) in &self.edges {
            let opposite = image.map(|s| -i64::from(s));
            if opposite.iter().any(|&s| i32::try_from(s).is_err())
                || !unique.contains(&(dst, src, opposite.map(|s| s as i32)))
            {
                return Err(
                    format!("missing reverse edge for {src}->{dst}, image {image:?}").into(),
                );
            }
        }
        Ok(computed)
    }
}

pub(crate) fn run(model_path: &Path, frames_path: &Path, dtype: Dtype) -> Result<()> {
    let model: Model = load(model_path)?;
    model
        .validate()
        .map_err(|e| format!("{}: {e}", model_path.display()))?;
    let frames: Vec<Frame> = load(frames_path)?;
    if frames.is_empty() {
        return Err(format!("{}: empty frame set", frames_path.display()).into());
    }
    for (i, frame) in frames.into_iter().enumerate() {
        let evaluate = || -> Result<_> {
            let hash = frame.validate()?;
            let replay = match dtype {
                Dtype::F32 => ef::replay::<f32>,
                Dtype::F64 => ef::replay::<f64>,
            };
            let (energy, forces) = replay(
                &model.parameters,
                &frame.positions,
                &frame.cell,
                &frame.species,
                &frame.edges,
            )?;
            Ok((hash, energy, forces))
        };
        let (hash, energy, forces) =
            evaluate().map_err(|e| format!("{}: frame {}: {e}", frames_path.display(), i + 1))?;
        println!(
            "{}",
            json!({"subset_sha256": hash, "energy": energy, "forces": forces})
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn sample_model() -> Model {
        Model {
            schema: "mace-ef-example-v1".into(),
            normalization: "density-plus-one".into(),
            parameters: Parameters {
                species: vec![8, 14],
                embedding: vec![0.6, 0.9],
                selector: vec![0.8, 1.1],
                atomic_energy: vec![-0.12, -0.18],
                product: std::array::from_fn(|_| {
                    [vec![0.7, 0.8], vec![0.2, 0.3], vec![-0.05, 0.06]]
                }),
                radial: [[0.8, 0.1, 0.1], [0.6, 0.2, 0.2]],
                angular: [0.35; 2],
                residual: 0.25,
                readout: [0.4, 0.7, 0.3],
                pair: 0.12,
                scale: 1.2,
                shift: 0.02,
            },
        }
    }

    fn sample_frame() -> Frame {
        let positions = vec![[0., 0., 0.], [1., 0.5, 0.], [0., 1., 1.], [5., 9., 3.]];
        let cell = [[4., 0., 0.], [0., 20., 0.], [0., 0., 20.]];
        let species = vec![8, 14, 14, 8];
        let pbc = [true, false, false];
        let hash = structure_sha256(&positions, &cell, &species, pbc);
        Frame {
            subset_sha256: Some(hash),
            species,
            positions,
            cell,
            pbc,
            edges: vec![
                (0, 1, [0, 0, 0]),
                (1, 0, [0, 0, 0]),
                (0, 1, [-1, 0, 0]),
                (1, 0, [1, 0, 0]),
                (0, 2, [0, 0, 0]),
                (2, 0, [0, 0, 0]),
            ],
        }
    }

    #[test]
    fn sha256_matches_standard_test_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn model_validation_rejects_invalid_configs() {
        assert!(sample_model().validate().is_ok());

        let mut bad = sample_model();
        bad.schema = "wrong-schema".into();
        assert!(bad
            .validate()
            .unwrap_err()
            .to_string()
            .contains("unsupported model schema"));

        let mut bad = sample_model();
        bad.normalization = "other".into();
        assert!(bad
            .validate()
            .unwrap_err()
            .to_string()
            .contains("unknown normalization"));

        let mut bad = sample_model();
        bad.parameters.species = vec![8, 8];
        assert!(bad
            .validate()
            .unwrap_err()
            .to_string()
            .contains("invalid model species map"));

        let mut bad = sample_model();
        bad.parameters.embedding = vec![0.6];
        assert!(bad
            .validate()
            .unwrap_err()
            .to_string()
            .contains("invalid embedding dimensions"));

        let mut bad = sample_model();
        bad.parameters.embedding[0] = f64::NAN;
        assert!(bad
            .validate()
            .unwrap_err()
            .to_string()
            .contains("nonfinite"));

        let mut bad = sample_model();
        bad.parameters.scale = f64::INFINITY;
        assert!(bad
            .validate()
            .unwrap_err()
            .to_string()
            .contains("nonfinite"));

        let mut bad = sample_model();
        bad.parameters.radial[0][2] = -0.01;
        assert!(bad
            .validate()
            .unwrap_err()
            .to_string()
            .contains("negative density coefficient"));
    }

    #[test]
    fn frame_validation_rejects_invalid_inputs() {
        assert!(sample_frame().validate().is_ok());

        // Missing subset_sha256 is computed deterministically from frame geometry.
        let mut no_hash = sample_frame();
        no_hash.subset_sha256 = None;
        assert_eq!(
            no_hash.validate().unwrap(),
            sample_frame().subset_sha256.unwrap()
        );

        let mut bad = sample_frame();
        bad.subset_sha256 = Some("not-a-hash".into());
        assert!(bad
            .validate()
            .unwrap_err()
            .to_string()
            .contains("invalid structure hash"));

        let mut bad = sample_frame();
        bad.subset_sha256 = Some("0".repeat(64));
        assert!(bad
            .validate()
            .unwrap_err()
            .to_string()
            .contains("structure hash mismatch"));

        let mut bad = sample_frame();
        bad.species.pop();
        assert!(bad
            .validate()
            .unwrap_err()
            .to_string()
            .contains("invalid positions/species dimensions"));

        let mut bad = sample_frame();
        bad.positions[0][0] = f64::NAN;
        assert!(bad
            .validate()
            .unwrap_err()
            .to_string()
            .contains("nonfinite"));

        let mut bad = sample_frame();
        bad.edges.push((0, 0, [0, 0, 0]));
        assert!(bad
            .validate()
            .unwrap_err()
            .to_string()
            .contains("invalid edge"));

        let mut bad = sample_frame();
        bad.edges.push((0, 1, [0, 1, 0]));
        assert!(bad
            .validate()
            .unwrap_err()
            .to_string()
            .contains("invalid edge"));

        let mut bad = sample_frame();
        bad.edges.push((0, 1, [0, 0, 0]));
        assert!(bad
            .validate()
            .unwrap_err()
            .to_string()
            .contains("duplicate edge"));

        let mut bad = sample_frame();
        bad.edges.pop();
        assert!(bad
            .validate()
            .unwrap_err()
            .to_string()
            .contains("missing reverse edge"));
    }

    #[test]
    fn replay_run_handles_valid_and_error_files() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("mace-replay-test-{}", std::process::id()));
        fs::create_dir_all(&dir)?;
        let model_path = dir.join("model.json");
        let frames_path = dir.join("frames.json");

        let model_json = json!({
            "schema": "mace-ef-example-v1",
            "normalization": "density-plus-one",
            "parameters": {
                "species": [8, 14],
                "embedding": [0.6, 0.9],
                "selector": [0.8, 1.1],
                "atomic_energy": [-0.12, -0.18],
                "product": [[[0.7, 0.8], [0.2, 0.3], [-0.05, 0.06]], [[0.7, 0.8], [0.2, 0.3], [-0.05, 0.06]]],
                "radial": [[0.8, 0.1, 0.1], [0.6, 0.2, 0.2]],
                "angular": [0.35, 0.35],
                "residual": 0.25,
                "readout": [0.4, 0.7, 0.3],
                "pair": 0.12,
                "scale": 1.2,
                "shift": 0.02
            }
        });
        fs::write(&model_path, model_json.to_string())?;

        let f = sample_frame();
        let frame_json = json!([{
            "subset_sha256": f.subset_sha256,
            "species": f.species,
            "positions": f.positions,
            "cell": f.cell,
            "pbc": f.pbc,
            "edges": f.edges
        }]);
        fs::write(&frames_path, frame_json.to_string())?;

        run(&model_path, &frames_path, Dtype::F64)?;
        run(&model_path, &frames_path, Dtype::F32)?;

        // Wrong species in frame.
        let mut bad_frame = frame_json.clone();
        bad_frame[0]["species"][0] = json!(99);
        bad_frame[0]["subset_sha256"] = json!(null);
        fs::write(&frames_path, bad_frame.to_string())?;
        assert!(run(&model_path, &frames_path, Dtype::F64)
            .unwrap_err()
            .to_string()
            .contains("unknown atomic number 99"));

        // Empty frame set.
        fs::write(&frames_path, "[]")?;
        assert!(run(&model_path, &frames_path, Dtype::F64)
            .unwrap_err()
            .to_string()
            .contains("empty frame set"));

        // Malformed JSON.
        fs::write(&frames_path, "{not json")?;
        assert!(run(&model_path, &frames_path, Dtype::F64).is_err());

        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }
}
