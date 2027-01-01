//! File adapter for the generated two-layer replay architecture.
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
    subset_sha256: String,
    species: Vec<u32>,
    positions: Vec<Vec3>,
    cell: [Vec3; 3],
    pbc: [bool; 3],
    edges: Vec<Edge>,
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
        }
        if p.radial.iter().any(|r| r[2] < 0.) {
            return Err("negative density coefficient".into());
        }
        Ok(())
    }
}

impl Frame {
    fn validate(&self) -> Result<()> {
        if self.subset_sha256.len() != 64
            || !self.subset_sha256.bytes().all(|b| b.is_ascii_hexdigit())
        {
            return Err("invalid structure hash".into());
        }
        let n = self.positions.len();
        if n == 0 || self.species.len() != n {
            return Err("invalid positions/species dimensions".into());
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
        Ok(())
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
            frame.validate()?;
            let replay = match dtype {
                Dtype::F32 => ef::replay::<f32>,
                Dtype::F64 => ef::replay::<f64>,
            };
            replay(
                &model.parameters,
                &frame.positions,
                &frame.cell,
                &frame.species,
                &frame.edges,
            )
        };
        let (energy, forces) =
            evaluate().map_err(|e| format!("{}: frame {}: {e}", frames_path.display(), i + 1))?;
        println!(
            "{}",
            json!({"subset_sha256": frame.subset_sha256, "energy": energy, "forces": forces})
        );
    }
    Ok(())
}
