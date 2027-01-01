//! File adapter for local replay exports (`mace-mp0b-runtime-plan-v1` and
//! `mace-ef-example-v1`) and JSON frame sets.
use std::{
    collections::{HashMap, HashSet},
    fs::{self, File},
    io::BufReader,
    path::{Component, Path, PathBuf},
};

use serde::Deserialize;
use serde_json::{json, Value};

use crate::{
    ef::{self, Parameters},
    geometry::{Edge, Vec3},
    interaction::ConvTpPlan,
    mp0b::{ContractionBlockNames, Mp0bModel, TensorRecord, MP0B_SCHEMA},
    Result,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Dtype {
    F32,
    F64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ExampleModel {
    schema: String,
    normalization: String,
    parameters: Parameters,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PairRepulsionReplay {
    #[serde(rename = "type")]
    kind: String,
    polynomial_cutoff_p: usize,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ConvTpPlanReplay {
    layer: usize,
    irreps_in1: String,
    irreps_in2: String,
    irreps_out: String,
    weight_numel: usize,
    instruction_in1_segment: Vec<usize>,
    instruction_in2_segment: Vec<usize>,
    instruction_out_segment: Vec<usize>,
    instruction_cg_offset: Vec<usize>,
    instruction_cg_len: Vec<usize>,
    instruction_weight_offset: Vec<usize>,
    instruction_path_weight: Vec<f64>,
    cg_i_m: Vec<usize>,
    cg_j_m: Vec<usize>,
    cg_k_m: Vec<usize>,
    cg_value: Vec<f64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ContractionBlockReplay {
    kind: String,
    outputs: usize,
    u_tensors: [String; 3],
    weight_tensors: [String; 3],
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BinaryTensorEntry {
    name: String,
    shape: Vec<usize>,
    dtype: String,
    byte_offset: usize,
    byte_len: usize,
    sha256: String,
}

fn default_true() -> bool {
    true
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Mp0bReplaySpec {
    schema: String,
    #[serde(default = "default_true")]
    strict_production: bool,
    atomic_numbers: Vec<u32>,
    #[serde(default)]
    type_names: Vec<String>,
    cutoff: f64,
    l_max: usize,
    num_bessel: usize,
    polynomial_cutoff_p: usize,
    distance_transform: String,
    #[serde(default)]
    pair_repulsion: Option<PairRepulsionReplay>,
    num_features: usize,
    mlp_hidden: usize,
    readout1_hidden: usize,
    sh_normalization: String,
    conv_tp_plans: Vec<ConvTpPlanReplay>,
    product0_blocks: Vec<ContractionBlockReplay>,
    product1_blocks: Vec<ContractionBlockReplay>,
    weights_file: PathBuf,
    weights_sha256: String,
    tensors: Vec<BinaryTensorEntry>,
}

enum LoadedModel {
    Example(Box<ExampleModel>),
    Mp0b(Box<Mp0bModel>),
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Frame {
    #[serde(default)]
    subset_sha256: Option<String>,
    species: Vec<u32>,
    positions: Vec<Vec3>,
    cell: [Vec3; 3],
    pbc: [bool; 3],
    #[serde(default)]
    edges: Option<Vec<Edge>>,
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

fn resolve_relative_file(base_dir: &Path, rel: &Path) -> Result<PathBuf> {
    if rel.is_absolute()
        || rel.components().any(|c| {
            matches!(
                c,
                Component::ParentDir | Component::RootDir | Component::Prefix(_)
            )
        })
    {
        return Err(format!("invalid relative weights path {:?}", rel).into());
    }
    let base_canon = base_dir
        .canonicalize()
        .map_err(|e| format!("cannot canonicalize model directory: {e}"))?;
    let candidate = base_dir.join(rel);
    let canon = candidate
        .canonicalize()
        .map_err(|e| format!("cannot open weights file {}: {e}", candidate.display()))?;
    if !canon.starts_with(&base_canon) || !canon.is_file() {
        return Err(format!("weights path {:?} escapes model directory", rel).into());
    }
    Ok(canon)
}

fn load_model(model_path: &Path) -> Result<LoadedModel> {
    let raw: Value = load(model_path)?;
    let schema = raw
        .get("schema")
        .and_then(Value::as_str)
        .ok_or_else(|| format!("{}: missing string \"schema\" field", model_path.display()))?;
    match schema {
        "mace-ef-example-v1" => {
            let model: ExampleModel = serde_json::from_value(raw)
                .map_err(|e| format!("{}: {e}", model_path.display()))?;
            model
                .validate()
                .map_err(|e| format!("{}: {e}", model_path.display()))?;
            Ok(LoadedModel::Example(Box::new(model)))
        }
        MP0B_SCHEMA => {
            let spec: Mp0bReplaySpec = serde_json::from_value(raw)
                .map_err(|e| format!("{}: {e}", model_path.display()))?;
            let base_dir = model_path
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."));
            let mp0b = load_mp0b_model(spec, base_dir)
                .map_err(|e| format!("{}: {e}", model_path.display()))?;
            Ok(LoadedModel::Mp0b(Box::new(mp0b)))
        }
        other => Err(format!(
            "{}: unsupported model schema {other:?}; expected {MP0B_SCHEMA:?} or \"mace-ef-example-v1\"",
            model_path.display()
        )
        .into()),
    }
}

fn load_mp0b_model(spec: Mp0bReplaySpec, base_dir: &Path) -> Result<Mp0bModel> {
    let use_agnesi = match spec.distance_transform.as_str() {
        "Agnesi" => true,
        "None" => false,
        other => {
            return Err(format!(
                "unknown distance_transform {other:?}; expected \"Agnesi\" or \"None\""
            )
            .into())
        }
    };
    let pair_repulsion_cutoff_p = match &spec.pair_repulsion {
        None => None,
        Some(p) if p.kind == "zbl" => Some(p.polynomial_cutoff_p),
        Some(p) => {
            return Err(
                format!("unknown pair_repulsion type {:?}; expected \"zbl\"", p.kind).into(),
            )
        }
    };

    if spec.conv_tp_plans.len() != 2 {
        return Err(format!("expected 2 conv_tp_plans, got {}", spec.conv_tp_plans.len()).into());
    }
    let mut plan0 = None;
    let mut plan1 = None;
    for raw_plan in &spec.conv_tp_plans {
        let built = ConvTpPlan::from_raw(
            &raw_plan.irreps_in1,
            &raw_plan.irreps_in2,
            &raw_plan.irreps_out,
            raw_plan.weight_numel,
            &raw_plan.instruction_in1_segment,
            &raw_plan.instruction_in2_segment,
            &raw_plan.instruction_out_segment,
            &raw_plan.instruction_cg_offset,
            &raw_plan.instruction_cg_len,
            &raw_plan.instruction_weight_offset,
            &raw_plan.instruction_path_weight,
            &raw_plan.cg_i_m,
            &raw_plan.cg_j_m,
            &raw_plan.cg_k_m,
            &raw_plan.cg_value,
        )?;
        match raw_plan.layer {
            0 if plan0.is_none() => plan0 = Some(built),
            1 if plan1.is_none() => plan1 = Some(built),
            other => return Err(format!("invalid or duplicate conv_tp_plans layer {other}").into()),
        }
    }
    let conv_tp_plans = [
        plan0.ok_or("missing conv_tp_plans layer 0")?,
        plan1.ok_or("missing conv_tp_plans layer 1")?,
    ];

    let weights_path = resolve_relative_file(base_dir, &spec.weights_file)?;
    let raw_bytes = fs::read(&weights_path)
        .map_err(|e| format!("failed reading {}: {e}", weights_path.display()))?;
    let actual_weights_sha = sha256_hex(&raw_bytes);
    if !actual_weights_sha.eq_ignore_ascii_case(&spec.weights_sha256) {
        return Err(format!(
            "weights_file checksum mismatch: declared {}, actual {actual_weights_sha}",
            spec.weights_sha256
        )
        .into());
    }

    let mut tensors = HashMap::with_capacity(spec.tensors.len());
    for entry in spec.tensors {
        if tensors.contains_key(&entry.name) {
            return Err(format!("duplicate tensor {:?}", entry.name).into());
        }
        let elem_bytes = match entry.dtype.as_str() {
            "f64" => 8usize,
            "f32" => 4usize,
            other => {
                return Err(
                    format!("unsupported tensor dtype {other:?} for {:?}", entry.name).into(),
                )
            }
        };
        let numel = entry
            .shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| format!("tensor {:?} shape overflow", entry.name))?;
        let expected_len = numel
            .checked_mul(elem_bytes)
            .ok_or_else(|| format!("tensor {:?} byte length overflow", entry.name))?;
        if entry.byte_len != expected_len {
            return Err(format!(
                "tensor {:?} byte_len {} != expected {expected_len}",
                entry.name, entry.byte_len
            )
            .into());
        }
        let end = entry
            .byte_offset
            .checked_add(entry.byte_len)
            .filter(|&e| e <= raw_bytes.len())
            .ok_or_else(|| {
                format!(
                    "tensor {:?} slice out of bounds of weights file",
                    entry.name
                )
            })?;
        let slice = &raw_bytes[entry.byte_offset..end];
        let actual_sha = sha256_hex(slice);
        if !actual_sha.eq_ignore_ascii_case(&entry.sha256) {
            return Err(format!(
                "tensor {:?} checksum mismatch: declared {}, actual {actual_sha}",
                entry.name, entry.sha256
            )
            .into());
        }
        let values: Vec<f64> = if elem_bytes == 8 {
            slice
                .as_chunks::<8>()
                .0
                .iter()
                .map(|&b| f64::from_le_bytes(b))
                .collect()
        } else {
            slice
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| f64::from(f32::from_le_bytes(b)))
                .collect()
        };
        if values.iter().any(|v| !v.is_finite()) {
            return Err(format!("nonfinite value in tensor {:?}", entry.name).into());
        }
        tensors.insert(
            entry.name,
            TensorRecord {
                shape: entry.shape,
                values,
            },
        );
    }

    let map_blocks = |blocks: Vec<ContractionBlockReplay>| -> Vec<ContractionBlockNames> {
        blocks
            .into_iter()
            .map(|b| ContractionBlockNames {
                kind: b.kind,
                outputs: b.outputs,
                u_tensors: b.u_tensors,
                weight_tensors: b.weight_tensors,
            })
            .collect()
    };

    let model = Mp0bModel {
        schema: spec.schema,
        atomic_numbers: spec.atomic_numbers,
        type_names: spec.type_names,
        cutoff: spec.cutoff,
        l_max: spec.l_max,
        num_bessel: spec.num_bessel,
        polynomial_cutoff_p: spec.polynomial_cutoff_p,
        use_agnesi,
        pair_repulsion_cutoff_p,
        num_features: spec.num_features,
        mlp_hidden: spec.mlp_hidden,
        readout1_hidden: spec.readout1_hidden,
        sh_normalization: spec.sh_normalization,
        conv_tp_plans,
        product0_blocks: map_blocks(spec.product0_blocks),
        product1_blocks: map_blocks(spec.product1_blocks),
        tensors,
    };
    model.validate(spec.strict_production)?;
    Ok(model)
}

impl ExampleModel {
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
    fn validate(&self, require_edges: bool) -> Result<String> {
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
        if let Some(edges) = &self.edges {
            let mut unique = HashSet::new();
            for (i, &(src, dst, image)) in edges.iter().enumerate() {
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
            for &(src, dst, image) in edges {
                let opposite = image.map(|s| -i64::from(s));
                if opposite.iter().any(|&s| i32::try_from(s).is_err())
                    || !unique.contains(&(dst, src, opposite.map(|s| s as i32)))
                {
                    return Err(
                        format!("missing reverse edge for {src}->{dst}, image {image:?}").into(),
                    );
                }
            }
        } else if require_edges {
            return Err("missing required edges list".into());
        }
        Ok(computed)
    }
}

fn load_frames(frames_path: &Path, model: &LoadedModel) -> Result<Vec<Frame>> {
    let text =
        fs::read_to_string(frames_path).map_err(|e| format!("{}: {e}", frames_path.display()))?;
    let trimmed = text.trim_start();
    if trimmed.is_empty() {
        return Err(format!("{}: empty frame set", frames_path.display()).into());
    }
    if trimmed.starts_with('[') || trimmed.starts_with('{') {
        let frames: Vec<Frame> =
            serde_json::from_str(trimmed).map_err(|e| format!("{}: {e}", frames_path.display()))?;
        return Ok(frames);
    }
    parse_extxyz_frames(&text, model).map_err(|e| format!("{}: {e}", frames_path.display()).into())
}

const CHEMICAL_SYMBOLS: [&str; 118] = [
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P", "S", "Cl",
    "Ar", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As",
    "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In",
    "Sn", "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb",
    "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl",
    "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk",
    "Cf", "Es", "Fm", "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds", "Rg", "Cn", "Nh",
    "Fl", "Mc", "Lv", "Ts", "Og",
];

fn chemical_symbol_to_z(sym: &str) -> Option<u32> {
    CHEMICAL_SYMBOLS
        .iter()
        .position(|&s| s == sym)
        .map(|idx| (idx + 1) as u32)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SpeciesColKind {
    SymbolOrZ,
    AtomicNumber,
}

#[derive(Clone, Copy, Debug)]
struct ExtxyzLayout {
    total_cols: usize,
    species_col: Option<(usize, SpeciesColKind)>,
    numbers_col: Option<usize>,
    pos_col: usize,
}

fn parse_extxyz_header(header: &str, line_no: usize) -> Result<HashMap<String, String>> {
    let bytes = header.as_bytes();
    let mut i = 0usize;
    let mut fields = HashMap::new();
    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let key_start = i;
        while i < bytes.len() && !bytes[i].is_ascii_whitespace() && bytes[i] != b'=' {
            i += 1;
        }
        if i >= bytes.len() || bytes[i] != b'=' {
            // Plain free-text comment token (not a key=value field).
            continue;
        }
        let key = &header[key_start..i];
        i += 1; // skip '='
        if key.is_empty() {
            return Err(format!("empty key in extxyz header at line {line_no}").into());
        }
        if i >= bytes.len() {
            return Err(
                format!("missing value for {key:?} in extxyz header at line {line_no}").into(),
            );
        }
        let value = if bytes[i] == b'"' || bytes[i] == b'{' {
            let close = if bytes[i] == b'"' { b'"' } else { b'}' };
            i += 1;
            let val_start = i;
            while i < bytes.len() && bytes[i] != close {
                i += 1;
            }
            if i >= bytes.len() {
                return Err(format!(
                    "unterminated quoted value for {key:?} in extxyz header at line {line_no}"
                )
                .into());
            }
            let val = &header[val_start..i];
            i += 1; // skip closing delimiter
            val.to_owned()
        } else {
            let val_start = i;
            while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            header[val_start..i].to_owned()
        };
        fields.insert(key.to_owned(), value);
    }
    Ok(fields)
}

fn parse_extxyz_properties(spec: Option<&str>, line_no: usize) -> Result<ExtxyzLayout> {
    let Some(spec) = spec else {
        return Ok(ExtxyzLayout {
            total_cols: 4,
            species_col: Some((0, SpeciesColKind::SymbolOrZ)),
            numbers_col: None,
            pos_col: 1,
        });
    };
    let parts: Vec<&str> = spec.split(':').collect();
    if parts.is_empty() || !parts.len().is_multiple_of(3) {
        return Err(
            format!("invalid Properties specification {spec:?} at extxyz line {line_no}").into(),
        );
    }
    let mut col_offset = 0usize;
    let mut species_col = None;
    let mut numbers_col = None;
    let mut pos_col = None;
    for &[name, ty, count_str] in parts.as_chunks::<3>().0 {
        if name.is_empty() {
            return Err(format!("empty column name in Properties at extxyz line {line_no}").into());
        }
        if !matches!(ty, "S" | "R" | "I" | "L") {
            return Err(format!(
                "unsupported Properties column type {ty:?} for {name:?} at extxyz line {line_no}"
            )
            .into());
        }
        let count: usize = count_str.parse().map_err(|_| {
            format!(
                "invalid Properties column width {count_str:?} for {name:?} at extxyz line {line_no}"
            )
        })?;
        if count == 0 {
            return Err(format!(
                "Properties column width must be positive for {name:?} at extxyz line {line_no}"
            )
            .into());
        }
        match name {
            "pos" => {
                if ty != "R" || count != 3 {
                    return Err(format!(
                        "Properties column 'pos' must have layout R:3, got {ty}:{count} at extxyz line {line_no}"
                    )
                    .into());
                }
                if pos_col.is_some() {
                    return Err(format!(
                        "duplicate 'pos' column in Properties at extxyz line {line_no}"
                    )
                    .into());
                }
                pos_col = Some(col_offset);
            }
            "species" => {
                let kind = match (ty, count) {
                    ("S", 1) => SpeciesColKind::SymbolOrZ,
                    ("I", 1) => SpeciesColKind::AtomicNumber,
                    _ => {
                        return Err(format!(
                            "Properties column 'species' must have layout S:1 or I:1, got {ty}:{count} at extxyz line {line_no}"
                        )
                        .into());
                    }
                };
                if species_col.is_some() {
                    return Err(format!(
                        "duplicate 'species' column in Properties at extxyz line {line_no}"
                    )
                    .into());
                }
                species_col = Some((col_offset, kind));
            }
            "Z" | "numbers" => {
                if ty != "I" || count != 1 {
                    return Err(format!(
                        "Properties column {name:?} must have layout I:1, got {ty}:{count} at extxyz line {line_no}"
                    )
                    .into());
                }
                if numbers_col.is_some() {
                    return Err(format!(
                        "duplicate atomic-number column in Properties at extxyz line {line_no}"
                    )
                    .into());
                }
                numbers_col = Some(col_offset);
            }
            _ => {}
        }
        col_offset = col_offset
            .checked_add(count)
            .ok_or_else(|| format!("Properties column width overflow at extxyz line {line_no}"))?;
    }
    let Some(pos_col) = pos_col else {
        return Err(
            format!("Properties missing required pos:R:3 column at extxyz line {line_no}").into(),
        );
    };
    if species_col.is_none() && numbers_col.is_none() {
        return Err(format!(
            "Properties missing required species/Z/numbers column at extxyz line {line_no}"
        )
        .into());
    }
    Ok(ExtxyzLayout {
        total_cols: col_offset,
        species_col,
        numbers_col,
        pos_col,
    })
}

fn parse_species_token(
    token: &str,
    kind: SpeciesColKind,
    sym_map: &HashMap<&str, u32>,
    line_no: usize,
) -> Result<u32> {
    match kind {
        SpeciesColKind::AtomicNumber => {
            token.parse::<u32>().ok().filter(|&z| z > 0).ok_or_else(|| {
                format!("invalid atomic number {token:?} at extxyz line {line_no}").into()
            })
        }
        SpeciesColKind::SymbolOrZ => {
            if let Ok(num) = token.parse::<u32>() {
                if num > 0 {
                    return Ok(num);
                }
                return Err(format!("invalid atomic number 0 at extxyz line {line_no}").into());
            }
            if let Some(z) = chemical_symbol_to_z(token) {
                return Ok(z);
            }
            if let Some(&z) = sym_map.get(token) {
                return Ok(z);
            }
            Err(format!("unknown species {token:?} at extxyz line {line_no}").into())
        }
    }
}

fn parse_extxyz_frames(text: &str, model: &LoadedModel) -> Result<Vec<Frame>> {
    let sym_map: HashMap<&str, u32> = match model {
        LoadedModel::Mp0b(m) => m
            .type_names
            .iter()
            .zip(&m.atomic_numbers)
            .map(|(s, &z)| (s.as_str(), z))
            .collect(),
        LoadedModel::Example(_) => HashMap::new(),
    };
    let lines: Vec<&str> = text.lines().collect();
    let mut frames = Vec::new();
    let mut idx = 0usize;
    while idx < lines.len() {
        while idx < lines.len() && lines[idx].trim().is_empty() {
            idx += 1;
        }
        if idx >= lines.len() {
            break;
        }
        let natoms: usize = lines[idx]
            .trim()
            .parse()
            .map_err(|_| format!("invalid extxyz atom count at line {}", idx + 1))?;
        if natoms == 0 {
            return Err(format!("zero atoms in extxyz frame at line {}", idx + 1).into());
        }
        let remaining_atom_lines = lines.len().saturating_sub(idx.saturating_add(2));
        if natoms > remaining_atom_lines {
            return Err(format!("truncated extxyz frame at line {}", idx + 1).into());
        }
        let header_line_no = idx + 2;
        let fields = parse_extxyz_header(lines[idx + 1], header_line_no)?;
        let lattice = match fields.get("Lattice") {
            Some(lat) => {
                let vals: Vec<f64> = lat
                    .split_whitespace()
                    .map(|t| t.parse::<f64>())
                    .collect::<std::result::Result<Vec<_>, _>>()
                    .map_err(|_| {
                        format!("invalid Lattice float in extxyz line {header_line_no}")
                    })?;
                if vals.len() != 9 || vals.iter().any(|v| !v.is_finite()) {
                    return Err(format!(
                        "Lattice must have 9 finite floats at line {header_line_no}"
                    )
                    .into());
                }
                Some([
                    [vals[0], vals[1], vals[2]],
                    [vals[3], vals[4], vals[5]],
                    [vals[6], vals[7], vals[8]],
                ])
            }
            None => None,
        };
        let pbc_opt = match fields.get("pbc") {
            Some(pbc_str) => {
                let flags: Vec<bool> = pbc_str
                    .split_whitespace()
                    .map(|t| match t {
                        "T" | "t" | "true" | "True" | "1" => Ok(true),
                        "F" | "f" | "false" | "False" | "0" => Ok(false),
                        _ => Err(format!("invalid pbc token {t:?} at line {header_line_no}")),
                    })
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                if flags.len() != 3 {
                    return Err(format!("pbc must have 3 flags at line {header_line_no}").into());
                }
                Some([flags[0], flags[1], flags[2]])
            }
            None => None,
        };
        let (cell, pbc) = match (lattice, pbc_opt) {
            (Some(cell), Some(pbc)) => (cell, pbc),
            (None, Some(pbc)) if pbc.iter().any(|&b| b) => {
                return Err(format!(
                    "missing Lattice for periodic extxyz frame (pbc={pbc:?}) at line {header_line_no}"
                )
                .into());
            }
            (None, Some(pbc)) => ([[0.0; 3]; 3], pbc),
            (Some(_), None) => {
                return Err(format!(
                    "missing pbc for extxyz frame with Lattice at line {header_line_no}"
                )
                .into());
            }
            (None, None) => ([[0.0; 3]; 3], [false; 3]),
        };
        let layout =
            parse_extxyz_properties(fields.get("Properties").map(String::as_str), header_line_no)?;

        let mut species = Vec::with_capacity(natoms);
        let mut positions = Vec::with_capacity(natoms);
        for row_offset in 0..natoms {
            let line_no = idx + 3 + row_offset;
            let cols: Vec<&str> = lines[idx + 2 + row_offset].split_whitespace().collect();
            if cols.len() != layout.total_cols {
                return Err(format!(
                    "expected {} columns per extxyz Properties layout, got {} at extxyz line {line_no}",
                    layout.total_cols,
                    cols.len()
                )
                .into());
            }
            let z = match (layout.species_col, layout.numbers_col) {
                (Some((sc, kind)), None) => parse_species_token(cols[sc], kind, &sym_map, line_no)?,
                (None, Some(nc)) => {
                    parse_species_token(cols[nc], SpeciesColKind::AtomicNumber, &sym_map, line_no)?
                }
                (Some((sc, kind)), Some(nc)) => {
                    let zs = parse_species_token(cols[sc], kind, &sym_map, line_no)?;
                    let zn = parse_species_token(
                        cols[nc],
                        SpeciesColKind::AtomicNumber,
                        &sym_map,
                        line_no,
                    )?;
                    if zs != zn {
                        return Err(format!(
                            "inconsistent species ({zs}) and atomic number ({zn}) at extxyz line {line_no}"
                        )
                        .into());
                    }
                    zs
                }
                (None, None) => unreachable!("Properties layout guarantees a species column"),
            };
            let p = layout.pos_col;
            let x: f64 = cols[p]
                .parse()
                .map_err(|_| format!("invalid x coord at extxyz line {line_no}"))?;
            let y: f64 = cols[p + 1]
                .parse()
                .map_err(|_| format!("invalid y coord at extxyz line {line_no}"))?;
            let zc: f64 = cols[p + 2]
                .parse()
                .map_err(|_| format!("invalid z coord at extxyz line {line_no}"))?;
            species.push(z);
            positions.push([x, y, zc]);
        }
        frames.push(Frame {
            subset_sha256: None,
            species,
            positions,
            cell,
            pbc,
            edges: None,
        });
        idx += 2 + natoms;
    }
    Ok(frames)
}

pub(crate) fn run(model_path: &Path, frames_path: &Path, dtype: Dtype) -> Result<()> {
    let model = load_model(model_path)?;
    let frames = load_frames(frames_path, &model)?;
    if frames.is_empty() {
        return Err(format!("{}: empty frame set", frames_path.display()).into());
    }
    for (i, frame) in frames.into_iter().enumerate() {
        let evaluate = || -> Result<_> {
            let hash = frame.validate(false)?;
            let (energy, forces) = match &model {
                LoadedModel::Example(ex) => {
                    let edges = match &frame.edges {
                        Some(edges) => edges.clone(),
                        None => crate::geometry::build_directed_edges(
                            &frame.positions,
                            &frame.cell,
                            frame.pbc,
                            crate::radial::CUTOFF,
                        )?
                        .into_iter()
                        .map(|e| (e.src, e.dst, e.shift))
                        .collect(),
                    };
                    let replay = match dtype {
                        Dtype::F32 => ef::replay::<f32>,
                        Dtype::F64 => ef::replay::<f64>,
                    };
                    replay(
                        &ex.parameters,
                        &frame.positions,
                        &frame.cell,
                        &frame.species,
                        &edges,
                    )?
                }
                LoadedModel::Mp0b(mp0b) => match dtype {
                    Dtype::F32 => mp0b.evaluate::<f32>(
                        &frame.positions,
                        &frame.cell,
                        frame.pbc,
                        &frame.species,
                        frame.edges.as_deref(),
                    )?,
                    Dtype::F64 => mp0b.evaluate::<f64>(
                        &frame.positions,
                        &frame.cell,
                        frame.pbc,
                        &frame.species,
                        frame.edges.as_deref(),
                    )?,
                },
            };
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

    fn sample_model() -> ExampleModel {
        ExampleModel {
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
            edges: Some(vec![
                (0, 1, [0, 0, 0]),
                (1, 0, [0, 0, 0]),
                (0, 1, [-1, 0, 0]),
                (1, 0, [1, 0, 0]),
                (0, 2, [0, 0, 0]),
                (2, 0, [0, 0, 0]),
            ]),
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
        assert!(sample_frame().validate(true).is_ok());

        // Missing subset_sha256 is computed deterministically from frame geometry.
        let mut no_hash = sample_frame();
        no_hash.subset_sha256 = None;
        assert_eq!(
            no_hash.validate(true).unwrap(),
            sample_frame().subset_sha256.unwrap()
        );

        let mut bad = sample_frame();
        bad.subset_sha256 = Some("not-a-hash".into());
        assert!(bad
            .validate(true)
            .unwrap_err()
            .to_string()
            .contains("invalid structure hash"));

        let mut bad = sample_frame();
        bad.subset_sha256 = Some("0".repeat(64));
        assert!(bad
            .validate(true)
            .unwrap_err()
            .to_string()
            .contains("structure hash mismatch"));

        let mut bad = sample_frame();
        bad.species.pop();
        assert!(bad
            .validate(true)
            .unwrap_err()
            .to_string()
            .contains("invalid positions/species dimensions"));

        let mut bad = sample_frame();
        bad.positions[0][0] = f64::NAN;
        assert!(bad
            .validate(true)
            .unwrap_err()
            .to_string()
            .contains("nonfinite"));

        let mut bad = sample_frame();
        bad.edges.as_mut().unwrap().push((0, 0, [0, 0, 0]));
        assert!(bad
            .validate(true)
            .unwrap_err()
            .to_string()
            .contains("invalid edge"));

        let mut bad = sample_frame();
        bad.edges.as_mut().unwrap().push((0, 1, [0, 1, 0]));
        assert!(bad
            .validate(true)
            .unwrap_err()
            .to_string()
            .contains("invalid edge"));

        let mut bad = sample_frame();
        bad.edges.as_mut().unwrap().push((0, 1, [0, 0, 0]));
        assert!(bad
            .validate(true)
            .unwrap_err()
            .to_string()
            .contains("duplicate edge"));

        let mut bad = sample_frame();
        bad.edges.as_mut().unwrap().pop();
        assert!(bad
            .validate(true)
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

    #[test]
    fn replay_run_mp0b_binary_bundle_and_errors() -> Result<()> {
        use crate::mp0b::tests::build_synthetic_mp0b_model;

        let dir = std::env::temp_dir().join(format!("mace-mp0b-replay-{}", std::process::id()));
        fs::create_dir_all(&dir)?;
        let model = build_synthetic_mp0b_model(vec![8, 14], 4, 8, 4);

        // Serialize flat little-endian f64 weights + replay metadata JSON.
        let mut blob = Vec::<u8>::new();
        let mut tensor_entries = Vec::new();
        let mut names: Vec<_> = model.tensors.keys().cloned().collect();
        names.sort();
        for name in names {
            let rec = &model.tensors[&name];
            let offset = blob.len();
            let mut raw = Vec::with_capacity(rec.values.len() * 8);
            for &v in &rec.values {
                raw.extend_from_slice(&v.to_le_bytes());
            }
            let sha = sha256_hex(&raw);
            blob.extend_from_slice(&raw);
            tensor_entries.push(json!({
                "name": name,
                "shape": rec.shape,
                "dtype": "f64",
                "byte_offset": offset,
                "byte_len": raw.len(),
                "sha256": sha,
            }));
        }
        let weights_sha = sha256_hex(&blob);
        fs::write(dir.join("weights.bin"), &blob)?;

        // Rebuild raw instruction arrays for the two test plans.
        let pack_plan = |layer: usize, f: usize| {
            if layer == 0 {
                let mut i1 = Vec::new();
                let mut i2 = Vec::new();
                let mut os = Vec::new();
                let mut co = Vec::new();
                let mut cl = Vec::new();
                let mut wo = Vec::new();
                let mut pw = Vec::new();
                let mut ci = Vec::new();
                let mut cj = Vec::new();
                let mut ck = Vec::new();
                let mut cv = Vec::new();
                for (l, dim) in [1usize, 3, 5, 7].into_iter().enumerate() {
                    let off = cv.len();
                    for m in 0..dim {
                        ci.push(0);
                        cj.push(m);
                        ck.push(m);
                        cv.push(1.0);
                    }
                    for c in 0..f {
                        i1.push(c);
                        i2.push(l);
                        os.push(l * f + c);
                        co.push(off);
                        cl.push(dim);
                        wo.push(l * f + c);
                        pw.push((dim as f64).sqrt());
                    }
                }
                json!({
                    "layer": 0,
                    "irreps_in1": format!("{f}x0e"),
                    "irreps_in2": "1x0e+1x1o+1x2e+1x3o",
                    "irreps_out": format!("{f}x0e+{f}x1o+{f}x2e+{f}x3o"),
                    "weight_numel": 4 * f,
                    "instruction_in1_segment": i1,
                    "instruction_in2_segment": i2,
                    "instruction_out_segment": os,
                    "instruction_cg_offset": co,
                    "instruction_cg_len": cl,
                    "instruction_weight_offset": wo,
                    "instruction_path_weight": pw,
                    "cg_i_m": ci,
                    "cg_j_m": cj,
                    "cg_k_m": ck,
                    "cg_value": cv,
                })
            } else {
                let path_meta: [(usize, usize, usize); 10] = [
                    (0, 0, 0),
                    (1, 1, 0),
                    (0, 1, 1),
                    (1, 0, 1),
                    (1, 2, 1),
                    (0, 2, 2),
                    (1, 1, 2),
                    (1, 3, 2),
                    (0, 3, 3),
                    (1, 2, 3),
                ];
                let mut i1 = Vec::new();
                let mut i2 = Vec::new();
                let mut os = Vec::new();
                let mut co = Vec::new();
                let mut cl = Vec::new();
                let mut wo = Vec::new();
                let mut pw = Vec::new();
                let mut ci = Vec::new();
                let mut cj = Vec::new();
                let mut ck = Vec::new();
                let mut cv = Vec::new();
                for (b, &(in1_blk, in2_l, out_l)) in path_meta.iter().enumerate() {
                    let off = cv.len();
                    ci.push(0);
                    cj.push(0);
                    ck.push(0);
                    cv.push(1.0);
                    for c in 0..f {
                        i1.push(in1_blk * f + c);
                        i2.push(in2_l);
                        os.push(b * f + c);
                        co.push(off);
                        cl.push(1);
                        wo.push(b * f + c);
                        pw.push(((2 * out_l + 1) as f64).sqrt());
                    }
                }
                json!({
                    "layer": 1,
                    "irreps_in1": format!("{f}x0e+{f}x1o"),
                    "irreps_in2": "1x0e+1x1o+1x2e+1x3o",
                    "irreps_out": format!("{f}x0e+{f}x0e+{f}x1o+{f}x1o+{f}x1o+{f}x2e+{f}x2e+{f}x2e+{f}x3o+{f}x3o"),
                    "weight_numel": 10 * f,
                    "instruction_in1_segment": i1,
                    "instruction_in2_segment": i2,
                    "instruction_out_segment": os,
                    "instruction_cg_offset": co,
                    "instruction_cg_len": cl,
                    "instruction_weight_offset": wo,
                    "instruction_path_weight": pw,
                    "cg_i_m": ci,
                    "cg_j_m": cj,
                    "cg_k_m": ck,
                    "cg_value": cv,
                })
            }
        };

        let meta = json!({
            "schema": MP0B_SCHEMA,
            "strict_production": false,
            "atomic_numbers": [8, 14],
            "type_names": ["O", "Si"],
            "cutoff": 6.0,
            "l_max": 3,
            "num_bessel": 10,
            "polynomial_cutoff_p": 5,
            "distance_transform": "Agnesi",
            "pair_repulsion": {"type": "zbl", "polynomial_cutoff_p": 5},
            "num_features": 4,
            "mlp_hidden": 8,
            "readout1_hidden": 4,
            "sh_normalization": "component",
            "conv_tp_plans": [pack_plan(0, 4), pack_plan(1, 4)],
            "product0_blocks": [
                {
                    "kind": "scalar", "outputs": 1,
                    "u_tensors": [
                        "products.0.symmetric_contractions.contractions.0.U_matrix_1",
                        "products.0.symmetric_contractions.contractions.0.U_matrix_2",
                        "products.0.symmetric_contractions.contractions.0.U_matrix_3"
                    ],
                    "weight_tensors": [
                        "products.0.symmetric_contractions.contractions.0.weights.0",
                        "products.0.symmetric_contractions.contractions.0.weights.1",
                        "products.0.symmetric_contractions.contractions.0.weights_max"
                    ]
                },
                {
                    "kind": "vector", "outputs": 3,
                    "u_tensors": [
                        "products.0.symmetric_contractions.contractions.1.U_matrix_1",
                        "products.0.symmetric_contractions.contractions.1.U_matrix_2",
                        "products.0.symmetric_contractions.contractions.1.U_matrix_3"
                    ],
                    "weight_tensors": [
                        "products.0.symmetric_contractions.contractions.1.weights.0",
                        "products.0.symmetric_contractions.contractions.1.weights.1",
                        "products.0.symmetric_contractions.contractions.1.weights_max"
                    ]
                }
            ],
            "product1_blocks": [
                {
                    "kind": "scalar", "outputs": 1,
                    "u_tensors": [
                        "products.1.symmetric_contractions.contractions.0.U_matrix_1",
                        "products.1.symmetric_contractions.contractions.0.U_matrix_2",
                        "products.1.symmetric_contractions.contractions.0.U_matrix_3"
                    ],
                    "weight_tensors": [
                        "products.1.symmetric_contractions.contractions.0.weights.0",
                        "products.1.symmetric_contractions.contractions.0.weights.1",
                        "products.1.symmetric_contractions.contractions.0.weights_max"
                    ]
                }
            ],
            "weights_file": "weights.bin",
            "weights_sha256": weights_sha,
            "tensors": tensor_entries,
        });

        let model_path = dir.join("model.json");
        let frames_path = dir.join("frames.json");
        fs::write(&model_path, meta.to_string())?;
        // Omit `edges` to test periodic neighbor construction from (cell, positions, pbc).
        fs::write(
            &frames_path,
            json!([{
                "species": [8, 14, 14],
                "positions": [[0.0, 0.0, 0.0], [1.3, 0.5, 0.1], [0.2, 1.8, 1.4]],
                "cell": [[4.5, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 20.0]],
                "pbc": [true, false, false]
            }])
            .to_string(),
        )?;

        run(&model_path, &frames_path, Dtype::F64)?;
        run(&model_path, &frames_path, Dtype::F32)?;

        // Direct .extxyz frame loading (standard chemical symbols + Properties layout).
        let extxyz_path = dir.join("frames.extxyz");
        fs::write(
            &extxyz_path,
            "3\nLattice=\"4.5 0 0 0 20 0 0 0 20\" Properties=species:S:1:pos:R:3 pbc=\"T F F\"\n\
             O 0.0 0.0 0.0\nSi 1.3 0.5 0.1\nSi 0.2 1.8 1.4\n",
        )?;
        run(&model_path, &extxyz_path, Dtype::F64)?;

        // Valid IUPAC chemical symbol absent from model atomic_numbers -> unknown atomic number.
        fs::write(
            &extxyz_path,
            "1\nLattice=\"4 0 0 0 4 0 0 0 4\" pbc=\"T T T\"\nXe 0.0 0.0 0.0\n",
        )?;
        assert!(run(&model_path, &extxyz_path, Dtype::F64)
            .unwrap_err()
            .to_string()
            .contains("unknown atomic number 54"));

        // Non-element unknown species token -> rejected by extxyz parser.
        fs::write(
            &extxyz_path,
            "1\nLattice=\"4 0 0 0 4 0 0 0 4\" pbc=\"T T T\"\nXx 0.0 0.0 0.0\n",
        )?;
        assert!(run(&model_path, &extxyz_path, Dtype::F64)
            .unwrap_err()
            .to_string()
            .contains("unknown species"));

        // Reject missing Lattice for periodic pbc="T T T" rather than evaluating as non-periodic.
        fs::write(
            &extxyz_path,
            "1\nProperties=species:S:1:pos:R:3 pbc=\"T T T\"\nO 0.0 0.0 0.0\n",
        )?;
        assert!(run(&model_path, &extxyz_path, Dtype::F64)
            .unwrap_err()
            .to_string()
            .contains("missing Lattice"));

        // Reject strict_production=true on wrong dimensions (num_features=4 != 128).
        let mut strict_bad = meta.clone();
        strict_bad["strict_production"] = json!(true);
        fs::write(&model_path, strict_bad.to_string())?;
        assert!(run(&model_path, &frames_path, Dtype::F64).is_err());

        // Reject unknown SH normalization.
        let mut bad_norm = meta.clone();
        bad_norm["sh_normalization"] = json!("norm");
        fs::write(&model_path, bad_norm.to_string())?;
        assert!(run(&model_path, &frames_path, Dtype::F64)
            .unwrap_err()
            .to_string()
            .contains("unknown spherical-harmonics normalization"));

        // Reject path traversal in weights_file.
        let mut bad_path = meta.clone();
        bad_path["weights_file"] = json!("../weights.bin");
        fs::write(&model_path, bad_path.to_string())?;
        assert!(run(&model_path, &frames_path, Dtype::F64)
            .unwrap_err()
            .to_string()
            .contains("invalid relative weights path"));

        // Reject tampered weights checksum.
        fs::write(&model_path, meta.to_string())?;
        let mut corrupted = blob.clone();
        corrupted[0] ^= 0xff;
        fs::write(dir.join("weights.bin"), &corrupted)?;
        assert!(run(&model_path, &frames_path, Dtype::F64)
            .unwrap_err()
            .to_string()
            .contains("checksum mismatch"));

        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn extxyz_properties_layout_symbols_and_pbc_validation() -> Result<()> {
        // Test with ExampleModel (which has no type_names) and with Mp0bModel using
        // non-symbol type_names ("Z8", "Z14") to verify standard ASE chemical symbols
        // (`O`, `Si`) always map to Z independently of model type_names.
        let ex_loaded = LoadedModel::Example(Box::new(sample_model()));
        let mut mp0b = crate::mp0b::tests::build_synthetic_mp0b_model(vec![8, 14], 4, 8, 4);
        mp0b.type_names = vec!["Z8".into(), "Z14".into()];
        let mp0b_loaded = LoadedModel::Mp0b(Box::new(mp0b));

        let canonical_xyz = "\
3
Lattice=\"4.5 0 0 0 20 0 0 0 20\" Properties=species:S:1:pos:R:3 pbc=\"T F F\"
O  0.0 0.0 0.0
Si 1.3 0.5 0.1
Si 0.2 1.8 1.4
";
        // Regression test: extra `charge:R:1` column before `pos` (zero and nonzero values)
        // must yield identical coordinates, species, structure hash, energy, and forces.
        let charge_before_pos_xyz = "\
3
Lattice=\"4.5 0 0 0 20 0 0 0 20\" Properties=species:S:1:charge:R:1:pos:R:3 pbc=\"T F F\"
O   0.0  0.0 0.0 0.0
Si  0.0  1.3 0.5 0.1
Si -0.25 0.2 1.8 1.4
";
        // Reordered columns (`pos` before `species`, plus trailing `forces:R:3`) and `Z:I:1`.
        let reordered_xyz = "\
3
Lattice=\"4.5 0 0 0 20 0 0 0 20\" Properties=\"pos:R:3:species:S:1:forces:R:3\" pbc=\"T F F\"
0.0 0.0 0.0 O  0.1 0.2 0.3
1.3 0.5 0.1 Si 0.4 0.5 0.6
0.2 1.8 1.4 Si 0.7 0.8 0.9
";
        let z_col_xyz = "\
3
Lattice=\"4.5 0 0 0 20 0 0 0 20\" Properties=charge:R:1:Z:I:1:pos:R:3 pbc=\"T F F\"
0.0 8  0.0 0.0 0.0
0.0 14 1.3 0.5 0.1
0.0 14 0.2 1.8 1.4
";

        for model in [&ex_loaded, &mp0b_loaded] {
            let f_base = &parse_extxyz_frames(canonical_xyz, model)?[0];
            let h_base = f_base.validate(false)?;
            for variant in [charge_before_pos_xyz, reordered_xyz, z_col_xyz] {
                let f_var = &parse_extxyz_frames(variant, model)?[0];
                assert_eq!(f_var.species, f_base.species);
                assert_eq!(f_var.positions, f_base.positions);
                assert_eq!(f_var.cell, f_base.cell);
                assert_eq!(f_var.pbc, f_base.pbc);
                assert_eq!(f_var.validate(false)?, h_base);
            }
        }

        // End-to-end energy & forces equality on the Mp0bModel with non-symbol type_names.
        let LoadedModel::Mp0b(ref mp0b_model) = mp0b_loaded else {
            unreachable!();
        };
        let f_base = &parse_extxyz_frames(canonical_xyz, &mp0b_loaded)?[0];
        let f_charge = &parse_extxyz_frames(charge_before_pos_xyz, &mp0b_loaded)?[0];
        let (e_base, force_base) = mp0b_model.evaluate::<f64>(
            &f_base.positions,
            &f_base.cell,
            f_base.pbc,
            &f_base.species,
            None,
        )?;
        let (e_charge, force_charge) = mp0b_model.evaluate::<f64>(
            &f_charge.positions,
            &f_charge.cell,
            f_charge.pbc,
            &f_charge.species,
            None,
        )?;
        assert_eq!(e_base, e_charge);
        assert_eq!(force_base, force_charge);

        // Model type_names fallback (`Z8`, `Z14`) also works.
        let custom_name_xyz = "\
2
Lattice=\"4.5 0 0 0 20 0 0 0 20\" Properties=species:S:1:pos:R:3 pbc=\"T F F\"
Z8  0.0 0.0 0.0
Z14 1.3 0.5 0.1
";
        assert_eq!(
            parse_extxyz_frames(custom_name_xyz, &mp0b_loaded)?[0].species,
            vec![8, 14]
        );

        // Non-periodic frame without Lattice is allowed when pbc="F F F" or omitted.
        let non_periodic = "1\nProperties=species:S:1:pos:R:3 pbc=\"F F F\"\nO 0.0 0.0 0.0\n";
        let f_np = &parse_extxyz_frames(non_periodic, &mp0b_loaded)?[0];
        assert_eq!(f_np.pbc, [false; 3]);
        assert_eq!(f_np.cell, [[0.0; 3]; 3]);

        // Reject missing Lattice when any pbc axis is true.
        for bad_pbc in ["T T T", "T F F", "F T F"] {
            let txt = format!("1\nProperties=species:S:1:pos:R:3 pbc=\"{bad_pbc}\"\nO 0 0 0\n");
            assert!(parse_extxyz_frames(&txt, &mp0b_loaded)
                .unwrap_err()
                .to_string()
                .contains("missing Lattice"));
        }

        // Reject Lattice without explicit pbc.
        let lattice_no_pbc =
            "1\nLattice=\"4 0 0 0 4 0 0 0 4\" Properties=species:S:1:pos:R:3\nO 0 0 0\n";
        assert!(parse_extxyz_frames(lattice_no_pbc, &mp0b_loaded)
            .unwrap_err()
            .to_string()
            .contains("missing pbc"));

        // Reject malformed / unsupported Properties layouts and column-count mismatches.
        for (txt, expected_err) in [
            (
                "1\nLattice=\"4 0 0 0 4 0 0 0 4\" Properties=species:S:1:pos:R:2 pbc=\"T T T\"\nO 0 0\n",
                "layout R:3",
            ),
            (
                "1\nLattice=\"4 0 0 0 4 0 0 0 4\" Properties=species:S:1 pbc=\"T T T\"\nO\n",
                "missing required pos:R:3",
            ),
            (
                "1\nLattice=\"4 0 0 0 4 0 0 0 4\" Properties=pos:R:3 pbc=\"T T T\"\n0 0 0\n",
                "missing required species/Z/numbers",
            ),
            (
                "1\nLattice=\"4 0 0 0 4 0 0 0 4\" Properties=species:S:1:pos:R:3 pbc=\"T T T\"\nO 0.0 0.0 0.0 1.0\n",
                "expected 4 columns",
            ),
            (
                "1\nLattice=\"4 0 0 0 4 0 0 0 4\" pbc=\"T T T\"\nO 0.0 0.0 0.0 0.0\n",
                "expected 4 columns",
            ),
            (
                "1\nLattice=\"4 0 0 0 4 0 0 0 4\" Properties=species:S:1:Z:I:1:pos:R:3 pbc=\"T T T\"\nO 14 0.0 0.0 0.0\n",
                "inconsistent species",
            ),
        ] {
            let err = parse_extxyz_frames(txt, &mp0b_loaded)
                .unwrap_err()
                .to_string();
            assert!(
                err.contains(expected_err),
                "expected {expected_err:?} in error {err:?}"
            );
        }

        // Regression tests: overflowing atom counts and Properties column widths must
        // return errors without arithmetic overflow or giant Vec::with_capacity panics.
        for bad_count in [usize::MAX, usize::MAX - 1, 2] {
            let txt = format!(
                "{bad_count}\nLattice=\"4 0 0 0 4 0 0 0 4\" Properties=species:S:1:pos:R:3 pbc=\"T T T\"\nO 0.0 0.0 0.0\n"
            );
            let err = parse_extxyz_frames(&txt, &mp0b_loaded)
                .unwrap_err()
                .to_string();
            assert!(
                err.contains("truncated extxyz frame"),
                "expected truncated error for natoms={bad_count}, got {err:?}"
            );
        }
        for (pad_width, desc) in [
            (usize::MAX, "usize::MAX before pos"),
            (usize::MAX - 2, "pos:R:3 pushing past usize::MAX"),
        ] {
            let txt = format!(
                "1\nLattice=\"4 0 0 0 4 0 0 0 4\" Properties=species:S:1:pad:R:{pad_width}:pos:R:3 pbc=\"T T T\"\nO 0.0 0.0 0.0\n"
            );
            let err = parse_extxyz_frames(&txt, &mp0b_loaded)
                .unwrap_err()
                .to_string();
            assert!(
                err.contains("Properties column width overflow"),
                "expected overflow error for {desc}, got {err:?}"
            );
        }
        Ok(())
    }
}
