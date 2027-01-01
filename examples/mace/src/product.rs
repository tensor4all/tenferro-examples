//! Example-local lowering of the MACE symmetric contraction.

use std::collections::BTreeMap;

use strided_basic::{Exec, RawStridedMut, RawStridedRef};
use strided_multilinear::{IndexMode, Layout, Operation, Path, SegPolyElem, SegPolyPlan, Spec};

use crate::Result;

// One declared tensor pair from an output block. U is [output, input^degree,
// basis]; learned weights are [export species, basis, channel], lane last.
pub(crate) struct Basis<'a> {
    pub(crate) degree: u32,
    pub(crate) outputs: usize,
    pub(crate) params: usize,
    pub(crate) u: &'a [f64],
    pub(crate) weights: &'a [f64],
}

#[derive(Clone, Copy)]
pub(crate) struct Shape {
    pub(crate) species: usize,
    pub(crate) rows: usize,
    pub(crate) inputs: usize,
    pub(crate) outputs: usize,
    pub(crate) channels: usize,
}

// The caller supplies a bound on the batch by preparing for its node count.
// Check compact shape products before computing strides or passing layouts on.
fn size(dims: &[usize]) -> Result<usize> {
    dims.iter()
        .try_fold(1usize, |n, &d| n.checked_mul(d))
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or_else(|| "product shape overflow".into())
}

impl Shape {
    fn active(self, export: &[u32], atoms: &[u32]) -> Result<(Vec<usize>, Vec<i32>)> {
        if [
            self.species,
            self.rows,
            self.inputs,
            self.outputs,
            self.channels,
        ]
        .contains(&0)
            || self.inputs > u32::MAX as usize
            || self.outputs > u32::MAX as usize
            || self.species != export.len()
            || self.rows != atoms.len()
        {
            return Err("invalid product shape".into());
        }
        let map: BTreeMap<_, _> = export.iter().enumerate().map(|(i, &z)| (z, i)).collect();
        if map.len() != export.len() {
            return Err("duplicate export species".into());
        }
        let mut active = Vec::new();
        let mut gather = Vec::new();
        for z in atoms {
            let &row = map.get(z).ok_or("unknown atomic number")?;
            let slot = active
                .iter()
                .position(|&i| i == row)
                .unwrap_or(active.len());
            if slot == active.len() {
                active.push(row);
            }
            gather.push(i32::try_from(slot)?);
        }
        Ok((active, gather))
    }
}

// d is implicit in each table. The unused tuple slots are zero.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Term {
    output: u32,
    ids: [u32; 3],
}

impl Basis<'_> {
    fn visit(&self, shape: Shape, mut emit: impl FnMut(Term, usize, f64)) -> Result<()> {
        if !(1..=3).contains(&self.degree) || self.params == 0 || self.outputs == 0 {
            return Err("invalid product basis".into());
        }
        let tuples = shape
            .inputs
            .checked_pow(self.degree)
            .ok_or("product tuple overflow")?;
        if self.u.len() != size(&[self.outputs, tuples, self.params])?
            || self.weights.len() != size(&[shape.species, self.params, shape.channels])?
        {
            return Err("wrong U or weight tensor shape".into());
        }
        for (i, &value) in self.u.iter().enumerate().filter(|(_, u)| **u != 0.0) {
            let (mut tuple, param) = (i / self.params, i % self.params);
            let mut ids = [0; 3];
            for id in ids[..self.degree as usize].iter_mut().rev() {
                *id = (tuple % shape.inputs) as u32;
                tuple /= shape.inputs;
            }
            emit(
                Term {
                    output: tuple as u32,
                    ids,
                },
                param,
                value,
            );
        }
        Ok(())
    }

    fn fold(&self, shape: Shape, active: &[usize]) -> Result<(Vec<Term>, Vec<f64>)> {
        let lanes = size(&[active.len(), shape.channels])?;
        let mut folded = BTreeMap::new();
        self.visit(shape, |mut term, param, u| {
            term.ids[..self.degree as usize].sort_unstable();
            let row = folded.entry(term).or_insert_with(|| vec![0.0; lanes]);
            for (k, &species) in active.iter().enumerate() {
                for c in 0..shape.channels {
                    row[k * shape.channels + c] +=
                        u * self.weights[(species * self.params + param) * shape.channels + c];
                }
            }
        })?;
        let n = folded.len();
        u32::try_from(n)?;
        let mut values = vec![0.0; size(&[active.len(), n, shape.channels])?];
        let mut terms = Vec::with_capacity(n);
        for (t, (term, row)) in folded.into_iter().enumerate() {
            terms.push(term);
            for s in 0..active.len() {
                let start = (s * n + t) * shape.channels;
                values[start..start + shape.channels]
                    .copy_from_slice(&row[s * shape.channels..(s + 1) * shape.channels]);
            }
        }
        Ok((terms, values))
    }
}

#[derive(Clone, Copy)]
struct Compact {
    dims: [usize; 3],
    strides: [isize; 3],
    len: usize,
}

impl Compact {
    fn new(rows: usize, segments: usize, lanes: usize) -> Result<Self> {
        let dims = [rows, segments, lanes];
        Ok(Self {
            dims,
            strides: [size(&dims[1..])? as isize, lanes as isize, 1],
            len: size(&dims)?,
        })
    }

    fn layout(&self) -> Layout<'_> {
        Layout {
            dims: &self.dims,
            strides: &self.strides,
        }
    }
}

pub(crate) struct Product<T> {
    tables: Vec<(Compact, Vec<T>)>,
    gather: Vec<i32>,
    x: Compact,
    y: Compact,
    forward: SegPolyPlan<T>,
    reverse: SegPolyPlan<T>,
    reverse_uses_x: bool,
}

impl<T: SegPolyElem> Product<T> {
    // Blocks are contiguous in output order. Each block supplies its own degrees.
    pub(crate) fn prepare(
        shape: Shape,
        export: &[u32],
        atoms: &[u32],
        blocks: &[&[Basis<'_>]],
    ) -> Result<Self> {
        let (active, gather) = shape.active(export, atoms)?;
        let x = Compact::new(shape.rows, shape.inputs, shape.channels)?;
        let y = Compact::new(shape.rows, shape.outputs, shape.channels)?;
        let mut tables = Vec::new();
        let mut structure = Vec::new();
        let mut offset = 0;
        for block in blocks {
            let width = block.first().ok_or("empty product block")?.outputs;
            if width > shape.outputs - offset {
                return Err("product block exceeds output shape".into());
            }
            let mut degrees = [false; 4];
            for basis in *block {
                let d = basis.degree as usize;
                if basis.outputs != width || !(1..=3).contains(&d) || degrees[d] {
                    return Err("inconsistent block shape or degree".into());
                }
                degrees[d] = true;
                let (terms, weights) = basis.fold(shape, &active)?;
                if !terms.is_empty() {
                    tables.push((
                        Compact::new(active.len(), terms.len(), shape.channels)?,
                        weights.into_iter().map(T::from_coefficient).collect(),
                    ));
                    structure.push((d, offset as u32, terms));
                }
            }
            offset += width;
        }
        if offset != shape.outputs {
            return Err("product blocks do not cover output".into());
        }
        let forward = Self::compile(x, y, &tables, &structure, &gather, false)?;
        let reverse_uses_x = structure.iter().any(|(d, _, _)| *d > 1);
        let reverse = Self::compile(x, y, &tables, &structure, &gather, true)?;
        Ok(Self {
            tables,
            gather,
            x,
            y,
            forward,
            reverse,
            reverse_uses_x,
        })
    }

    fn compile(
        x: Compact,
        y: Compact,
        tables: &[(Compact, Vec<T>)],
        structure: &[(usize, u32, Vec<Term>)],
        gather: &[i32],
        reverse: bool,
    ) -> Result<SegPolyPlan<T>> {
        let uses_x = !reverse || structure.iter().any(|(d, _, _)| *d > 1);
        let mut layouts = Vec::new();
        if uses_x {
            layouts.push(x.layout());
        }
        if reverse {
            layouts.push(y.layout());
        }
        let first_coeff = layouts.len() as u32;
        layouts.extend(tables.iter().map(|(dims, _)| dims.layout()));
        let out = u32::try_from(layouts.len())?;
        let mut buffers = Vec::new();
        let mut segments = Vec::new();
        let mut ranges = Vec::new();
        for (k, (degree, offset, terms)) in structure.iter().enumerate() {
            let coeff = first_coeff + u32::try_from(k)?;
            let mut ids = [0; 5];
            ids[0] = coeff;
            ids[1] = u32::from(reverse && uses_x);
            ids[degree + 1] = out;
            buffers.push((ids, degree + 2));
            let start = u32::try_from(segments.len())?;
            let count = size(&[terms.len(), if reverse { *degree } else { 1 }])?;
            start
                .checked_add(u32::try_from(count)?)
                .ok_or("too many product paths")?;
            ranges.push((start, count as u32));
            for (t, term) in terms.iter().enumerate() {
                let o = offset + term.output;
                let input = &term.ids[..*degree];
                if reverse {
                    for q in 0..*degree {
                        let mut ids = [t as u32, o, 0, 0, 0];
                        ids[2..2 + q].copy_from_slice(&input[..q]);
                        ids[2 + q..degree + 1].copy_from_slice(&input[q + 1..]);
                        ids[degree + 1] = input[q];
                        segments.push((ids, degree + 2));
                    }
                } else {
                    let mut ids = [t as u32, 0, 0, 0, 0];
                    ids[1..degree + 1].copy_from_slice(input);
                    ids[degree + 1] = o;
                    segments.push((ids, degree + 2));
                }
            }
        }
        let operations: Vec<_> = buffers
            .iter()
            .zip(ranges)
            .map(|((ids, len), (path_start, num_paths))| Operation {
                buffers: &ids[..*len],
                path_start,
                num_paths,
            })
            .collect();
        let paths: Vec<_> = segments
            .iter()
            .map(|(ids, len)| Path {
                segments: &ids[..*len],
                coefficient: 1.0,
            })
            .collect();
        let indexes = indexes(first_coeff as usize, tables.len(), gather);
        let indexes: Vec<_> = indexes.iter().map(|m| &m[..]).collect();
        let spec = Spec {
            num_batch_axes: 1,
            operations: &operations,
            paths: &paths,
            indexes: &indexes,
        };
        Ok(SegPolyPlan::compile(
            &spec,
            &layouts,
            &[if reverse { x.layout() } else { y.layout() }],
        )?)
    }

    pub(crate) fn scratch_len(&self) -> usize {
        let rows = self.gather.len();
        self.forward
            .scratch_len(1, rows)
            .max(self.reverse.scratch_len(1, rows))
    }

    // Supplying bar_y selects the independent reverse replay; no forward output
    // or intermediate is needed. Output and scratch are reused by the caller.
    pub(crate) fn replay(
        &self,
        x: &[T],
        bar_y: Option<&[T]>,
        out: &mut [T],
        scratch: &mut [T],
    ) -> Result<()> {
        let (plan, dst) = if bar_y.is_some() {
            (&self.reverse, self.x)
        } else {
            (&self.forward, self.y)
        };
        if x.len() != self.x.len
            || out.len() != dst.len
            || bar_y.is_some_and(|b| b.len() != self.y.len)
            || scratch.len() < plan.scratch_len(1, self.gather.len())
        {
            return Err("wrong product replay buffer size".into());
        }
        let mut inputs = Vec::new();
        if bar_y.is_none() || self.reverse_uses_x {
            inputs.push(RawStridedRef::new(x, &self.x.dims, &self.x.strides, 0)?);
        }
        if let Some(bar) = bar_y {
            inputs.push(RawStridedRef::new(bar, &self.y.dims, &self.y.strides, 0)?);
        }
        for (layout, values) in &self.tables {
            inputs.push(RawStridedRef::new(
                values,
                &layout.dims,
                &layout.strides,
                0,
            )?);
        }
        let mut outputs = [RawStridedMut::new(out, &dst.dims, &dst.strides, 0)?];
        let modes = indexes(
            inputs.len() - self.tables.len(),
            self.tables.len(),
            &self.gather,
        );
        let modes: Vec<_> = modes.iter().map(|m| &m[..]).collect();
        plan.execute_into(&mut outputs, &inputs, &modes, &[], scratch, Exec::serial())?;
        Ok(())
    }
}

fn indexes(frame_buffers: usize, tables: usize, gather: &[i32]) -> Vec<[IndexMode<'_>; 1]> {
    let mut modes = vec![[IndexMode::Batched]; frame_buffers];
    modes.extend(std::iter::repeat_n([IndexMode::Gather(gather)], tables));
    modes.push([IndexMode::Batched]);
    modes
}

#[cfg(test)]
mod tests;
