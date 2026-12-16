//! Which tokens are the context and which are predicted.

use crate::nn::Graph;
use crate::rng::TorchRng;
use burn::tensor::Tensor;
use serde::{Deserialize, Serialize};
use std::str::FromStr;

/// The pattern in which tokens are hidden from the context encoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MaskMode {
    /// A uniformly random subset of the tokens.
    Random,
    /// One contiguous block at a random position.
    Block,
    /// Always the last tokens: a causal mask.
    Forecast,
    /// A block or the last tokens, with equal probability.
    Mixed,
}

impl MaskMode {
    /// Every mode with its name.
    pub const ALL: [(&'static str, MaskMode); 4] = [
        ("random", MaskMode::Random),
        ("block", MaskMode::Block),
        ("forecast", MaskMode::Forecast),
        ("mixed", MaskMode::Mixed),
    ];
}

impl FromStr for MaskMode {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        crate::config::parse_name(s, &Self::ALL, "mask mode")
    }
}

/// Rows of token indices, all of the same length.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Index {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<usize>,
}

impl Index {
    pub fn from_rows(rows: Vec<Vec<usize>>) -> Self {
        let cols = rows.first().map_or(0, Vec::len);
        Index {
            rows: rows.len(),
            cols,
            data: rows.into_iter().flatten().collect(),
        }
    }

    pub fn row(&self, i: usize) -> &[usize] {
        &self.data[i * self.cols..(i + 1) * self.cols]
    }

    /// Every row `times` times, next to each other.
    pub fn repeat_rows(&self, times: usize) -> Index {
        let rows = (0..self.rows).flat_map(|r| std::iter::repeat_n(self.row(r), times));
        Index {
            rows: self.rows * times,
            cols: self.cols,
            data: rows.flatten().copied().collect(),
        }
    }

    /// The rows of tokens that are not in the corresponding row of `self`.
    fn complement(&self, n_tokens: usize) -> Index {
        let mut data = Vec::with_capacity(self.rows * (n_tokens - self.cols));
        let mut hidden = vec![false; n_tokens];
        for r in 0..self.rows {
            hidden.fill(false);
            self.row(r).iter().for_each(|&t| hidden[t] = true);
            data.extend((0..n_tokens).filter(|&t| !hidden[t]));
        }
        Index {
            rows: self.rows,
            cols: n_tokens - self.cols,
            data,
        }
    }
}

/// Context and target tokens.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct MaskSet {
    pub ctx: Index,
    pub tgt: Index,
}

/// The positions of the `k` smallest values, in ascending order of position.
fn smallest(values: &[f32], k: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..values.len()).collect();
    order.sort_by(|&a, &b| values[a].total_cmp(&values[b]));
    order.truncate(k);
    order.sort_unstable();
    order
}

/// One (context, target) split per row, for training.
pub(crate) fn sample_masks(
    rows: usize,
    n_tokens: usize,
    n_mask: usize,
    mode: MaskMode,
    rng: &mut TorchRng,
) -> MaskSet {
    let last = n_tokens - n_mask;
    let tgt: Vec<Vec<usize>> = if mode == MaskMode::Random {
        let u = rng.rand(rows * n_tokens);
        u.chunks(n_tokens)
            .map(|row| smallest(row, n_mask))
            .collect()
    } else {
        // the positions are drawn in every mode, so that the modes leave the
        // generator in comparable states
        let mut start: Vec<usize> = (0..rows).map(|_| rng.randint(0, last + 1)).collect();
        match mode {
            MaskMode::Forecast => start.fill(last),
            MaskMode::Mixed => {
                for (s, u) in start.iter_mut().zip(rng.rand(rows)) {
                    if u < 0.5 {
                        *s = last;
                    }
                }
            }
            _ => {}
        }
        start
            .into_iter()
            .map(|s| (s..s + n_mask).collect())
            .collect()
    };
    let tgt = Index::from_rows(tgt);
    MaskSet {
        ctx: tgt.complement(n_tokens),
        tgt,
    }
}

/// The masks shared by all rows when scoring.
///
/// The block modes enumerate every position if `n_samples` is `None` or large
/// enough; `Random` cuts random permutations into groups, so that every token
/// is hidden about equally often.
pub(crate) fn eval_masks(
    n_tokens: usize,
    n_mask: usize,
    mode: MaskMode,
    n_samples: Option<usize>,
    rng: &mut TorchRng,
) -> MaskSet {
    let last = n_tokens - n_mask;
    let block = |s: usize| (s..s + n_mask).collect::<Vec<_>>();
    let tgt = match mode {
        MaskMode::Forecast => vec![block(last)],
        MaskMode::Block | MaskMode::Mixed => {
            let mut starts: Vec<usize> = (0..=last).collect();
            if let Some(k) = n_samples.filter(|&k| k < starts.len()) {
                starts = rng.randperm(starts.len());
                starts.truncate(k);
                starts.sort_unstable();
            }
            starts.into_iter().map(block).collect()
        }
        MaskMode::Random => {
            let k = n_samples.unwrap_or(8);
            let mut rows = Vec::with_capacity(k);
            while rows.len() < k {
                let perm = rng.randperm(n_tokens);
                for group in perm.chunks_exact(n_mask).take(k - rows.len()) {
                    let mut g = group.to_vec();
                    g.sort_unstable();
                    rows.push(g);
                }
            }
            rows
        }
    };
    let tgt = Index::from_rows(tgt);
    MaskSet {
        ctx: tgt.complement(n_tokens),
        tgt,
    }
}

// ----------------------------------------------------------------------
// T-JEPA
// ----------------------------------------------------------------------

/// Smallest and largest number of context and of target tokens.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct SizeRanges {
    pub ctx: (usize, usize),
    pub tgt: (usize, usize),
}

/// Token counts for the shares, at least one context and one target token.
pub(crate) fn tjepa_size_ranges(n_tokens: usize, ctx: (f64, f64), tgt: (f64, f64)) -> SizeRanges {
    let t = n_tokens;
    let count = |share: f64| (t as f64 * share).round_ties_even() as usize;
    let c_lo = count(ctx.0).max(1).min(t - 1);
    let t_lo = count(tgt.0).max(1).min(t - c_lo);
    let c_hi = count(ctx.1).max(c_lo).min(t - t_lo);
    let t_hi = count(tgt.1).max(t_lo).min(t - c_lo);
    SizeRanges {
        ctx: (c_lo, c_hi),
        tgt: (t_lo, t_hi),
    }
}

/// One (context, target) size, shared by a batch.
pub(crate) fn sample_tjepa_sizes(
    n_tokens: usize,
    r: &SizeRanges,
    rng: &mut TorchRng,
) -> (usize, usize) {
    let pick = |(lo, hi): (usize, usize), u: f32| {
        lo + ((hi - lo) as f64 * f64::from(u)).round_ties_even() as usize
    };
    for _ in 0..100 {
        let u = rng.rand(2);
        let (c, t) = (pick(r.ctx, u[0]), pick(r.tgt, u[1]));
        if c + t <= n_tokens {
            return (c, t);
        }
    }
    (r.ctx.0, r.tgt.0)
}

/// T-JEPA's training masks: a random context of `n_ctx` tokens per row and
/// `n_pred` random target sets of `n_tgt` tokens among the others. The target
/// index has `rows * n_pred` rows.
pub(crate) fn sample_tjepa_masks(
    rows: usize,
    n_tokens: usize,
    n_ctx: usize,
    n_tgt: usize,
    n_pred: usize,
    rng: &mut TorchRng,
) -> MaskSet {
    let u = rng.rand(rows * n_tokens);
    let rest_len = n_tokens - n_ctx;
    let pick = rng.rand(rows * n_pred * rest_len);
    let (mut ctx, mut tgt) = (Vec::with_capacity(rows), Vec::with_capacity(rows * n_pred));
    for (r, row) in u.chunks(n_tokens).enumerate() {
        let mut perm: Vec<usize> = (0..n_tokens).collect();
        perm.sort_by(|&a, &b| row[a].total_cmp(&row[b]));
        let rest = &perm[n_ctx..];
        for p in 0..n_pred {
            let start = (r * n_pred + p) * rest_len;
            let chosen = smallest(&pick[start..start + rest_len], n_tgt);
            let mut t: Vec<usize> = chosen.into_iter().map(|i| rest[i]).collect();
            t.sort_unstable();
            tgt.push(t);
        }
        let mut c = perm[..n_ctx].to_vec();
        c.sort_unstable();
        ctx.push(c);
    }
    MaskSet {
        ctx: Index::from_rows(ctx),
        tgt: Index::from_rows(tgt),
    }
}

/// T-JEPA's masks for scoring: the targets walk through random permutations,
/// the context of each is a random subset of the remaining tokens.
pub(crate) fn eval_tjepa_masks(
    n_tokens: usize,
    n_ctx: usize,
    n_tgt: usize,
    n_samples: usize,
    rng: &mut TorchRng,
) -> MaskSet {
    let (mut ctx, mut tgt) = (Vec::new(), Vec::new());
    while tgt.len() < n_samples {
        let perm = rng.randperm(n_tokens);
        for group in perm.chunks_exact(n_tgt) {
            let rest: Vec<usize> = (0..n_tokens).filter(|t| !group.contains(t)).collect();
            let keep = rng.randperm(rest.len());
            let mut c: Vec<usize> = keep[..n_ctx].iter().map(|&i| rest[i]).collect();
            c.sort_unstable();
            let mut t = group.to_vec();
            t.sort_unstable();
            ctx.push(c);
            tgt.push(t);
            if tgt.len() == n_samples {
                break;
            }
        }
    }
    MaskSet {
        ctx: Index::from_rows(ctx),
        tgt: Index::from_rows(tgt),
    }
}

// ----------------------------------------------------------------------
// gathering
// ----------------------------------------------------------------------

/// How the rows of an [`Index`] apply to the rows of a batch.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Pick<'a> {
    /// Row `b` of the index belongs to row `b / (index rows / batch)`.
    PerRow(&'a Index),
    /// Every row of the index applies to every row of the batch: the result has
    /// `batch * index.rows` rows, those of one batch row next to each other.
    Shared(&'a Index),
}

impl Pick<'_> {
    pub fn cols(&self) -> usize {
        match self {
            Pick::PerRow(i) | Pick::Shared(i) => i.cols,
        }
    }

    /// `x[b, index[b]]` of (B, T, D).
    pub fn gather(&self, g: &Graph, x: Tensor<3>) -> Tensor<3> {
        let [b, t, d] = x.dims();
        let (flat, rows, cols): (Vec<i64>, usize, usize) = match self {
            Pick::PerRow(idx) => {
                let per = idx.rows / b;
                let flat = idx.data.iter().enumerate();
                let flat = flat.map(|(i, &v)| ((i / idx.cols / per) * t + v) as i64);
                (flat.collect(), idx.rows, idx.cols)
            }
            Pick::Shared(idx) => {
                let flat = (0..b).flat_map(|r| idx.data.iter().map(move |&v| (r * t + v) as i64));
                (flat.collect(), b * idx.rows, idx.cols)
            }
        };
        x.reshape([b * t, d])
            .select(0, g.ints(flat))
            .reshape([rows, cols, d])
    }

    /// `table[index]` for a table (T, D), broadcast over a batch of `b` rows.
    pub fn lookup(&self, g: &Graph, table: Tensor<2>, b: usize) -> Tensor<3> {
        let d = table.dims()[1];
        let (Pick::PerRow(idx) | Pick::Shared(idx)) = self;
        let flat = idx.data.iter().map(|&v| v as i64).collect();
        let rows = table
            .select(0, g.ints(flat))
            .reshape([idx.rows, idx.cols, d]);
        match self {
            Pick::PerRow(_) => rows,
            Pick::Shared(_) => rows.repeat_dim(0, b),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn masks_split_the_tokens() {
        let mut g = TorchRng::new(0);
        for (_, mode) in MaskMode::ALL {
            for set in [
                sample_masks(5, 9, 3, mode, &mut g),
                eval_masks(9, 3, mode, None, &mut g),
            ] {
                for r in 0..set.tgt.rows {
                    let mut all = [set.ctx.row(r), set.tgt.row(r)].concat();
                    all.sort_unstable();
                    assert_eq!(all, (0..9).collect::<Vec<_>>());
                }
            }
        }
    }

    #[test]
    fn block_masks_cover_every_position() {
        let set = eval_masks(10, 3, MaskMode::Block, None, &mut TorchRng::new(0));
        assert_eq!(set.tgt.rows, 8);
        assert_eq!(set.tgt.row(7), [7, 8, 9]);
        let some = eval_masks(10, 3, MaskMode::Block, Some(4), &mut TorchRng::new(0));
        assert_eq!(some.tgt.rows, 4);
    }

    #[test]
    fn tjepa_targets_avoid_the_context() {
        let mut g = TorchRng::new(3);
        for t in [2usize, 3, 10, 40] {
            let r = tjepa_size_ranges(t, (0.2, 0.4), (0.2, 0.4));
            let (c, m) = sample_tjepa_sizes(t, &r, &mut g);
            assert!(c >= 1 && m >= 1 && c + m <= t);
            let set = sample_tjepa_masks(6, t, c, m, 4, &mut g);
            for row in 0..set.tgt.rows {
                let ctx = set.ctx.row(row / 4);
                assert!(set.tgt.row(row).iter().all(|v| !ctx.contains(v)));
            }
            let set = eval_tjepa_masks(t, c, m, 8, &mut g);
            assert_eq!((set.ctx.rows, set.tgt.rows), (8, 8));
        }
    }
}
