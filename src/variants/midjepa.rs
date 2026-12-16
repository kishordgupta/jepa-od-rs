//! Mid-JEPA (arXiv:2612.03235) without its action heads: the embedding of the
//! middle patch of an interval is predicted from those of its two ends,
//! recursively.

use super::{forward_split, Loss, Spec, Step, Version};
use crate::config::{invalid, Result};
use crate::masks::MaskSet;
use crate::nn::layers::{Activation, LayerNorm, Linear, Mlp};
use crate::nn::{Builder, Graph};
use crate::regs::{mse, sigreg};
use burn::tensor::{activation, Tensor};

#[derive(Debug, Clone)]
pub(super) struct MidJepa {
    tokenizer: Mlp,
    hidden: [(Linear, LayerNorm); 2],
    out: Linear,
    n_tokens: usize,
    d_model: usize,
    weight: f64,
    slices: usize,
}

impl MidJepa {
    pub fn new(s: &Spec, b: &mut Builder) -> Result<Self> {
        if s.n_tokens < 3 {
            return Err(invalid("midjepa needs at least three patches per window"));
        }
        let d = s.d_model;
        let tokenizer = Mlp::new(b, "tokenizer", [s.token_dim(), d, d], Activation::Gelu);
        let h = ((s.params.num("hidden_mult") * d as f64) as usize).max(1);
        let (hidden, out) = b.scoped("midpoint", |b| {
            let first = (Linear::new(b, "0", 2 * d, h), LayerNorm::new(b, "1", h));
            let second = (Linear::new(b, "3", h, h), LayerNorm::new(b, "4", h));
            ([first, second], Linear::new(b, "6", h, d))
        });
        Ok(MidJepa {
            tokenizer,
            hidden,
            out,
            n_tokens: s.n_tokens,
            d_model: d,
            weight: s.params.num("sigreg_weight"),
            slices: s.sigreg_slices,
        })
    }

    fn middle(&self, g: &Graph, u: Tensor<3>, v: Tensor<3>) -> Tensor<3> {
        let mut h = Tensor::cat(vec![u.clone(), v.clone()], 2);
        for (lin, norm) in &self.hidden {
            h = activation::gelu(norm.forward(g, lin.forward(g, h)));
        }
        (u + v) * 0.5 + self.out.forward(g, h)
    }

    /// The tree of midpoints between the patches `lo` and `hi`: for every depth
    /// the patches and their predicted embeddings (B, n, D).
    fn tree(&self, g: &Graph, z: &Tensor<3>, lo: usize, hi: usize) -> Vec<(Vec<usize>, Tensor<3>)> {
        let b = z.dims()[0];
        let mut levels = Vec::new();
        let mut nodes = vec![(lo, hi)];
        let mut ends = (z.clone().narrow(1, lo, 1), z.clone().narrow(1, hi, 1));
        loop {
            let keep: Vec<usize> = (0..nodes.len())
                .filter(|&i| nodes[i].1 - nodes[i].0 > 1)
                .collect();
            if keep.is_empty() {
                return levels;
            }
            let pick = || g.ints(keep.iter().map(|&i| i as i64).collect());
            let (u, v) = (ends.0.select(1, pick()), ends.1.select(1, pick()));
            let w = self.middle(g, u.clone(), v.clone());
            let mids: Vec<usize> = keep
                .iter()
                .map(|&i| nodes[i].0 + (nodes[i].1 - nodes[i].0) / 2)
                .collect();
            nodes = keep
                .iter()
                .zip(&mids)
                .flat_map(|(&i, &m)| [(nodes[i].0, m), (m, nodes[i].1)])
                .collect();
            levels.push((mids, w.clone()));
            // the children of (u, v) are (u, w) and (w, v)
            let interleave = |a: Tensor<3>, b2: Tensor<3>| {
                let n = a.dims()[1];
                Tensor::stack::<4>(vec![a, b2], 2).reshape([b, 2 * n, self.d_model])
            };
            ends = (interleave(u, w.clone()), interleave(w, v));
        }
    }
}

fn pick_tokens(g: &Graph, z: &Tensor<3>, at: &[usize]) -> Tensor<3> {
    z.clone()
        .select(1, g.ints(at.iter().map(|&i| i as i64).collect()))
}

impl Version for MidJepa {
    fn loss(&self, g: &Graph, x: Tensor<3>, step: &mut Step) -> Loss {
        let n = self.n_tokens;
        let length = step.rng.randint(2, n);
        let lo = step.rng.randint(0, n - length);
        let z = self.tokenizer.forward(g, x);
        let levels = self.tree(g, &z, lo, lo + length);
        let depth = levels.len() as f64;
        let terms = levels
            .into_iter()
            .map(|(at, w)| mse(w, pick_tokens(g, &z, &at).detach()));
        let pred = terms
            .reduce(|a, b| a + b)
            .expect("an interval has a middle")
            * (1.0 / depth);
        let real = z.narrow(1, lo, length + 1).swap_dims(0, 1);
        Loss {
            total: pred.clone() + sigreg(g, real, self.slices, step.rng) * self.weight,
            pred,
        }
    }

    fn errors(&self, g: &Graph, x: Tensor<3>, _: &MaskSet) -> (Tensor<3>, Tensor<3>) {
        let z = self.tokenizer.forward(g, x);
        let (mut order, mut parts) = (Vec::new(), Vec::new());
        for (at, w) in self.tree(g, &z, 0, self.n_tokens - 1) {
            parts.push((w - pick_tokens(g, &z, &at)).square().mean_dim(2));
            order.extend(at);
        }
        // the midpoints are all inner patches, in the order of the tree
        let mut back: Vec<i64> = (0..order.len() as i64).collect();
        back.sort_by_key(|&i| order[i as usize]);
        let err = Tensor::cat(parts, 1).select(1, g.ints(back));
        (err.swap_dims(1, 2), z)
    }

    fn fixed_masks(&self) -> Option<MaskSet> {
        Some(forward_split(1, self.n_tokens - 1))
    }
}
