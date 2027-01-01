//! L2WM, the Locally Linear World Model (arXiv:2612.39633), without its
//! action input.
//!
//! The predictor is not a Transformer. With `z_t` the embedding of a patch and
//! `h_t` the last `history` states, newest first, the next state is
//!
//! `z_(t+1) = z_t + U(h_t) D V(h_t) z_t`.
//!
//! `V` reads `rank` features from `z_t` and `U` writes them back; both are
//! block diagonal over the heads, and each is the output of a small network on
//! `h_t`. `D` mixes the features of all heads. In the paper a network makes
//! `D` from the action; a series has none, so the hidden layer of that network
//! is a learned vector here. Its output layer starts at zero: the untrained
//! predictor is the identity.
//!
//! A rollout starts at a patch with its state repeated `history` times, and
//! every predicted state enters the history of the next step. For the `pred`
//! score a patch gets the mean squared error of its embedding as predicted by
//! the rollouts that reach it, one for each number of steps.

use super::next_latent::whole;
use super::{forward_split, Loss, Spec, Step, Version};
use crate::config::{invalid, Result};
use crate::masks::MaskSet;
use crate::nn::layers::{Activation, Linear, Mlp};
use crate::nn::{Builder, Graph, Id};
use crate::regs::wem_reg;
use burn::tensor::Tensor;

/// The largest absolute value of a coordinate of a predicted state: its square
/// still fits a 32-bit float. The update is a product of three factors that
/// all grow with the input, and a patch far outside the training data would
/// otherwise overflow.
const STATE_LIMIT: f64 = 1e15;

/// The largest divisor of `n` that is at most `limit`.
fn largest_divisor(n: usize, limit: usize) -> usize {
    (1..=limit.min(n).max(1))
        .rev()
        .find(|d| n.is_multiple_of(*d))
        .unwrap_or(1)
}

/// The multiple of `heads` nearest to a sixth of `d_model` (the paper has rank
/// 32 at an embedding of 192), at least `heads`.
fn default_rank(d_model: usize, heads: usize) -> usize {
    let multiple = (d_model as f64 / (6 * heads) as f64).round_ties_even();
    heads * (multiple as usize).max(1)
}

#[derive(Debug, Clone)]
pub(super) struct L2Wm {
    tokenizer: Mlp,
    /// The networks that give `V` and `U` from the last states.
    read: Mlp,
    write: Mlp,
    /// What stands in for the hidden layer of the paper's action network.
    no_action: Id,
    mix: Linear,
    n_tokens: usize,
    d_model: usize,
    heads: usize,
    rank: usize,
    history: usize,
    /// Steps of a rollout.
    steps: usize,
    slices: usize,
    reg_weight: f64,
}

impl L2Wm {
    pub fn new(s: &Spec, b: &mut Builder) -> Result<Self> {
        let (d, p) = (s.d_model, &s.params);
        let history = whole(p, "history", 1)?;
        let rollout = whole(p, "rollout", 1)?;
        let heads = largest_divisor(d, whole(p, "n_op_heads", 1)?);
        let rank = match p.given_num("rank") {
            Some(v) if v.is_finite() && v >= 0.0 => v as usize,
            Some(v) => {
                return Err(invalid(format!(
                    "the constant \"rank\" must be a whole number, got {v}"
                )))
            }
            None => default_rank(d, heads),
        };
        if rank < heads || !rank.is_multiple_of(heads) {
            return Err(invalid(format!(
                "the constant \"rank\" must be a multiple of the {heads} heads of the operator, got {rank}"
            )));
        }
        let sizes = [
            history.checked_mul(d),
            rank.checked_mul(rank),
            (rank / heads).checked_mul(d),
        ];
        let [Some(wide), Some(square), Some(out)] = sizes else {
            return Err(invalid(
                "the constants \"history\" and \"rank\" are too large",
            ));
        };
        let tokenizer = Mlp::new(b, "tokenizer", [s.token_dim(), d, d], Activation::Gelu);
        let read = Mlp::new(b, "read", [wide, d, out], Activation::Silu);
        let write = Mlp::new(b, "write", [wide, d, out], Activation::Silu);
        let no_action = b.randn("no_action", &[d], 1.0);
        // drawn like every linear layer, then set to zero
        let mix = Linear::new(b, "mix", d, square);
        for id in [mix.weight, mix.bias] {
            b.store.entries[id.0].data.fill(0.0);
        }
        Ok(L2Wm {
            tokenizer,
            read,
            write,
            no_action,
            mix,
            n_tokens: s.n_tokens,
            d_model: d,
            heads,
            rank,
            history,
            steps: rollout.min(s.n_tokens.saturating_sub(1)),
            slices: s.sigreg_slices,
            reg_weight: p.num("reg_weight"),
        })
    }

    /// The matrix `D` that mixes the features of the heads, (rank, rank).
    fn mixer(&self, g: &Graph) -> Tensor<2> {
        let (d, r) = (self.d_model, self.rank);
        let hidden = Activation::Silu.apply(g.get::<1>(self.no_action));
        let scale = 4.0 / (r as f64 * (d as f64).sqrt());
        self.mix.forward2(g, hidden.reshape([1, d])).reshape([r, r]) * scale
    }

    /// One application of the operator. `hist` (B, n, history * D) holds the
    /// last states, newest first; the next state is (B, n, D).
    fn step(&self, g: &Graph, hist: Tensor<3>, mixer: &Tensor<2>) -> Tensor<3> {
        let [b, n, _] = hist.dims();
        let (h, d, r) = (self.heads, self.d_model, self.rank);
        let rows = b * n;
        let z = hist.clone().narrow(2, 0, d);
        let v = self.read.forward(g, hist.clone());
        let u = self.write.forward(g, hist);
        let feats = v
            .reshape([rows * h, r / h, d / h])
            .matmul(z.clone().reshape([rows * h, d / h, 1]))
            .reshape([rows, r]);
        let mixed = feats.matmul(mixer.clone().transpose());
        let update = u
            .reshape([rows * h, d / h, r / h])
            .matmul(mixed.reshape([rows * h, r / h, 1]))
            .reshape([b, n, d]);
        let out = z + update;
        // an input far outside the training data can overflow in the products;
        // such a state is kept finite
        let lost = out.clone().is_nan();
        out.clamp(-STATE_LIMIT, STATE_LIMIT)
            .mask_fill(lost, STATE_LIMIT)
    }

    /// For `k = 1 ..= steps` the states that the rollouts predict after `k`
    /// steps and the embeddings of the patches they are predictions of, each
    /// (B, T - k, D): entry `s` belongs to the rollout that started at patch
    /// `s` and is a prediction of patch `s + k`.
    fn rollouts(&self, g: &Graph, z: &Tensor<3>) -> Vec<(Tensor<3>, Tensor<3>)> {
        let t = z.dims()[1];
        let mixer = self.mixer(g);
        let mut states = vec![z.clone().narrow(1, 0, t - 1); self.history];
        let mut pairs = Vec::with_capacity(self.steps);
        for k in 1..=self.steps {
            let n = t - k;
            states = states.into_iter().map(|s| s.narrow(1, 0, n)).collect();
            let pred = self.step(g, Tensor::cat(states.clone(), 2), &mixer);
            pairs.push((pred.clone(), z.clone().narrow(1, k, n)));
            states.pop();
            states.insert(0, pred);
        }
        pairs
    }
}

impl Version for L2Wm {
    fn loss(&self, g: &Graph, x: Tensor<3>, step: &mut Step) -> Loss {
        let z = self.tokenizer.forward(g, x);
        let mut sum: Option<Tensor<1>> = None;
        let mut count = 0;
        for (pred, target) in self.rollouts(g, &z) {
            count += pred.dims().iter().product::<usize>();
            let part = (pred - target).square().sum();
            sum = Some(match sum {
                Some(v) => v + part,
                None => part,
            });
        }
        let Some(sum) = sum else {
            unreachable!("a window has two patches or more, so a rollout has a step")
        };
        let pred = sum * (1.0 / count as f64);
        let reg = wem_reg(g, z.swap_dims(0, 1), self.slices, step.rng);
        Loss {
            total: pred.clone() + reg * self.reg_weight,
            pred,
        }
    }

    fn errors(&self, g: &Graph, x: Tensor<3>, _: &MaskSet) -> (Tensor<3>, Tensor<3>) {
        let [b, t, _] = x.dims();
        let z = self.tokenizer.forward(g, x);
        let mut total = Tensor::<2>::zeros([b, t - 1], g.device());
        for (k, (pred, target)) in self.rollouts(g, &z).into_iter().enumerate() {
            // the rollouts of k + 1 steps reach the patches from k + 1 on
            let err = (pred - target).square().mean_dim(2).reshape([b, t - 1 - k]);
            total = total
                + if k == 0 {
                    err
                } else {
                    Tensor::cat(vec![Tensor::zeros([b, k], g.device()), err], 1)
                };
        }
        let reached = (0..t - 1).map(|j| (j + 1).min(self.steps) as f32);
        let reached = g.tensor(reached.collect(), [1, t - 1]);
        ((total / reached).reshape([b, 1, t - 1]), z)
    }

    fn fixed_masks(&self) -> Option<MaskSet> {
        Some(forward_split(1, self.n_tokens))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_of_the_operator() {
        assert_eq!(largest_divisor(64, 4), 4);
        assert_eq!(largest_divisor(18, 4), 3);
        assert_eq!(largest_divisor(7, 4), 1);
        assert_eq!(largest_divisor(6, 100), 6);
        // the paper: rank 32 at an embedding of 192
        assert_eq!(default_rank(192, 4), 32);
        assert_eq!(default_rank(64, 4), 12);
        assert_eq!(default_rank(16, 4), 4);
        assert_eq!(default_rank(8, 8), 8);
    }
}
