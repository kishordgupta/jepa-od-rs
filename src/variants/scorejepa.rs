//! The S-JEPA of "Planning as Likelihood Evaluation" (arXiv:2611.39990) without
//! actions and language: the predictor is a conditional denoiser of the target
//! representation of a later patch, and the score is its weighted denoising
//! error at the observed next patch.

use super::dpc::scalar_embedding;
use super::{forward_split, Ema, Loss, Spec, Step, Version};
use crate::config::Schedule;
use crate::masks::{Index, MaskSet, Pick};
use crate::nn::layers::{causal_mask, Activation, BatchNorm, Embedding, Linear, Mlp, Stack};
use crate::nn::{Builder, Copied, Graph, Id};
use crate::regs::{mse, one_group, variance_loss};
use crate::rng::TorchRng;
use burn::tensor::Tensor;

#[derive(Debug, Clone)]
pub(super) struct ScoreJepa {
    encoder: Mlp,
    run: std::ops::Range<usize>,
    copy: Copied,
    target_norm: BatchNorm,
    in_context: Linear,
    in_target: Linear,
    pos: Id,
    horizon: Embedding,
    backbone: Stack,
    out: Linear,
    alpha_bar: Vec<f32>,
    /// Noise levels of the score from the highest down, with their weights.
    levels: Vec<(usize, f64)>,
    score_eps: Vec<f32>,
    n_tokens: usize,
    max_context: usize,
    max_horizon: usize,
    high_from: f64,
    high_share: f64,
    hinge_weight: f64,
}

impl ScoreJepa {
    pub fn new(s: &Spec, b: &mut Builder) -> Self {
        let (d, p) = (s.d_model, &s.params);
        let max_context = p.count("max_context").min(s.n_tokens - 1);
        let max_horizon = p.count("max_horizon").min(s.n_tokens - 1);
        let (encoder, run) =
            b.tracked(|b| Mlp::new(b, "encoder", [s.token_dim(), d, d], Activation::Gelu));
        let copy = b.frozen_copy(run.clone(), "encoder", "target_encoder");

        let n_levels = p.count("n_levels");
        let beta = p.list("beta");
        let mut product = 1.0;
        let alpha_bar: Vec<f64> = (0..n_levels)
            .map(|i| {
                let share = i as f64 / (n_levels.max(2) - 1) as f64;
                product *= 1.0 - (beta[0] + (beta[1] - beta[0]) * share);
                product
            })
            .collect();
        let mut chosen: Vec<usize> = p
            .list("score_levels")
            .iter()
            .map(|&v| (v.max(0.0) as usize).min(n_levels - 1))
            .collect();
        chosen.sort_unstable_by(|a, b| b.cmp(a));
        chosen.dedup();
        // rectangle rule: half the width of the interval of signal-to-noise ratios
        let mut last = 0.0;
        let levels: Vec<(usize, f64)> = chosen
            .into_iter()
            .map(|l| {
                let snr = alpha_bar[l] / (1.0 - alpha_bar[l]);
                let width = snr - last;
                last = snr;
                (l, 0.5 * width)
            })
            .collect();
        ScoreJepa {
            encoder,
            run,
            copy,
            target_norm: BatchNorm::new(b, "target_norm", d, false),
            in_context: Linear::new(b, "inp_context", d, d),
            in_target: Linear::new(b, "inp_target", d, d),
            pos: b.randn("pos", &[max_context + 1, d], 0.02),
            horizon: Embedding::new(b, "horizon", max_horizon, d),
            backbone: Stack::new(b, "backbone", s.encoder(), s.encoder_norm),
            out: Linear::new(b, "out", d, d),
            alpha_bar: alpha_bar.into_iter().map(|v| v as f32).collect(),
            score_eps: TorchRng::new(0).randn(levels.len() * d),
            levels,
            n_tokens: s.n_tokens,
            max_context,
            max_horizon,
            high_from: p.num("high_from"),
            high_share: p.num("high_share"),
            hinge_weight: p.num("hinge_weight"),
        }
    }

    /// Standardised target representations (B, T, D).
    fn targets(&self, g: &Graph, x: Tensor<3>) -> Tensor<3> {
        let z = self.encoder.forward(&g.copy(self.copy), x);
        let [b, t, d] = z.dims();
        self.target_norm
            .forward(g, z.reshape([b * t, d]))
            .reshape([b, t, d])
    }

    /// Targets (N, D) noised to one level per row.
    fn noised(&self, g: &Graph, x: Tensor<2>, levels: &[usize], eps: Tensor<2>) -> Tensor<2> {
        let n = levels.len();
        let column = |f: fn(f32) -> f32| {
            g.tensor(
                levels.iter().map(|&l| f(self.alpha_bar[l])).collect(),
                [n, 1],
            )
        };
        x * column(|a| a.sqrt()) + eps * column(|a| (1.0 - a).sqrt())
    }

    /// Estimate (N, D) of the clean target from the context (N, k, D).
    fn predict(
        &self,
        g: &Graph,
        context: Tensor<3>,
        noisy: Tensor<2>,
        levels: &[usize],
        horizon: usize,
    ) -> Tensor<2> {
        let [n, k, d] = context.dims();
        let tokens = Tensor::cat(
            vec![
                self.in_context.forward(g, context),
                self.in_target.forward2(g, noisy).reshape([n, 1, d]),
            ],
            1,
        );
        let levels: Vec<f32> = levels.iter().map(|&l| l as f32).collect();
        let cond = scalar_embedding(g, &levels, d, 1.0) + self.horizon.row(g, horizon - 1);
        let pos = g.get::<2>(self.pos).narrow(0, self.max_context - k, k + 1);
        let tokens = tokens + pos.unsqueeze() + cond.reshape([n, 1, d]);
        let h = self.backbone.masked(g, tokens, Some(causal_mask(g, k + 1)));
        self.out.forward2(g, h.narrow(1, k, 1).squeeze_dim(1))
    }

    /// Levels of a batch: a share of them from the upper end of the schedule.
    fn sample_levels(&self, n: usize, rng: &mut TorchRng) -> Vec<usize> {
        let total = self.alpha_bar.len();
        let any: Vec<usize> = (0..n).map(|_| rng.randint(0, total)).collect();
        let from = ((self.high_from * total as f64) as usize).min(total - 1);
        let high: Vec<usize> = (0..n).map(|_| rng.randint(from, total)).collect();
        let share = (self.high_share * n as f64).round_ties_even() as usize;
        rng.randperm(n)
            .into_iter()
            .zip(any.into_iter().zip(high))
            .map(|(p, (a, h))| if p < share { h } else { a })
            .collect()
    }

    fn energy(&self, g: &Graph, context: Tensor<3>, goal: Tensor<2>) -> Tensor<2> {
        let [n, d] = goal.dims();
        let mut sum: Option<Tensor<2>> = None;
        for (i, (level, weight)) in self.levels.iter().enumerate() {
            let levels = vec![*level; n];
            let eps = g.tensor(self.score_eps[i * d..(i + 1) * d].to_vec(), [1, d]);
            let noisy = self.noised(g, goal.clone(), &levels, eps);
            let est = self.predict(g, context.clone(), noisy, &levels, 1);
            let part = (est - goal.clone()).square().mean_dim(1) * *weight;
            sum = Some(match sum {
                Some(v) => v + part,
                None => part,
            });
        }
        sum.expect("there is at least one level")
    }
}

/// Windows `i .. i + k` of tokens for `i < n`.
fn windows(n: usize, k: usize) -> Index {
    Index::from_rows((0..n).map(|i| (i..i + k).collect()).collect())
}

impl Version for ScoreJepa {
    fn loss(&self, g: &Graph, x: Tensor<3>, step: &mut Step) -> Loss {
        let t = self.n_tokens;
        let k = step.rng.randint(1, self.max_context + 1);
        let h = step.rng.randint(1, self.max_horizon.min(t - k) + 1);
        let z = self.encoder.forward(g, x.clone());
        let target = self.targets(g, x).detach();
        let [b, _, d] = z.dims();
        let n = t - k - h + 1;
        let context = Pick::Shared(&windows(n, k)).gather(g, z);
        let target = target.narrow(1, k + h - 1, n).reshape([b * n, d]);
        let levels = self.sample_levels(b * n, step.rng);
        let eps = g.tensor(step.rng.randn(b * n * d), [b * n, d]);
        let noisy = self.noised(g, target.clone(), &levels, eps);
        let est = self.predict(g, context.clone(), noisy, &levels, h);
        let pred = mse(est, target);
        Loss {
            total: pred.clone() + variance_loss(one_group(context)) * self.hinge_weight,
            pred,
        }
    }

    fn errors(&self, g: &Graph, x: Tensor<3>, _: &MaskSet) -> (Tensor<3>, Tensor<3>) {
        let z = self.encoder.forward(g, x.clone());
        let goal = self.targets(g, x);
        let [b, t, d] = z.dims();
        let k = self.max_context;
        let mut parts = Vec::new();
        // the first patches have fewer than k patches before them
        for i in 1..k.min(t) {
            let context = z.clone().narrow(1, 0, i);
            let energy = self.energy(g, context, goal.clone().narrow(1, i, 1).reshape([b, d]));
            parts.push(energy.reshape([b, 1, 1]));
        }
        if t > k {
            let context = Pick::Shared(&windows(t - k, k)).gather(g, z.clone());
            let rest = goal.narrow(1, k, t - k).reshape([b * (t - k), d]);
            parts.push(self.energy(g, context, rest).reshape([b, 1, t - k]));
        }
        (Tensor::cat(parts, 2), z)
    }

    fn fixed_masks(&self) -> Option<MaskSet> {
        Some(forward_split(1, self.n_tokens))
    }

    fn ema(&self) -> Option<Ema> {
        Some(Ema {
            pairs: vec![self.copy.pair(self.run.clone())],
            schedule: Schedule::Fixed,
            end: 1.0,
        })
    }
}
