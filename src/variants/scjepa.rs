//! SC-JEPA, first published as MTS-JEPA (arXiv:2602.04643): the first half of the
//! window predicts the second, one variable at a time, as distributions over the
//! prototypes of a soft codebook and at two resolutions.

use super::{forward_split, Ema, Loss, Params, Spec, Step, Version};
use crate::config::{Result, Schedule};
use crate::masks::MaskSet;
use crate::nn::layers::{
    interleaved_positions, Activation, Attention, Linear, Mlp, Stack, StackSize,
};
use crate::nn::{Builder, Copied, EmaPair, Graph, Id};
use crate::regs::normalize;
use crate::train::Trainer;
use burn::tensor::{activation, Tensor};

/// Linear input, positions, Transformer: the common part of both predictors.
#[derive(Debug, Clone)]
struct History {
    input: Linear,
    pos: Id,
    body: Stack,
}

impl History {
    fn new(b: &mut Builder, prefix: &str, n_codes: usize, n_ctx: usize, size: StackSize) -> Self {
        History {
            input: Linear::new(b, &format!("{prefix}_in"), n_codes, size.dim),
            pos: b.randn(&format!("{prefix}_pos"), &[n_ctx, size.dim], 0.02),
            body: Stack::new(b, &format!("{prefix}_body"), size, true),
        }
    }

    fn forward(&self, g: &Graph, p: Tensor<3>) -> Tensor<3> {
        let h = self.input.forward(g, p) + g.get::<2>(self.pos).unsqueeze();
        self.body.forward(g, h)
    }
}

#[derive(Debug, Clone)]
pub(super) struct ScJepa {
    tokenizer: Mlp,
    pos: Vec<f32>,
    body: Stack,
    codes: Id,
    /// Encoder and codebook, which the targets have copies of.
    run: std::ops::Range<usize>,
    copy: Copied,
    fine: History,
    fine_out: Linear,
    coarse: History,
    query: Id,
    attention: Attention,
    coarse_out: Linear,
    decoder: Linear,
    /// 1 for every variable that is used, 0 for those constant in training.
    keep: Id,
    n_ctx: usize,
    n_fut: usize,
    patch_len: usize,
    n_channels: usize,
    d_model: usize,
    pred_dim: usize,
    params: Params,
}

/// One sequence per window and variable.
struct Views {
    ctx: Tensor<3>,
    fut: Tensor<3>,
    raw: Tensor<3>,
    mean: Tensor<3>,
    std: Tensor<3>,
}

/// `KL(target || prediction)` of log-probabilities over the last axis, which is
/// kept.
fn kl(target: Tensor<3>, pred: Tensor<3>) -> Tensor<3> {
    (target.clone().exp() * (target - pred)).sum_dim(2)
}

impl ScJepa {
    pub fn new(s: &Spec, b: &mut Builder) -> Self {
        let d = s.d_model;
        let n_fut = s.n_tokens / 2;
        let n_ctx = s.n_tokens - n_fut;
        let k = s.params.count("n_codes");
        let size = s.predictor();
        let ((tokenizer, body, codes), run) = b.tracked(|b| {
            let (tokenizer, body) = b.scoped("encoder", |b| {
                let tokenizer = Mlp::new(b, "tokenizer", [s.patch_len, d, d], Activation::Gelu);
                (
                    tokenizer,
                    Stack::new(b, "body", s.encoder(), s.encoder_norm),
                )
            });
            let scale = 1.0 / (d as f32).sqrt();
            (
                tokenizer,
                body,
                b.scoped("codebook", |b| b.randn("codes", &[k, d], scale)),
            )
        });
        let copy = b.frozen_copy(run.clone(), "", "target_");
        let fine = History::new(b, "fine", k, n_ctx, size);
        let fine_out = Linear::new(b, "fine_out", size.dim, k);
        let coarse = History::new(b, "coarse", k, n_ctx, size);
        ScJepa {
            tokenizer,
            pos: interleaved_positions(n_ctx, d),
            body,
            codes,
            run,
            copy,
            fine,
            fine_out,
            coarse,
            query: b.randn("coarse_query", &[size.dim], 0.02),
            attention: Attention::new(b, "coarse_attn", size.dim, size.heads, size.dropout),
            coarse_out: Linear::new(b, "coarse_out", size.dim, k),
            decoder: Linear::new(b, "decoder", d, s.patch_len),
            keep: b.buffer("keep", &[s.n_channels], vec![1.0; s.n_channels]),
            n_ctx,
            n_fut,
            patch_len: s.patch_len,
            n_channels: s.n_channels,
            d_model: d,
            pred_dim: size.dim,
            params: s.params.clone(),
        }
    }

    fn encode(&self, g: &Graph, x: Tensor<3>) -> Tensor<3> {
        let t = x.dims()[1];
        let pos = self.pos[..t * self.d_model].to_vec();
        let h = self.tokenizer.forward(g, x) + g.tensor(pos, [1, t, self.d_model]);
        self.body.forward(g, h)
    }

    /// Log-probabilities of the codes and the expected prototype.
    fn quantise(&self, g: &Graph, h: Tensor<3>) -> (Tensor<3>, Tensor<3>) {
        let codes = g.get::<2>(self.codes);
        let similarity =
            normalize(h, 1e-12).matmul(normalize(codes, 1e-12).transpose().unsqueeze());
        let logp = activation::log_softmax(similarity * (1.0 / self.params.num("temperature")), 2);
        let z = self.expected(g, logp.clone());
        (logp, z)
    }

    fn expected(&self, g: &Graph, logp: Tensor<3>) -> Tensor<3> {
        logp.exp().matmul(g.get::<2>(self.codes).unsqueeze())
    }

    fn views(&self, g: &Graph, x: Tensor<3>) -> Views {
        let (l, b) = (self.patch_len, x.dims()[0]);
        let steps = (self.n_ctx + self.n_fut) * l;
        let used: Vec<i64> = g
            .running(self.keep)
            .iter()
            .enumerate()
            .filter(|(_, k)| **k > 0.0)
            .map(|(i, _)| i as i64)
            .collect();
        let n = b * used.len();
        let xs = x
            .reshape([b, steps, self.n_channels])
            .select(2, g.ints(used))
            .swap_dims(1, 2)
            .reshape([n, steps]);
        let normalise = |u: Tensor<2>| {
            if !self.params.flag("instance_norm") {
                let one = Tensor::<2>::ones([n, 1], g.device());
                return (u, one.zeros_like(), one);
            }
            let mean = u.clone().mean_dim(1);
            let std = (u.clone().var_bias(1) + 1e-5).sqrt();
            ((u - mean.clone()) / std.clone(), mean, std)
        };
        let raw = xs.clone().narrow(1, 0, self.n_ctx * l);
        let (ctx, mean, std) = normalise(raw.clone());
        let (fut, _, _) = normalise(xs.narrow(1, self.n_ctx * l, self.n_fut * l));
        Views {
            ctx: ctx.reshape([n, self.n_ctx, l]),
            fut: fut.reshape([n, self.n_fut, l]),
            raw: raw.reshape([n, self.n_ctx, l]),
            mean: mean.reshape([n, 1, 1]),
            std: std.reshape([n, 1, 1]),
        }
    }

    /// Log-probabilities of the codes of the second half (N, n_fut, K) and of its
    /// coarse view (N, 1, K), from the code distributions of the first half.
    fn predict(&self, g: &Graph, p: Tensor<3>) -> (Tensor<3>, Tensor<3>) {
        let n = p.dims()[0];
        let fine = self.fine_out.forward(g, self.fine.forward(g, p.clone()));
        let memory = self.coarse.forward(g, p);
        let query = g
            .get::<1>(self.query)
            .reshape([1, 1, self.pred_dim])
            .repeat_dim(0, n);
        let coarse = self
            .coarse_out
            .forward(g, self.attention.cross(g, query, memory));
        (
            activation::log_softmax(fine.narrow(1, self.n_ctx - self.n_fut, self.n_fut), 2),
            activation::log_softmax(coarse, 2),
        )
    }

    /// Codes and expected prototypes of the second half and the codes of its
    /// time average, from the moving averages.
    fn targets(&self, g: &Graph, fut: Tensor<3>) -> [Tensor<3>; 3] {
        let g = &g.copy(self.copy);
        let n = fut.dims()[0];
        let (logp, z) = self.quantise(g, self.encode(g, fut.clone()));
        let coarse = fut
            .reshape([n, self.patch_len, self.n_fut])
            .mean_dim(2)
            .reshape([n, 1, self.patch_len]);
        let (coarse, _) = self.quantise(g, self.encode(g, coarse));
        [logp, z, coarse]
    }
}

impl Version for ScJepa {
    fn loss(&self, g: &Graph, x: Tensor<3>, step: &mut Step) -> Loss {
        let v = self.views(g, x);
        let per_sequence = 1.0 / v.ctx.dims()[0] as f64;
        let h = self.encode(g, v.ctx);
        let (logp, z) = self.quantise(g, h.clone());
        let p = logp.clone().exp();
        let (fine, coarse) = self.predict(g, p.clone());
        let [t_logp, t_z, t_coarse] = self.targets(g, v.fut).map(Tensor::detach);
        let [n, t, k] = p.dims();
        let marginal = p.clone().reshape([n * t, k]).mean_dim(0);

        let kl_fine = kl(t_logp, fine.clone()).sum() * per_sequence;
        let mse_fine = (t_z - self.expected(g, fine)).square().sum() * per_sequence;
        let kl_coarse = kl(t_coarse, coarse).sum() * per_sequence;
        let emb = (z.clone().detach() - h.clone()).square().sum() * per_sequence;
        let com = (z.clone() - h.detach()).square().sum() * per_sequence;
        let ent_sample = (p * logp).sum() * (-1.0 / (n * t) as f64);
        let ent_batch = (marginal.clone() * (marginal + 1e-12).log()).sum() * -1.0;
        let rec = (self.decoder.forward(g, z) * v.std + v.mean - v.raw)
            .square()
            .sum()
            * per_sequence;

        let w = |name: &str| self.params.num(name);
        let rec_weight =
            w("rec_weight_start") + (w("rec_weight_end") - w("rec_weight_start")) * step.frac;
        let total = (kl_fine.clone() + mse_fine * w("mse_weight")) * w("fine_weight")
            + kl_coarse * w("coarse_weight")
            + emb * w("emb_weight")
            + com * w("com_weight")
            + ent_sample * w("ent_sample_weight")
            - ent_batch * w("ent_batch_weight")
            + rec * rec_weight;
        Loss {
            total,
            pred: kl_fine,
        }
    }

    /// The largest error and code probability over the variables.
    fn errors(&self, g: &Graph, x: Tensor<3>, _: &MaskSet) -> (Tensor<3>, Tensor<3>) {
        let b = x.dims()[0];
        let v = self.views(g, x);
        let (logp, _) = self.quantise(g, self.encode(g, v.ctx.clone()));
        let (fine, coarse) = self.predict(g, logp.exp());
        let [t_logp, t_z, t_coarse] = self.targets(g, v.fut);
        let coarse_weight = self.params.num("coarse_weight") / self.params.num("fine_weight");
        let err = kl(t_logp.clone(), fine.clone())
            + (t_z - self.expected(g, fine)).square().sum_dim(2) * self.params.num("mse_weight")
            + kl(t_coarse, coarse) * coarse_weight;
        let target = g.copy(self.copy);
        let (first, _) = self.quantise(&target, self.encode(&target, v.ctx));
        let codes = Tensor::cat(vec![first, t_logp], 1).exp();
        let [n, t, k] = codes.dims();
        let vars = n / b;
        (
            err.reshape([b, vars, self.n_fut]).max_dim(1),
            codes
                .reshape([b, vars, t * k])
                .max_dim(1)
                .reshape([b, t, k]),
        )
    }

    fn fixed_masks(&self) -> Option<MaskSet> {
        Some(forward_split(self.n_ctx, self.n_ctx + self.n_fut))
    }

    fn ema(&self) -> Option<Ema> {
        let pair: EmaPair = self.copy.pair(self.run.clone());
        Some(Ema {
            pairs: vec![pair],
            schedule: Schedule::Fixed,
            end: 1.0,
        })
    }

    /// Leave out the variables without variance in the training windows.
    fn prepare(&self, t: &mut Trainer) -> Result<()> {
        let c = self.n_channels;
        let n = (t.data.values.len() / c) as f64;
        let keep: Vec<f32> = (0..c)
            .map(|j| {
                let values = || {
                    t.data
                        .values
                        .iter()
                        .skip(j)
                        .step_by(c)
                        .map(|&v| f64::from(v))
                };
                let mean = values().sum::<f64>() / n;
                let var = values().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0).max(1.0);
                f32::from(u8::from(var.sqrt() > 1e-6))
            })
            .collect();
        if keep.iter().any(|k| *k > 0.0) {
            t.store.entries[self.keep.0].data = keep;
        }
        Ok(())
    }
}
