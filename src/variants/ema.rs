//! I-JEPA and the versions that add something to it.

use super::core::{JepaNet, More, Predictor, PredictorNames, Target};
use super::{squared_errors, Ema, Loss, ParamValue, Spec, Step, Version};
use crate::config::{Result, Schedule, Variant};
use crate::masks::{sample_masks, MaskMode, MaskSet, Pick};
use crate::nn::layers::{layer_norm, Activation, Linear, Mlp};
use crate::nn::{Builder, Graph, Id};
use crate::regs::{self, covariance_loss, huber_elements, l1, mse, smooth_l1, variance_loss};
use crate::rng::TorchRng;
use crate::train::Trainer;
use burn::tensor::{activation, Tensor};

/// I-JEPA with squared and V-JEPA with absolute error.
#[derive(Debug, Clone)]
pub(super) struct IJepa {
    net: JepaNet,
    absolute: bool,
    recon_weight: f64,
}

impl IJepa {
    pub fn new(variant: Variant, s: &Spec, b: &mut Builder) -> Self {
        IJepa {
            net: JepaNet::new(s.into(), b, Target::Ema),
            absolute: variant == Variant::VJepa,
            recon_weight: s.recon_weight,
        }
    }
}

impl Version for IJepa {
    fn loss(&self, g: &Graph, x: Tensor<3>, step: &mut Step) -> Loss {
        let out = self.net.forward(g, x.clone(), step.masks());
        let pred = if self.absolute {
            l1(out.pred, out.target)
        } else {
            mse(out.pred, out.target)
        };
        let mut total = pred.clone();
        if let Some(rec) = self.net.reconstruction_loss(g, out.h_all, x) {
            total = total + rec * self.recon_weight;
        }
        Loss { total, pred }
    }

    fn errors(&self, g: &Graph, x: Tensor<3>, masks: &MaskSet) -> (Tensor<3>, Tensor<3>) {
        self.net.errors(g, x, masks)
    }

    fn ema(&self) -> Option<Ema> {
        self.net.ema(Schedule::Linear)
    }
}

/// C-JEPA: VICReg on the projected mean context embeddings of two mask draws.
#[derive(Debug, Clone)]
pub(super) struct CJepa {
    net: JepaNet,
    projector: Mlp,
    n_tokens: usize,
    n_mask: usize,
    mask_mode: MaskMode,
    /// Overall weight and the weights of the three VICReg terms.
    weights: [f64; 4],
}

impl CJepa {
    pub fn new(s: &Spec, b: &mut Builder) -> Self {
        let d = s.d_model;
        let p = &s.params;
        CJepa {
            net: JepaNet::new(s.into(), b, Target::Ema),
            projector: Mlp::new(b, "projector", [d, 2 * d, d], Activation::Gelu),
            n_tokens: s.n_tokens,
            n_mask: s.n_mask,
            mask_mode: s.mask_mode,
            weights: ["vicreg_weight", "sim_weight", "var_weight", "cov_weight"].map(|n| p.num(n)),
        }
    }

    /// Prediction loss and the projected mean context embedding (1, B, D).
    fn view(&self, g: &Graph, x: Tensor<3>, masks: &MaskSet) -> (Tensor<1>, Tensor<3>) {
        let [b, _, _] = x.dims();
        let (ctx, tgt) = (Pick::PerRow(&masks.ctx), Pick::PerRow(&masks.tgt));
        let tokens = self.net.embed(g, x);
        let h_ctx = self.net.encode_context(g, tokens.clone(), ctx);
        let target = tgt.gather(g, self.net.encode_target(g, tokens));
        let pred = self.net.predict(g, h_ctx.clone(), ctx, tgt, b);
        let d = h_ctx.dims()[2];
        let z = self
            .projector
            .forward(g, h_ctx.mean_dim(1).reshape([1, b, d]));
        (mse(pred, target), z)
    }
}

impl Version for CJepa {
    fn loss(&self, g: &Graph, x: Tensor<3>, step: &mut Step) -> Loss {
        let b = x.dims()[0];
        let second = sample_masks(b, self.n_tokens, self.n_mask, self.mask_mode, step.rng);
        let (l_a, z_a) = self.view(g, x.clone(), step.masks());
        let (l_b, z_b) = self.view(g, x, &second);
        let pred = (l_a + l_b) * 0.5;
        let [all, sim, var, cov] = self.weights;
        let reg = mse(z_a.clone(), z_b.clone()) * sim
            + (variance_loss(z_a.clone()) + variance_loss(z_b.clone())) * (0.5 * var)
            + (covariance_loss(z_a, false) + covariance_loss(z_b, false)) * cov;
        Loss {
            total: pred.clone() + reg * all,
            pred,
        }
    }

    fn errors(&self, g: &Graph, x: Tensor<3>, masks: &MaskSet) -> (Tensor<3>, Tensor<3>) {
        self.net.errors(g, x, masks)
    }

    fn ema(&self) -> Option<Ema> {
        self.net.ema(Schedule::Linear)
    }
}

/// Stochastic-latent JEPA: a Gaussian latent enters the predictor as a prefix
/// token. Scores use the mean of the prior.
#[derive(Debug, Clone)]
pub(super) struct SJepa {
    net: JepaNet,
    latent: usize,
    prior: Mlp,
    posterior: Mlp,
    latent_in: Linear,
    kl_weight: f64,
}

impl SJepa {
    pub fn new(s: &Spec, b: &mut Builder) -> Self {
        let d = s.d_model;
        let net = JepaNet::new(s.into(), b, Target::Ema);
        let latent = match s.params.given("latent_dim") {
            Some(ParamValue::Number(v)) if *v >= 1.0 => *v as usize,
            _ => (d / 4).max(8),
        };
        SJepa {
            net,
            latent,
            prior: Mlp::new(b, "prior_net", [d, d, 2 * latent], Activation::Gelu),
            posterior: Mlp::new(b, "post_net", [2 * d, d, 2 * latent], Activation::Gelu),
            latent_in: Linear::new(b, "latent_in", latent, s.predictor().dim),
            kl_weight: s.params.num("kl_weight"),
        }
    }

    /// Mean and log-variance.
    fn gaussian(&self, out: Tensor<2>) -> (Tensor<2>, Tensor<2>) {
        let mu = out.clone().narrow(1, 0, self.latent);
        (mu, out.narrow(1, self.latent, self.latent).clamp(-8.0, 8.0))
    }

    fn predict(
        &self,
        g: &Graph,
        h_ctx: Tensor<3>,
        z: Tensor<2>,
        ctx: Pick,
        tgt: Pick,
        b: usize,
    ) -> Tensor<3> {
        let prefix = self.latent_in.forward2(g, z).unsqueeze_dim(1);
        let more = More {
            prefix: Some(prefix),
            noise: None,
        };
        let h = self.net.predictor.hidden(g, h_ctx, ctx, tgt, more, b);
        self.net.predictor.output(g, h)
    }
}

fn token_mean(h: Tensor<3>) -> Tensor<2> {
    h.mean_dim(1).squeeze_dim(1)
}

impl Version for SJepa {
    fn loss(&self, g: &Graph, x: Tensor<3>, step: &mut Step) -> Loss {
        let b = x.dims()[0];
        let noise = g.tensor(step.rng.randn(b * self.latent), [b, self.latent]);
        let masks = step.masks();
        let (ctx, tgt) = (Pick::PerRow(&masks.ctx), Pick::PerRow(&masks.tgt));
        let tokens = self.net.embed(g, x);
        let h_ctx = self.net.encode_context(g, tokens.clone(), ctx);
        let h_tgt = tgt.gather(g, self.net.encode_target(g, tokens));
        let c = token_mean(h_ctx.clone());
        let (mu_p, lv_p) = self.gaussian(self.prior.forward2(g, c.clone()));
        let both = Tensor::cat(vec![c, token_mean(h_tgt.clone())], 1);
        let (mu_q, lv_q) = self.gaussian(self.posterior.forward2(g, both));
        let z = mu_q.clone() + noise * (lv_q.clone() * 0.5).exp();
        let pred = self.predict(g, h_ctx, z, ctx, tgt, b);
        let ratio = (lv_q.clone().exp() + (mu_q - mu_p).square()) / lv_p.clone().exp();
        let kl = (lv_p - lv_q + ratio - 1.0).sum() * (0.5 / b as f64);
        let [_, m, d] = pred.dims();
        let l_pred = mse(pred, h_tgt);
        Loss {
            total: l_pred.clone() + kl * (self.kl_weight / (m * d) as f64),
            pred: l_pred,
        }
    }

    fn errors(&self, g: &Graph, x: Tensor<3>, masks: &MaskSet) -> (Tensor<3>, Tensor<3>) {
        let b = x.dims()[0];
        let (ctx, tgt) = (Pick::Shared(&masks.ctx), Pick::Shared(&masks.tgt));
        let tokens = self.net.embed(g, x);
        let h_all = self.net.encode_target(g, tokens.clone());
        let h_ctx = self.net.encode_context(g, tokens, ctx);
        let z = self
            .gaussian(self.prior.forward2(g, token_mean(h_ctx.clone())))
            .0;
        let pred = self.predict(g, h_ctx, z, ctx, tgt, b);
        (squared_errors(pred, tgt.gather(g, h_all.clone()), b), h_all)
    }

    fn ema(&self) -> Option<Ema> {
        self.net.ema(Schedule::Linear)
    }
}

/// N-JEPA: a second predictor with noise on its mask tokens.
#[derive(Debug, Clone)]
pub(super) struct NJepa {
    net: JepaNet,
    noisy: Predictor,
    pred_dim: usize,
    /// Mean and standard deviation of the log noise level.
    level: (f64, f64),
    denoise_weight: f64,
}

impl NJepa {
    pub fn new(s: &Spec, b: &mut Builder) -> Self {
        let names = PredictorNames {
            input: "pred_in2",
            mask: "mask_token2",
            pos: "pred_pos2",
            body: "predictor2",
            out: "pred_out2",
        };
        let p = &s.params;
        NJepa {
            net: JepaNet::new(s.into(), b, Target::Ema),
            noisy: Predictor::new(b, &names, s.n_tokens, (s.d_model, s.d_model), s.predictor()),
            pred_dim: s.predictor().dim,
            level: (p.num("p_mean"), p.num("p_std")),
            denoise_weight: p.num("denoise_weight"),
        }
    }
}

impl Version for NJepa {
    fn loss(&self, g: &Graph, x: Tensor<3>, step: &mut Step) -> Loss {
        let b = x.dims()[0];
        let m = step.masks().tgt.cols;
        let sigma = step.rng.randn(b);
        let per_row = m * self.pred_dim;
        let mut noise = step.rng.randn(b * per_row);
        for (row, s) in noise.chunks_mut(per_row).zip(sigma) {
            let s = (self.level.0 as f32 + self.level.1 as f32 * s).exp();
            row.iter_mut().for_each(|v| *v *= s);
        }
        let masks = step.masks();
        let (ctx, tgt) = (Pick::PerRow(&masks.ctx), Pick::PerRow(&masks.tgt));
        let tokens = self.net.embed(g, x);
        let h_ctx = self.net.encode_context(g, tokens.clone(), ctx);
        let h_tgt = tgt.gather(g, self.net.encode_target(g, tokens));
        let clean = self.net.predict(g, h_ctx.clone(), ctx, tgt, b);
        let more = More {
            prefix: None,
            noise: Some(g.tensor(noise, [b, m, self.pred_dim])),
        };
        let hidden = self.noisy.hidden(g, h_ctx, ctx, tgt, more, b);
        let noisy = self.noisy.output(g, hidden);
        let l_pred = smooth_l1(clean.clone(), h_tgt.clone());
        Loss {
            total: l_pred.clone()
                + smooth_l1(noisy.clone(), h_tgt)
                + mse(noisy, clean) * self.denoise_weight,
            pred: l_pred,
        }
    }

    fn errors(&self, g: &Graph, x: Tensor<3>, masks: &MaskSet) -> (Tensor<3>, Tensor<3>) {
        self.net.errors(g, x, masks)
    }

    fn ema(&self) -> Option<Ema> {
        self.net.ema(Schedule::Linear)
    }
}

/// GMM-anchored JEPA: a cluster head on the predictor's output is trained on the
/// posteriors of a Gaussian mixture of the patches.
#[derive(Debug, Clone)]
pub(super) struct GmmJepa {
    net: JepaNet,
    head: Linear,
    /// Means, precisions and log constants of the components.
    mixture: [Id; 3],
    components: usize,
    weights: (f64, f64),
    max_fit: usize,
    seed: u64,
}

impl GmmJepa {
    pub fn new(s: &Spec, b: &mut Builder) -> Self {
        let net = JepaNet::new(s.into(), b, Target::Ema);
        let k = s.params.count("n_components");
        let dim = s.token_dim();
        GmmJepa {
            net,
            head: Linear::new(b, "cluster_head", s.predictor().dim, k),
            mixture: [
                b.buffer("gmm_mean", &[k, dim], vec![0.0; k * dim]),
                b.buffer("gmm_prec", &[k, dim], vec![1.0; k * dim]),
                b.buffer("gmm_const", &[k], vec![0.0; k]),
            ],
            components: k,
            weights: (s.params.num("weight_start"), s.params.num("weight_end")),
            max_fit: s.params.count("max_fit"),
            seed: s.seed,
        }
    }

    /// Posteriors (N, K) of raw tokens (N, token_dim).
    fn posteriors(&self, g: &Graph, x: Tensor<2>) -> Tensor<2> {
        let [mean, prec, constant] = self.mixture;
        let (mean, prec) = (g.get::<2>(mean), g.get::<2>(prec));
        let weighted = mean.clone() * prec.clone();
        let offset = (mean * weighted.clone()).sum_dim(1).transpose();
        let d2 = x.clone().square().matmul(prec.transpose()) - x.matmul(weighted.transpose()) * 2.0
            + offset;
        activation::softmax(g.get::<1>(constant).unsqueeze::<2>() - d2 * 0.5, 1)
    }
}

impl Version for GmmJepa {
    fn loss(&self, g: &Graph, x: Tensor<3>, step: &mut Step) -> Loss {
        let b = x.dims()[0];
        let masks = step.masks();
        let (ctx, tgt) = (Pick::PerRow(&masks.ctx), Pick::PerRow(&masks.tgt));
        let tokens = self.net.embed(g, x.clone());
        let h_ctx = self.net.encode_context(g, tokens.clone(), ctx);
        let hidden = self
            .net
            .predictor
            .hidden(g, h_ctx, ctx, tgt, More::default(), b);
        let h_tgt = tgt.gather(g, self.net.encode_target(g, tokens));
        let l_pred = mse(self.net.predictor.output(g, hidden.clone()), h_tgt);
        let [_, m, pd] = hidden.dims();
        let logits = self.head.forward2(g, hidden.reshape([b * m, pd]));
        let raw = tgt.gather(g, x);
        let dim = raw.dims()[2];
        let q = self.posteriors(g, raw.reshape([b * m, dim]));
        let log_q = q.clone().clamp_min(f64::from(f32::MIN_POSITIVE)).log();
        let kl = (q * (log_q - activation::log_softmax(logits, 1))).sum() * (1.0 / (b * m) as f64);
        let (start, end) = self.weights;
        Loss {
            total: l_pred.clone() + kl * (start + (end - start) * step.frac),
            pred: l_pred,
        }
    }

    fn errors(&self, g: &Graph, x: Tensor<3>, masks: &MaskSet) -> (Tensor<3>, Tensor<3>) {
        self.net.errors(g, x, masks)
    }

    fn ema(&self) -> Option<Ema> {
        self.net.ema(Schedule::Linear)
    }

    fn prepare(&self, t: &mut Trainer) -> Result<()> {
        if t.options.epochs == 0 {
            return Ok(()); // the cluster head is used in training only
        }
        let dim = t.data.token_dim;
        let mut rows: Vec<usize> = (0..t.data.values.len() / dim).collect();
        if rows.len() > self.max_fit {
            rows = t.rng.randperm(rows.len());
            rows.truncate(self.max_fit);
            rows.sort_unstable();
        }
        let x: Vec<f64> = rows
            .iter()
            .flat_map(|&r| &t.data.values[r * dim..(r + 1) * dim])
            .map(|&v| f64::from(v))
            .collect();
        let k = self.components.min((rows.len() / 2).max(1));
        let gmm = crate::mixture::DiagonalMixture::fit(&x, dim, k, 1e-3, 50, self.seed);
        let [mean, prec, constant] = self.mixture.map(|i| i.0);
        let entries = &mut t.store.entries;
        entries[constant].data.fill(-1e30);
        for c in 0..k {
            let mut log_det = 0.0;
            for j in 0..dim {
                let v = gmm.variances[c * dim + j];
                entries[mean].data[c * dim + j] = gmm.means[c * dim + j] as f32;
                entries[prec].data[c * dim + j] = (1.0 / v) as f32;
                log_det += v.ln();
            }
            entries[constant].data[c] = (gmm.weights[c].max(1e-30).ln() - 0.5 * log_det) as f32;
        }
        Ok(())
    }
}

/// Variational JEPA: the predictor returns a Gaussian, the error of a patch is
/// its negative log-likelihood.
#[derive(Debug, Clone)]
pub(super) struct Variational {
    net: JepaNet,
    logvar: Linear,
    kl_weight: f64,
    target_std: f64,
}

impl Variational {
    pub fn new(s: &Spec, b: &mut Builder) -> Self {
        Variational {
            net: JepaNet::new(s.into(), b, Target::Ema),
            logvar: Linear::new(b, "pred_logvar", s.predictor().dim, s.d_model),
            kl_weight: s.params.num("kl_weight"),
            target_std: s.params.num("target_std"),
        }
    }

    fn distribution(
        &self,
        g: &Graph,
        h_ctx: Tensor<3>,
        ctx: Pick,
        tgt: Pick,
        b: usize,
    ) -> (Tensor<3>, Tensor<3>) {
        let hidden = self
            .net
            .predictor
            .hidden(g, h_ctx, ctx, tgt, More::default(), b);
        let logvar = self.logvar.forward(g, hidden.clone()).clamp(-8.0, 8.0);
        (self.net.predictor.output(g, hidden), logvar)
    }

    fn nll(target: Tensor<3>, mean: Tensor<3>, logvar: Tensor<3>) -> Tensor<3> {
        (logvar.clone() + (target - mean).square() / logvar.exp()) * 0.5
    }
}

impl Version for Variational {
    fn loss(&self, g: &Graph, x: Tensor<3>, step: &mut Step) -> Loss {
        let b = x.dims()[0];
        let masks = step.masks();
        let (ctx, tgt) = (Pick::PerRow(&masks.ctx), Pick::PerRow(&masks.tgt));
        let tokens = self.net.embed(g, x);
        let h_ctx = self.net.encode_context(g, tokens.clone(), ctx);
        let (mean, logvar) = self.distribution(g, h_ctx, ctx, tgt, b);
        let h_tgt = tgt.gather(g, self.net.encode_target(g, tokens.clone()));
        let online = self.net.encode(g, tokens);
        let shape = h_tgt.dims();
        let noise = g.tensor(step.rng.randn(shape.iter().product()), shape);
        let sample = h_tgt.clone() + noise * self.target_std;
        let nll = Self::nll(sample, mean.clone(), logvar).mean();
        let v = self.target_std * self.target_std;
        let kl = (online.square().mean() + (v - v.ln() - 1.0)) * 0.5;
        Loss {
            total: nll + kl * self.kl_weight,
            pred: mse(mean, h_tgt),
        }
    }

    fn errors(&self, g: &Graph, x: Tensor<3>, masks: &MaskSet) -> (Tensor<3>, Tensor<3>) {
        let b = x.dims()[0];
        let (ctx, tgt) = (Pick::Shared(&masks.ctx), Pick::Shared(&masks.tgt));
        let tokens = self.net.embed(g, x);
        let h_all = self.net.encode_target(g, tokens.clone());
        let h_ctx = self.net.encode_context(g, tokens, ctx);
        let (mean, logvar) = self.distribution(g, h_ctx, ctx, tgt, b);
        let err = Self::nll(tgt.gather(g, h_all.clone()), mean, logvar).mean_dim(2);
        (err.reshape([b, masks.tgt.rows, masks.tgt.cols]), h_all)
    }

    fn ema(&self) -> Option<Ema> {
        self.net.ema(Schedule::Linear)
    }
}

/// PhiJEPA: prediction towards a corrupted view, then towards the clean one.
#[derive(Debug, Clone)]
pub(super) struct PhiJepa {
    net: JepaNet,
    head: Mlp,
    n_channels: usize,
    clean_weight: f64,
    p_corrupt: f32,
    gain_std: f32,
    noise_std: f32,
}

impl PhiJepa {
    pub fn new(s: &Spec, b: &mut Builder) -> Self {
        let d = s.d_model;
        let hidden = (8.0 * d as f64 / 3.0).round_ties_even() as usize;
        let p = &s.params;
        PhiJepa {
            net: JepaNet::new(s.into(), b, Target::Ema),
            head: Mlp::new(b, "head", [d, hidden, d], Activation::Gelu),
            n_channels: s.n_channels,
            clean_weight: p.num("clean_weight"),
            p_corrupt: p.num("p_corrupt") as f32,
            gain_std: p.num("gain_std") as f32,
            noise_std: p.num("noise_std") as f32,
        }
    }

    /// A copy of the windows with a random gain and offset per channel, a
    /// three-point moving average and noise, each with its own probability.
    fn corrupt(&self, x: &[f32], b: usize, rng: &mut TorchRng) -> Vec<f32> {
        let c = self.n_channels;
        let per_row = x.len() / b;
        let steps = per_row / c;
        let on: Vec<bool> = rng
            .rand(b)
            .into_iter()
            .map(|u| u < self.p_corrupt)
            .collect();
        let mut coin = |p: f32| -> Vec<bool> {
            let u = rng.rand(b);
            on.iter().zip(u).map(|(on, u)| *on && u < p).collect()
        };
        let (gain, smooth, noise) = (coin(0.8), coin(0.5), coin(0.5));
        let (scale, offset) = (rng.randn(b * c), rng.randn(b * c));
        let eps = rng.randn(x.len());
        let mut out = x.to_vec();
        for (r, row) in out.chunks_mut(per_row).enumerate() {
            if gain[r] {
                for (i, v) in row.iter_mut().enumerate() {
                    let j = r * c + i % c;
                    *v = *v * (1.0 + self.gain_std * scale[j]) + self.gain_std * offset[j];
                }
            }
            if smooth[r] {
                let raw = row.to_vec();
                for t in 0..steps {
                    let (lo, hi) = (t.saturating_sub(1), (t + 2).min(steps));
                    for j in 0..c {
                        let sum: f32 = (lo..hi).map(|s| raw[s * c + j]).sum();
                        row[t * c + j] = sum / (hi - lo) as f32;
                    }
                }
            }
            if noise[r] {
                for (v, e) in row.iter_mut().zip(&eps[r * per_row..]) {
                    *v += self.noise_std * e;
                }
            }
        }
        out
    }
}

/// `2 - 2 cos(u, v)` over the last dimension, which is kept.
fn cosine_distance(u: Tensor<3>, v: Tensor<3>) -> Tensor<3> {
    regs::cosine(u, v) * -2.0 + 2.0
}

impl Version for PhiJepa {
    fn loss(&self, g: &Graph, x: Tensor<3>, step: &mut Step) -> Loss {
        let shape = x.dims();
        let raw = crate::nn::to_vec(x.clone());
        let first = g.tensor(self.corrupt(&raw, shape[0], step.rng), shape);
        let second = g.tensor(self.corrupt(&raw, shape[0], step.rng), shape);
        let masks = step.masks();
        let (ctx, tgt) = (Pick::PerRow(&masks.ctx), Pick::PerRow(&masks.tgt));
        let h_ctx = self.net.encode_context(g, self.net.embed(g, first), ctx);
        let pred = self.net.predict(g, h_ctx, ctx, tgt, shape[0]);
        let target = |x| tgt.gather(g, self.net.encode_target(g, self.net.embed(g, x)));
        let l_pred = cosine_distance(pred.clone(), target(second)).mean();
        let l_clean = cosine_distance(self.head.forward(g, pred), target(x)).mean();
        Loss {
            total: l_pred.clone() + l_clean * self.clean_weight,
            pred: l_pred,
        }
    }

    fn errors(&self, g: &Graph, x: Tensor<3>, masks: &MaskSet) -> (Tensor<3>, Tensor<3>) {
        let b = x.dims()[0];
        let out = self.net.forward_all(g, x, masks);
        let err = cosine_distance(self.head.forward(g, out.pred), out.target);
        (err.reshape([b, masks.tgt.rows, masks.tgt.cols]), out.h_all)
    }

    fn ema(&self) -> Option<Ema> {
        self.net.ema(Schedule::Linear)
    }
}

/// HAR-JEPA: targets that are not normalised; variance, correlation and norm
/// terms on the predictions.
#[derive(Debug, Clone)]
pub(super) struct HarJepa {
    net: JepaNet,
    weights: [f64; 4],
    gamma: f64,
    dispersion: f64,
}

impl HarJepa {
    pub fn new(s: &Spec, b: &mut Builder) -> Self {
        HarJepa {
            net: JepaNet::new(s.into(), b, Target::EmaPlain),
            weights: ["sim_weight", "var_weight", "cov_weight", "norm_weight"]
                .map(|n| s.params.num(n)),
            gamma: s.params.num("gamma"),
            dispersion: s.params.num("dispersion"),
        }
    }
}

impl Version for HarJepa {
    fn loss(&self, g: &Graph, x: Tensor<3>, step: &mut Step) -> Loss {
        let out = self.net.forward(g, x, step.masks());
        let l_pred = smooth_l1(out.pred.clone(), out.target);
        let z = regs::one_group(out.pred);
        let [_, n, d] = z.dims();
        let std = (z.clone().var(1) + 1e-4).sqrt();
        let l_var = activation::relu(std.clone() * -1.0 + self.gamma).mean();
        // the correlations are a covariance of rescaled columns
        let l_cov = covariance_loss(z.clone() / (std + 1e-4), false);
        let tau = 1.0 + self.dispersion * ((d as f64).sqrt() - 1.0);
        let l_norm = (regs::norm_last(z, 1e-12) - tau).square().sum() * (1.0 / n as f64);
        let [sim, var, cov, norm] = self.weights;
        Loss {
            total: l_pred.clone() * sim + l_var * var + l_cov * cov + l_norm * norm,
            pred: l_pred,
        }
    }

    fn errors(&self, g: &Graph, x: Tensor<3>, masks: &MaskSet) -> (Tensor<3>, Tensor<3>) {
        self.net.errors(g, x, masks)
    }

    fn ema(&self) -> Option<Ema> {
        self.net.ema(Schedule::Linear)
    }
}

/// JEPA-HITS: normalised predictions, a Huber loss, a spectral term and VICReg
/// terms.
#[derive(Debug, Clone)]
pub(super) struct HitsJepa {
    net: JepaNet,
    spec_weight: f64,
    ac_weight: f64,
    delta: f64,
}

impl HitsJepa {
    pub fn new(s: &Spec, b: &mut Builder) -> Self {
        HitsJepa {
            net: JepaNet::new(s.into(), b, Target::Ema),
            spec_weight: s.params.num("spec_weight"),
            ac_weight: s.params.num("ac_weight"),
            delta: s.params.num("huber_delta"),
        }
    }

    /// `log(1 + |rFFT|)` along the tokens, (B, m, D) -> (B, D, m / 2 + 1).
    fn spectrum(g: &Graph, z: Tensor<3>) -> Tensor<3> {
        let m = z.dims()[1];
        let bins = m / 2 + 1;
        let table = |f: fn(f64) -> f64| {
            let angle = |i: usize| {
                -2.0 * std::f64::consts::PI * ((i / bins) * (i % bins) % m) as f64 / m as f64
            };
            g.tensor(
                (0..m * bins).map(|i| f(angle(i)) as f32).collect(),
                [1, m, bins],
            )
        };
        let z = z.swap_dims(1, 2);
        let re = z.clone().matmul(table(f64::cos));
        let im = z.matmul(table(f64::sin));
        (re.square() + im.square()).clamp_min(1e-20).sqrt().log1p()
    }
}

impl Version for HitsJepa {
    fn loss(&self, g: &Graph, x: Tensor<3>, step: &mut Step) -> Loss {
        let b = x.dims()[0];
        let masks = step.masks();
        let (ctx, tgt) = (Pick::PerRow(&masks.ctx), Pick::PerRow(&masks.tgt));
        let tokens = self.net.embed(g, x);
        let h_ctx = self.net.encode_context(g, tokens.clone(), ctx);
        let target = tgt.gather(g, self.net.encode_target(g, tokens));
        let pred = layer_norm(self.net.predict(g, h_ctx.clone(), ctx, tgt, b));
        let l_pred = huber_elements(pred.clone(), target.clone(), self.delta).mean();
        let l_spec = l1(Self::spectrum(g, pred), Self::spectrum(g, target));
        let flat = regs::one_group(h_ctx);
        let l_ac = variance_loss(flat.clone()) + covariance_loss(flat, false);
        Loss {
            total: l_pred.clone() + l_ac * self.ac_weight + l_spec * self.spec_weight,
            pred: l_pred,
        }
    }

    fn errors(&self, g: &Graph, x: Tensor<3>, masks: &MaskSet) -> (Tensor<3>, Tensor<3>) {
        let b = x.dims()[0];
        let out = self.net.forward_all(g, x, masks);
        (
            squared_errors(layer_norm(out.pred), out.target, b),
            out.h_all,
        )
    }

    fn ema(&self) -> Option<Ema> {
        self.net.ema(Schedule::Linear)
    }
}
