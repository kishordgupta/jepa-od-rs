//! Denoising Predictive Coding (arXiv:2612.07941), its forecasting case: a
//! denoiser estimates the latent of a patch from a noised copy and the clean
//! latents before it. The encoder learns through the clean context only.

use super::{forward_split, squared_errors, Loss, Spec, Step, Version};
use crate::masks::MaskSet;
use crate::nn::layers::{additive_mask, Activation, Embedding, LayerNorm, Linear, Mlp, Stack};
use crate::nn::{Builder, Graph, Id};
use crate::regs::mse;
use crate::rng::TorchRng;
use burn::tensor::{activation, Tensor};

/// Sinusoidal features (n, dim) of the numbers `t * scale`.
pub(super) fn scalar_embedding(g: &Graph, t: &[f32], dim: usize, scale: f32) -> Tensor<2> {
    let half = dim / 2;
    let rate = (-(10_000f64.ln()) / half.max(1) as f64) as f32;
    let freq: Vec<f32> = (0..half).map(|i| (i as f32 * rate).exp()).collect();
    let mut out = Vec::with_capacity(t.len() * dim);
    for v in t {
        let arg = v * scale;
        out.extend(freq.iter().map(|f| (arg * f).sin()));
        out.extend(freq.iter().map(|f| (arg * f).cos()));
        out.extend(std::iter::repeat_n(0.0, dim - 2 * half));
    }
    g.tensor(out, [t.len(), dim])
}

/// Estimate of the clean latent from the output of the backbone, the noisy
/// latent and a condition.
#[derive(Debug, Clone)]
struct DenoisingHead {
    read: Linear,
    context: Linear,
    norm: LayerNorm,
    first: Linear,
    second: Linear,
}

impl DenoisingHead {
    fn new(b: &mut Builder, name: &str, d: usize) -> Self {
        b.scoped(name, |b| DenoisingHead {
            read: Linear::new(b, "read", d, d),
            context: Linear::new(b, "context", d, d),
            norm: LayerNorm::new(b, "net.0", d),
            first: Linear::new(b, "net.1", d, 2 * d),
            second: Linear::new(b, "net.3", 2 * d, d),
        })
    }

    fn forward(&self, g: &Graph, h: Tensor<3>, z_noisy: Tensor<3>, cond: Tensor<3>) -> Tensor<3> {
        let y = self.read.forward(g, z_noisy) + self.context.forward(g, h) + cond;
        let y = activation::gelu(self.first.forward(g, self.norm.forward(g, y)));
        self.second.forward(g, y)
    }
}

#[derive(Debug, Clone)]
pub(super) struct Dpc {
    tokenizer: Mlp,
    token_norm: LayerNorm,
    input: Linear,
    pos: Id,
    level: Mlp,
    offset: Embedding,
    backbone: Stack,
    head: DenoisingHead,
    skip_head: DenoisingHead,
    /// The one noise draw that every score uses.
    score_eps: Vec<f32>,
    n_tokens: usize,
    d_model: usize,
    score_tau: f64,
    shift: f64,
    tau_min: f64,
    weights: [f64; 2],
}

/// Latents mixed with noise: the mixture, the share of noise per token and the
/// noise.
struct Noised {
    z: Tensor<3>,
    tau: Vec<f32>,
    eps: Tensor<3>,
}

impl Dpc {
    pub fn new(s: &Spec, b: &mut Builder) -> Self {
        let (d, t, p) = (s.d_model, s.n_tokens, &s.params);
        Dpc {
            tokenizer: Mlp::new(b, "tokenizer.0", [s.token_dim(), d, d], Activation::Gelu),
            token_norm: LayerNorm::new(b, "tokenizer.1", d),
            input: Linear::new(b, "inp", d, d),
            pos: b.randn("pos", &[t, d], 0.02),
            level: Mlp::new(b, "level", [d, d, d], Activation::Silu),
            offset: Embedding::new(b, "offset", t - 1, d),
            backbone: Stack::new(b, "backbone", s.encoder(), s.encoder_norm),
            head: DenoisingHead::new(b, "head", d),
            skip_head: DenoisingHead::new(b, "skip_head", d),
            score_eps: TorchRng::new(0).randn(t * d),
            n_tokens: t,
            d_model: d,
            score_tau: p.num("score_tau"),
            shift: p.num("noise_shift"),
            tau_min: p.num("tau_min"),
            weights: [p.num("latent_weight"), p.num("skip_weight")],
        }
    }

    fn latents(&self, g: &Graph, x: Tensor<3>) -> Tensor<3> {
        self.token_norm.forward(g, self.tokenizer.forward(g, x))
    }

    fn level_embedding(&self, g: &Graph, tau: &[f32], shape: [usize; 3]) -> Tensor<3> {
        let features = scalar_embedding(g, tau, self.d_model, 1000.0);
        self.level.forward2(g, features).reshape(shape)
    }

    /// A clean patch attends to the clean patches up to itself, a noisy one to
    /// the clean patches before it and to itself.
    fn denoise(
        &self,
        g: &Graph,
        clean: Tensor<3>,
        noisy: Tensor<3>,
        tau: &[f32],
    ) -> (Tensor<3>, Tensor<3>) {
        let shape @ [_, t, _] = clean.dims();
        let pos = g.get::<2>(self.pos).unsqueeze::<3>();
        let cond = self.level_embedding(g, tau, shape);
        let zero = self.level_embedding(g, &[0.0], [1, 1, self.d_model]);
        let a = self.input.forward(g, clean) + pos.clone() + zero;
        let b = self.input.forward(g, noisy.clone()) + pos + cond.clone();
        let mask = additive_mask(g, 2 * t, |row, col| match (row < t, col < t) {
            (true, true) => col <= row,
            (false, true) => col < row - t,
            (false, false) => row == col,
            (true, false) => false,
        });
        let h = self
            .backbone
            .masked(g, Tensor::cat(vec![a, b], 1), Some(mask));
        let h = h.narrow(1, t, t);
        (self.head.forward(g, h.clone(), noisy, cond), h)
    }

    /// Mix latents with noise at levels from a shifted logit-normal distribution.
    fn noised(&self, g: &Graph, z: Tensor<3>, rng: &mut TorchRng) -> Noised {
        let shape @ [b, t, _] = z.dims();
        let shift = self.shift as f32;
        let tau: Vec<f32> = rng
            .randn(b * t)
            .into_iter()
            .map(|n| 1.0 / (1.0 + (-n).exp()))
            .map(|s| shift * s / (1.0 + (shift - 1.0) * s))
            .collect();
        let eps = g.tensor(rng.randn(shape.iter().product()), shape);
        let level = g.tensor(tau.clone(), [b, t, 1]);
        Noised {
            z: z * (level.clone() * -1.0 + 1.0) + level * eps.clone(),
            tau,
            eps,
        }
    }

    /// Flow-matching loss of an estimate of the clean latent.
    fn velocity_loss(&self, g: &Graph, estimate: Tensor<3>, n: &Noised, z: Tensor<3>) -> Tensor<1> {
        let [b, t, _] = z.dims();
        let min = self.tau_min as f32;
        let scale = n.tau.iter().map(|v| 1.0 / v.max(min)).collect();
        mse(
            (n.z.clone() - estimate) * g.tensor(scale, [b, t, 1]),
            n.eps.clone() - z,
        )
    }
}

impl Version for Dpc {
    fn loss(&self, g: &Graph, x: Tensor<3>, step: &mut Step) -> Loss {
        let z = self.latents(g, x);
        let [b, t, d] = z.dims();
        let fixed = z.clone().detach();
        let noisy = self.noised(g, fixed.clone(), step.rng);
        let (estimate, h) = self.denoise(g, z, noisy.z.clone(), &noisy.tau);
        let pred = self.velocity_loss(g, estimate, &noisy, fixed.clone());
        let mut total = pred.clone() * self.weights[0];
        if self.weights[1] > 0.0 {
            let k = step.rng.randint(1, t);
            let target = fixed.narrow(1, k, t - k);
            let noisy = self.noised(g, target.clone(), step.rng);
            let cond = self.level_embedding(g, &noisy.tau, [b, t - k, d])
                + self.offset.row(g, k - 1).unsqueeze();
            let anchors = h.narrow(1, 0, t - k);
            let estimate = self.skip_head.forward(g, anchors, noisy.z.clone(), cond);
            total = total + self.velocity_loss(g, estimate, &noisy, target) * self.weights[1];
        }
        Loss { total, pred }
    }

    fn errors(&self, g: &Graph, x: Tensor<3>, _: &MaskSet) -> (Tensor<3>, Tensor<3>) {
        let z = self.latents(g, x);
        let [b, t, d] = z.dims();
        let eps = g.tensor(self.score_eps.clone(), [1, t, d]);
        let noisy = z.clone() * (1.0 - self.score_tau) + eps * self.score_tau;
        let tau = vec![self.score_tau as f32; b * t];
        let (estimate, _) = self.denoise(g, z.clone(), noisy, &tau);
        let part = |v: Tensor<3>| v.narrow(1, 1, t - 1);
        (squared_errors(part(estimate), part(z.clone()), b), z)
    }

    fn fixed_masks(&self) -> Option<MaskSet> {
        Some(forward_split(1, self.n_tokens))
    }
}
