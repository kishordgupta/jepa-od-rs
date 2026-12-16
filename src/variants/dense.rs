//! Versions with targets at several encoder depths: V-JEPA 2.1 and Re-JEPA.

use super::shared::ramp;
use super::{squared_errors, Ema, Loss, Params, Spec, Step, Version};
use crate::config::Schedule;
use crate::masks::{MaskSet, Pick};
use crate::nn::layers::{
    layer_norm, Activation, LayerNorm, Linear, Mlp, Stack, StackSize, TokenLinear,
};
use crate::nn::{Builder, Copied, Graph, Id};
use crate::regs::{
    covariance_loss, huber_elements, l1, normalize, one_group, smooth_l1, variance_loss,
};
use burn::tensor::{activation, Tensor};
use std::f64::consts::PI;

/// The outputs of several encoder depths are fused before the predictor, which
/// returns one prediction per depth for visible and hidden tokens.
#[derive(Debug, Clone)]
struct DenseNet {
    tokenizer: TokenLinear,
    pos: Id,
    encoder: Stack,
    run: std::ops::Range<usize>,
    copy: Copied,
    /// Depths used, the last one included.
    levels: Vec<usize>,
    fuse: Mlp,
    mask_token: Id,
    pred_pos: Id,
    predictor: Stack,
    heads: Vec<Linear>,
}

impl DenseNet {
    fn new(s: &Spec, b: &mut Builder) -> Self {
        let (d, layers) = (s.d_model, s.n_layers);
        let n = s.params.count("max_levels").min(layers);
        let mut levels: Vec<usize> = (1..=n)
            .map(|i| ((layers * i) as f64 / n as f64).round_ties_even() as usize)
            .collect();
        levels.dedup();
        let size = s.predictor();
        let tokenizer = TokenLinear::new(b, "tokenizer", s.n_tokens, s.token_dim(), d);
        let pos = b.randn("pos", &[s.n_tokens, d], 0.02);
        let (encoder, run) = b.tracked(|b| Stack::new(b, "encoder", s.encoder(), s.encoder_norm));
        let copy = b.frozen_copy(run.clone(), "encoder", "target_encoder");
        DenseNet {
            tokenizer,
            pos,
            encoder,
            run,
            copy,
            fuse: Mlp::new(b, "fuse", [levels.len() * d, d, size.dim], Activation::Gelu),
            mask_token: b.randn("mask_token", &[size.dim], 0.02),
            pred_pos: b.randn("pred_pos", &[s.n_tokens, size.dim], 0.02),
            predictor: Stack::new(b, "predictor", size, true),
            heads: (0..levels.len())
                .map(|i| Linear::new(b, &format!("pred_out.{i}"), size.dim, d))
                .collect(),
            levels,
        }
    }

    fn embed(&self, g: &Graph, x: Tensor<3>) -> Tensor<3> {
        self.tokenizer.forward(g, x) + g.get::<2>(self.pos).unsqueeze()
    }

    /// Normalised outputs of the encoder after the chosen depths.
    fn level_outputs(&self, g: &Graph, tokens: Tensor<3>) -> Vec<Tensor<3>> {
        let depth = self.encoder.layers.len();
        let mut h = tokens;
        let mut out = Vec::with_capacity(self.levels.len());
        for i in 1..=depth {
            h = self.encoder.layers.layer(g, i - 1, h, None);
            if self.levels.contains(&i) {
                let o = if i == depth {
                    self.encoder.normalise(g, h.clone())
                } else {
                    h.clone()
                };
                out.push(layer_norm(o));
            }
        }
        out
    }

    fn targets(&self, g: &Graph, tokens: Tensor<3>) -> Vec<Tensor<3>> {
        self.level_outputs(&g.copy(self.copy), tokens.detach())
    }

    /// One (rows, c + m, D) prediction per depth, the context tokens first.
    fn predict(&self, g: &Graph, tokens: Tensor<3>, ctx: Pick, tgt: Pick) -> Vec<Tensor<3>> {
        let b = tokens.dims()[0];
        let levels = self.level_outputs(g, ctx.gather(g, tokens));
        let pos = g.get::<2>(self.pred_pos);
        let c = self.fuse.forward(g, Tensor::cat(levels, 2)) + ctx.lookup(g, pos.clone(), b);
        let q = tgt.lookup(g, pos, b) + g.get::<1>(self.mask_token).unsqueeze();
        let out = self.predictor.forward(g, Tensor::cat(vec![c, q], 1));
        self.heads
            .iter()
            .map(|h| h.forward(g, out.clone()))
            .collect()
    }

    fn errors(&self, g: &Graph, x: Tensor<3>, masks: &MaskSet) -> (Tensor<3>, Tensor<3>) {
        let b = x.dims()[0];
        let (ctx, tgt) = (Pick::Shared(&masks.ctx), Pick::Shared(&masks.tgt));
        let tokens = self.embed(g, x);
        let h_all = last(self.targets(g, tokens.clone()));
        let pred = last(self.predict(g, tokens, ctx, tgt)).narrow(1, ctx.cols(), tgt.cols());
        (squared_errors(pred, tgt.gather(g, h_all.clone()), b), h_all)
    }

    fn ema(&self, schedule: Schedule) -> Option<Ema> {
        Some(Ema {
            pairs: vec![self.copy.pair(self.run.clone())],
            schedule,
            end: 1.0,
        })
    }
}

fn last(mut levels: Vec<Tensor<3>>) -> Tensor<3> {
    levels.pop().expect("there is at least one depth")
}

/// `1 / sqrt(distance to the nearest hidden token)` for every visible token, as
/// (rows, c, 1).
fn closeness(g: &Graph, masks: &MaskSet) -> Tensor<3> {
    let (rows, c) = (masks.ctx.rows, masks.ctx.cols);
    let mut w = Vec::with_capacity(rows * c);
    for r in 0..rows {
        let tgt = masks.tgt.row(r);
        w.extend(masks.ctx.row(r).iter().map(|&v| {
            let d = tgt.iter().map(|&t| v.abs_diff(t)).min().unwrap_or(1);
            1.0 / (d.max(1) as f32).sqrt()
        }));
    }
    g.tensor(w, [rows, c, 1])
}

fn mean_of(terms: Vec<Tensor<1>>) -> Tensor<1> {
    let n = terms.len();
    Tensor::cat(terms, 0).sum() * (1.0 / n as f64)
}

// ----------------------------------------------------------------------

/// V-JEPA 2.1: absolute error on the hidden tokens and, weighted by their
/// distance to them, on the visible ones.
#[derive(Debug, Clone)]
pub(super) struct VJepa21 {
    net: DenseNet,
    params: Params,
}

impl VJepa21 {
    pub fn new(s: &Spec, b: &mut Builder) -> Self {
        VJepa21 {
            net: DenseNet::new(s, b),
            params: s.params.clone(),
        }
    }
}

impl Version for VJepa21 {
    fn loss(&self, g: &Graph, x: Tensor<3>, step: &mut Step) -> Loss {
        let masks = step.masks();
        let (ctx, tgt) = (Pick::PerRow(&masks.ctx), Pick::PerRow(&masks.tgt));
        let (c, m) = (ctx.cols(), tgt.cols());
        let tokens = self.net.embed(g, x);
        let preds = self.net.predict(g, tokens.clone(), ctx, tgt);
        let targets = self.net.targets(g, tokens);
        let weight = self.params.num("context_weight") * ramp(&self.params, step.frac);
        let w = closeness(g, masks) * weight;
        let (mut hidden, mut visible) = (Vec::new(), Vec::new());
        for (pred, h_all) in preds.into_iter().zip(targets) {
            hidden.push(l1(
                pred.clone().narrow(1, c, m),
                tgt.gather(g, h_all.clone()),
            ));
            visible.push((w.clone() * (pred.narrow(1, 0, c) - ctx.gather(g, h_all)).abs()).mean());
        }
        let pred = mean_of(hidden);
        Loss {
            total: pred.clone() + mean_of(visible),
            pred,
        }
    }

    fn errors(&self, g: &Graph, x: Tensor<3>, masks: &MaskSet) -> (Tensor<3>, Tensor<3>) {
        self.net.errors(g, x, masks)
    }

    fn ema(&self) -> Option<Ema> {
        self.net.ema(Schedule::Fixed)
    }
}

// ----------------------------------------------------------------------

/// The two decoders that rebuild the Fourier amplitudes and phases of the hidden
/// patches.
#[derive(Debug, Clone)]
struct SpectralDecoder {
    norm_in: LayerNorm,
    fuse: [Linear; 2],
    norm_out: LayerNorm,
    amp: Stack,
    amp_head: Mlp,
    phase: Stack,
    phase_head: Mlp,
    patch_len: usize,
    n_channels: usize,
}

/// Targets of the reconstruction, (rows, channels, bins) as rows of bins.
struct Spectrum {
    log_amp: Vec<f32>,
    /// Real and imaginary parts next to each other.
    unit: Vec<f32>,
    amp: Vec<f32>,
}

impl SpectralDecoder {
    const EPS: f32 = 1e-6;

    fn new(s: &Spec, n_levels: usize, b: &mut Builder) -> Option<Self> {
        let bins = s.patch_len / 2;
        if bins == 0 {
            return None;
        }
        let (d, wide) = (s.d_model, n_levels * s.d_model);
        let out = s.n_channels * bins;
        let size = StackSize {
            layers: s.pred_layers,
            ..s.encoder()
        };
        let middle = d.max(wide / 2);
        let (norm_in, fuse, norm_out) = b.scoped("rec_fuse", |b| {
            let norm = LayerNorm::new(b, "0", wide);
            let first = Linear::new(b, "1", wide, middle);
            let second = Linear::new(b, "3", middle, d);
            (norm, [first, second], LayerNorm::new(b, "4", d))
        });
        Some(SpectralDecoder {
            norm_in,
            fuse,
            norm_out,
            amp: Stack::new(b, "amp_decoder", size, true),
            amp_head: Mlp::new(b, "amp_head", [d, d, out], Activation::Gelu),
            phase: Stack::new(b, "phase_decoder", size, true),
            phase_head: Mlp::new(b, "phase_head", [d, d, 2 * out], Activation::Tanh),
            patch_len: s.patch_len,
            n_channels: s.n_channels,
        })
    }

    /// Windowed spectra of raw patches (time-major values of all channels),
    /// without the constant bin.
    fn spectrum(&self, patches: &[f32]) -> Spectrum {
        let (p, c, bins) = (self.patch_len, self.n_channels, self.patch_len / 2);
        let hann: Vec<f32> = (0..p)
            .map(|n| (0.5 - 0.5 * (2.0 * PI * n as f64 / p as f64).cos()) as f32)
            .collect();
        let hann_sum = hann.iter().sum::<f32>().max(Self::EPS);
        let table: Vec<(f32, f32)> = (0..p)
            .map(|k| (-2.0 * PI * k as f64 / p as f64).sin_cos())
            .map(|(s, c)| (c as f32, s as f32))
            .collect();
        let n = patches.len() / p;
        let mut out = Spectrum {
            log_amp: Vec::with_capacity(n * bins),
            unit: Vec::with_capacity(2 * n * bins),
            amp: Vec::with_capacity(n * bins),
        };
        let mut x = vec![0.0f32; p];
        for patch in patches.chunks_exact(p * c) {
            for ch in 0..c {
                let mean = (0..p).map(|t| patch[t * c + ch]).sum::<f32>() / p as f32;
                for t in 0..p {
                    x[t] = (patch[t * c + ch] - mean) * hann[t];
                }
                for k in 1..=bins {
                    let (mut re, mut im) = (0.0f32, 0.0f32);
                    for (t, v) in x.iter().enumerate() {
                        let (cos, sin) = table[t * k % p];
                        re += v * cos;
                        im += v * sin;
                    }
                    let mag = re.hypot(im);
                    // the bin at the Nyquist frequency has no mirror image
                    let kappa = if 2 * k == p { 1.0 } else { 2.0 };
                    let amp = kappa * mag / hann_sum;
                    out.log_amp.push((amp + Self::EPS).ln());
                    out.amp.push(amp);
                    out.unit.push(re / mag.max(Self::EPS));
                    out.unit.push(im / mag.max(Self::EPS));
                }
            }
        }
        out
    }

    /// Smooth L1 loss of the log-amplitudes and the amplitude-weighted cosine
    /// loss of the phases.
    fn losses(
        &self,
        g: &Graph,
        preds: Vec<Tensor<3>>,
        hidden: Tensor<3>,
        cap: f64,
    ) -> (Tensor<1>, Tensor<1>) {
        let [b, m, _] = hidden.dims();
        let bins = self.patch_len / 2;
        let rows = b * m * self.n_channels;
        let r = self.norm_in.forward(g, Tensor::cat(preds, 2));
        let r = self.fuse[1].forward(g, activation::gelu(self.fuse[0].forward(g, r)));
        let r = self.norm_out.forward(g, r);
        let c = r.dims()[1] - m;
        let amp = self.amp_head.forward(g, self.amp.forward(g, r.clone()));
        let amp = amp.narrow(1, c, m).reshape([rows, bins]);
        let phase = self.phase_head.forward(g, self.phase.forward(g, r));
        let phase = phase.narrow(1, c, m).reshape([rows, bins, 2]);
        let phase = normalize(phase, f64::from(Self::EPS));

        let spec = self.spectrum(&crate::nn::to_vec(hidden));
        let l_amp = smooth_l1(amp, g.tensor(spec.log_amp, [rows, bins]));
        let mut w = spec.amp;
        for row in w.chunks_mut(bins) {
            let mean = row.iter().sum::<f32>() / bins as f32;
            row.iter_mut()
                .for_each(|v| *v = (*v / mean.max(Self::EPS)).min(cap as f32));
        }
        let total = f64::from(w.iter().sum::<f32>().max(Self::EPS));
        let cos = (phase * g.tensor(spec.unit, [rows, bins, 2])).sum_dim(2);
        let l_phase = (g.tensor(w, [rows, bins, 1]) * (cos * -1.0 + 1.0)).sum() * (1.0 / total);
        (l_amp, l_phase)
    }
}

/// Re-JEPA: smooth L1 at several depths, a context term, VICReg terms and the
/// reconstruction of the spectra of the hidden patches.
#[derive(Debug, Clone)]
pub(super) struct ReJepa {
    net: DenseNet,
    decoder: Option<SpectralDecoder>,
    params: Params,
}

impl ReJepa {
    pub fn new(s: &Spec, b: &mut Builder) -> Self {
        let net = DenseNet::new(s, b);
        ReJepa {
            decoder: SpectralDecoder::new(s, net.levels.len(), b),
            net,
            params: s.params.clone(),
        }
    }
}

impl Version for ReJepa {
    fn loss(&self, g: &Graph, x: Tensor<3>, step: &mut Step) -> Loss {
        let masks = step.masks();
        let (ctx, tgt) = (Pick::PerRow(&masks.ctx), Pick::PerRow(&masks.tgt));
        let (c, m) = (ctx.cols(), tgt.cols());
        let tokens = self.net.embed(g, x.clone());
        let preds = self.net.predict(g, tokens.clone(), ctx, tgt);
        let targets = self.net.targets(g, tokens);
        let w = closeness(g, masks);
        let p = |name: &str| self.params.num(name);
        let (mut latent, mut aux) = (Vec::new(), Vec::new());
        for (pred, h_all) in preds.iter().zip(targets) {
            let hidden = pred.clone().narrow(1, c, m);
            latent.push(smooth_l1(hidden.clone(), tgt.gather(g, h_all.clone())));
            let visible = huber_elements(pred.clone().narrow(1, 0, c), ctx.gather(g, h_all), 1.0);
            let flat = one_group(hidden);
            aux.push(
                (w.clone() * visible).mean() * p("context_weight")
                    + variance_loss(flat.clone()) * p("var_weight")
                    + covariance_loss(flat, false) * p("cov_weight"),
            );
        }
        let pred = mean_of(latent);
        let mut total = pred.clone() + mean_of(aux) * ramp(&self.params, step.frac);
        if let Some(d) = &self.decoder {
            let (amp, phase) = d.losses(g, preds, tgt.gather(g, x), p("phase_cap"));
            total = total + amp * p("amp_weight") + phase * p("phase_weight");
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
