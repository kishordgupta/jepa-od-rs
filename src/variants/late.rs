//! Three versions from papers of December 2026 that have a target network:
//! GLIMPSE, DecJEPA and Stroke-JEPA.

use super::core::{JepaNet, Target};
use super::{squared_errors, Ema, Loss, Spec, Step, Version};
use crate::config::{invalid, ParamValue, Result, Schedule};
use crate::masks::{Index, MaskSet, Pick};
use crate::nn::layers::{
    causal_mask, layer_norm, Activation, Attention, LayerNorm, Linear, Mlp, Stack, StackSize,
};
use crate::nn::{to_vec, Builder, Copied, Graph, Id};
use crate::regs::{cosine, mse, smooth_l1, variance_floor};
use crate::rng::TorchRng;
use burn::tensor::Tensor;
use std::ops::Range;

// ----------------------------------------------------------------------
// GLIMPSE: hidden samples replaced at the input, latent and signal targets
// ----------------------------------------------------------------------

/// A convolution over the time axis of every patch (kernel = stride = 3, or
/// the patch if that is shorter) and a linear layer. A patch whose length is
/// no multiple of the kernel is continued with its last timestamp. The
/// convolution is a linear map of its pieces, which do not overlap.
#[derive(Debug, Clone)]
struct PatchTokenizer {
    conv: Linear,
    fc: Linear,
    n_channels: usize,
    pieces: usize,
    pad: usize,
}

impl PatchTokenizer {
    fn new(b: &mut Builder, patch_len: usize, n_channels: usize, out: usize) -> Self {
        let kernel = patch_len.clamp(1, 3);
        let pieces = patch_len.div_ceil(kernel);
        b.scoped("tokenizer", |b| PatchTokenizer {
            conv: Linear::new(b, "conv", kernel * n_channels, out),
            fc: Linear::new(b, "fc", pieces * out, out),
            n_channels,
            pieces,
            pad: pieces * kernel - patch_len,
        })
    }

    /// (B, T, patch_len * C), time-major inside a patch, to (B, T, D).
    fn forward(&self, g: &Graph, x: Tensor<3>) -> Tensor<3> {
        let [b, t, width] = x.dims();
        let last = x
            .clone()
            .narrow(2, width - self.n_channels, self.n_channels);
        let mut parts = vec![x];
        parts.extend((0..self.pad).map(|_| last.clone()));
        let x = Tensor::cat(parts, 2);
        let piece = x.dims()[2] / self.pieces;
        let h = self
            .conv
            .forward2(g, x.reshape([b * t * self.pieces, piece]));
        let d = self.conv.out_dim;
        self.fc
            .forward2(g, h.reshape([b * t, self.pieces * d]))
            .reshape([b, t, d])
    }
}

/// Pre-norm cross-attention and feed-forward layer: the queries attend to the
/// memory, not to each other.
#[derive(Debug, Clone)]
struct CrossBlock {
    norm_q: LayerNorm,
    norm_m: LayerNorm,
    attn: Attention,
    norm_f: LayerNorm,
    ff: Mlp,
}

impl CrossBlock {
    fn new(b: &mut Builder, name: &str, d: usize, heads: usize, dropout: f64) -> Self {
        b.scoped(name, |b| CrossBlock {
            norm_q: LayerNorm::new(b, "norm_q", d),
            norm_m: LayerNorm::new(b, "norm_m", d),
            attn: Attention::new(b, "attn", d, heads, dropout),
            norm_f: LayerNorm::new(b, "norm_f", d),
            ff: Mlp::new(b, "ff", [d, 2 * d, d], Activation::Gelu),
        })
    }

    fn forward(&self, g: &Graph, q: Tensor<3>, memory: Tensor<3>) -> Tensor<3> {
        let m = self.norm_m.forward(g, memory);
        let q = q.clone() + self.attn.cross(g, self.norm_q.forward(g, q), m);
        q.clone() + self.ff.forward(g, self.norm_f.forward(g, q))
    }
}

/// Every row of `x` once per row of a shared index, next to each other.
fn repeat_rows(x: Tensor<3>, times: usize) -> Tensor<3> {
    let [b, t, d] = x.dims();
    x.reshape([b, 1, t * d])
        .repeat_dim(1, times)
        .reshape([b * times, t, d])
}

/// One where a token is among those that `pick` names, (rows, T, 1).
fn chosen(g: &Graph, pick: Pick, batch: usize, t: usize) -> Tensor<3> {
    let (index, repeats) = match pick {
        Pick::PerRow(i) => (i, 1),
        Pick::Shared(i) => (i, batch),
    };
    let rows = index.rows * repeats;
    let mut data = vec![0.0f32; rows * t];
    for r in 0..rows {
        for &token in index.row(r % index.rows) {
            data[r * t + token] = 1.0;
        }
    }
    g.tensor(data, [rows, t, 1])
}

/// GLIMPSE (arXiv:2612.22218), an encoder of gaze and pupil series.
///
/// The samples of the hidden patches are replaced, before the tokenizer, by a
/// learned value per channel, and the student encodes all positions of the
/// masked window. A cross-attention predictor with one learned query per
/// position reads the student's outputs and predicts the layer-normalised
/// outputs of the teacher, a moving average of the whole encoder that sees the
/// unmasked window. A decoder reconstructs the hidden samples. The paper's
/// third term, which tells recorded from missing samples, is left out.
#[derive(Debug, Clone)]
pub(super) struct Glimpse {
    tokenizer: PatchTokenizer,
    pos: Id,
    body: Stack,
    student: Range<usize>,
    teacher: Copied,
    mask_value: Id,
    query: Id,
    query_pos: Id,
    predictor: Vec<CrossBlock>,
    pred_norm: LayerNorm,
    pred_out: Linear,
    decoder: Mlp,
    patch_len: usize,
    signal_weight: f64,
}

impl Glimpse {
    pub fn new(s: &Spec, b: &mut Builder) -> Self {
        let d = s.d_model;
        let ((tokenizer, pos, body), student) = b.tracked(|b| {
            b.scoped("student", |b| {
                (
                    PatchTokenizer::new(b, s.patch_len, s.n_channels, d),
                    b.randn("pos", &[s.n_tokens, d], 0.02),
                    Stack::new(b, "body", s.encoder(), s.encoder_norm),
                )
            })
        });
        let teacher = b.frozen_copy(student.clone(), "student", "teacher");
        let mask_value = b.randn("mask_value", &[s.n_channels], 0.02);
        let query = b.randn("query", &[d], 0.02);
        let query_pos = b.randn("query_pos", &[s.n_tokens, d], 0.02);
        let blocks = (0..s.pred_layers).map(|i| {
            b.scoped("predictor", |b| {
                CrossBlock::new(b, &i.to_string(), d, s.n_heads, s.dropout)
            })
        });
        let predictor = blocks.collect();
        let (pred_norm, pred_out) = b.scoped("pred_out", |b| {
            (LayerNorm::new(b, "0", d), Linear::new(b, "1", d, d))
        });
        Glimpse {
            tokenizer,
            pos,
            body,
            student,
            teacher,
            mask_value,
            query,
            query_pos,
            predictor,
            pred_norm,
            pred_out,
            decoder: Mlp::new(b, "decoder", [d, 2 * d, s.token_dim()], Activation::Gelu),
            patch_len: s.patch_len,
            signal_weight: s.params.num("signal_weight"),
        }
    }

    /// Tokenizer, positions and Transformer; with the graph of the copy, the
    /// teacher.
    fn encode(&self, g: &Graph, x: Tensor<3>) -> Tensor<3> {
        let tokens = self.tokenizer.forward(g, x) + g.get::<2>(self.pos).unsqueeze();
        self.body.forward(g, tokens)
    }

    /// The teacher's outputs for the unmasked window, without gradient.
    fn teach(&self, g: &Graph, x: Tensor<3>) -> Tensor<3> {
        self.encode(&g.copy(self.teacher), x.detach())
    }

    /// The student's outputs for windows whose hidden samples are replaced.
    fn study(&self, g: &Graph, x: Tensor<3>, hidden: Tensor<3>) -> Tensor<3> {
        let c = g.get::<1>(self.mask_value).dims()[0];
        // a token is time-major: patch_len times the values of the channels
        let value = g
            .get::<1>(self.mask_value)
            .reshape([1, c])
            .repeat_dim(0, self.patch_len)
            .reshape([1, 1, self.patch_len * c]);
        self.encode(g, x * (hidden.clone() * -1.0 + 1.0) + value * hidden)
    }

    /// Predictions (rows, m, D) for the patches `tgt` from the student's
    /// outputs.
    fn predict(&self, g: &Graph, h: Tensor<3>, tgt: Pick, batch: usize) -> Tensor<3> {
        let mut q =
            tgt.lookup(g, g.get::<2>(self.query_pos), batch) + g.get::<1>(self.query).unsqueeze();
        for block in &self.predictor {
            q = block.forward(g, q, h.clone());
        }
        self.pred_out.forward(g, self.pred_norm.forward(g, q))
    }
}

impl Version for Glimpse {
    fn loss(&self, g: &Graph, x: Tensor<3>, step: &mut Step) -> Loss {
        let [b, t, _] = x.dims();
        let tgt = Pick::PerRow(&step.masks().tgt);
        let h = self.study(g, x.clone(), chosen(g, tgt, b, t));
        let target = tgt.gather(g, layer_norm(self.teach(g, x.clone())));
        let pred = smooth_l1(self.predict(g, h.clone(), tgt, b), target);
        let signal = mse(self.decoder.forward(g, tgt.gather(g, h)), tgt.gather(g, x));
        Loss {
            total: pred.clone() + signal * self.signal_weight,
            pred,
        }
    }

    fn errors(&self, g: &Graph, x: Tensor<3>, masks: &MaskSet) -> (Tensor<3>, Tensor<3>) {
        let [b, t, _] = x.dims();
        let tgt = Pick::Shared(&masks.tgt);
        let h_all = self.teach(g, x.clone());
        let masked = repeat_rows(x, masks.tgt.rows);
        let h = self.study(g, masked, chosen(g, tgt, b, t));
        let pred = self.predict(g, h, tgt, b);
        let target = tgt.gather(g, layer_norm(h_all.clone()));
        (squared_errors(pred, target, b), h_all)
    }

    fn ema(&self) -> Option<Ema> {
        Some(Ema {
            pairs: vec![self.teacher.pair(self.student.clone())],
            schedule: Schedule::Linear,
            end: 0.9999,
        })
    }
}

// ----------------------------------------------------------------------
// DecJEPA: spectral corruption of the context, decoder of the window
// ----------------------------------------------------------------------

/// Outer radii of the bands of frequency bins that can be removed, as
/// `(low, high)`: a band is the bins `low < k <= high`.
///
/// The bins up to 3 are never removed. The first band ends at bin 4, and the
/// outer radius grows by the factor 1.5 but by no more than 16 bins, up to the
/// last bin (the annuli of Table S.1 of arXiv:2612.18609).
fn stop_bands(n_bins: usize) -> Vec<(f32, f32)> {
    let mut bands = Vec::new();
    let (mut low, mut radius) = (3.0f32, 4.0f32);
    let last = (n_bins - 1) as f32;
    while low < last {
        bands.push((low, radius.min(last)));
        (low, radius) = (radius, (1.5 * radius).min(radius + 16.0));
    }
    bands
}

/// For each of `n` windows of `length` timestamps the frequency bins that a
/// filter removes; empty for a window that is left as it is.
///
/// With probability `p` a window gets a filter: a low-pass with a cutoff drawn
/// from `cutoff` (cycles per timestamp) or, equally often, a random choice of
/// at least one and at most half of the [`stop_bands`] is removed.
fn spectral_masks(
    n: usize,
    length: usize,
    p: f64,
    cutoff: (f64, f64),
    rng: &mut TorchRng,
) -> Vec<Vec<usize>> {
    let n_bins = length / 2 + 1;
    let on = rng.rand(n);
    let low_pass = rng.rand(n);
    let (low, span) = (cutoff.0 as f32, (cutoff.1 - cutoff.0) as f32);
    let radius: Vec<f32> = rng.rand(n).into_iter().map(|u| low + span * u).collect();
    let bands = stop_bands(n_bins);
    let k = bands.len();
    let (order, count) = if k > 0 {
        let order = rng.rand(n * k);
        let count: Vec<usize> = (0..n).map(|_| rng.randint(1, k.div_ceil(2) + 1)).collect();
        (order, count)
    } else {
        (Vec::new(), vec![0; n])
    };
    let one = |i: usize| -> Vec<usize> {
        if on[i] >= p as f32 {
            return Vec::new();
        }
        let bins = 0..n_bins;
        if low_pass[i] < 0.5 {
            let kept = |bin: &usize| *bin as f32 / length as f32 <= radius[i];
            return bins.filter(|bin| !kept(bin)).collect();
        }
        // the bands with the smallest draws go
        let draws = &order[i * k..(i + 1) * k];
        let rank = |j: usize| draws.iter().filter(|v| **v < draws[j]).count();
        let inside = |bin: usize, (lo, hi): (f32, f32)| bin as f32 > lo && bin as f32 <= hi;
        let removed = |bin: &usize| (0..k).any(|j| rank(j) < count[i] && inside(*bin, bands[j]));
        bins.filter(removed).collect()
    };
    (0..n).map(one).collect()
}

/// Remove the frequency bins `bins` from every channel of one window, given as
/// (length, C) values: what `irfft(rfft(x) * mask)` does.
fn remove_bins(window: &mut [f32], channels: usize, bins: &[usize]) {
    let length = window.len() / channels;
    for c in 0..channels {
        let series: Vec<f64> = (0..length)
            .map(|t| f64::from(window[t * channels + c]))
            .collect();
        let mut out = series.clone();
        for &k in bins {
            let angle =
                |t: usize| 2.0 * std::f64::consts::PI * ((k * t) % length) as f64 / length as f64;
            let re: f64 = (0..length).map(|t| series[t] * angle(t).cos()).sum();
            let im: f64 = (0..length).map(|t| -series[t] * angle(t).sin()).sum();
            // a bin and its mirror image, but for the mean and the highest
            // frequency of an even length
            let twice = if k == 0 || 2 * k == length { 1.0 } else { 2.0 };
            for (t, v) in out.iter_mut().enumerate() {
                *v -= twice * (re * angle(t).cos() - im * angle(t).sin()) / length as f64;
            }
        }
        for (t, v) in out.into_iter().enumerate() {
            window[t * channels + c] = v as f32;
        }
    }
}

/// DecJEPA (arXiv:2612.18609): the I-JEPA network, whose context encoder sees
/// the visible patches of a spectrally corrupted copy of the window while the
/// target encoder sees the clean one, and a decoder that reconstructs the whole
/// clean window from the context embeddings alone. The error of a hidden patch
/// is `1 - cos` between prediction and target, from uncorrupted input.
#[derive(Debug, Clone)]
pub(super) struct DecJepa {
    net: JepaNet,
    dec_in: Linear,
    dec_mask: Id,
    dec_pos: Id,
    decoder: Stack,
    dec_out: Linear,
    n_channels: usize,
    recon_weight: f64,
    p_corrupt: f64,
    cutoff: (f64, f64),
}

impl DecJepa {
    pub fn new(s: &Spec, b: &mut Builder) -> Result<Self> {
        let (d, p) = (s.d_model, &s.params);
        let layers = p.num("dec_layers");
        if !(layers.is_finite() && layers >= 1.0) {
            return Err(invalid(format!(
                "the constant \"dec_layers\" must be at least 1, got {layers}"
            )));
        }
        let Some(ParamValue::List(cutoff)) = p.given("cutoff") else {
            unreachable!("the cutoff is a pair of numbers")
        };
        let size = StackSize {
            layers: layers as usize,
            ..s.encoder()
        };
        Ok(DecJepa {
            net: JepaNet::new(s.into(), b, Target::Ema),
            dec_in: Linear::new(b, "dec_in", d, d),
            dec_mask: b.randn("dec_mask", &[d], 0.02),
            dec_pos: b.randn("dec_pos", &[s.n_tokens, d], 0.02),
            decoder: Stack::new(b, "decoder", size, true),
            dec_out: Linear::new(b, "dec_out", d, s.token_dim()),
            n_channels: s.n_channels,
            recon_weight: p.num("recon_weight"),
            p_corrupt: p.num("p_corrupt"),
            cutoff: (cutoff[0], cutoff[1]),
        })
    }

    /// A copy of the raw tokens with some frequencies of some windows removed.
    fn corrupt(&self, g: &Graph, x: Tensor<3>, rng: &mut TorchRng) -> Tensor<3> {
        let [b, t, width] = x.dims();
        let length = t * width / self.n_channels;
        let masks = spectral_masks(b, length, self.p_corrupt, self.cutoff, rng);
        let mut values = to_vec(x);
        for (window, bins) in values.chunks_exact_mut(t * width).zip(&masks) {
            if !bins.is_empty() {
                remove_bins(window, self.n_channels, bins);
            }
        }
        g.tensor(values, [b, t, width])
    }

    /// The window (B, T, token_dim) reconstructed from the context embeddings;
    /// a learned token stands for every hidden patch.
    fn decode(&self, g: &Graph, h_ctx: Tensor<3>, ctx: &Index) -> Tensor<3> {
        let [b, n_ctx, d] = h_ctx.dims();
        let t = self.net.n_tokens();
        let hidden = g
            .get::<1>(self.dec_mask)
            .reshape([1, 1, d])
            .repeat_dim(0, b);
        let source = Tensor::cat(vec![self.dec_in.forward(g, h_ctx), hidden], 1);
        // where every position of the window finds its token
        let mut from = vec![n_ctx; b * t];
        for row in 0..b {
            for (j, &token) in ctx.row(row).iter().enumerate() {
                from[row * t + token] = j;
            }
        }
        let from = Index {
            rows: b,
            cols: t,
            data: from,
        };
        let tokens = Pick::PerRow(&from).gather(g, source) + g.get::<2>(self.dec_pos).unsqueeze();
        self.dec_out.forward(g, self.decoder.forward(g, tokens))
    }
}

impl Version for DecJepa {
    fn loss(&self, g: &Graph, x: Tensor<3>, step: &mut Step) -> Loss {
        let b = x.dims()[0];
        let corrupted = self.corrupt(g, x.clone(), step.rng);
        let masks = step.masks();
        let (ctx, tgt) = (Pick::PerRow(&masks.ctx), Pick::PerRow(&masks.tgt));
        let h_ctx = self
            .net
            .encode_context(g, self.net.embed(g, corrupted), ctx);
        let target = tgt.gather(g, self.net.encode_target(g, self.net.embed(g, x.clone())));
        let guess = self.net.predict(g, h_ctx.clone(), ctx, tgt, b);
        let pred = cosine(guess, target).mean() * -1.0 + 1.0;
        let rebuilt = mse(self.decode(g, h_ctx, &masks.ctx), x);
        Loss {
            total: pred.clone() + rebuilt * self.recon_weight,
            pred,
        }
    }

    fn errors(&self, g: &Graph, x: Tensor<3>, masks: &MaskSet) -> (Tensor<3>, Tensor<3>) {
        let b = x.dims()[0];
        let p = self.net.forward_all(g, x, masks);
        let distance = cosine(p.pred, p.target) * -1.0 + 1.0;
        let m = distance.dims()[1];
        (distance.reshape([b, masks.tgt.rows, m]), p.h_all)
    }

    fn ema(&self) -> Option<Ema> {
        self.net.ema(Schedule::Linear)
    }
}

// ----------------------------------------------------------------------
// Stroke-JEPA: causal context encoder, order-free targets
// ----------------------------------------------------------------------

/// Stroke-JEPA's encoder: `e = LN(f(patch) + Emb(place))`, a learned start
/// token and a Transformer that is run causally (context) or with full
/// attention (targets).
#[derive(Debug, Clone)]
struct SequenceEncoder {
    tokenizer: Mlp,
    place: Id,
    norm: LayerNorm,
    start: Id,
    body: Stack,
}

impl SequenceEncoder {
    fn new(b: &mut Builder, s: &Spec) -> Self {
        let d = s.d_model;
        b.scoped("encoder", |b| SequenceEncoder {
            tokenizer: Mlp::new(b, "tokenizer", [s.token_dim(), d, d], Activation::Gelu),
            place: b.randn("place", &[s.n_tokens, d], 0.02),
            norm: LayerNorm::new(b, "norm", d),
            start: b.randn("start", &[1, d], 0.02),
            body: Stack::new(b, "body", s.encoder(), s.encoder_norm),
        })
    }

    fn tokens(&self, g: &Graph, x: Tensor<3>) -> Tensor<3> {
        let e = self.tokenizer.forward(g, x) + g.get::<2>(self.place).unsqueeze();
        self.norm.forward(g, e)
    }

    /// Outputs (B, T + 1, D) at the start token and the patches.
    fn causal(&self, g: &Graph, x: Tensor<3>) -> Tensor<3> {
        let e = self.tokens(g, x);
        let [b, t, d] = e.dims();
        let start = g.get::<2>(self.start).reshape([1, 1, d]).repeat_dim(0, b);
        let h = Tensor::cat(vec![start, e], 1);
        self.body.masked(g, h, Some(causal_mask(g, t + 1)))
    }

    /// Outputs (B, T, D) with attention over the whole window.
    fn full(&self, g: &Graph, x: Tensor<3>) -> Tensor<3> {
        self.body.forward(g, self.tokens(g, x))
    }
}

/// Stroke-JEPA (arXiv:2612.18513) without its coarse predictor; a patch takes
/// the place of a stroke.
///
/// A causal context encoder reads the patches in order, after a learned start
/// token; a moving average of it attends over the whole window and gives the
/// targets, layer-normalised. A causal predictor reads, at every step, the
/// context so far joined with a query that says where the next patch lies, and
/// predicts the target of that patch. The first patch is predicted from the
/// start token, so every patch is a target.
#[derive(Debug, Clone)]
pub(super) struct StrokeJepa {
    encoder: SequenceEncoder,
    online: Range<usize>,
    target: Copied,
    query: Id,
    norm_h: LayerNorm,
    norm_q: LayerNorm,
    join: Linear,
    norm_u: LayerNorm,
    predictor: Stack,
    pred_out: Linear,
    n_tokens: usize,
    var_weight: f64,
    gamma: f64,
}

impl StrokeJepa {
    pub fn new(s: &Spec, b: &mut Builder) -> Self {
        let d = s.d_model;
        let (encoder, online) = b.tracked(|b| SequenceEncoder::new(b, s));
        let target = b.frozen_copy(online.clone(), "encoder", "target_encoder");
        let size = StackSize {
            layers: s.pred_layers,
            ..s.encoder()
        };
        StrokeJepa {
            encoder,
            online,
            target,
            query: b.randn("query", &[s.n_tokens, d], 0.02),
            norm_h: LayerNorm::new(b, "norm_h", d),
            norm_q: LayerNorm::new(b, "norm_q", d),
            join: Linear::new(b, "join", 2 * d, d),
            norm_u: LayerNorm::new(b, "norm_u", d),
            predictor: Stack::new(b, "predictor", size, true),
            pred_out: Linear::new(b, "pred_out", d, d),
            n_tokens: s.n_tokens,
            var_weight: s.params.num("var_weight"),
            gamma: s.params.num("gamma"),
        }
    }

    /// Predictions (B, T, D): that of patch `t` reads the patches before `t`
    /// and the place of `t`.
    fn predict(&self, g: &Graph, x: Tensor<3>) -> Tensor<3> {
        let [b, t, _] = x.dims();
        // after the start token and the patches 0 .. T-2
        let h = self.encoder.causal(g, x).narrow(1, 0, t);
        let q = self.norm_q.forward(g, g.get::<2>(self.query));
        let q = q.unsqueeze::<3>().repeat_dim(0, b);
        let joined = Tensor::cat(vec![self.norm_h.forward(g, h), q], 2);
        let u = self.norm_u.forward(g, self.join.forward(g, joined));
        let y = self.predictor.masked(g, u, Some(causal_mask(g, t)));
        self.pred_out.forward(g, y)
    }

    /// The layer-normalised outputs of the target encoder, without gradient.
    fn targets(&self, g: &Graph, x: Tensor<3>) -> Tensor<3> {
        layer_norm(self.encoder.full(&g.copy(self.target), x.detach()))
    }
}

impl Version for StrokeJepa {
    fn loss(&self, g: &Graph, x: Tensor<3>, _: &mut Step) -> Loss {
        let guess = self.predict(g, x.clone());
        let pred = smooth_l1(guess, self.targets(g, x.clone()));
        // a floor on the spread of the online encoder's outputs under full
        // attention
        let full = self.encoder.full(g, x);
        let [b, t, d] = full.dims();
        let spread = variance_floor(full.reshape([1, b * t, d]), self.gamma);
        Loss {
            total: pred.clone() + spread * self.var_weight,
            pred,
        }
    }

    fn errors(&self, g: &Graph, x: Tensor<3>, _: &MaskSet) -> (Tensor<3>, Tensor<3>) {
        let b = x.dims()[0];
        let target = self.targets(g, x.clone());
        (
            squared_errors(self.predict(g, x), target.clone(), b),
            target,
        )
    }

    fn fixed_masks(&self) -> Option<MaskSet> {
        Some(MaskSet {
            ctx: Index::from_rows(vec![vec![0]]),
            tgt: Index::from_rows(vec![(0..self.n_tokens).collect()]),
        })
    }

    fn ema(&self) -> Option<Ema> {
        Some(Ema {
            pairs: vec![self.target.pair(self.online.clone())],
            schedule: Schedule::Linear,
            end: 1.0,
        })
    }
}
