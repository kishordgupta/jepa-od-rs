//! PhaseJEPA (arXiv:2612.26644), a JEPA for multivariate time series.
//!
//! One encoder, shared by all channels, maps a stretch of one channel to
//! complex latents, one number per mode. The predictor has no network: the
//! latent some timestamps later is the earlier one with every mode turned by
//! its learned frequency times the gap. Complex numbers are kept as pairs of
//! real numbers.

use super::{forward_split, Loss, Spec, Step, Version};
use crate::config::{invalid, Result};
use crate::masks::MaskSet;
use crate::nn::layers::{Activation, Linear};
use crate::nn::{cpu, to_vec, Builder, Graph, Id};
use crate::regs::sigreg;
use crate::rng::{batches_per_epoch, BatchSampler, TorchRng};
use crate::train::Trainer;
use burn::tensor::Tensor;

/// The latents that the estimate of `tr(M^2)` is taken from, at most.
const MAX_NORM_SAMPLE: usize = 2048;

#[derive(Debug, Clone)]
pub(super) struct PhaseJepa {
    conv1: Linear,
    conv2: Linear,
    out: Linear,
    /// Angular frequency of every mode.
    omega: Id,
    /// Mean and standard deviation of the two terms of the paper's score.
    stats: Id,
    n_tokens: usize,
    patch_len: usize,
    n_channels: usize,
    n_modes: usize,
    max_gap: usize,
    /// The gaps, in patches, that a score averages over.
    gaps: Vec<usize>,
    /// The `pred` score adds the squared norm of the latent.
    paper: bool,
    weights: [f64; 2],
    n_pairs: usize,
    curriculum: f64,
    slices: usize,
}

/// Real and imaginary parts of latents, (rows, channels, modes) each.
struct Latents {
    re: Tensor<3>,
    im: Tensor<3>,
}

/// `torch.logspace(log10(low), log10(high), n)` in `f32`.
fn logspace(low: f64, high: f64, n: usize) -> Vec<f32> {
    let (start, end) = (low.log10() as f32, high.log10() as f32);
    let step = if n > 1 {
        (end - start) / (n - 1) as f32
    } else {
        0.0
    };
    let exponent = |i: usize| {
        if i < n / 2 {
            start + step * i as f32
        } else {
            end - step * (n - i - 1) as f32
        }
    };
    (0..n).map(|i| 10f32.powf(exponent(i))).collect()
}

impl PhaseJepa {
    pub fn new(s: &Spec, b: &mut Builder) -> Result<Self> {
        let (d, p) = (s.d_model, &s.params);
        let (low, high) = (p.num("freq_min"), p.num("freq_max"));
        if !(low > 0.0 && low <= high && high.is_finite()) {
            return Err(invalid(format!(
                "the frequencies must satisfy 0 < freq_min <= freq_max, got {low} and {high}"
            )));
        }
        let whole = |name: &str| {
            let v = p.num(name);
            if v.is_finite() && v >= 1.0 {
                Ok(v as usize)
            } else {
                Err(invalid(format!(
                    "the constant {name:?} must be at least 1, got {v}"
                )))
            }
        };
        let (max_gap, n_pairs) = (whole("max_gap")?, whole("n_pairs")?);
        let paper = p.choice("pred_score", &["error", "paper"])? == 1;
        let n_modes = (d / 2).max(1);
        // the gap between two neighbouring patches is always among the gaps
        let max_gap = max_gap.max(s.patch_len).min((s.n_tokens - 1) * s.patch_len);
        let reduced = s.patch_len.div_ceil(2).div_ceil(2);
        let omega: Vec<f32> = logspace(low, high, n_modes)
            .into_iter()
            .map(|v| (2.0 * std::f64::consts::PI) as f32 * v)
            .collect();
        Ok(PhaseJepa {
            conv1: b.scoped("conv1", |b| Linear::new(b, "linear", 3, d)),
            conv2: b.scoped("conv2", |b| Linear::new(b, "linear", 3 * d, d)),
            out: Linear::new(b, "out", reduced * d, 2 * n_modes),
            omega: b.add("omega", &[n_modes], omega, crate::nn::Role::Param),
            stats: b.buffer("score_stats", &[4], vec![0.0, 1.0, 0.0, 1.0]),
            n_tokens: s.n_tokens,
            patch_len: s.patch_len,
            n_channels: s.n_channels,
            n_modes,
            max_gap,
            gaps: (1..s.n_tokens)
                .filter(|k| k * s.patch_len <= max_gap)
                .collect(),
            paper,
            weights: [p.num("pred_weight"), p.num("sigreg_weight")],
            n_pairs,
            curriculum: p.num("curriculum"),
            slices: s.sigreg_slices,
        })
    }

    /// A convolution with kernel 3, stride 2 and zero padding on (N, L, C),
    /// computed as a linear map of the unfolded input: (N, ceil(L / 2), out).
    fn strided(layer: &Linear, g: &Graph, x: Tensor<3>) -> Tensor<3> {
        let [n, l, c] = x.dims();
        let edge = Tensor::zeros([n, 1, c], &x.device());
        let padded = Tensor::cat(vec![edge.clone(), x, edge], 1);
        let l_out = l.div_ceil(2);
        let taps = (0..3).map(|k| {
            let at = (0..l_out).map(|i| (2 * i + k) as i64).collect();
            padded.clone().select(1, g.ints(at))
        });
        let unfolded: Tensor<4> = Tensor::stack(taps.collect(), 3);
        layer
            .forward2(g, unfolded.reshape([n * l_out, c * 3]))
            .reshape([n, l_out, layer.out_dim])
    }

    /// Stretches of one channel (N, patch_len) to latents (N, 2 * modes), the
    /// real and the imaginary part of a mode next to each other.
    fn encode(&self, g: &Graph, w: Tensor<2>) -> Tensor<2> {
        let [n, l] = w.dims();
        let h = Activation::Gelu.apply(Self::strided(&self.conv1, g, w.reshape([n, l, 1])));
        let h = Activation::Gelu.apply(Self::strided(&self.conv2, g, h));
        let [_, l2, d] = h.dims();
        self.out.forward2(g, h.reshape([n, l2 * d]))
    }

    fn split(&self, z: Tensor<2>) -> Latents {
        let rows = z.dims()[0] / self.n_channels;
        let z = z.reshape([rows * self.n_channels, self.n_modes, 2]);
        let part = |i: usize| {
            z.clone()
                .narrow(2, i, 1)
                .reshape([rows, self.n_channels, self.n_modes])
        };
        Latents {
            re: part(0),
            im: part(1),
        }
    }

    /// Windows (B, T, patch_len * C) to the latents of their patches, with
    /// B * T rows.
    fn latents(&self, g: &Graph, x: Tensor<3>) -> Latents {
        let [b, t, _] = x.dims();
        let (l, c) = (self.patch_len, self.n_channels);
        let stretches = x.reshape([b * t, l, c]).swap_dims(1, 2);
        self.split(self.encode(g, stretches.reshape([b * t * c, l])))
    }

    /// The prediction error of the patches `1 .. T-1` of `b` windows, (B, T-1)
    /// on the host: for every gap, the latents of the earlier patch turned by
    /// the frequencies times the gap against those of the later one.
    fn gap_errors(&self, g: &Graph, z: &Latents, b: usize) -> Vec<f32> {
        let t = self.n_tokens;
        let omega = to_vec(g.get::<1>(self.omega));
        let (c, m) = (self.n_channels, self.n_modes);
        let windows = |v: &Tensor<3>| v.clone().reshape([b, t, c * m]);
        let (re, im) = (windows(&z.re), windows(&z.im));
        let mut total = vec![0.0f32; b * (t - 1)];
        let mut count = vec![0.0f32; t - 1];
        for &k in &self.gaps {
            let tau = (k * self.patch_len) as f32;
            let turn = |f: fn(f32) -> f32| {
                let one = omega.iter().map(|w| f(w * tau));
                let all: Vec<f32> = (0..c).flat_map(|_| one.clone()).collect();
                g.tensor(all, [1, 1, c * m])
            };
            let (cos, sin) = (turn(f32::cos), turn(f32::sin));
            let early = |v: &Tensor<3>| v.clone().narrow(1, 0, t - k);
            let late = |v: &Tensor<3>| v.clone().narrow(1, k, t - k);
            let d_re = early(&re) * cos.clone() - early(&im) * sin.clone() - late(&re);
            let d_im = early(&re) * sin + early(&im) * cos - late(&im);
            let err = to_vec((d_re.square() + d_im.square()).mean_dim(2));
            for (row, errors) in err.chunks_exact(t - k).enumerate() {
                for (i, e) in errors.iter().enumerate() {
                    total[row * (t - 1) + k - 1 + i] += e;
                }
            }
            count[k - 1..].iter_mut().for_each(|n| *n += 1.0);
        }
        for (i, v) in total.iter_mut().enumerate() {
            *v /= count[i % (t - 1)];
        }
        total
    }

    /// The squared norm of the latent of every patch over all channels and
    /// modes, (B * T) on the host.
    fn squared_norms(z: &Latents) -> Vec<f32> {
        let [rows, c, m] = z.re.dims();
        let sq = z.re.clone().square() + z.im.clone().square();
        to_vec(sq.reshape([rows, c * m]).sum_dim(1))
    }

    /// The pairs of stretches of a training step: for every window and each of
    /// `n_pairs`, a gap `tau` uniform on 1 ..= `limit` and a place uniform in
    /// the window. Returns the earlier and the later stretches of every
    /// channel, (n_pairs * B * C, patch_len) each, and the gaps.
    fn draw_pairs(
        &self,
        x: &[f32],
        b: usize,
        limit: usize,
        rng: &mut TorchRng,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let (span, c) = (self.patch_len, self.n_channels);
        let length = self.n_tokens * span;
        let limit = limit.clamp(1, self.max_gap);
        let n = self.n_pairs * b;
        let tau: Vec<usize> = (0..n).map(|_| rng.randint(1, limit + 1)).collect();
        let place = rng.rand(n);
        let (mut earlier, mut later) = (Vec::new(), Vec::new());
        for (i, (&tau, u)) in tau.iter().zip(place).enumerate() {
            let last = length - span - tau;
            let start = ((u * (last + 1) as f32).floor() as usize).min(last);
            let series = &x[(i % b) * length * c..(i % b + 1) * length * c];
            for ch in 0..c {
                let stretch = |from: usize| (from..from + span).map(move |t| series[t * c + ch]);
                earlier.extend(stretch(start));
                later.extend(stretch(start + tau));
            }
        }
        (earlier, later, tau.into_iter().map(|t| t as f32).collect())
    }

    /// For every stretch the latent of one channel, drawn at random, as real
    /// vectors.
    fn one_channel(&self, g: &Graph, z: Tensor<2>, rng: &mut TorchRng) -> Tensor<2> {
        let c = self.n_channels;
        let rows = z.dims()[0] / c;
        let pick = (0..rows).map(|i| (i * c + rng.randint(0, c)) as i64);
        z.select(0, g.ints(pick.collect()))
    }

    fn score(&self, g: &Graph, x: Tensor<3>) -> (Vec<f32>, Latents) {
        let b = x.dims()[0];
        let z = self.latents(g, x);
        let mut err = self.gap_errors(g, &z, b);
        if self.paper {
            let stats = to_vec(g.get::<1>(self.stats));
            let norms = Self::squared_norms(&z);
            let t = self.n_tokens;
            for (i, e) in err.iter_mut().enumerate() {
                let norm = norms[(i / (t - 1)) * t + i % (t - 1) + 1];
                *e = (*e - stats[0]) / stats[1] + (norm - stats[2]) / stats[3];
            }
        }
        (err, z)
    }
}

impl Version for PhaseJepa {
    fn loss(&self, g: &Graph, x: Tensor<3>, step: &mut Step) -> Loss {
        let b = x.dims()[0];
        let ramp = if self.curriculum <= 0.0 {
            1.0
        } else {
            (step.frac / self.curriculum).min(1.0)
        };
        let limit = 1 + ((self.max_gap - 1) as f64 * ramp).round_ties_even() as usize;
        let (earlier, later, tau) = self.draw_pairs(&to_vec(x), b, limit, step.rng);
        let rows = self.n_pairs * b * self.n_channels;
        let stretches = |v: Vec<f32>| g.tensor(v, [rows, self.patch_len]);
        let earlier = self.encode(g, stretches(earlier));
        let later = self.encode(g, stretches(later));
        // the prediction: every mode turned by its frequency times the gap
        let angle =
            g.get::<1>(self.omega).unsqueeze::<3>() * g.tensor(tau, [self.n_pairs * b, 1, 1]);
        let (cos, sin) = (angle.clone().cos(), angle.sin());
        let (from, to) = (self.split(earlier.clone()), self.split(later.clone()));
        let d_re = from.re.clone() * cos.clone() - from.im.clone() * sin.clone() - to.re;
        let d_im = from.re * sin + from.im * cos - to.im;
        let pred = (d_re.square() + d_im.square()).mean();
        let sample = vec![
            self.one_channel(g, earlier, step.rng),
            self.one_channel(g, later, step.rng),
        ];
        let sample = Tensor::cat(sample, 0);
        let [n, d] = sample.dims();
        // not multiplied by the size of the sample, as it is for the others
        let reg = sigreg(g, sample.reshape([1, n, d]), self.slices, step.rng) * (1.0 / n as f64);
        Loss {
            total: pred.clone() * self.weights[0] + reg * self.weights[1],
            pred,
        }
    }

    fn errors(&self, g: &Graph, x: Tensor<3>, _: &MaskSet) -> (Tensor<3>, Tensor<3>) {
        let [b, t, _] = x.dims();
        let (err, z) = self.score(g, x);
        // the embedding of a patch: the modulus of each mode, averaged over
        // the channels
        let moduli = (z.re.square() + z.im.square()).sqrt().mean_dim(1);
        (
            g.tensor(err, [b, 1, t - 1]),
            moduli.reshape([b, t, self.n_modes]),
        )
    }

    fn fixed_masks(&self) -> Option<MaskSet> {
        Some(forward_split(1, self.n_tokens))
    }

    fn embedding_dim(&self) -> Option<usize> {
        Some(self.n_modes)
    }

    /// The statistics of the two terms of the paper's score on the training
    /// windows: the error with its mean and standard deviation, the squared
    /// norm with the moments `tr M` and `2 tr(M^2)` of a scaled chi-squared
    /// law, `M` the second-moment matrix of the latents.
    fn finish(&self, trainer: &mut Trainer, _: &MaskSet) -> Result<()> {
        if !self.paper {
            return Ok(());
        }
        let (n, size) = (trainer.data.len(), trainer.options.batch_size);
        let drop_last = trainer.drop_last();
        let per_batch = MAX_NORM_SAMPLE
            .div_ceil(batches_per_epoch(n, size, drop_last).max(1))
            .max(1);
        let bound = trainer.store.bind(&cpu(), |_| false);
        let g = Graph::eval(&bound);
        let width = self.n_channels * self.n_modes;
        let (mut errors, mut norms, mut kept) = (Vec::new(), Vec::new(), Vec::new());
        let mut batches = BatchSampler::new(&mut trainer.rng, n, size, drop_last);
        while let Some(rows) = batches.next_batch(Some(&mut trainer.rng)) {
            let b = rows.len();
            let z = self.latents(&g, trainer.data.select(&rows, &cpu()));
            errors.extend(self.gap_errors(&g, &z, b).into_iter().map(f64::from));
            norms.extend(Self::squared_norms(&z).into_iter().map(f64::from));
            let host = |v: &Tensor<3>| to_vec(v.clone().reshape([b * self.n_tokens, width]));
            let (re, im) = (host(&z.re), host(&z.im));
            let pick = trainer.rng.randperm(b * self.n_tokens);
            for row in pick.into_iter().take(per_batch) {
                let at = row * width..(row + 1) * width;
                let both = re[at.clone()].iter().zip(&im[at]);
                kept.push(
                    both.flat_map(|(r, i)| [f64::from(*r), f64::from(*i)])
                        .collect::<Vec<_>>(),
                );
            }
        }
        kept.truncate(MAX_NORM_SAMPLE);
        let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len().max(1) as f64;
        let spread = |v: &[f64], m: f64| v.iter().map(|x| (x - m).powi(2)).sum::<f64>();
        let (e_mean, n_mean) = (mean(&errors), mean(&norms));
        let e_std = (spread(&errors, e_mean) / errors.len().max(1) as f64).sqrt();
        // tr(M^2) is the mean of the squared inner products of two
        // independent latents
        let k = kept.len();
        let trace_sq = if k > 1 {
            let mut sum = 0.0;
            for i in 0..k {
                for j in 0..i {
                    let inner: f64 = kept[i].iter().zip(&kept[j]).map(|(a, b)| a * b).sum();
                    sum += 2.0 * inner * inner;
                }
            }
            sum / (k * (k - 1)) as f64
        } else {
            spread(&norms, n_mean) / (norms.len().max(2) - 1) as f64
        };
        let n_std = (2.0 * trace_sq.max(0.0)).sqrt();
        let stats = [e_mean, e_std.max(1e-8), n_mean, n_std.max(1e-8)];
        trainer.store.entries[self.stats.0].data = stats.map(|v| v as f32).to_vec();
        Ok(())
    }
}
