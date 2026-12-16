//! CF-JEPA (arXiv:2606.07031): random crops of the window are the context, the
//! three zones after a crop are predicted by one linear map each, and a
//! convolutional encoder gives one embedding per time step.

use super::{forward_split, Ema, Loss, ParamValue, Spec, Step, Version};
use crate::config::{invalid, Result, Schedule};
use crate::masks::MaskSet;
use crate::nn::layers::{BatchNorm, Linear};
use crate::nn::{Builder, Copied, Graph, Id, Role};
use crate::regs::{covariance_loss, normalize, variance_loss};
use burn::tensor::{activation, module, ops::ConvOptions, Tensor};

/// Parallel depthwise convolutions, batch norm, GELU, a pointwise layer and a
/// residual connection on (B, L, C).
#[derive(Debug, Clone)]
struct DilatedBlock {
    /// Kernel size, weight and bias of every convolution.
    convs: Vec<(usize, Id, Id)>,
    norm: BatchNorm,
    point: (Id, Id),
    dilation: usize,
}

impl DilatedBlock {
    fn new(b: &mut Builder, name: &str, width: usize, dilation: usize) -> Self {
        let conv = |b: &mut Builder, name: &str, shape: [usize; 3], fan_in: usize| {
            let bound = 1.0 / (fan_in as f64).sqrt();
            b.scoped(name, |b| {
                let w = b.rng.uniform_range(shape.iter().product(), -bound, bound);
                let weight = b.add("weight", &shape, w, Role::Param);
                let v = b.rng.uniform_range(width, -bound, bound);
                (weight, b.add("bias", &[width], v, Role::Param))
            })
        };
        b.scoped(name, |b| DilatedBlock {
            convs: [3, 9, 15]
                .into_iter()
                .enumerate()
                .map(|(i, k)| {
                    let (w, v) = conv(b, &format!("convs.{i}"), [width, 1, k], k);
                    (k, w, v)
                })
                .collect(),
            norm: BatchNorm::new(b, "bn", width, true),
            point: conv(b, "point", [width, width, 1], width),
            dilation,
        })
    }

    fn forward(&self, g: &Graph, x: Tensor<3>) -> Tensor<3> {
        let [b, l, c] = x.dims();
        let series = x.clone().swap_dims(1, 2);
        let sum = self.convs.iter().map(|(k, w, v)| {
            let pad = self.dilation * (k - 1) / 2;
            let options = ConvOptions::new([1], [pad], [self.dilation], c);
            module::conv1d(series.clone(), g.get(*w), Some(g.get(*v)), options)
        });
        let y = sum.reduce(|a, b| a + b).expect("there are three kernels");
        let y = y.swap_dims(1, 2).reshape([b * l, c]);
        let y = activation::gelu(self.norm.forward(g, y));
        let w = g.get::<3>(self.point.0).reshape([c, c]).transpose();
        let y = y.matmul(w) + g.get::<1>(self.point.1).unsqueeze();
        x + y.reshape([b, l, c])
    }
}

/// (B, L, channels) to one embedding per time step (B, L, D).
#[derive(Debug, Clone)]
struct ConvEncoder {
    input: Linear,
    blocks: Vec<DilatedBlock>,
    out: Linear,
}

impl ConvEncoder {
    fn new(b: &mut Builder, name: &str, channels: usize, width: usize, n_blocks: usize) -> Self {
        b.scoped(name, |b| ConvEncoder {
            input: Linear::new(b, "inp", channels, width),
            blocks: (0..n_blocks)
                .map(|i| DilatedBlock::new(b, &format!("blocks.{i}"), width, 1 << i))
                .collect(),
            out: Linear::new(b, "out", width, width),
        })
    }

    fn forward(&self, g: &Graph, x: Tensor<3>) -> Tensor<3> {
        let h = self.input.forward(g, x);
        let h = self.blocks.iter().fold(h, |h, block| block.forward(g, h));
        self.out.forward(g, h)
    }
}

/// Adaptive average pooling of (B, L, D) along time to `out` steps.
fn pool(g: &Graph, x: Tensor<3>, out: usize) -> Tensor<3> {
    let l = x.dims()[1];
    let mut weights = vec![0.0f32; l * out];
    for o in 0..out {
        let (lo, hi) = (o * l / out, ((o + 1) * l).div_ceil(out));
        for t in lo..hi {
            weights[t * out + o] = 1.0 / (hi - lo) as f32;
        }
    }
    x.swap_dims(1, 2)
        .matmul(g.tensor(weights, [1, l, out]))
        .swap_dims(1, 2)
}

#[derive(Debug, Clone)]
pub(super) struct CfJepa {
    encoder: ConvEncoder,
    run: std::ops::Range<usize>,
    copy: Copied,
    predictors: Vec<Linear>,
    n_tokens: usize,
    patch_len: usize,
    n_crops: usize,
    /// Smallest and largest share of the window in a crop.
    crop: (f64, f64),
    /// Leading patches that are the context of the score.
    n_ctx: usize,
    weights: [f64; 3],
}

impl CfJepa {
    pub fn new(s: &Spec, b: &mut Builder) -> Result<Self> {
        let (d, p) = (s.d_model, &s.params);
        let window = s.n_tokens * s.patch_len;
        let crop = match p.given("crop_ratio") {
            Some(ParamValue::List(v))
                if v.len() == 2 && 0.0 < v[0] && v[0] <= v[1] && v[1] < 1.0 =>
            {
                (v[0], v[1])
            }
            Some(v) => {
                return Err(invalid(format!(
                    "crop_ratio must be two shares in (0, 1), got {v}"
                )));
            }
            None if window >= 50 => (0.367, 0.418),
            None => (0.6, 0.8),
        };
        let middle = 0.5 * (crop.0 + crop.1) * s.n_tokens as f64;
        let n_blocks = p.count("n_blocks");
        if n_blocks > 16 {
            return Err(invalid(format!(
                "n_blocks must be at most 16, got {n_blocks}"
            )));
        }
        let (encoder, run) =
            b.tracked(|b| ConvEncoder::new(b, "encoder", s.n_channels, d, n_blocks));
        let predictors: Vec<Linear> = (0..3)
            .map(|i| Linear::new(b, &format!("predictors.{i}"), d, d))
            .collect();
        for lin in &predictors {
            // near the identity
            let noise = b.rng.randn(d * d);
            let entries = &mut b.store.entries;
            for (i, (w, e)) in entries[lin.weight.0].data.iter_mut().zip(noise).enumerate() {
                *w = f32::from(u8::from(i / d == i % d)) + 1e-3 * e;
            }
            entries[lin.bias.0].data.fill(0.0);
        }
        let copy = b.frozen_copy(run.clone(), "encoder", "target_encoder");
        Ok(CfJepa {
            encoder,
            run,
            copy,
            predictors,
            n_tokens: s.n_tokens,
            patch_len: s.patch_len,
            n_crops: p.count("n_crops"),
            crop,
            n_ctx: (middle.round_ties_even() as usize).clamp(1, s.n_tokens - 1),
            weights: ["var_weight", "cov_weight", "inv_weight"].map(|n| p.num(n)),
        })
    }

    /// Patches back to the series (B, L, channels).
    fn series(&self, x: Tensor<3>) -> Tensor<3> {
        let [b, t, dim] = x.dims();
        x.reshape([b, t * self.patch_len, dim / self.patch_len])
    }

    /// Absolute error (B, R) between the unit-normalised zone predictions and
    /// targets at every step after the crop.
    fn zone_errors(&self, g: &Graph, crop: Tensor<3>, future: Tensor<3>) -> Tensor<2> {
        let [b, r, _] = future.dims();
        let zones = r.min(3);
        let mut start = 0;
        let mut out = Vec::with_capacity(zones);
        for (i, lin) in self.predictors.iter().take(zones).enumerate() {
            let len = r / zones + usize::from(i < r % zones);
            let p = pool(g, lin.forward(g, crop.clone()), len);
            let t = future.clone().narrow(1, start, len);
            let err = (normalize(p, 1e-12) - normalize(t, 1e-12))
                .abs()
                .mean_dim(2);
            out.push(err.reshape([b, len]));
            start += len;
        }
        Tensor::cat(out, 1)
    }
}

impl Version for CfJepa {
    fn loss(&self, g: &Graph, x: Tensor<3>, step: &mut Step) -> Loss {
        let xs = self.series(x);
        let window = xs.dims()[1];
        let full = self
            .encoder
            .forward(&g.copy(self.copy), xs.clone())
            .detach();
        let (lo, hi) = self.crop;
        let (mut crops, mut horizon) = (Vec::new(), Vec::new());
        for _ in 0..self.n_crops {
            let share = lo + (hi - lo) * f64::from(step.rng.uniform());
            let len = ((share * window as f64) as usize).max(2).min(window - 1);
            let start = step.rng.randint(0, window - len + 1);
            let z = self.encoder.forward(g, xs.clone().narrow(1, start, len));
            crops.push(z.clone());
            let rest = window - start - len;
            if rest > 0 {
                horizon.push(
                    self.zone_errors(g, z, full.clone().narrow(1, start + len, rest))
                        .mean(),
                );
            }
        }
        let l_horizon = if horizon.is_empty() {
            xs.sum() * 0.0
        } else {
            let n = horizon.len();
            Tensor::cat(horizon, 0).sum() * (1.0 / n as f64)
        };
        let mut l_inv: Option<Tensor<1>> = None;
        for p in [2, 4, 8] {
            let views = crops.iter().map(|z| pool(g, z.clone(), p)).collect();
            let spread = Tensor::stack::<4>(views, 0).var_bias(0).mean() * (1.0 / 3.0);
            l_inv = Some(match l_inv {
                Some(v) => v + spread,
                None => spread,
            });
        }
        let pooled: Vec<Tensor<3>> = crops
            .into_iter()
            .map(|z| z.mean_dim(1).swap_dims(0, 1))
            .collect();
        let pooled = Tensor::cat(pooled, 1); // (1, crops * B, D)
        let w = 1.0 - (step.epoch + 1) as f64 / step.epochs.max(1) as f64;
        let [var, cov, inv] = self.weights;
        let mut total = l_horizon.clone() * w
            + variance_loss(pooled.clone()) * var
            + covariance_loss(pooled, false) * cov;
        if let Some(l) = l_inv {
            total = total + l * inv;
        }
        Loss {
            total,
            pred: l_horizon,
        }
    }

    fn errors(&self, g: &Graph, x: Tensor<3>, _: &MaskSet) -> (Tensor<3>, Tensor<3>) {
        let b = x.dims()[0];
        let xs = self.series(x);
        let (window, lead) = (xs.dims()[1], self.n_ctx * self.patch_len);
        let full = self.encoder.forward(&g.copy(self.copy), xs.clone());
        let crop = self.encoder.forward(g, xs.narrow(1, 0, lead));
        let err = self.zone_errors(g, crop, full.clone().narrow(1, lead, window - lead));
        let m = self.n_tokens - self.n_ctx;
        let err = err
            .reshape([b, m, self.patch_len])
            .mean_dim(2)
            .reshape([b, 1, m]);
        let d = full.dims()[2];
        let h = full
            .reshape([b, self.n_tokens, self.patch_len, d])
            .mean_dim(2)
            .reshape([b, self.n_tokens, d]);
        (err, h)
    }

    fn fixed_masks(&self) -> Option<MaskSet> {
        Some(forward_split(self.n_ctx, self.n_tokens))
    }

    fn ema(&self) -> Option<Ema> {
        Some(Ema {
            pairs: vec![self.copy.pair(self.run.clone())],
            schedule: Schedule::Cosine,
            end: 1.0,
        })
    }
}
