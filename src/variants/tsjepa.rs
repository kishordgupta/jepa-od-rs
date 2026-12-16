//! TS-JEPA (arXiv:2509.25449): convolutional patch embedding, fixed positions, a
//! normalised encoder and a moving average of the whole encoder.

use super::{squared_errors, Ema, Loss, Spec, Step, Version};
use crate::config::Schedule;
use crate::masks::{MaskSet, Pick};
use crate::nn::layers::{layer_norm, sincos_positions, Linear, Stack, StackSize};
use crate::nn::{Builder, Copied, Graph, Id, Role};
use crate::regs::l1;
use burn::tensor::Tensor;

/// `Conv1d` with equal kernel and stride over the time axis of a patch, then a
/// linear layer.
#[derive(Debug, Clone)]
struct ConvTokenizer {
    weight: Id,
    bias: Id,
    fc: Linear,
    channels: usize,
    patch_len: usize,
    kernel: usize,
    width: usize,
}

impl ConvTokenizer {
    const KERNEL: usize = 3;

    fn new(b: &mut Builder, name: &str, s: &Spec) -> Self {
        let kernel = Self::KERNEL.min(s.patch_len);
        let (c, d) = (s.n_channels, s.d_model);
        b.scoped(name, |b| {
            let (weight, bias) = b.scoped("conv", |b| {
                let bound = 1.0 / ((c * kernel) as f64).sqrt();
                let w = b.rng.uniform_range(d * c * kernel, -bound, bound);
                let weight = b.add("weight", &[d, c, kernel], w, Role::Param);
                let v = b.rng.uniform_range(d, -bound, bound);
                (weight, b.add("bias", &[d], v, Role::Param))
            });
            ConvTokenizer {
                weight,
                bias,
                fc: Linear::new(b, "fc", d * (s.patch_len / kernel), d),
                channels: c,
                patch_len: s.patch_len,
                kernel,
                width: d,
            }
        })
    }

    fn forward(&self, g: &Graph, x: Tensor<3>) -> Tensor<3> {
        let [b, t, _] = x.dims();
        let (n, c, k, d) = (b * t, self.channels, self.kernel, self.width);
        let steps = self.patch_len / k;
        // stride = kernel: every output step sees its own k x c values
        let pieces = x
            .reshape([n, self.patch_len, c])
            .narrow(1, 0, steps * k)
            .reshape([n * steps, k, c])
            .swap_dims(1, 2)
            .reshape([n * steps, c * k]);
        let w = g.get::<3>(self.weight).reshape([d, c * k]).transpose();
        let y = pieces.matmul(w) + g.get::<1>(self.bias).unsqueeze();
        let y = y
            .reshape([n, steps, d])
            .swap_dims(1, 2)
            .reshape([n, d * steps]);
        self.fc.forward2(g, y).reshape([b, t, d])
    }
}

#[derive(Debug, Clone)]
struct Encoder {
    tokenizer: ConvTokenizer,
    pos: Vec<f32>,
    body: Stack,
    size: [usize; 2],
}

impl Encoder {
    fn forward(&self, g: &Graph, x: Tensor<3>, ctx: Option<Pick>) -> Tensor<3> {
        let pos = g.tensor::<2>(self.pos.clone(), self.size);
        let tokens = self.tokenizer.forward(g, x) + pos.unsqueeze();
        self.body.forward(
            g,
            match ctx {
                Some(ctx) => ctx.gather(g, tokens),
                None => tokens,
            },
        )
    }
}

#[derive(Debug, Clone)]
pub(super) struct TsJepa {
    encoder: Encoder,
    run: std::ops::Range<usize>,
    copy: Copied,
    pred_in: Linear,
    mask_token: Id,
    predictor: Stack,
    pred_out: Linear,
}

impl TsJepa {
    pub fn new(s: &Spec, b: &mut Builder) -> Self {
        let d = s.d_model;
        let wide = StackSize {
            feedforward: 4 * d,
            ..s.encoder()
        };
        let (encoder, run) = b.tracked(|b| {
            b.scoped("encoder", |b| Encoder {
                tokenizer: ConvTokenizer::new(b, "tokenizer", s),
                pos: sincos_positions(s.n_tokens, d, 10_000.0),
                body: Stack::new(b, "body", wide, s.encoder_norm),
                size: [s.n_tokens, d],
            })
        });
        let pred_in = Linear::new(b, "pred_in", d, d);
        let mask_token = b.constant("mask_token", &[d], 0.0);
        let size = StackSize {
            layers: s.pred_layers,
            ..wide
        };
        let predictor = Stack::new(b, "predictor", size, true);
        let pred_out = Linear::new(b, "pred_out", d, d);
        b.redraw_linears();
        let copy = b.frozen_copy(run.clone(), "encoder", "target_encoder");
        TsJepa {
            encoder,
            run,
            copy,
            pred_in,
            mask_token,
            predictor,
            pred_out,
        }
    }

    fn embeddings(&self, g: &Graph, x: Tensor<3>) -> Tensor<3> {
        layer_norm(self.encoder.forward(&g.copy(self.copy), x, None))
    }

    fn predict(&self, g: &Graph, x: Tensor<3>, ctx: Pick, tgt: Pick) -> Tensor<3> {
        let b = x.dims()[0];
        let h = self.encoder.forward(g, x, Some(ctx));
        let pos = g.tensor::<2>(self.encoder.pos.clone(), self.encoder.size);
        let c = self.pred_in.forward(g, h) + ctx.lookup(g, pos.clone(), b);
        let q = tgt.lookup(g, pos, b) + g.get::<1>(self.mask_token).unsqueeze();
        let (n, m) = (c.dims()[1], q.dims()[1]);
        let out = self.predictor.forward(g, Tensor::cat(vec![c, q], 1));
        self.pred_out.forward(g, out.narrow(1, n, m))
    }
}

impl Version for TsJepa {
    fn loss(&self, g: &Graph, x: Tensor<3>, step: &mut Step) -> Loss {
        let masks = step.masks();
        let tgt = Pick::PerRow(&masks.tgt);
        let target = tgt.gather(g, self.embeddings(g, x.clone()));
        Loss::only(l1(
            self.predict(g, x, Pick::PerRow(&masks.ctx), tgt),
            target,
        ))
    }

    fn errors(&self, g: &Graph, x: Tensor<3>, masks: &MaskSet) -> (Tensor<3>, Tensor<3>) {
        let b = x.dims()[0];
        let tgt = Pick::Shared(&masks.tgt);
        let h_all = self.embeddings(g, x.clone());
        let pred = self.predict(g, x, Pick::Shared(&masks.ctx), tgt);
        (squared_errors(pred, tgt.gather(g, h_all.clone()), b), h_all)
    }

    fn ema(&self) -> Option<Ema> {
        Some(Ema {
            pairs: vec![self.copy.pair(self.run.clone())],
            schedule: Schedule::Linear,
            end: 1.0,
        })
    }
}
