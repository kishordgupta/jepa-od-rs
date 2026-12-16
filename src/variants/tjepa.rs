//! T-JEPA (Thimonier et al., ICLR 2025, arXiv:2410.05016).
//!
//! Learned `[REG]` tokens are appended to the input of both encoders and dropped
//! from the output, the encoder is a post-norm ReLU Transformer with a
//! normalised output head, positions are fixed, and the target encoder is a
//! moving average of the whole encoder.

use super::{squared_errors, Ema, Loss, Spec, Step, Version};
use crate::config::Schedule;
use crate::masks::{MaskSet, Pick};
use crate::nn::layers::{
    dropout, sincos_positions, Activation, LayerNorm, Layers, Linear, StackSize, TokenLinear,
};
use crate::nn::{Builder, Copied, EmaPair, Graph, Id};
use crate::regs::mse;
use burn::tensor::Tensor;

/// A Transformer followed by `LayerNorm -> Linear -> LayerNorm`, or, without
/// output normalisation, a pre-norm Transformer and a linear layer.
#[derive(Debug, Clone)]
struct NormHeadStack {
    layers: Layers,
    norm1: Option<LayerNorm>,
    fc: Linear,
    norm2: Option<LayerNorm>,
    dropout: f64,
}

impl NormHeadStack {
    fn new(b: &mut Builder, name: &str, size: StackSize, output_norm: bool) -> Self {
        b.scoped(name, |b| NormHeadStack {
            layers: Layers::new(b, "layers", size, Activation::Relu, !output_norm),
            norm1: output_norm.then(|| LayerNorm::new(b, "norm1", size.dim)),
            fc: Linear::new(b, "fc", size.dim, size.dim),
            norm2: output_norm.then(|| LayerNorm::new(b, "norm2", size.dim)),
            dropout: size.dropout,
        })
    }

    fn forward(&self, g: &Graph, x: Tensor<3>) -> Tensor<3> {
        let norm = |n: &Option<LayerNorm>, x: Tensor<3>| match n {
            Some(n) => n.forward(g, x),
            None => x,
        };
        let x = dropout(g, self.layers.forward(g, x, None), self.dropout);
        let x = dropout(g, self.fc.forward(g, norm(&self.norm1, x)), self.dropout);
        norm(&self.norm2, x)
    }
}

/// Sizes of a [`TJepaNet`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct TJepaSize {
    pub n_tokens: usize,
    pub token_dim: usize,
    pub encoder: StackSize,
    pub predictor: StackSize,
    pub n_reg_tokens: usize,
    pub encoder_norm: bool,
}

#[derive(Debug, Clone)]
struct Encoder {
    tokenizer: TokenLinear,
    pos: Vec<f32>,
    reg: Option<Id>,
    body: NormHeadStack,
}

impl Encoder {
    fn new(b: &mut Builder, s: &TJepaSize) -> Self {
        let d = s.encoder.dim;
        b.scoped("encoder", |b| Encoder {
            tokenizer: TokenLinear::new(b, "tokenizer", s.n_tokens, s.token_dim, d),
            pos: sincos_positions(s.n_tokens, d, 100.0),
            reg: (s.n_reg_tokens > 0).then(|| b.randn("reg", &[s.n_reg_tokens, d], 0.02)),
            body: NormHeadStack::new(b, "body", s.encoder, s.encoder_norm),
        })
    }

    fn forward(&self, g: &Graph, x: Tensor<3>, ctx: Option<Pick>) -> Tensor<3> {
        let mut tokens = self.tokenizer.forward(g, x);
        let [_, t, d] = tokens.dims();
        tokens = tokens + g.tensor(self.pos.clone(), [1, t, d]);
        if let Some(ctx) = ctx {
            tokens = ctx.gather(g, tokens);
        }
        let [b, n, _] = tokens.dims();
        if let Some(reg) = self.reg {
            let reg = g.get::<2>(reg).unsqueeze::<3>().repeat_dim(0, b);
            tokens = Tensor::cat(vec![tokens, reg], 1);
        }
        self.body.forward(g, tokens).narrow(1, 0, n)
    }
}

/// The network, for tokens of features or of patches.
#[derive(Debug, Clone)]
pub(crate) struct TJepaNet {
    encoder: Encoder,
    run: std::ops::Range<usize>,
    copy: Copied,
    pred_in: Linear,
    pred_pos: Vec<f32>,
    mask_token: Id,
    predictor: NormHeadStack,
    pred_norm: LayerNorm,
    pred_out: Linear,
    n_tokens: usize,
    pred_dim: usize,
}

impl TJepaNet {
    pub fn new(s: &TJepaSize, b: &mut Builder) -> Self {
        let (d, pd) = (s.encoder.dim, s.predictor.dim);
        let (encoder, run) = b.tracked(|b| Encoder::new(b, s));
        let pred_in = Linear::new(b, "pred_in", d, pd);
        let mask_token = b.randn("mask_token", &[pd], 0.02);
        let predictor = NormHeadStack::new(b, "predictor", s.predictor, true);
        let pred_norm = LayerNorm::new(b, "pred_norm", pd);
        let pred_out = Linear::new(b, "pred_out", pd, d);
        b.redraw_linears();
        let copy = b.frozen_copy(run.clone(), "encoder", "target_encoder");
        TJepaNet {
            encoder,
            run,
            copy,
            pred_in,
            pred_pos: sincos_positions(s.n_tokens, pd, 10_000.0),
            mask_token,
            predictor,
            pred_norm,
            pred_out,
            n_tokens: s.n_tokens,
            pred_dim: pd,
        }
    }

    pub fn embeddings(&self, g: &Graph, x: Tensor<3>) -> Tensor<3> {
        self.encoder.forward(&g.copy(self.copy), x, None)
    }

    fn predict(&self, g: &Graph, h_ctx: Tensor<3>, ctx: Pick, tgt: Pick, b: usize) -> Tensor<3> {
        let pos = g.tensor::<2>(self.pred_pos.clone(), [self.n_tokens, self.pred_dim]);
        let c = self.pred_in.forward(g, h_ctx) + ctx.lookup(g, pos.clone(), b);
        let q = tgt.lookup(g, pos, b) + g.get::<1>(self.mask_token).unsqueeze();
        let (n, m) = (c.dims()[1], q.dims()[1]);
        let out = self.predictor.forward(g, Tensor::cat(vec![c, q], 1));
        self.pred_out
            .forward(g, self.pred_norm.forward(g, out).narrow(1, n, m))
    }

    /// Predictions and targets for one context and any number of target sets per
    /// row.
    pub fn forward(&self, g: &Graph, x: Tensor<3>, masks: &MaskSet) -> (Tensor<3>, Tensor<3>) {
        let b = x.dims()[0];
        let per_row = masks.tgt.rows / b;
        let h_all = self.embeddings(g, x.clone());
        let mut h_ctx = self.encoder.forward(g, x, Some(Pick::PerRow(&masks.ctx)));
        let ctx = masks.ctx.repeat_rows(per_row);
        if per_row > 1 {
            let rows = (0..masks.tgt.rows).map(|r| (r / per_row) as i64).collect();
            h_ctx = h_ctx.select(0, g.ints(rows));
        }
        let tgt = Pick::PerRow(&masks.tgt);
        let pred = self.predict(g, h_ctx, Pick::PerRow(&ctx), tgt, masks.tgt.rows);
        (pred, tgt.gather(g, h_all))
    }

    pub fn errors(&self, g: &Graph, x: Tensor<3>, masks: &MaskSet) -> (Tensor<3>, Tensor<3>) {
        let b = x.dims()[0];
        let (ctx, tgt) = (Pick::Shared(&masks.ctx), Pick::Shared(&masks.tgt));
        let h_all = self.embeddings(g, x.clone());
        let h_ctx = self.encoder.forward(g, x, Some(ctx));
        let pred = self.predict(g, h_ctx, ctx, tgt, b);
        (squared_errors(pred, tgt.gather(g, h_all.clone()), b), h_all)
    }

    pub fn ema_pair(&self) -> EmaPair {
        self.copy.pair(self.run.clone())
    }
}

/// T-JEPA on the patches of a window.
#[derive(Debug, Clone)]
pub(super) struct TJepa(TJepaNet);

impl TJepa {
    pub fn new(s: &Spec, b: &mut Builder) -> Self {
        let encoder = StackSize {
            feedforward: 4 * s.d_model,
            ..s.encoder()
        };
        let size = TJepaSize {
            n_tokens: s.n_tokens,
            token_dim: s.token_dim(),
            encoder,
            predictor: StackSize {
                layers: s.pred_layers,
                ..encoder
            },
            n_reg_tokens: 1,
            encoder_norm: s.encoder_norm,
        };
        TJepa(TJepaNet::new(&size, b))
    }
}

impl Version for TJepa {
    fn loss(&self, g: &Graph, x: Tensor<3>, step: &mut Step) -> Loss {
        let (pred, target) = self.0.forward(g, x, step.masks());
        Loss::only(mse(pred, target))
    }

    fn errors(&self, g: &Graph, x: Tensor<3>, masks: &MaskSet) -> (Tensor<3>, Tensor<3>) {
        self.0.errors(g, x, masks)
    }

    fn ema(&self) -> Option<Ema> {
        Some(Ema {
            pairs: vec![self.0.ema_pair()],
            schedule: Schedule::Linear,
            end: 1.0,
        })
    }
}
