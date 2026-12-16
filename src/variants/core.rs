//! The JEPA network that most versions share.
//!
//! ```text
//! context tokens --encoder--> h_ctx --predictor (+ mask tokens)--> prediction
//! all tokens     --target encoder--> h_all --gather--> target
//! ```

use super::{squared_errors, Ema, Spec};
use crate::config::Schedule;
use crate::masks::{MaskSet, Pick};
use crate::nn::layers::{layer_norm, Linear, Stack, StackSize, TokenLinear};
use crate::nn::{Builder, Copied, Graph, Id};
use burn::tensor::{activation, Tensor};

/// Where the targets come from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Target {
    /// The online encoder itself.
    Shared,
    /// The online encoder with a ReLU on its output.
    SharedRectified,
    /// A moving average of the encoder, layer-normalised.
    Ema,
    /// A moving average of the encoder as it is.
    EmaPlain,
}

/// Mask token, positions and Transformer that predict hidden tokens.
#[derive(Debug, Clone)]
pub(crate) struct Predictor {
    input: Linear,
    mask_token: Id,
    pos: Id,
    body: Stack,
    out: Linear,
}

/// Additional inputs of a [`Predictor`].
#[derive(Default)]
pub(crate) struct More {
    /// Tokens before the context.
    pub prefix: Option<Tensor<3>>,
    /// Added to the mask tokens.
    pub noise: Option<Tensor<3>>,
}

/// Names of the parts of a [`Predictor`].
pub(crate) struct PredictorNames {
    pub input: &'static str,
    pub mask: &'static str,
    pub pos: &'static str,
    pub body: &'static str,
    pub out: &'static str,
}

impl Predictor {
    pub fn new(
        b: &mut Builder,
        names: &PredictorNames,
        n_tokens: usize,
        (in_dim, out_dim): (usize, usize),
        size: StackSize,
    ) -> Self {
        Predictor {
            input: Linear::new(b, names.input, in_dim, size.dim),
            mask_token: b.randn(names.mask, &[size.dim], 0.02),
            pos: b.randn(names.pos, &[n_tokens, size.dim], 0.02),
            body: Stack::new(b, names.body, size, true),
            out: Linear::new(b, names.out, size.dim, out_dim),
        }
    }

    /// Output of the Transformer at the target tokens.
    pub fn hidden(
        &self,
        g: &Graph,
        h_ctx: Tensor<3>,
        ctx: Pick,
        tgt: Pick,
        more: More,
        batch: usize,
    ) -> Tensor<3> {
        let pos = g.get::<2>(self.pos);
        let c = self.input.forward(g, h_ctx) + ctx.lookup(g, pos.clone(), batch);
        let mut q = tgt.lookup(g, pos, batch) + g.get::<1>(self.mask_token).unsqueeze();
        if let Some(n) = more.noise {
            q = q + n;
        }
        let m = q.dims()[1];
        let mut parts = vec![c, q];
        if let Some(p) = more.prefix {
            parts.insert(0, p);
        }
        let out = self.body.forward(g, Tensor::cat(parts, 1));
        let t = out.dims()[1];
        out.narrow(1, t - m, m)
    }

    pub fn output(&self, g: &Graph, hidden: Tensor<3>) -> Tensor<3> {
        self.out.forward(g, hidden)
    }

    pub fn forward(
        &self,
        g: &Graph,
        h_ctx: Tensor<3>,
        ctx: Pick,
        tgt: Pick,
        batch: usize,
    ) -> Tensor<3> {
        self.output(g, self.hidden(g, h_ctx, ctx, tgt, More::default(), batch))
    }
}

/// Predictions, their targets and the target embeddings of all tokens.
pub(crate) struct Pass {
    pub pred: Tensor<3>,
    pub target: Tensor<3>,
    pub h_all: Tensor<3>,
}

#[derive(Debug, Clone)]
pub(crate) struct JepaNet {
    n_tokens: usize,
    tokenizer: TokenLinear,
    tokenizer_run: std::ops::Range<usize>,
    pos: Id,
    encoder: Stack,
    encoder_run: std::ops::Range<usize>,
    mode: Target,
    copy: Option<Copied>,
    pub predictor: Predictor,
    recon: Option<TokenLinear>,
}

/// Tokens, sizes and options of a [`JepaNet`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct NetSize {
    pub n_tokens: usize,
    pub token_dim: usize,
    pub encoder: StackSize,
    pub predictor: StackSize,
    pub encoder_norm: bool,
    pub reconstruct: bool,
}

impl From<&Spec> for NetSize {
    fn from(s: &Spec) -> Self {
        NetSize {
            n_tokens: s.n_tokens,
            token_dim: s.token_dim(),
            encoder: s.encoder(),
            predictor: s.predictor(),
            encoder_norm: s.encoder_norm,
            reconstruct: s.recon_weight > 0.0,
        }
    }
}

impl JepaNet {
    pub fn new(s: NetSize, b: &mut Builder, mode: Target) -> Self {
        let d = s.encoder.dim;
        let (tokenizer, tokenizer_run) =
            b.tracked(|b| TokenLinear::new(b, "tokenizer", s.n_tokens, s.token_dim, d));
        let pos = b.randn("pos", &[s.n_tokens, d], 0.02);
        // the rectified encoder of the Python package wraps the Transformer
        let name = if mode == Target::SharedRectified {
            "encoder.body"
        } else {
            "encoder"
        };
        let (encoder, encoder_run) = b.tracked(|b| Stack::new(b, name, s.encoder, s.encoder_norm));
        let copy = matches!(mode, Target::Ema | Target::EmaPlain)
            .then(|| b.frozen_copy(encoder_run.clone(), "encoder", "target_encoder"));
        let names = PredictorNames {
            input: "pred_in",
            mask: "mask_token",
            pos: "pred_pos",
            body: "predictor",
            out: "pred_out",
        };
        let predictor = Predictor::new(b, &names, s.n_tokens, (d, d), s.predictor);
        let recon = s
            .reconstruct
            .then(|| TokenLinear::new(b, "recon_head", s.n_tokens, d, s.token_dim));
        JepaNet {
            n_tokens: s.n_tokens,
            tokenizer,
            tokenizer_run,
            pos,
            encoder,
            encoder_run,
            mode,
            copy,
            predictor,
            recon,
        }
    }

    pub fn n_tokens(&self) -> usize {
        self.n_tokens
    }

    /// Raw tokens to token embeddings with positions.
    pub fn embed(&self, g: &Graph, x: Tensor<3>) -> Tensor<3> {
        self.tokenizer.forward(g, x) + g.get::<2>(self.pos).unsqueeze()
    }

    /// The online encoder.
    pub fn encode(&self, g: &Graph, tokens: Tensor<3>) -> Tensor<3> {
        let h = self.encoder.forward(g, tokens);
        if self.mode == Target::SharedRectified {
            activation::relu(h)
        } else {
            h
        }
    }

    /// Embeddings of all tokens as the targets are taken from.
    pub fn encode_target(&self, g: &Graph, tokens: Tensor<3>) -> Tensor<3> {
        let Some(copy) = self.copy else {
            return self.encode(g, tokens);
        };
        let h = self.encoder.forward(&g.copy(copy), tokens.detach());
        if self.mode == Target::Ema {
            layer_norm(h)
        } else {
            h
        }
    }

    pub fn encode_context(&self, g: &Graph, tokens: Tensor<3>, ctx: Pick) -> Tensor<3> {
        self.encode(g, ctx.gather(g, tokens))
    }

    pub fn predict(
        &self,
        g: &Graph,
        h_ctx: Tensor<3>,
        ctx: Pick,
        tgt: Pick,
        batch: usize,
    ) -> Tensor<3> {
        self.predictor.forward(g, h_ctx, ctx, tgt, batch)
    }

    /// Training pass: one split per row.
    pub fn forward(&self, g: &Graph, x: Tensor<3>, masks: &MaskSet) -> Pass {
        let b = x.dims()[0];
        let (ctx, tgt) = (Pick::PerRow(&masks.ctx), Pick::PerRow(&masks.tgt));
        let tokens = self.embed(g, x);
        let h_ctx = self.encode_context(g, tokens.clone(), ctx);
        let h_all = self.encode_target(g, tokens);
        Pass {
            pred: self.predict(g, h_ctx, ctx, tgt, b),
            target: tgt.gather(g, h_all.clone()),
            h_all,
        }
    }

    /// Scoring pass: every split for every row. Predictions and targets have
    /// `B * K` rows.
    pub fn forward_all(&self, g: &Graph, x: Tensor<3>, masks: &MaskSet) -> Pass {
        let b = x.dims()[0];
        let (ctx, tgt) = (Pick::Shared(&masks.ctx), Pick::Shared(&masks.tgt));
        let tokens = self.embed(g, x);
        let h_all = self.encode_target(g, tokens.clone());
        let h_ctx = self.encode_context(g, tokens, ctx);
        Pass {
            pred: self.predict(g, h_ctx, ctx, tgt, b),
            target: tgt.gather(g, h_all.clone()),
            h_all,
        }
    }

    pub fn errors(&self, g: &Graph, x: Tensor<3>, masks: &MaskSet) -> (Tensor<3>, Tensor<3>) {
        let b = x.dims()[0];
        let p = self.forward_all(g, x, masks);
        (squared_errors(p.pred, p.target, b), p.h_all)
    }

    /// Squared error of the raw tokens rebuilt from the embeddings.
    pub fn reconstruction_loss(
        &self,
        g: &Graph,
        h_all: Tensor<3>,
        x: Tensor<3>,
    ) -> Option<Tensor<1>> {
        let head = self.recon.as_ref()?;
        Some(crate::regs::mse(head.forward(g, h_all), x))
    }

    /// The pair of online and target encoder.
    pub fn ema(&self, schedule: Schedule) -> Option<Ema> {
        Some(Ema {
            pairs: vec![self.copy?.pair(self.encoder_run.clone())],
            schedule,
            end: 1.0,
        })
    }

    /// The tokenizer and where its tensors are, for a version that copies it.
    pub fn tokenizer(&self) -> (&TokenLinear, std::ops::Range<usize>) {
        (&self.tokenizer, self.tokenizer_run.clone())
    }
}

/// Tokenizer, learned positions and Transformer in one module: the teacher of
/// SALT and the student of MADJEPA.
#[derive(Debug, Clone)]
pub(crate) struct TokenEncoder {
    tokenizer: TokenLinear,
    pos: Id,
    body: Stack,
}

impl TokenEncoder {
    pub fn new(b: &mut Builder, name: &str, s: &Spec, layers: usize) -> Self {
        b.scoped(name, |b| TokenEncoder {
            tokenizer: TokenLinear::new(b, "tokenizer", s.n_tokens, s.token_dim(), s.d_model),
            pos: b.randn("pos", &[s.n_tokens, s.d_model], 0.02),
            body: Stack::new(
                b,
                "body",
                StackSize {
                    layers,
                    ..s.encoder()
                },
                s.encoder_norm,
            ),
        })
    }

    pub fn forward(&self, g: &Graph, x: Tensor<3>, ctx: Option<Pick>) -> Tensor<3> {
        let mut tokens = self.tokenizer.forward(g, x) + g.get::<2>(self.pos).unsqueeze();
        if let Some(ctx) = ctx {
            tokens = ctx.gather(g, tokens);
        }
        self.body.forward(g, tokens)
    }
}
