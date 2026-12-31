//! The layers of the networks, with PyTorch's initialisation and names.

use super::{Builder, Copied, Graph, Id, Role};
use burn::tensor::{activation, module, Tensor};

pub(crate) const NORM_EPS: f64 = 1e-5;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Activation {
    Gelu,
    Relu,
    Silu,
    Tanh,
}

impl Activation {
    pub fn apply<const D: usize>(self, x: Tensor<D>) -> Tensor<D> {
        match self {
            Activation::Gelu => activation::gelu(x),
            Activation::Relu => activation::relu(x),
            Activation::Silu => activation::silu(x),
            Activation::Tanh => activation::tanh(x),
        }
    }
}

/// `nn.Linear`.
#[derive(Debug, Clone)]
pub(crate) struct Linear {
    pub weight: Id,
    pub bias: Id,
    pub out_dim: usize,
}

impl Linear {
    pub fn new(b: &mut Builder, name: &str, in_dim: usize, out_dim: usize) -> Self {
        let bound = 1.0 / (in_dim as f64).sqrt();
        b.scoped(name, |b| {
            let w = b.rng.uniform_range(in_dim * out_dim, -bound, bound);
            let weight = b.add("weight", &[out_dim, in_dim], w, Role::LinearWeight);
            let v = b.rng.uniform_range(out_dim, -bound, bound);
            let bias = b.add("bias", &[out_dim], v, Role::LinearBias);
            Linear {
                weight,
                bias,
                out_dim,
            }
        })
    }

    pub fn forward2(&self, g: &Graph, x: Tensor<2>) -> Tensor<2> {
        x.matmul(g.get::<2>(self.weight).transpose()) + g.get::<1>(self.bias).unsqueeze()
    }

    pub fn forward(&self, g: &Graph, x: Tensor<3>) -> Tensor<3> {
        let [b, t, d] = x.dims();
        self.forward2(g, x.reshape([b * t, d]))
            .reshape([b, t, self.out_dim])
    }
}

/// Two linear layers with an activation between them: `nn.Sequential(Linear,
/// act, Linear)`, named `0` and `2`.
#[derive(Debug, Clone)]
pub(crate) struct Mlp {
    first: Linear,
    second: Linear,
    act: Activation,
}

impl Mlp {
    pub fn new(b: &mut Builder, name: &str, dims: [usize; 3], act: Activation) -> Self {
        b.scoped(name, |b| Mlp {
            first: Linear::new(b, "0", dims[0], dims[1]),
            second: Linear::new(b, "2", dims[1], dims[2]),
            act,
        })
    }

    pub fn forward2(&self, g: &Graph, x: Tensor<2>) -> Tensor<2> {
        self.second
            .forward2(g, self.act.apply(self.first.forward2(g, x)))
    }

    pub fn forward(&self, g: &Graph, x: Tensor<3>) -> Tensor<3> {
        let [b, t, d] = x.dims();
        self.forward2(g, x.reshape([b * t, d]))
            .reshape([b, t, self.second.out_dim])
    }

    /// The input of the second linear layer: the first one and the activation.
    pub fn hidden(&self, g: &Graph, x: Tensor<3>) -> Tensor<3> {
        self.act.apply(self.first.forward(g, x))
    }
}

/// `nn.LayerNorm` over the last dimension.
#[derive(Debug, Clone)]
pub(crate) struct LayerNorm {
    weight: Id,
    bias: Id,
}

impl LayerNorm {
    pub fn new(b: &mut Builder, name: &str, dim: usize) -> Self {
        b.scoped(name, |b| LayerNorm {
            weight: b.constant("weight", &[dim], 1.0),
            bias: b.constant("bias", &[dim], 0.0),
        })
    }

    pub fn forward<const D: usize>(&self, g: &Graph, x: Tensor<D>) -> Tensor<D> {
        module::layer_norm(x, g.get(self.weight), Some(g.get(self.bias)), NORM_EPS)
    }
}

/// `F.layer_norm` over the last dimension, without parameters.
pub(crate) fn layer_norm<const D: usize>(x: Tensor<D>) -> Tensor<D> {
    let ones = Tensor::<1>::ones([x.dims()[D - 1]], &x.device());
    module::layer_norm(x, ones, None, NORM_EPS)
}

/// `nn.BatchNorm1d` on `(N, C)`.
#[derive(Debug, Clone)]
pub(crate) struct BatchNorm {
    affine: Option<(Id, Id)>,
    mean: Id,
    var: Id,
}

impl BatchNorm {
    const MOMENTUM: f32 = 0.1;

    pub fn new(b: &mut Builder, name: &str, dim: usize, affine: bool) -> Self {
        b.scoped(name, |b| BatchNorm {
            affine: affine.then(|| {
                (
                    b.constant("weight", &[dim], 1.0),
                    b.constant("bias", &[dim], 0.0),
                )
            }),
            mean: b.buffer("running_mean", &[dim], vec![0.0; dim]),
            var: b.buffer("running_var", &[dim], vec![1.0; dim]),
        })
    }

    pub fn forward(&self, g: &Graph, x: Tensor<2>) -> Tensor<2> {
        let [n, c] = x.dims();
        let (weight, bias) = match self.affine {
            Some((w, b)) => (g.get(w), g.get(b)),
            None => (
                Tensor::ones([c], g.device()),
                Tensor::zeros([c], g.device()),
            ),
        };
        if g.train.is_none() {
            let (mean, var) = (g.get(self.mean), g.get(self.var));
            return module::batch_norm(x, weight, bias, mean, var, NORM_EPS);
        }
        let out = module::batch_norm_train(x, weight, bias, NORM_EPS);
        let unbiased = n as f32 / (n as f32 - 1.0).max(1.0);
        g.update_running(self.mean, &super::to_vec(out.mean), Self::MOMENTUM);
        g.update_running(
            self.var,
            &super::to_vec(out.variance * unbiased),
            Self::MOMENTUM,
        );
        out.output
    }
}

/// `F.dropout` in training: the kept entries are drawn in the memory order of
/// the tensor.
pub(crate) fn dropout<const D: usize>(g: &Graph, x: Tensor<D>, p: f64) -> Tensor<D> {
    let Some(train) = g.train.filter(|_| p > 0.0) else {
        return x;
    };
    let shape = x.dims();
    let n = shape.iter().product();
    let kept = (1.0 / (1.0 - p)) as f32;
    let mask = train.dropout.borrow_mut().bernoulli(n, 1.0 - p, kept);
    x * g.tensor(mask, shape)
}

/// `nn.MultiheadAttention` with equal query, key and value widths.
#[derive(Debug, Clone)]
pub(crate) struct Attention {
    in_weight: Id,
    in_bias: Id,
    out: Linear,
    heads: usize,
    dropout: f64,
}

impl Attention {
    pub fn new(b: &mut Builder, name: &str, dim: usize, heads: usize, dropout: f64) -> Self {
        b.scoped(name, |b| {
            // PyTorch creates the output layer before it draws the input
            // weights, then sets the output bias to zero
            let in_weight = b.add(
                "in_proj_weight",
                &[3 * dim, dim],
                vec![0.0; 3 * dim * dim],
                Role::Param,
            );
            let in_bias = b.constant("in_proj_bias", &[3 * dim], 0.0);
            let out = Linear::new(b, "out_proj", dim, dim);
            let bound = (6.0 / (4 * dim) as f64).sqrt();
            let w = b.rng.uniform_range(3 * dim * dim, -bound, bound);
            b.store.entries[in_weight.0].data = w;
            b.store.entries[out.bias.0].data.fill(0.0);
            Attention {
                in_weight,
                in_bias,
                out,
                heads,
                dropout,
            }
        })
    }

    fn split_heads(&self, x: Tensor<2>, b: usize, t: usize) -> Tensor<4> {
        let d = x.dims()[1];
        x.reshape([b, t, self.heads, d / self.heads])
            .swap_dims(1, 2)
    }

    /// Self-attention; `mask` (T, T) is added to the attention scores.
    pub fn forward(&self, g: &Graph, x: Tensor<3>, mask: Option<Tensor<2>>) -> Tensor<3> {
        let [b, t, d] = x.dims();
        let qkv = x
            .reshape([b * t, d])
            .matmul(g.get::<2>(self.in_weight).transpose())
            + g.get::<1>(self.in_bias).unsqueeze();
        let part = |i: usize| self.split_heads(qkv.clone().narrow(1, i * d, d), b, t);
        self.attend(g, part(0), part(1), part(2), mask)
    }

    /// Attention of `query` (B, S, D) to `memory` (B, T, D).
    pub fn cross(&self, g: &Graph, query: Tensor<3>, memory: Tensor<3>) -> Tensor<3> {
        let [b, s, d] = query.dims();
        let t = memory.dims()[1];
        let w = g.get::<2>(self.in_weight);
        let bias = g.get::<1>(self.in_bias);
        let project = |x: Tensor<3>, i: usize, t: usize| {
            let y = x
                .reshape([b * t, d])
                .matmul(w.clone().narrow(0, i * d, d).transpose())
                + bias.clone().narrow(0, i * d, d).unsqueeze();
            self.split_heads(y, b, t)
        };
        let q = project(query, 0, s);
        let k = project(memory.clone(), 1, t);
        let v = project(memory, 2, t);
        self.attend(g, q, k, v, None)
    }

    fn attend(
        &self,
        g: &Graph,
        q: Tensor<4>,
        k: Tensor<4>,
        v: Tensor<4>,
        mask: Option<Tensor<2>>,
    ) -> Tensor<3> {
        let [b, h, s, dh] = q.dims();
        let mut scores = q.matmul(k.swap_dims(2, 3)) * (1.0 / (dh as f32).sqrt());
        if let Some(m) = mask {
            scores = scores + m.unsqueeze();
        }
        let probs = dropout(g, activation::softmax(scores, 3), self.dropout);
        let y = probs.matmul(v).swap_dims(1, 2).reshape([b * s, h * dh]);
        self.out.forward2(g, y).reshape([b, s, h * dh])
    }
}

/// Sizes of a Transformer.
#[derive(Debug, Clone, Copy)]
pub(crate) struct StackSize {
    pub dim: usize,
    pub heads: usize,
    pub layers: usize,
    pub feedforward: usize,
    pub dropout: f64,
}

impl StackSize {
    /// Sizes of the predictor that goes with an encoder: half its width.
    pub fn narrow_predictor(&self, layers: usize) -> StackSize {
        let dim = (self.dim / 2).max(16);
        StackSize {
            dim,
            heads: self.heads.min(dim / 16).max(1),
            layers,
            feedforward: 2 * dim,
            dropout: self.dropout,
        }
    }
}

/// `nn.TransformerEncoderLayer`.
#[derive(Debug, Clone)]
pub(crate) struct EncoderLayer {
    attn: Attention,
    linear1: Linear,
    linear2: Linear,
    norm1: LayerNorm,
    norm2: LayerNorm,
    act: Activation,
    norm_first: bool,
    dropout: f64,
}

impl EncoderLayer {
    fn new(b: &mut Builder, size: StackSize, act: Activation, norm_first: bool) -> Self {
        EncoderLayer {
            attn: Attention::new(b, "self_attn", size.dim, size.heads, size.dropout),
            linear1: Linear::new(b, "linear1", size.dim, size.feedforward),
            linear2: Linear::new(b, "linear2", size.feedforward, size.dim),
            norm1: LayerNorm::new(b, "norm1", size.dim),
            norm2: LayerNorm::new(b, "norm2", size.dim),
            act,
            norm_first,
            dropout: size.dropout,
        }
    }

    fn self_attention(&self, g: &Graph, x: Tensor<3>, mask: Option<Tensor<2>>) -> Tensor<3> {
        let y = self.attn.forward(g, x, mask);
        if g.train.is_none() || self.dropout == 0.0 {
            return y;
        }
        // PyTorch holds this tensor time-major
        dropout(g, y.swap_dims(0, 1), self.dropout).swap_dims(0, 1)
    }

    fn feed_forward(&self, g: &Graph, x: Tensor<3>) -> Tensor<3> {
        let h = dropout(g, self.act.apply(self.linear1.forward(g, x)), self.dropout);
        dropout(g, self.linear2.forward(g, h), self.dropout)
    }

    pub fn forward(&self, g: &Graph, x: Tensor<3>, mask: Option<Tensor<2>>) -> Tensor<3> {
        if self.norm_first {
            let x = x.clone() + self.self_attention(g, self.norm1.forward(g, x), mask);
            x.clone() + self.feed_forward(g, self.norm2.forward(g, x))
        } else {
            let x = self
                .norm1
                .forward(g, x.clone() + self.self_attention(g, x, mask));
            self.norm2.forward(g, x.clone() + self.feed_forward(g, x))
        }
    }
}

/// `nn.TransformerEncoder`: copies of one layer, which start with the same
/// weights as in PyTorch.
#[derive(Debug, Clone)]
pub(crate) struct Layers {
    layer: EncoderLayer,
    copies: Vec<Option<Copied>>,
}

impl Layers {
    pub fn new(
        b: &mut Builder,
        name: &str,
        size: StackSize,
        act: Activation,
        norm_first: bool,
    ) -> Self {
        b.scoped(name, |b| {
            b.scoped("layers", |b| {
                let (layer, run) =
                    b.tracked(|b| b.scoped("0", |b| EncoderLayer::new(b, size, act, norm_first)));
                let copies = (0..size.layers)
                    .map(|i| (i > 0).then(|| b.trained_copy(run.clone(), "0", &i.to_string())))
                    .collect();
                Layers { layer, copies }
            })
        })
    }

    pub fn len(&self) -> usize {
        self.copies.len()
    }

    /// Output of layer `i` for the input `x`.
    pub fn layer(&self, g: &Graph, i: usize, x: Tensor<3>, mask: Option<Tensor<2>>) -> Tensor<3> {
        match self.copies[i] {
            None => self.layer.forward(g, x, mask),
            Some(c) => self.layer.forward(&g.copy(c), x, mask),
        }
    }

    pub fn forward(&self, g: &Graph, x: Tensor<3>, mask: Option<Tensor<2>>) -> Tensor<3> {
        (0..self.len()).fold(x, |x, i| self.layer(g, i, x, mask.clone()))
    }
}

/// The package's `TransformerStack`: a pre-norm GELU Transformer with an
/// optional final layer normalisation.
///
/// Encoders have no final normalisation: the residual stream keeps the
/// magnitude of extreme inputs, so an out-of-range token maps to an
/// out-of-range embedding instead of a direction that is easy to predict.
#[derive(Debug, Clone)]
pub(crate) struct Stack {
    pub layers: Layers,
    norm: Option<LayerNorm>,
}

impl Stack {
    pub fn new(b: &mut Builder, name: &str, size: StackSize, final_norm: bool) -> Self {
        b.scoped(name, |b| Stack {
            layers: Layers::new(b, "layers", size, Activation::Gelu, true),
            norm: final_norm.then(|| LayerNorm::new(b, "norm", size.dim)),
        })
    }

    pub fn forward(&self, g: &Graph, x: Tensor<3>) -> Tensor<3> {
        self.masked(g, x, None)
    }

    pub fn masked(&self, g: &Graph, x: Tensor<3>, mask: Option<Tensor<2>>) -> Tensor<3> {
        self.normalise(g, self.layers.forward(g, x, mask))
    }

    /// The final normalisation, the identity if there is none.
    pub fn normalise(&self, g: &Graph, x: Tensor<3>) -> Tensor<3> {
        match &self.norm {
            Some(n) => n.forward(g, x),
            None => x,
        }
    }
}

/// The package's `Tokenizer`: an affine map of its own for every token.
#[derive(Debug, Clone)]
pub(crate) struct TokenLinear {
    weight: Id,
    bias: Id,
}

impl TokenLinear {
    pub fn new(
        b: &mut Builder,
        name: &str,
        n_tokens: usize,
        in_dim: usize,
        out_dim: usize,
    ) -> Self {
        b.scoped(name, |b| TokenLinear {
            weight: {
                let data = b.rng.randn(n_tokens * in_dim * out_dim);
                let scale = (in_dim as f32).sqrt();
                let data = data.into_iter().map(|v| v / scale).collect();
                b.add("weight", &[n_tokens, in_dim, out_dim], data, Role::Param)
            },
            bias: b.constant("bias", &[n_tokens, out_dim], 0.0),
        })
    }

    /// (B, T, in_dim) -> (B, T, out_dim).
    pub fn forward(&self, g: &Graph, x: Tensor<3>) -> Tensor<3> {
        x.swap_dims(0, 1)
            .matmul(g.get::<3>(self.weight))
            .swap_dims(0, 1)
            + g.get::<2>(self.bias).unsqueeze()
    }
}

/// `nn.Embedding`.
#[derive(Debug, Clone)]
pub(crate) struct Embedding {
    weight: Id,
}

impl Embedding {
    pub fn new(b: &mut Builder, name: &str, n: usize, dim: usize) -> Self {
        b.scoped(name, |b| Embedding {
            weight: b.randn("weight", &[n, dim], 1.0),
        })
    }

    /// Row `i` as (1, dim).
    pub fn row(&self, g: &Graph, i: usize) -> Tensor<2> {
        g.get::<2>(self.weight).narrow(0, i, 1)
    }
}

/// Additive attention mask (T, T) that hides later positions.
pub(crate) fn causal_mask(g: &Graph, t: usize) -> Tensor<2> {
    additive_mask(g, t, |row, col| col <= row)
}

/// Additive attention mask from the pairs (query, key) that may see each other.
pub(crate) fn additive_mask(
    g: &Graph,
    t: usize,
    allowed: impl Fn(usize, usize) -> bool,
) -> Tensor<2> {
    // large enough for a probability of exactly zero in f32, and finite, so
    // that no NaN can appear
    const HIDDEN: f32 = -1e9;
    let data = (0..t * t)
        .map(|i| if allowed(i / t, i % t) { 0.0 } else { HIDDEN })
        .collect();
    g.tensor(data, [t, t])
}

/// Sinusoidal table (n, dim): sines in the first half of the columns, cosines
/// in the second.
pub(crate) fn sincos_positions(n: usize, dim: usize, base: f64) -> Vec<f32> {
    let half = dim.div_ceil(2);
    let freq: Vec<f32> = (0..half)
        .map(|i| (i as f32 * (-base.ln() / half as f64) as f32).exp())
        .collect();
    let mut out = Vec::with_capacity(n * dim);
    for pos in 0..n {
        let row = freq.iter().map(|f| (pos as f32 * f).sin());
        let row = row.chain(freq.iter().map(|f| (pos as f32 * f).cos()));
        out.extend(row.take(dim));
    }
    out
}

/// Sinusoidal table (n, dim) with sines in the even and cosines in the odd
/// columns.
pub(crate) fn interleaved_positions(n: usize, dim: usize) -> Vec<f32> {
    let mut out = vec![0.0; n * dim];
    for pos in 0..n {
        for i in (0..dim).step_by(2) {
            let div = (i as f32 * (-(10_000f64.ln()) / dim as f64) as f32).exp();
            let angle = pos as f32 * div;
            out[pos * dim + i] = angle.sin();
            if i + 1 < dim {
                out[pos * dim + i + 1] = angle.cos();
            }
        }
    }
    out
}
