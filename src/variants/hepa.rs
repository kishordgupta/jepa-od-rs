//! HEPA (arXiv:2605.11130): a causal summary and a horizon predict the embedding
//! of the next interval of patches.

use super::{forward_split, Loss, Spec, Step, Version};
use crate::masks::{Index, MaskSet, Pick};
use crate::nn::layers::{
    causal_mask, interleaved_positions, Activation, Embedding, Linear, Mlp, Stack,
};
use crate::nn::{Builder, Graph};
use crate::regs::{l1, sigreg};
use burn::tensor::{activation, Tensor};

#[derive(Debug, Clone)]
pub(super) struct Hepa {
    tokenizer: Linear,
    pos: Vec<f32>,
    encoder: Stack,
    pool: Linear,
    horizon: Embedding,
    predictor: Mlp,
    n_tokens: usize,
    d_model: usize,
    slices: usize,
    weight: f64,
    n_pairs: usize,
}

impl Hepa {
    pub fn new(s: &Spec, b: &mut Builder) -> Self {
        let d = s.d_model;
        Hepa {
            tokenizer: Linear::new(b, "tokenizer", s.token_dim(), d),
            pos: interleaved_positions(s.n_tokens, d),
            encoder: Stack::new(b, "encoder", s.encoder(), s.encoder_norm),
            pool: Linear::new(b, "pool", d, 1),
            horizon: Embedding::new(b, "horizon", s.n_tokens, d),
            predictor: Mlp::new(b, "predictor", [d, d, d], Activation::Gelu),
            n_tokens: s.n_tokens,
            d_model: d,
            slices: s.sigreg_slices,
            weight: s.params.num("sigreg_weight"),
            n_pairs: s.params.count("n_pairs"),
        }
    }

    fn embed(&self, g: &Graph, x: Tensor<3>) -> Tensor<3> {
        let t = x.dims()[1];
        let pos = self.pos[..t * self.d_model].to_vec();
        self.tokenizer.forward(g, x) + g.tensor(pos, [1, t, self.d_model])
    }

    /// Entry `t` of (B, T, D) summarises the patches up to `t`.
    fn summaries(&self, g: &Graph, x: Tensor<3>) -> Tensor<3> {
        let tokens = self.embed(g, x);
        self.encoder
            .masked(g, tokens, Some(causal_mask(g, self.n_tokens)))
    }

    /// Attention-pooled embeddings (N, D) of intervals (N, dt, token_dim).
    fn interval(&self, g: &Graph, x: Tensor<3>) -> Tensor<2> {
        let h = self.encoder.forward(g, self.embed(g, x));
        let w = activation::softmax(self.pool.forward(g, h.clone()), 1);
        (w * h).sum_dim(1).squeeze_dim(1)
    }

    fn predict(&self, g: &Graph, summary: Tensor<2>, dt: usize) -> Tensor<2> {
        self.predictor
            .forward2(g, summary + self.horizon.row(g, dt - 1))
    }
}

impl Version for Hepa {
    fn loss(&self, g: &Graph, x: Tensor<3>, step: &mut Step) -> Loss {
        let n = self.n_tokens;
        let h = self.summaries(g, x.clone());
        let (mut preds, mut targets) = (Vec::new(), Vec::new());
        for _ in 0..self.n_pairs {
            let t = step.rng.randint(1, n);
            let u = f64::from(step.rng.uniform());
            let longest = (n - t) as f64;
            let dt = (u * longest.ln())
                .exp()
                .round_ties_even()
                .clamp(1.0, longest) as usize;
            let summary = h.clone().narrow(1, t - 1, 1).squeeze_dim(1);
            preds.push(self.predict(g, summary, dt));
            targets.push(self.interval(g, x.clone().narrow(1, t, dt)));
        }
        let pred: Tensor<3> = Tensor::stack(preds, 0);
        let l_pred = l1(pred.clone(), Tensor::stack(targets, 0));
        let reg = sigreg(g, pred, self.slices, step.rng);
        Loss {
            total: l_pred.clone() * (1.0 - self.weight) + reg * self.weight,
            pred: l_pred,
        }
    }

    /// A patch gets the mean error of the intervals that contain it.
    fn errors(&self, g: &Graph, x: Tensor<3>, _: &MaskSet) -> (Tensor<3>, Tensor<3>) {
        let [b, t, _] = x.dims();
        let h = self.summaries(g, x.clone());
        let mut sum: Option<Tensor<2>> = None;
        let mut count = vec![0.0f32; t - 1];
        for dt in [1, 2, 4, 8, 16, 32].into_iter().filter(|dt| *dt < t) {
            let n = t - dt; // the intervals start at patch 1 ..= n
            let spans = Index::from_rows((1..=n).map(|s| (s..s + dt).collect()).collect());
            let target = self.interval(g, Pick::Shared(&spans).gather(g, x.clone()));
            let summary = h.clone().narrow(1, 0, n).reshape([b * n, self.d_model]);
            let err = (self.predict(g, summary, dt) - target)
                .abs()
                .mean_dim(1)
                .reshape([b, n]);
            let mut covers = vec![0.0f32; n * (t - 1)];
            for s in 0..n {
                for p in s..s + dt {
                    covers[s * (t - 1) + p] = 1.0;
                    count[p] += 1.0;
                }
            }
            let part = err.matmul(g.tensor(covers, [n, t - 1]));
            sum = Some(match sum {
                Some(v) => v + part,
                None => part,
            });
        }
        let sum = sum.expect("a window has at least two patches");
        let err = sum / g.tensor(count, [1, t - 1]);
        (err.reshape([b, 1, t - 1]), h)
    }

    fn fixed_masks(&self) -> Option<MaskSet> {
        Some(forward_split(1, self.n_tokens))
    }
}
