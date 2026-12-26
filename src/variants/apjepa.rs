//! AP-JEPA (arXiv:2612.24874): a per-patch encoder and no predictor network.
//!
//! Every coordinate of the embedding of a patch is predicted from the same
//! coordinate of the patch before it, `y'_j = r_j y_j`. During training the
//! coefficients are the regression coefficients of the batch, in closed form;
//! for the scores they are fitted once more on the training windows.

use super::next_latent::{all_but_first, all_but_last};
use super::{forward_split, Loss, Spec, Step, Version};
use crate::config::Result;
use crate::masks::MaskSet;
use crate::nn::layers::{Activation, Mlp};
use crate::nn::{to_vec, Builder, Graph, Id};
use crate::regs::{anisotropic_loss, pair_sigreg};
use crate::train::Trainer;
use burn::tensor::Tensor;

#[derive(Debug, Clone)]
pub(super) struct ApJepa {
    tokenizer: Mlp,
    /// The coefficients that the scores use.
    coef: Id,
    n_tokens: usize,
    slices: usize,
    reg_weight: f64,
    pair_weight: f64,
}

impl ApJepa {
    pub fn new(s: &Spec, b: &mut Builder) -> Self {
        let d = s.d_model;
        ApJepa {
            tokenizer: Mlp::new(b, "tokenizer", [s.token_dim(), d, d], Activation::Gelu),
            coef: b.buffer("coef", &[d], vec![0.0; d]),
            n_tokens: s.n_tokens,
            slices: s.sigreg_slices,
            reg_weight: s.params.num("reg_weight"),
            pair_weight: s.params.num("pair_weight"),
        }
    }

    /// The embeddings of all pairs of consecutive patches of a batch, (N, D)
    /// each, and those of all patches.
    fn pairs(&self, g: &Graph, x: Tensor<3>) -> (Tensor<2>, Tensor<2>, Tensor<3>) {
        let z = self.tokenizer.forward(g, x);
        let [b, t, d] = z.dims();
        let flat = |v: Tensor<3>| v.reshape([b * (t - 1), d]);
        (
            flat(all_but_last(z.clone())),
            flat(all_but_first(z.clone())),
            z,
        )
    }
}

impl Version for ApJepa {
    fn loss(&self, g: &Graph, x: Tensor<3>, step: &mut Step) -> Loss {
        let (y, y_next, _) = self.pairs(g, x);
        let d = y.dims()[1];
        // the mean over the coordinates; the paper prints their sum
        let pred = anisotropic_loss(y.clone(), y_next.clone()) * (1.0 / d as f64);
        let reg = pair_sigreg(g, y, y_next, self.pair_weight, self.slices, step.rng);
        Loss {
            total: pred.clone() + reg * self.reg_weight,
            pred,
        }
    }

    fn errors(&self, g: &Graph, x: Tensor<3>, _: &MaskSet) -> (Tensor<3>, Tensor<3>) {
        let [b, t, _] = x.dims();
        let (y, y_next, z) = self.pairs(g, x);
        let guess = y * g.get::<1>(self.coef).unsqueeze();
        let errors = (y_next - guess).square().mean_dim(1);
        (errors.reshape([b, 1, t - 1]), z)
    }

    fn fixed_masks(&self) -> Option<MaskSet> {
        Some(forward_split(1, self.n_tokens))
    }

    /// Fit the coefficients of the scores on the training windows.
    fn finish(&self, trainer: &mut Trainer, _: &MaskSet) -> Result<()> {
        let d = trainer.store.entries[self.coef.0].data.len();
        let (mut cross, mut square) = (vec![0.0f64; d], vec![0.0f64; d]);
        trainer.visit(&mut |g, x| {
            let (y, y_next, _) = self.pairs(g, x);
            let sums = |v: Tensor<2>| to_vec(v.sum_dim(0));
            let both = sums(y.clone() * y_next).into_iter().zip(sums(y.square()));
            for (j, (c, s)) in both.enumerate() {
                cross[j] += f64::from(c);
                square[j] += f64::from(s);
            }
        });
        let coef = cross.iter().zip(&square).map(|(c, s)| c / s.max(1e-12));
        trainer.store.entries[self.coef.0].data = coef.map(|v| v as f32).collect();
        Ok(())
    }
}
