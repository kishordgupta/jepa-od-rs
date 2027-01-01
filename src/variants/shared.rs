//! Versions without a moving-average encoder: LeJEPA and its relatives, SALT and
//! STST-JEPA.

use super::core::{JepaNet, Predictor, PredictorNames, Target, TokenEncoder};
use super::{squared_errors, Ema, Loss, Params, Spec, Step, Version};
use crate::config::{invalid, Result, Schedule, Variant};
use crate::masks::{MaskSet, Pick};
use crate::nn::layers::{layer_norm, LayerNorm, Linear};
use crate::nn::{to_vec, Builder, Copied, Graph, Id};
use crate::regs::{
    axes_and_random_directions, covariance_loss, cw_mmd, l1, mse, predictive_isotropy, rdm_reg,
    sac_reg, sigreg, smooth_l1, variance_loss,
};
use crate::train::Trainer;
use burn::tensor::{activation, Tensor};

/// What keeps the embeddings of a [`SharedEncoder`] from collapsing.
#[derive(Debug, Clone)]
enum Regulariser {
    SigReg {
        weight: f64,
        slices: usize,
    },
    VicReg {
        var: f64,
        cov: f64,
    },
    /// Cramer-Wold MMD, with running estimates that standardise the targets.
    Kernel {
        weight: f64,
        prior: f64,
        mean: Id,
        var: Id,
    },
    /// Rectified generalised Gaussian.
    Rectified {
        weight: f64,
        p: f64,
        shift: f64,
        slices: usize,
    },
    /// The divergence of lambda-JEPA.
    Divergence {
        weight: f64,
        eps: f64,
    },
    /// Predictive isotropy: a test of the predictions, not of the embeddings,
    /// along the coordinate axes and fixed random directions.
    Isotropy {
        weight: f64,
        cov: f64,
        directions: Id,
    },
}

/// One encoder for context and targets; the targets get no gradient.
#[derive(Debug, Clone)]
pub(super) struct SharedEncoder {
    net: JepaNet,
    reg: Regulariser,
    recon_weight: f64,
}

impl SharedEncoder {
    pub fn new(variant: Variant, s: &Spec, b: &mut Builder) -> Result<Self> {
        let mode = if variant == Variant::LpJepa {
            Target::SharedRectified
        } else {
            Target::Shared
        };
        let net = JepaNet::new(s.into(), b, mode);
        let p = &s.params;
        let reg = match variant {
            Variant::VicReg => Regulariser::VicReg {
                var: p.num("var_weight"),
                cov: p.num("cov_weight"),
            },
            Variant::KerJepa => Regulariser::Kernel {
                weight: p.num("reg_weight"),
                prior: p.num("prior_scale"),
                mean: b.buffer("tgt_mean", &[s.d_model], vec![0.0; s.d_model]),
                var: b.buffer("tgt_var", &[1], vec![1.0]),
            },
            Variant::LpJepa => {
                let shape = p.num("p");
                if shape != 1.0 && shape != 2.0 {
                    return Err(invalid(format!(
                        "the constant p of lpjepa must be 1 or 2, got {shape}"
                    )));
                }
                Regulariser::Rectified {
                    weight: p.num("reg_weight"),
                    p: shape,
                    shift: p.num("mean_shift"),
                    slices: s.sigreg_slices,
                }
            }
            Variant::LambdaJepa => Regulariser::Divergence {
                weight: p.num("reg_weight"),
                eps: p.num("eps"),
            },
            Variant::PiReg => {
                // drawn once from the seed, not from the generator of the
                // weights: the untrained network is that of LeJEPA
                let d = s.d_model;
                let table = axes_and_random_directions(d, s.sigreg_slices, s.seed);
                Regulariser::Isotropy {
                    weight: p.num("reg_weight"),
                    cov: p.num("cov_weight"),
                    directions: b.buffer("directions", &[d + s.sigreg_slices, d], table),
                }
            }
            _ => Regulariser::SigReg {
                weight: s.sigreg_weight,
                slices: s.sigreg_slices,
            },
        };
        Ok(SharedEncoder {
            net,
            reg,
            recon_weight: s.recon_weight,
        })
    }

    /// Targets in the units in which they are compared with the predictions.
    fn scale_target(&self, g: &Graph, target: Tensor<3>) -> Tensor<3> {
        let Regulariser::Kernel { mean, var, .. } = &self.reg else {
            return target;
        };
        let mean = g.running(*mean);
        let std = g.running(*var)[0].max(1e-8).sqrt();
        let d = mean.len();
        (target - g.tensor(mean, [1, 1, d])) * (1.0 / std)
    }

    fn update_statistics(&self, g: &Graph, h_all: &Tensor<3>) {
        const RATE: f32 = 0.01;
        let Regulariser::Kernel { mean, var, .. } = &self.reg else {
            return;
        };
        let [b, t, d] = h_all.dims();
        let flat = h_all.clone().detach().reshape([b * t, d]);
        g.update_running(*mean, &to_vec(flat.clone().mean_dim(0)), RATE);
        g.update_running(*var, &to_vec(flat.var(0).mean()), RATE);
    }
}

impl Version for SharedEncoder {
    fn loss(&self, g: &Graph, x: Tensor<3>, step: &mut Step) -> Loss {
        let out = self.net.forward(g, x.clone(), step.masks());
        self.update_statistics(g, &out.h_all);
        let pred = mse(out.pred.clone(), self.scale_target(g, out.target).detach());
        let per_token = out.h_all.clone().swap_dims(0, 1); // a group per position
        let mut total = match &self.reg {
            Regulariser::SigReg { weight, slices } => {
                pred.clone() * (1.0 - weight) + sigreg(g, per_token, *slices, step.rng) * *weight
            }
            Regulariser::VicReg { var, cov } => {
                let z = per_token;
                pred.clone() + variance_loss(z.clone()) * *var + covariance_loss(z, true) * *cov
            }
            Regulariser::Kernel { weight, prior, .. } => {
                pred.clone() + cw_mmd(per_token, *prior) * *weight
            }
            Regulariser::Rectified {
                weight,
                p,
                shift,
                slices,
            } => pred.clone() + rdm_reg(g, per_token, *p, *shift, *slices, step.rng) * *weight,
            Regulariser::Divergence { weight, eps } => {
                let [b, t, d] = out.h_all.dims();
                pred.clone()
                    + sac_reg(g, out.h_all.clone().reshape([b * t, d]), *eps, step.rng) * *weight
            }
            Regulariser::Isotropy {
                weight,
                cov,
                directions,
            } => {
                // the predictions of all hidden patches of the batch as one sample
                let [rows, m, d] = out.pred.dims();
                let all = out.pred.clone().reshape([rows * m, d]);
                pred.clone() + predictive_isotropy(all, g.get(*directions), *cov) * *weight
            }
        };
        if let Some(rec) = self.net.reconstruction_loss(g, out.h_all, x) {
            total = total + rec * self.recon_weight;
        }
        Loss { total, pred }
    }

    fn errors(&self, g: &Graph, x: Tensor<3>, masks: &MaskSet) -> (Tensor<3>, Tensor<3>) {
        let b = x.dims()[0];
        let out = self.net.forward_all(g, x, masks);
        let target = self.scale_target(g, out.target);
        (squared_errors(out.pred, target, b), out.h_all)
    }
}

// ----------------------------------------------------------------------
// SALT
// ----------------------------------------------------------------------

/// A teacher trained by masked reconstruction and then frozen; the student
/// predicts its normalised embeddings of the hidden patches.
#[derive(Debug, Clone)]
pub(super) struct Salt {
    student: JepaNet,
    teacher: TokenEncoder,
    decoder: Predictor,
    teacher_run: std::ops::Range<usize>,
    teacher_share: f64,
}

impl Salt {
    pub fn new(s: &Spec, b: &mut Builder) -> Self {
        let student = JepaNet::new(s.into(), b, Target::Shared);
        let ((teacher, decoder), teacher_run) = b.tracked(|b| {
            let teacher = TokenEncoder::new(b, "teacher", s, s.n_layers);
            let names = PredictorNames {
                input: "dec_in",
                mask: "dec_mask",
                pos: "dec_pos",
                body: "decoder",
                out: "dec_out",
            };
            let dims = (s.d_model, s.token_dim());
            (
                teacher,
                Predictor::new(b, &names, s.n_tokens, dims, s.predictor()),
            )
        });
        Salt {
            student,
            teacher,
            decoder,
            teacher_run,
            teacher_share: s.params.num("teacher_share"),
        }
    }

    fn teacher_epochs(&self, epochs: usize) -> usize {
        if epochs == 0 {
            return 0;
        }
        ((epochs as f64 * self.teacher_share).round_ties_even() as usize).max(1)
    }

    fn teacher_embeddings(&self, g: &Graph, x: Tensor<3>) -> Tensor<3> {
        layer_norm(self.teacher.forward(g, x, None).detach())
    }
}

impl Version for Salt {
    fn loss(&self, g: &Graph, x: Tensor<3>, step: &mut Step) -> Loss {
        let b = x.dims()[0];
        let masks = step.masks();
        let (ctx, tgt) = (Pick::PerRow(&masks.ctx), Pick::PerRow(&masks.tgt));
        let h_ctx = self
            .student
            .encode_context(g, self.student.embed(g, x.clone()), ctx);
        let pred = self.student.predict(g, h_ctx, ctx, tgt, b);
        let target = tgt.gather(g, self.teacher_embeddings(g, x));
        Loss::only(l1(pred, target))
    }

    fn errors(&self, g: &Graph, x: Tensor<3>, masks: &MaskSet) -> (Tensor<3>, Tensor<3>) {
        let b = x.dims()[0];
        let (ctx, tgt) = (Pick::Shared(&masks.ctx), Pick::Shared(&masks.tgt));
        let tokens = self.student.embed(g, x.clone());
        let target = tgt.gather(g, self.teacher_embeddings(g, x));
        let h_ctx = self.student.encode_context(g, tokens.clone(), ctx);
        let pred = self.student.predict(g, h_ctx, ctx, tgt, b);
        (
            squared_errors(pred, target, b),
            self.student.encode(g, tokens),
        )
    }

    fn main_epochs(&self, epochs: usize) -> usize {
        if epochs == 0 {
            return 0;
        }
        epochs.saturating_sub(self.teacher_epochs(epochs)).max(1)
    }

    fn prepare(&self, t: &mut Trainer) -> Result<()> {
        let epochs = self.teacher_epochs(t.options.epochs);
        let run = self.teacher_run.clone();
        t.run(
            "teacher",
            epochs,
            true,
            &|i| run.contains(&i),
            None,
            &mut |g, x, step| {
                let b = x.dims()[0];
                let masks = step.masks();
                let (ctx, tgt) = (Pick::PerRow(&masks.ctx), Pick::PerRow(&masks.tgt));
                let h = self.teacher.forward(g, x.clone(), Some(ctx));
                let rec = self.decoder.forward(g, h, ctx, tgt, b);
                Loss::only(mse(rec, tgt.gather(g, x)))
            },
        )?;
        for e in &mut t.store.entries[self.teacher_run.clone()] {
            e.trainable = false;
        }
        Ok(())
    }
}

// ----------------------------------------------------------------------
// STST-JEPA
// ----------------------------------------------------------------------

/// The hidden patches are predicted in the output space of a moving average of
/// the tokenizer, and their values are rebuilt from the predictions.
#[derive(Debug, Clone)]
pub(super) struct StstJepa {
    net: JepaNet,
    copy: Copied,
    proj_norm: LayerNorm,
    proj: [Linear; 2],
    rec_norm: LayerNorm,
    rec: [Linear; 2],
    rec_weight: f64,
}

/// `nn.Sequential(LayerNorm(d), Linear(d, h), GELU, Linear(h, out))`.
fn norm_mlp(b: &mut Builder, name: &str, dims: [usize; 3]) -> (LayerNorm, [Linear; 2]) {
    b.scoped(name, |b| {
        let norm = LayerNorm::new(b, "0", dims[0]);
        let first = Linear::new(b, "1", dims[0], dims[1]);
        (norm, [first, Linear::new(b, "3", dims[1], dims[2])])
    })
}

impl StstJepa {
    pub fn new(s: &Spec, b: &mut Builder) -> Self {
        let net = JepaNet::new(s.into(), b, Target::Shared);
        let copy = b.frozen_copy(net.tokenizer().1, "tokenizer", "target_tokenizer");
        let d = s.d_model;
        let (proj_norm, proj) = norm_mlp(b, "proj", [d, d, d]);
        let (rec_norm, rec) = norm_mlp(b, "rec_head", [d, 2 * d, s.token_dim()]);
        StstJepa {
            net,
            copy,
            proj_norm,
            proj,
            rec_norm,
            rec,
            rec_weight: s.params.num("rec_weight"),
        }
    }

    fn head(g: &Graph, norm: &LayerNorm, lin: &[Linear; 2], x: Tensor<3>) -> Tensor<3> {
        let h = activation::gelu(lin[0].forward(g, norm.forward(g, x)));
        lin[1].forward(g, h)
    }

    /// Projected predictions, the targets, and the online tokens.
    fn passes(
        &self,
        g: &Graph,
        x: Tensor<3>,
        ctx: Pick,
        tgt: Pick,
    ) -> (Tensor<3>, Tensor<3>, Tensor<3>) {
        let b = x.dims()[0];
        let tokens = self.net.embed(g, x.clone());
        let h_ctx = self.net.encode_context(g, tokens.clone(), ctx);
        let pred = self.net.predict(g, h_ctx, ctx, tgt, b);
        let pred = Self::head(g, &self.proj_norm, &self.proj, pred);
        let target = self.net.tokenizer().0.forward(&g.copy(self.copy), x);
        (pred, tgt.gather(g, target), tokens)
    }
}

impl Version for StstJepa {
    fn loss(&self, g: &Graph, x: Tensor<3>, step: &mut Step) -> Loss {
        let masks = step.masks();
        let tgt = Pick::PerRow(&masks.tgt);
        let (pred, target, _) = self.passes(g, x.clone(), Pick::PerRow(&masks.ctx), tgt);
        let rec = Self::head(g, &self.rec_norm, &self.rec, pred.clone());
        let l_pred = mse(pred, target);
        let l_rec = smooth_l1(rec, tgt.gather(g, x));
        Loss {
            total: l_pred.clone() + l_rec * self.rec_weight,
            pred: l_pred,
        }
    }

    fn errors(&self, g: &Graph, x: Tensor<3>, masks: &MaskSet) -> (Tensor<3>, Tensor<3>) {
        let b = x.dims()[0];
        let (ctx, tgt) = (Pick::Shared(&masks.ctx), Pick::Shared(&masks.tgt));
        let (pred, target, tokens) = self.passes(g, x, ctx, tgt);
        (squared_errors(pred, target, b), self.net.encode(g, tokens))
    }

    fn ema(&self) -> Option<Ema> {
        Some(Ema {
            pairs: vec![self.copy.pair(self.net.tokenizer().1)],
            schedule: Schedule::Linear,
            end: 0.9999,
        })
    }
}

/// Number `name` of `p` as a share of a training run, for the ramps of the
/// auxiliary losses.
pub(super) fn ramp(p: &Params, frac: f64) -> f64 {
    let warmup = p.num("warmup");
    if warmup <= 0.0 {
        1.0
    } else {
        (frac / warmup).min(1.0)
    }
}
