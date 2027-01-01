//! Versions that predict the embedding of the next patch from the patches before
//! it, without masks: LeNEPA, LeWorldModel and what builds on it.

use super::frames;
use super::{forward_split, squared_errors, Loss, Params, Spec, Step, Version};
use crate::config::{invalid, Result};
use crate::linalg;
use crate::masks::{Index, MaskSet, Pick};
use crate::nn::layers::{causal_mask, Activation, BatchNorm, LayerNorm, Linear, Mlp, Stack};
use crate::nn::optim::host_gradients;
use crate::nn::{cpu, scalar, to_vec, Builder, Graph, Id, Store};
use crate::regs::{self, bce_logits, log_cosh, mse, sigreg, Supply};
use crate::rng::TorchRng;
use crate::train::Tokens;
use burn::tensor::Tensor;
use std::sync::OnceLock;

/// Positions and the causal Transformer.
#[derive(Debug, Clone)]
pub(super) struct Backbone {
    pos: Id,
    body: Stack,
}

impl Backbone {
    pub(super) fn new(b: &mut Builder, s: &Spec) -> Self {
        Backbone {
            pos: b.randn("pos", &[s.n_tokens, s.d_model], 0.02),
            body: Stack::new(b, "backbone", s.encoder(), s.encoder_norm),
        }
    }

    pub(super) fn forward(&self, g: &Graph, z: Tensor<3>) -> Tensor<3> {
        let t = z.dims()[1];
        let z = z + g.get::<2>(self.pos).unsqueeze();
        self.body.masked(g, z, Some(causal_mask(g, t)))
    }
}

/// `nn.Sequential(Linear, BatchNorm1d, act, Linear)`.
#[derive(Debug, Clone)]
struct Projector {
    first: Linear,
    norm: BatchNorm,
    act: Activation,
    second: Linear,
}

impl Projector {
    fn new(b: &mut Builder, dims: [usize; 3], act: Activation) -> Self {
        b.scoped("projector", |b| Projector {
            first: Linear::new(b, "0", dims[0], dims[1]),
            norm: BatchNorm::new(b, "1", dims[1], true),
            act,
            second: Linear::new(b, "3", dims[1], dims[2]),
        })
    }

    fn forward(&self, g: &Graph, h: Tensor<3>) -> Tensor<3> {
        let [b, t, d] = h.dims();
        let y = self
            .norm
            .forward(g, self.first.forward2(g, h.reshape([b * t, d])));
        self.second
            .forward2(g, self.act.apply(y))
            .reshape([b, t, self.second.out_dim])
    }
}

pub(super) fn all_but_last(x: Tensor<3>) -> Tensor<3> {
    let t = x.dims()[1];
    x.narrow(1, 0, t - 1)
}

pub(super) fn all_but_first(x: Tensor<3>) -> Tensor<3> {
    let t = x.dims()[1];
    x.narrow(1, 1, t - 1)
}

/// LeNEPA: the Transformer output at a patch predicts the linear embedding of
/// the next one in the space of a shared projector.
#[derive(Debug, Clone)]
pub(super) struct LeNepa {
    tokenizer: Linear,
    projector: Projector,
    backbone: Backbone,
    n_tokens: usize,
    weight: f64,
    slices: usize,
}

impl LeNepa {
    const PROJECTION: usize = 64;

    pub fn new(s: &Spec, b: &mut Builder) -> Self {
        let d = s.d_model;
        LeNepa {
            tokenizer: Linear::new(b, "tokenizer", s.token_dim(), d),
            projector: Projector::new(b, [d, 2 * d, Self::PROJECTION], Activation::Relu),
            backbone: Backbone::new(b, s),
            n_tokens: s.n_tokens,
            weight: s.params.num("sigreg_weight"),
            slices: s.sigreg_slices,
        }
    }

    /// Projected input and output of the Transformer, and the output itself.
    fn forward(&self, g: &Graph, x: Tensor<3>) -> [Tensor<3>; 3] {
        let z = self.tokenizer.forward(g, x);
        let y = self.backbone.forward(g, z.clone());
        let u_in = self.projector.forward(g, z);
        [u_in, self.projector.forward(g, y.clone()), y]
    }
}

impl Version for LeNepa {
    fn loss(&self, g: &Graph, x: Tensor<3>, step: &mut Step) -> Loss {
        let [u_in, u_out, _] = self.forward(g, x);
        let diff = all_but_last(u_out.clone()) - all_but_first(u_in.clone());
        let [b, t, _] = diff.dims();
        let pred = diff.square().sum() * (1.0 / (b * t) as f64);
        // every window is a group: SIGReg over its own patches
        let reg = sigreg(g, u_in, self.slices, step.rng) + sigreg(g, u_out, self.slices, step.rng);
        Loss {
            total: pred.clone() + reg * (0.5 * self.weight),
            pred,
        }
    }

    fn errors(&self, g: &Graph, x: Tensor<3>, _: &MaskSet) -> (Tensor<3>, Tensor<3>) {
        let b = x.dims()[0];
        let [u_in, u_out, y] = self.forward(g, x);
        (
            squared_errors(all_but_last(u_out), all_but_first(u_in), b),
            y,
        )
    }

    fn fixed_masks(&self) -> Option<MaskSet> {
        Some(forward_split(1, self.n_tokens))
    }
}

// ----------------------------------------------------------------------

/// The versions on the network of LeWorldModel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Kind {
    LeWm,
    LogCosh,
    Straight,
    SubJepa,
    Motion,
    Lind,
    SvReg,
    Sadl,
    TdCare,
    Intact,
    Ada,
    ReWm,
    MigReg,
    Atlas,
}

/// A three-layer MLP with one logit: `nn.Sequential(Linear, GELU, Linear, GELU,
/// Linear)`.
#[derive(Debug, Clone)]
struct Classifier([Linear; 3]);

impl Classifier {
    fn new(b: &mut Builder, name: &str, in_dim: usize, width: usize) -> Self {
        b.scoped(name, |b| {
            Classifier([
                Linear::new(b, "0", in_dim, width),
                Linear::new(b, "2", width, width),
                Linear::new(b, "4", width, 1),
            ])
        })
    }

    fn forward(&self, g: &Graph, x: Tensor<3>) -> Tensor<3> {
        let [first, second, last] = &self.0;
        let h = Activation::Gelu.apply(first.forward(g, x));
        last.forward(g, Activation::Gelu.apply(second.forward(g, h)))
    }
}

/// The intent-to-action operator of INTACT: from the embedding of a patch, an
/// intent (a move in latent space) and the previous action to a diagonal
/// Gaussian law of the action.
#[derive(Debug, Clone)]
struct Operator {
    embed: Linear,
    layers: [Linear; 3],
    norms: [LayerNorm; 2],
    token_dim: usize,
}

/// The largest number whose square is a finite `f32`: the score of a patch at
/// which the operator overflows, so that it can still be standardised.
const OVERFLOW_SCORE: f32 = 1.844_674_3e19;

impl Operator {
    fn new(b: &mut Builder, d: usize, width: usize, token_dim: usize) -> Self {
        let embed = Linear::new(b, "action_embedding", token_dim, d);
        b.scoped("operator", |b| {
            let first = Linear::new(b, "0", 4 * d, width);
            let norm1 = LayerNorm::new(b, "1", width);
            let second = Linear::new(b, "3", width, width);
            let norm2 = LayerNorm::new(b, "4", width);
            let last = Linear::new(b, "6", width, 2 * token_dim);
            Operator {
                embed,
                layers: [first, second, last],
                norms: [norm1, norm2],
                token_dim,
            }
        })
    }

    /// The actions of windows (B, T, token_dim): the change from every patch to
    /// the next, (B, T-1, token_dim), and for each the change before it, zero
    /// for the first patch.
    fn changes(x: Tensor<3>) -> (Tensor<3>, Tensor<3>) {
        let action = all_but_first(x.clone()) - all_but_last(x);
        let [b, t, d] = action.dims();
        let mut previous = vec![Tensor::zeros([b, 1, d], &action.device())];
        if t > 1 {
            previous.push(all_but_last(action.clone()));
        }
        (action, Tensor::cat(previous, 1))
    }

    /// Negative log-likelihood of `action` (B, T-1, token_dim), averaged over
    /// the values of a patch: (B, T-1, 1).
    fn nll(
        &self,
        g: &Graph,
        z: Tensor<3>,
        intent: Tensor<3>,
        previous: Tensor<3>,
        action: Tensor<3>,
    ) -> Tensor<3> {
        let [first, second, last] = &self.layers;
        let product = z.clone() * intent.clone();
        let input = Tensor::cat(vec![z, intent, product, self.embed.forward(g, previous)], 2);
        let h = Activation::Gelu.apply(self.norms[0].forward(g, first.forward(g, input)));
        let h = Activation::Gelu.apply(self.norms[1].forward(g, second.forward(g, h)));
        let u = last.forward(g, h);
        let mean = u.clone().narrow(2, 0, self.token_dim);
        let log_std = u.narrow(2, self.token_dim, self.token_dim).clamp(-5.0, 2.0);
        let scaled = (action - mean) / log_std.clone().exp();
        let half_log_2pi = 0.5 * (2.0 * std::f64::consts::PI).ln();
        (scaled.square() * 0.5 + log_std + half_log_2pi).mean_dim(2)
    }
}

/// A whole number of at least `min` among the constants of a version.
pub(super) fn whole(p: &Params, name: &str, min: usize) -> Result<usize> {
    let v = p.num(name);
    if v.is_finite() && v >= min as f64 {
        Ok(v as usize)
    } else {
        Err(invalid(format!(
            "the constant {name:?} must be at least {min}, got {v}"
        )))
    }
}

fn not_negative(p: &Params, name: &str) -> Result<f64> {
    let v = p.num(name);
    if v.is_finite() && v >= 0.0 {
        Ok(v)
    } else {
        Err(invalid(format!(
            "the constant {name:?} must not be negative, got {v}"
        )))
    }
}

/// For every patch of `n` windows of `t` patches, a patch of the same window
/// at least `gap` positions away, uniform among those there are; and the
/// positions that have such a partner.
fn distant_partners(n: usize, t: usize, gap: usize, rng: &mut TorchRng) -> (Index, Vec<usize>) {
    let draw = rng.rand(n * t * t);
    let allowed = |i: usize, j: usize| i.abs_diff(j) >= gap;
    let partner = (0..n * t).map(|row| {
        let i = row % t;
        let mut best = (0, -1.0f32);
        for j in 0..t {
            let v = if allowed(i, j) {
                draw[row * t + j]
            } else {
                -1.0
            };
            if v > best.1 {
                best = (j, v);
            }
        }
        best.0
    });
    let index = Index {
        rows: n,
        cols: t,
        data: partner.collect(),
    };
    let valid = (0..t).filter(|&i| (0..t).any(|j| allowed(i, j)));
    (index, valid.collect())
}

/// `torch.quantile(values, q)` of `f32` values, with its linear interpolation.
fn quantile(values: &[f32], q: f32) -> f32 {
    let mut v = values.to_vec();
    v.sort_by(f32::total_cmp);
    let rank = q * (v.len() - 1) as f32;
    let low = rank.floor();
    let (a, b) = (v[low as usize], v[(rank.ceil() as usize).min(v.len() - 1)]);
    let w = rank - low;
    if w < 0.5 {
        a + w * (b - a)
    } else {
        b - (b - a) * (1.0 - w)
    }
}

/// Loss and additional parts of a [`Kind`].
#[derive(Debug, Clone)]
enum Extra {
    /// SIGReg per patch position; `robust` for the `log cosh` loss.
    SigReg {
        weight: f64,
        robust: bool,
    },
    Curvature {
        weight: f64,
    },
    /// Frozen row-orthonormal projections (K, D, d), stacked as columns.
    Subspaces {
        table: Vec<f32>,
        count: usize,
        dim: usize,
        weight: f64,
    },
    Differences {
        encoder: Mlp,
        predictor: Mlp,
        weights: [f64; 3],
    },
    Linear {
        map: Id,
        input: Linear,
        dim: usize,
        weights: [f64; 3],
    },
    Gated {
        gate: Id,
        weights: [f64; 2],
        slow: usize,
    },
    Supplied {
        projector: Projector,
        weights: [f64; 2],
        supply: Supply,
    },
    /// Temporal discrimination and CARE: two classifiers that are used in
    /// training only.
    Classified {
        pair: Classifier,
        error: Classifier,
        /// SIGReg, temporal discrimination, CARE.
        weights: [f64; 3],
        hard_share: f64,
        gap: usize,
    },
    /// INTACT's operator on the changes of the series.
    Intent {
        operator: Operator,
        /// SIGReg, local intent, goal intent.
        weights: [f64; 3],
        /// The `pred` score is the likelihood of the observed change.
        by_action: bool,
    },
    /// Trained like `Curvature`; adapts while a series is scored.
    Adaptive {
        weight: f64,
        /// Rates of the end of the predictor and of the per-patch encoder.
        rates: [f64; 2],
        steps: usize,
        buffer: usize,
        every: usize,
        last_layer: String,
    },
    /// Two learned direction embeddings (2, D): the predictor also predicts
    /// the previous patch.
    BothWays {
        direction: Id,
        weights: [f64; 2],
    },
    /// MIGReg: frozen subspaces (K, d, D) and, built at the first training
    /// step, the frame (d, R d).
    Frames {
        subspaces: Vec<f32>,
        dim: usize,
        bases: usize,
        weight: f64,
        frame: OnceLock<Vec<f32>>,
    },
    /// ATLAS: WEMReg in place of SIGReg, and the pairwise distances of the
    /// embeddings pulled to those of the hidden layer of the per-patch encoder.
    Anchored {
        /// WEMReg, the relational term.
        weights: [f64; 2],
    },
}

/// A per-patch encoder and a causal Transformer that predicts the embedding of
/// the next patch.
#[derive(Debug, Clone)]
pub(super) struct NextLatent {
    tokenizer: Mlp,
    head: Linear,
    backbone: Backbone,
    extra: Extra,
    n_tokens: usize,
    slices: usize,
}

/// Outputs of a [`NextLatent`].
struct Outputs {
    pred: Tensor<3>,
    /// Embeddings of all patches, which the predictions are compared with.
    z: Tensor<3>,
    /// Output of the encoder before the projector of SADL.
    h: Tensor<3>,
}

impl NextLatent {
    pub fn new(kind: Kind, s: &Spec, b: &mut Builder) -> Result<Self> {
        let (d, p) = (s.d_model, &s.params);
        let tokenizer = Mlp::new(b, "tokenizer", [s.token_dim(), d, d], Activation::Gelu);
        let d_lin = if kind == Kind::Lind {
            ((d as f64 * p.num("lin_share")).round_ties_even() as usize)
                .max(1)
                .min(d - 1)
        } else {
            0
        };
        // LiND-JEPA replaces the head further down
        let head = (kind != Kind::Lind).then(|| Linear::new(b, "head", d, d));
        if head.is_none() {
            b.discard(|b| Linear::new(b, "head", d, d));
        }
        let backbone = Backbone::new(b, s);
        let extra = match kind {
            Kind::LeWm | Kind::LogCosh => Extra::SigReg {
                weight: p.num("sigreg_weight"),
                robust: kind == Kind::LogCosh,
            },
            Kind::Straight => Extra::Curvature {
                weight: p.num("curv_weight"),
            },
            Kind::SubJepa => {
                let dim = p.count("subspace_dim").min(d);
                let count = ((d as f64 / dim as f64).round_ties_even() as usize).max(1);
                let mut own = TorchRng::new(s.seed);
                Extra::Subspaces {
                    table: (0..count)
                        .flat_map(|_| linalg::qr_q(&own.randn(d * dim), d, dim))
                        .collect(),
                    count,
                    dim,
                    weight: p.num("sigreg_weight"),
                }
            }
            Kind::Motion => Extra::Differences {
                encoder: Mlp::new(b, "diff_enc", [s.token_dim(), d, d], Activation::Gelu),
                predictor: Mlp::new(b, "diff_pred", [2 * d, d, d], Activation::Gelu),
                weights: ["z_weight", "d_weight", "diff_weight"].map(|n| p.num(n)),
            },
            Kind::Lind => {
                let eye =
                    (0..d_lin * d_lin).map(|i| if i / d_lin == i % d_lin { 1.0 } else { 0.0 });
                let map = b.constant("linear_map", &[d_lin, d_lin], 0.0);
                b.store.entries[map.0].data = eye.collect();
                Extra::Linear {
                    map,
                    input: Linear::new(b, "nl_in", d - d_lin, d),
                    dim: d_lin,
                    weights: ["var_weight", "corr_weight", "sigreg_weight"].map(|n| p.num(n)),
                }
            }
            Kind::SvReg => Extra::Gated {
                gate: b.constant("gate", &[d], p.num("gate_init") as f32),
                weights: ["reg_weight", "slow_weight"].map(|n| p.num(n)),
                slow: ((d as f64 * p.num("slow_share")).round_ties_even().max(0.0) as usize).min(d),
            },
            Kind::Sadl => Extra::Supplied {
                projector: Projector::new(b, [d, 2 * d, d], Activation::Gelu),
                weights: ["sigreg_weight", "supply_weight"].map(|n| p.num(n)),
                supply: Supply {
                    alpha: p.num("alpha"),
                    gamma: p.num("gamma"),
                    rho: p.num("rho"),
                    eps: p.num("eps"),
                },
            },
            // the new modules of the following versions come last, so that the
            // network of LeWorldModel starts from the same weights as there
            Kind::TdCare => {
                let hard_share = p.num("hard_share");
                if !(0.0..=1.0).contains(&hard_share) {
                    return Err(invalid(format!(
                        "the constant \"hard_share\" must be between 0 and 1, got {hard_share}"
                    )));
                }
                Extra::Classified {
                    pair: Classifier::new(b, "pair_classifier", 2 * d, d),
                    error: Classifier::new(b, "error_classifier", d, d),
                    weights: ["sigreg_weight", "temp_weight", "care_weight"].map(|n| p.num(n)),
                    hard_share,
                    gap: match p.given_num("gap") {
                        Some(_) => whole(p, "gap", 0)?,
                        None => (s.n_tokens / 2).max(2),
                    },
                }
            }
            Kind::Intact => {
                let width = match p.given_num("head_width") {
                    Some(_) => whole(p, "head_width", 1)?,
                    None => 4 * d,
                };
                Extra::Intent {
                    by_action: p.choice("pred_score", &["latent", "action"])? == 1,
                    operator: Operator::new(b, d, width, s.token_dim()),
                    weights: ["sigreg_weight", "inv_weight", "goal_weight"].map(|n| p.num(n)),
                }
            }
            Kind::Ada => Extra::Adaptive {
                weight: p.num("curv_weight"),
                rates: [
                    not_negative(p, "adapt_lr")?,
                    not_negative(p, "adapt_encoder_lr")?,
                ],
                steps: whole(p, "adapt_steps", 0)?,
                buffer: whole(p, "buffer", 1)?,
                every: whole(p, "adapt_every", 1)?,
                last_layer: format!("backbone.layers.layers.{}.", s.n_layers.max(1) - 1),
            },
            Kind::ReWm => Extra::BothWays {
                direction: b.constant("direction", &[2, d], 0.0),
                weights: ["sigreg_weight", "backward_weight"].map(|n| p.num(n)),
            },
            Kind::MigReg => {
                let dim = match p.given_num("subspace_dim") {
                    Some(_) => whole(p, "subspace_dim", 1)?,
                    None => frames::default_subspace_dim(d),
                };
                if !d.is_multiple_of(dim) {
                    return Err(invalid(format!(
                        "the constant \"subspace_dim\" must divide d_model ({d}), got {dim}"
                    )));
                }
                let mut own = TorchRng::new(s.seed);
                let q = linalg::qr_q(&own.randn(d * d), d, d);
                // the rows of the transposed factor, cut into blocks
                let rows = (0..d * d).map(|i| q[(i % d) * d + i / d]);
                Extra::Frames {
                    subspaces: rows.collect(),
                    dim,
                    bases: whole(p, "n_bases", 1)?,
                    weight: p.num("reg_weight"),
                    frame: OnceLock::new(),
                }
            }
            Kind::Atlas => Extra::Anchored {
                weights: ["reg_weight", "relational_weight"].map(|n| p.num(n)),
            },
        };
        let head = head.unwrap_or_else(|| Linear::new(b, "head", d, d - d_lin));
        Ok(NextLatent {
            tokenizer,
            head,
            backbone,
            extra,
            n_tokens: s.n_tokens,
            slices: s.sigreg_slices,
        })
    }

    /// The Transformer and the head on patch embeddings: a prediction for every
    /// position (B, T, D).
    fn predict(&self, g: &Graph, z: Tensor<3>) -> Tensor<3> {
        self.head.forward(g, self.backbone.forward(g, z))
    }

    fn forward(&self, g: &Graph, x: Tensor<3>) -> Outputs {
        let h = self.tokenizer.forward(g, x);
        let z = match &self.extra {
            Extra::Supplied { projector, .. } => projector.forward(g, h.clone()),
            _ => h.clone(),
        };
        let pred = match &self.extra {
            Extra::Linear {
                map, input, dim, ..
            } => {
                let d = z.dims()[2];
                let z_lin = z.clone().narrow(2, 0, *dim);
                let z_nl = z.clone().narrow(2, *dim, d - dim);
                let y = self.backbone.forward(g, input.forward(g, z_nl.clone()));
                let [b, t, _] = z_lin.dims();
                let moved = z_lin
                    .reshape([b * t, *dim])
                    .matmul(g.get::<2>(*map).transpose())
                    .reshape([b, t, *dim]);
                Tensor::cat(vec![moved, z_nl + self.head.forward(g, y)], 2)
            }
            Extra::Gated { gate, .. } => {
                let y = self.backbone.forward(g, z.clone());
                z.clone() + self.head.forward(g, y) * g.get::<1>(*gate).unsqueeze()
            }
            Extra::BothWays { direction, .. } => {
                let forwards = g.get::<2>(*direction).narrow(0, 0, 1).unsqueeze();
                self.predict(g, z.clone() + forwards)
            }
            _ => self.predict(g, z.clone()),
        };
        Outputs {
            pred: all_but_last(pred),
            z,
            h,
        }
    }

    /// SIGReg over the batch at every patch position.
    fn per_position(&self, g: &Graph, z: Tensor<3>, rng: &mut TorchRng) -> Tensor<1> {
        sigreg(g, z.swap_dims(0, 1), self.slices, rng)
    }
}

/// SIGReg of embeddings that are all zero, for `n` samples: the largest demand.
fn sigreg_at_zero(g: &Graph, groups: usize, n: usize) -> f32 {
    let zero = g.tensor(vec![0.0; groups * n], [groups, n, 1]);
    scalar(&sigreg(g, zero, 1, &mut TorchRng::new(0)))
}

impl Version for NextLatent {
    fn loss(&self, g: &Graph, x: Tensor<3>, step: &mut Step) -> Loss {
        let Outputs { pred, z, h } = self.forward(g, x.clone());
        let next = all_but_first(z.clone());
        let [b, t, d] = z.dims();
        let (total, pred) = match &self.extra {
            Extra::SigReg { weight, robust } => {
                let l = if *robust {
                    log_cosh(pred - next).mean()
                } else {
                    mse(pred, next)
                };
                (l.clone() + self.per_position(g, z, step.rng) * *weight, l)
            }
            Extra::Curvature { weight } => {
                let l = mse(pred, next.detach());
                if t < 3 {
                    return Loss::only(l);
                }
                let v = all_but_first(z.clone()) - all_but_last(z);
                let curve =
                    regs::cosine(all_but_last(v.clone()), all_but_first(v)).mean() * -1.0 + 1.0;
                (l.clone() + curve * *weight, l)
            }
            Extra::Subspaces {
                table,
                count,
                dim,
                weight,
            } => {
                let l = mse(pred, next);
                let q = g.tensor(table.clone(), [*count, d, *dim]);
                let groups = z.reshape([1, b * t, d]).repeat_dim(0, *count).matmul(q);
                (
                    l.clone() + sigreg(g, groups, self.slices, step.rng) * *weight,
                    l,
                )
            }
            Extra::Differences {
                encoder,
                predictor,
                weights,
            } => {
                let l = mse(pred, next);
                let diff = encoder.forward(g, all_but_first(x.clone()) - all_but_last(x));
                let ends = Tensor::cat(vec![all_but_last(z.clone()), all_but_first(z.clone())], 2);
                let guess = predictor.forward(g, ends);
                let total = l.clone()
                    + self.per_position(g, z, step.rng) * weights[0]
                    + self.per_position(g, diff.clone(), step.rng) * weights[1]
                    + mse(guess, diff) * weights[2];
                (total, l)
            }
            Extra::Linear { dim, weights, .. } => {
                let l = mse(pred, next);
                let z_lin = z.clone().narrow(2, 0, *dim);
                let total = l.clone()
                    + regs::squared_variance_hinge(z_lin.clone()) * weights[0]
                    + regs::correlation_loss(z_lin.swap_dims(0, 1)) * weights[1]
                    + self.per_position(g, z.narrow(2, *dim, d - dim), step.rng) * weights[2];
                (total, l)
            }
            Extra::Gated { weights, slow, .. } => {
                let l = mse(pred, next);
                let floor = regs::sliced_variance_floor(g, z.clone(), self.slices, step.rng);
                let mut total = l.clone() + floor * weights[0];
                if *slow > 0 && weights[1] > 0.0 {
                    total = total + regs::slowness(z.narrow(2, d - slow, *slow)) * weights[1];
                }
                (total, l)
            }
            Extra::Supplied {
                weights, supply, ..
            } => {
                let l = mse(pred, next);
                let demand = self.per_position(g, z.clone(), step.rng);
                let most = f64::from(sigreg_at_zero(g, t, b)).max(supply.eps);
                let ratio = f64::from(scalar(&demand)) / most;
                let flat = |v: Tensor<3>| v.reshape([b * t, d]);
                let total = l.clone()
                    + demand * weights[0]
                    + supply.loss(flat(h), flat(z), ratio) * weights[1];
                (total, l)
            }
            Extra::Classified {
                pair,
                error,
                weights,
                hard_share,
                gap,
            } => {
                let l = mse(pred.clone(), next.clone());
                let mut total = l.clone() + self.per_position(g, z.clone(), step.rng) * weights[0];
                if weights[1] > 0.0 {
                    let (partner, valid) = distant_partners(b, t, *gap, step.rng);
                    if !valid.is_empty() {
                        let ends = vec![all_but_last(z.clone()), all_but_first(z.clone())];
                        let near = pair.forward(g, Tensor::cat(ends, 2));
                        let other = Pick::PerRow(&partner).gather(g, z.clone());
                        let far = pair.forward(g, Tensor::cat(vec![z, other], 2));
                        let valid = g.ints(valid.into_iter().map(|v| v as i64).collect());
                        let far = far.select(1, valid);
                        let l_near = bce_logits(near.clone(), near.ones_like());
                        let l_far = bce_logits(far.clone(), far.zeros_like());
                        total = total + (l_near + l_far) * (0.5 * weights[1]);
                    }
                }
                if weights[2] > 0.0 {
                    let err = (pred.clone() - next).detach().square().mean_dim(2);
                    let err = to_vec(err);
                    let limit = quantile(&err, (1.0 - hard_share) as f32);
                    let hard = err.iter().map(|e| f32::from(*e >= limit)).collect();
                    let hard = g.tensor(hard, [b, t - 1, 1]);
                    total = total + bce_logits(error.forward(g, pred), hard) * weights[2];
                }
                (total, l)
            }
            Extra::Intent {
                operator, weights, ..
            } => {
                let l = mse(pred, next.clone());
                let mut total = l.clone() + self.per_position(g, z.clone(), step.rng) * weights[0];
                if weights[1] > 0.0 || weights[2] > 0.0 {
                    let (action, previous) = Operator::changes(x);
                    let here = all_but_last(z.clone());
                    let goal = z.narrow(1, t - 1, 1).detach() - here.clone();
                    let local = next - here.clone();
                    let local =
                        operator.nll(g, here.clone(), local, previous.clone(), action.clone());
                    let goal = operator.nll(g, here, goal, previous, action);
                    total = total + local.mean() * weights[1] + goal.mean() * weights[2];
                }
                (total, l)
            }
            Extra::Adaptive { weight, .. } => {
                let l = mse(pred, next.detach());
                if t < 3 {
                    return Loss::only(l);
                }
                let v = all_but_first(z.clone()) - all_but_last(z);
                let curve =
                    regs::cosine(all_but_last(v.clone()), all_but_first(v)).mean() * -1.0 + 1.0;
                (l.clone() + curve * *weight, l)
            }
            Extra::BothWays { direction, weights } => {
                let l = mse(pred, next);
                let mut total = l.clone() + self.per_position(g, z.clone(), step.rng) * weights[0];
                if weights[1] > 0.0 {
                    // the window in reversed order: the previous patch from those after it
                    let back = z.select(1, g.ints((0..t as i64).rev().collect()));
                    let backwards = g.get::<2>(*direction).narrow(0, 1, 1).unsqueeze();
                    let guess = self.predict(g, back.clone() + backwards);
                    total = total + mse(all_but_last(guess), all_but_first(back)) * weights[1];
                }
                (total, l)
            }
            Extra::Frames {
                subspaces,
                dim,
                bases,
                weight,
                frame,
            } => {
                let l = mse(pred, next);
                let frame = frame.get_or_init(|| frames::rotated_orthogonal_frame(*dim, *bases));
                let directions = frames::turned_directions(subspaces, frame, d, *dim, step.rng);
                let m = directions.len() / d;
                let proj = z
                    .swap_dims(0, 1)
                    .reshape([t * b, d])
                    .matmul(g.tensor(directions, [d, m]))
                    .reshape([t, b, m]);
                (l.clone() + regs::epps_pulley(proj) * *weight, l)
            }
            Extra::Anchored { weights } => {
                let l = mse(pred, next);
                // both terms over the batch at every patch position
                let per_position = z.swap_dims(0, 1);
                let reg = regs::wem_reg(g, per_position.clone(), self.slices, step.rng);
                let mut total = l.clone() + reg * weights[0];
                if weights[1] > 0.0 {
                    let anchor = self.tokenizer.hidden(g, x).swap_dims(0, 1);
                    total = total + regs::relational_loss(per_position, anchor) * weights[1];
                }
                (total, l)
            }
        };
        Loss { total, pred }
    }

    fn errors(&self, g: &Graph, x: Tensor<3>, _: &MaskSet) -> (Tensor<3>, Tensor<3>) {
        let [b, t, _] = x.dims();
        let Outputs { pred, z, .. } = self.forward(g, x.clone());
        if let Extra::Intent {
            operator,
            by_action: true,
            ..
        } = &self.extra
        {
            // how unlikely the operator finds the observed change, given the
            // move that the predictor expects
            let (action, previous) = Operator::changes(x);
            let here = all_but_last(z.clone());
            let nll = operator.nll(g, here.clone(), pred - here, previous, action);
            // the product of an embedding and a move overflows for values many
            // orders of magnitude outside the training range
            let capped = to_vec(nll).into_iter().map(|v| {
                if v.is_nan() {
                    OVERFLOW_SCORE
                } else {
                    v.clamp(f32::MIN, OVERFLOW_SCORE)
                }
            });
            return (g.tensor(capped.collect(), [b, 1, t - 1]), z);
        }
        (squared_errors(pred, all_but_first(z.clone()), b), z)
    }

    fn fixed_masks(&self) -> Option<MaskSet> {
        Some(forward_split(1, self.n_tokens))
    }

    fn adapt_every(&self) -> Option<usize> {
        match &self.extra {
            Extra::Adaptive { steps, every, .. } if *steps > 0 => Some(*every),
            _ => None,
        }
    }

    /// The update of AdaJEPA: steps of a newly made Adam on the squared error
    /// between the predicted and the observed embeddings of the last patches
    /// of the window, without gradient to the observed ones. The end of the
    /// predictor (its last Transformer layer, the normalisation and the linear
    /// layer after it) and the per-patch encoder change.
    fn adapt(&self, store: &mut Store, window: &Tokens) -> Result<()> {
        let Extra::Adaptive {
            rates,
            steps,
            buffer,
            last_layer,
            ..
        } = &self.extra
        else {
            return Ok(());
        };
        const BETAS: [f64; 2] = [0.9, 0.999];
        let rate = |name: &str| {
            let predictor = ["backbone.norm.", "head.", last_layer.as_str()];
            if predictor.iter().any(|p| name.starts_with(p)) {
                Some(rates[0])
            } else if name.starts_with("tokenizer.") {
                Some(rates[1])
            } else {
                None
            }
        };
        let rates: Vec<Option<f64>> = store.entries.iter().map(|e| rate(&e.name)).collect();
        let zeros = |store: &Store| -> Vec<Vec<f32>> {
            let all = store.entries.iter().zip(&rates);
            all.map(|(e, r)| vec![0.0; r.map_or(0, |_| e.data.len())])
                .collect()
        };
        let (mut first, mut second) = (zeros(store), zeros(store));
        let device = cpu().autodiff();
        for step in 1..=*steps {
            let bound = store.bind(&device, |i| rates[i].is_some());
            let g = Graph::eval(&bound);
            let Outputs { pred, z, .. } = self.forward(&g, window.select(&[0], &device));
            let t = pred.dims()[1];
            let k = (*buffer).min(t);
            let target = all_but_first(z).detach().narrow(1, t - k, k);
            let mut grads = mse(pred.narrow(1, t - k, k), target).backward();
            let grads = host_gradients(&bound, &mut grads);
            let correct = BETAS.map(|beta| (1.0 - beta.powi(step as i32)) as f32);
            let keep = BETAS.map(|beta| beta as f32);
            let add = BETAS.map(|beta| (1.0 - beta) as f32);
            for (i, grad) in grads.iter().enumerate() {
                let (Some(grad), Some(rate)) = (grad, rates[i]) else {
                    continue;
                };
                if rate == 0.0 {
                    continue;
                }
                let rate = rate as f32;
                let values = store.entries[i].data.iter_mut().zip(grad);
                for ((p, g), (m, v)) in values.zip(first[i].iter_mut().zip(second[i].iter_mut())) {
                    *m = *m * keep[0] + g * add[0];
                    *v = *v * keep[1] + g * g * add[1];
                    *p -= rate * (*m / correct[0]) / ((*v / correct[1]).sqrt() + 1e-8);
                }
            }
        }
        Ok(())
    }
}
