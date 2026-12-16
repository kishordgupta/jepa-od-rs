//! Versions that predict the embedding of the next patch from the patches before
//! it, without masks: LeNEPA, LeWorldModel and what builds on it.

use super::{forward_split, squared_errors, Loss, Spec, Step, Version};
use crate::linalg;
use crate::masks::MaskSet;
use crate::nn::layers::{causal_mask, Activation, BatchNorm, Linear, Mlp, Stack};
use crate::nn::{scalar, Builder, Graph, Id};
use crate::regs::{self, log_cosh, mse, sigreg, Supply};
use crate::rng::TorchRng;
use burn::tensor::Tensor;

/// Positions and the causal Transformer.
#[derive(Debug, Clone)]
struct Backbone {
    pos: Id,
    body: Stack,
}

impl Backbone {
    fn new(b: &mut Builder, s: &Spec) -> Self {
        Backbone {
            pos: b.randn("pos", &[s.n_tokens, s.d_model], 0.02),
            body: Stack::new(b, "backbone", s.encoder(), s.encoder_norm),
        }
    }

    fn forward(&self, g: &Graph, z: Tensor<3>) -> Tensor<3> {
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

fn all_but_last(x: Tensor<3>) -> Tensor<3> {
    let t = x.dims()[1];
    x.narrow(1, 0, t - 1)
}

fn all_but_first(x: Tensor<3>) -> Tensor<3> {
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
    pub fn new(kind: Kind, s: &Spec, b: &mut Builder) -> Self {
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
        };
        let head = head.unwrap_or_else(|| Linear::new(b, "head", d, d - d_lin));
        NextLatent {
            tokenizer,
            head,
            backbone,
            extra,
            n_tokens: s.n_tokens,
            slices: s.sigreg_slices,
        }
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
            _ => self.head.forward(g, self.backbone.forward(g, z.clone())),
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
        };
        Loss { total, pred }
    }

    fn errors(&self, g: &Graph, x: Tensor<3>, _: &MaskSet) -> (Tensor<3>, Tensor<3>) {
        let b = x.dims()[0];
        let Outputs { pred, z, .. } = self.forward(g, x);
        (squared_errors(pred, all_but_first(z.clone()), b), z)
    }

    fn fixed_masks(&self) -> Option<MaskSet> {
        Some(forward_split(1, self.n_tokens))
    }
}
