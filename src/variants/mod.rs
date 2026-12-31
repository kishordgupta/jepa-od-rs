//! The networks and training recipes of the JEPA versions.

mod ananke;
mod apjepa;
mod cfjepa;
mod core;
mod dense;
mod dpc;
mod ema;
mod frames;
mod hepa;
mod l2wm;
mod late;
mod madjepa;
mod midjepa;
mod next_latent;
mod phasejepa;
mod scjepa;
mod scorejepa;
mod shared;
mod tjepa;
mod tsjepa;

pub(crate) use self::core::{JepaNet, NetSize, Target};
pub(crate) use tjepa::{TJepaNet, TJepaSize};

use crate::config::{invalid, ParamValue, Result, Schedule, Variant};
use crate::masks::{Index, MaskMode, MaskSet, Pick};
use crate::nn::layers::StackSize;
use crate::nn::{Builder, EmaPair, Graph, Store};
use crate::rng::TorchRng;
use crate::train::{Tokens, Trainer};
use burn::tensor::Tensor;
use std::collections::BTreeMap;
use std::fmt::Debug;

/// Everything a version needs to know to build its network.
#[derive(Debug, Clone)]
pub(crate) struct Spec {
    pub n_tokens: usize,
    pub patch_len: usize,
    pub n_channels: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub n_layers: usize,
    pub pred_layers: usize,
    pub dropout: f64,
    pub encoder_norm: bool,
    pub mask_mode: MaskMode,
    pub n_mask: usize,
    pub sigreg_weight: f64,
    pub sigreg_slices: usize,
    pub recon_weight: f64,
    pub seed: u64,
    pub params: Params,
}

impl Spec {
    /// Values of one token.
    pub fn token_dim(&self) -> usize {
        self.patch_len * self.n_channels
    }

    /// Sizes of the encoder.
    pub fn encoder(&self) -> StackSize {
        StackSize {
            dim: self.d_model,
            heads: self.n_heads,
            layers: self.n_layers,
            feedforward: 2 * self.d_model,
            dropout: self.dropout,
        }
    }

    /// Sizes of the narrow predictor.
    pub fn predictor(&self) -> StackSize {
        self.encoder().narrow_predictor(self.pred_layers)
    }
}

/// Resolved constants of a version.
#[derive(Debug, Clone, Default)]
pub(crate) struct Params(BTreeMap<String, ParamValue>);

impl Params {
    /// The defaults of `variant` with the values of `overrides`.
    pub fn resolve(variant: Variant, overrides: &BTreeMap<String, ParamValue>) -> Result<Self> {
        let mut out: BTreeMap<String, ParamValue> = default_params(variant)
            .into_iter()
            .map(|(k, v)| (k.to_string(), v))
            .collect();
        for (k, v) in overrides {
            // in a JSON file and on the command line, `auto` is a word
            let auto = matches!(v, ParamValue::Text(t) if t == "auto");
            let v = if auto { &ParamValue::Auto } else { v };
            let Some(old) = out.get(k) else {
                let known: Vec<&str> = out.keys().map(String::as_str).collect();
                let known = if known.is_empty() {
                    "none".to_string()
                } else {
                    known.join(", ")
                };
                return Err(invalid(format!(
                    "{variant} has no constant {k:?}; known: {known}"
                )));
            };
            let fits = match (old, v) {
                (ParamValue::List(a), ParamValue::List(b)) => {
                    a.len() == b.len() || k == "score_levels" && !b.is_empty()
                }
                (ParamValue::Auto, v) => !matches!(v, ParamValue::Bool(_) | ParamValue::Text(_)),
                (ParamValue::Number(_), ParamValue::Number(_))
                | (ParamValue::Bool(_), ParamValue::Bool(_))
                | (ParamValue::Text(_), ParamValue::Text(_)) => true,
                _ => false,
            };
            let finite = match v {
                ParamValue::Number(x) => x.is_finite(),
                ParamValue::List(x) => x.iter().all(|x| x.is_finite()),
                _ => true,
            };
            if !fits || !finite {
                return Err(invalid(format!(
                    "{v} is no value for the constant {k:?} of {variant} (default {old})"
                )));
            }
            out.insert(k.clone(), v.clone());
        }
        Ok(Params(out))
    }

    /// A number. The names are those of [`default_params`], so a miss is a bug.
    pub fn num(&self, name: &str) -> f64 {
        match self.0.get(name) {
            Some(ParamValue::Number(v)) => *v,
            other => unreachable!("constant {name} is {other:?}"),
        }
    }

    /// A count of at least one.
    pub fn count(&self, name: &str) -> usize {
        self.num(name).max(1.0) as usize
    }

    pub fn flag(&self, name: &str) -> bool {
        matches!(self.0.get(name), Some(ParamValue::Bool(true)))
    }

    pub fn list(&self, name: &str) -> &[f64] {
        match self.0.get(name) {
            Some(ParamValue::List(v)) => v,
            other => unreachable!("constant {name} is {other:?}"),
        }
    }

    /// One of `allowed`, as its position.
    pub fn choice(&self, name: &str, allowed: &[&str]) -> Result<usize> {
        let Some(ParamValue::Text(v)) = self.0.get(name) else {
            unreachable!("constant {name} is a name")
        };
        allowed.iter().position(|a| a == v).ok_or_else(|| {
            invalid(format!(
                "the constant {name:?} must be one of {allowed:?}, got {v:?}"
            ))
        })
    }

    /// A number that is given, `None` if the version chooses it.
    pub fn given_num(&self, name: &str) -> Option<f64> {
        match self.given(name) {
            Some(ParamValue::Number(v)) => Some(*v),
            _ => None,
        }
    }

    /// The value, unless the version chooses it.
    pub fn given(&self, name: &str) -> Option<&ParamValue> {
        self.0.get(name).filter(|v| **v != ParamValue::Auto)
    }
}

/// What a training step hands to a loss.
#[derive(Debug)]
pub(crate) struct Step<'a> {
    /// The generator of the run: masks, projections and noise.
    pub rng: &'a mut TorchRng,
    /// One split per row; `None` for versions that hide no patches.
    pub masks: Option<MaskSet>,
    /// Share of the training steps done.
    pub frac: f64,
    pub epoch: usize,
    pub epochs: usize,
}

impl Step<'_> {
    /// The masks of a version that asked for them.
    pub fn masks(&self) -> &MaskSet {
        self.masks.as_ref().expect("the version is masked")
    }
}

/// The loss to minimise and, for the progress report, its latent prediction
/// part.
pub(crate) struct Loss {
    pub total: Tensor<1>,
    pub pred: Tensor<1>,
}

impl Loss {
    pub fn only(pred: Tensor<1>) -> Self {
        Loss {
            total: pred.clone(),
            pred,
        }
    }
}

/// Target networks and how they follow the online ones.
#[derive(Debug, Clone)]
pub(crate) struct Ema {
    pub pairs: Vec<EmaPair>,
    pub schedule: Schedule,
    pub end: f64,
}

/// Network, loss and score of one JEPA version.
pub(crate) trait Version: Debug + Send + Sync {
    /// Loss of a batch (B, T, token_dim).
    fn loss(&self, g: &Graph, x: Tensor<3>, step: &mut Step) -> Loss;

    /// Prediction error (B, K, m) of every target token of `masks` and the
    /// embeddings (B, T, D) of all tokens.
    fn errors(&self, g: &Graph, x: Tensor<3>, masks: &MaskSet) -> (Tensor<3>, Tensor<3>);

    /// The one split that a version without masks is scored with; `None` if the
    /// detector chooses the masks.
    fn fixed_masks(&self) -> Option<MaskSet> {
        None
    }

    fn ema(&self) -> Option<Ema> {
        None
    }

    /// Epochs of the main loop out of those asked for.
    fn main_epochs(&self, epochs: usize) -> usize {
        epochs
    }

    /// Anything before the main loop.
    fn prepare(&self, _: &mut Trainer) -> Result<()> {
        Ok(())
    }

    /// Anything after the main loop: later stages, statistics of the score.
    /// `eval_masks` are the masks used for scoring.
    fn finish(&self, _: &mut Trainer, _eval_masks: &MaskSet) -> Result<()> {
        Ok(())
    }

    /// For a version that keeps learning from the series it scores: the new
    /// patches between two updates. `None` for all others.
    fn adapt_every(&self) -> Option<usize> {
        None
    }

    /// One update of the weights in `store` on the newest window (one row).
    fn adapt(&self, _store: &mut Store, _window: &Tokens) -> Result<()> {
        Ok(())
    }

    /// Width of the token embeddings, if it is not `d_model`.
    fn embedding_dim(&self) -> Option<usize> {
        None
    }
}

/// The split of a version that predicts every token from `first` on (up to
/// `end`) from the ones before it.
fn forward_split(first: usize, end: usize) -> MaskSet {
    MaskSet {
        ctx: Index::from_rows(vec![(0..first).collect()]),
        tgt: Index::from_rows(vec![(first..end).collect()]),
    }
}

/// Mean over the last dimension of the squared difference, (rows, m) -> (B, K, m).
fn squared_errors(pred: Tensor<3>, target: Tensor<3>, b: usize) -> Tensor<3> {
    let [rows, m, _] = pred.dims();
    (pred - target)
        .square()
        .mean_dim(2)
        .reshape([b, rows / b, m])
}

/// Columns `index` (one row of tokens) of per-token errors (B, T), as (B, 1, m).
fn take_tokens(g: &Graph, errors: Tensor<2>, index: &Index) -> Tensor<3> {
    let [b, t] = errors.dims();
    let rows = Pick::Shared(index).gather(g, errors.reshape([b, t, 1]));
    rows.reshape([b, index.rows, index.cols])
}

/// What `None` means for `encoder_norm` and `ema_momentum`.
pub(crate) fn published_defaults(v: Variant) -> (bool, f64) {
    match v {
        Variant::TsJepa => (true, 0.998),
        Variant::TJepa => (true, 0.996),
        Variant::VJepa => (false, 0.998),
        Variant::VJepa21 => (false, 0.99925),
        Variant::CfJepa => (false, 0.983),
        Variant::StstJepa => (false, 0.9996),
        Variant::HitsJepa => (false, 0.99),
        Variant::ScoreJepa => (false, 0.999),
        Variant::DecJepa => (false, 0.99925),
        _ => (false, 0.996),
    }
}

/// The constants of a version, with the published value where the paper gives
/// one.
pub(crate) fn default_params(v: Variant) -> Vec<(&'static str, ParamValue)> {
    use ParamValue::{Auto, Bool, List, Number, Text};
    let n = Number;
    match v {
        Variant::LeJepa | Variant::IJepa | Variant::TsJepa | Variant::TJepa | Variant::VJepa => {
            vec![]
        }
        Variant::VJepa21 => vec![
            ("context_weight", n(0.5)),
            ("warmup", n(0.5)),
            ("max_levels", n(4.0)),
        ],
        Variant::CJepa => vec![
            ("vicreg_weight", n(0.001)),
            ("sim_weight", n(25.0)),
            ("var_weight", n(25.0)),
            ("cov_weight", n(1.0)),
        ],
        Variant::SJepa => vec![("kl_weight", n(1.0)), ("latent_dim", Auto)],
        Variant::Salt => vec![("teacher_share", n(1.0 / 6.0))],
        Variant::VicReg => vec![("var_weight", n(1.0)), ("cov_weight", n(80.0))],
        Variant::KerJepa => vec![("reg_weight", n(7.5)), ("prior_scale", n(1.0))],
        Variant::LpJepa => vec![
            ("reg_weight", n(5.0)),
            ("p", n(1.0)),
            ("mean_shift", n(0.0)),
        ],
        Variant::LambdaJepa => vec![("reg_weight", n(1.0)), ("eps", n(1e-4))],
        Variant::LeNepa => vec![("sigreg_weight", n(20.0))],
        Variant::LeWm | Variant::LogCosh => vec![("sigreg_weight", n(0.1))],
        Variant::CfJepa => vec![
            ("n_crops", n(4.0)),
            ("var_weight", n(0.081)),
            ("cov_weight", n(0.076)),
            ("inv_weight", n(1.101)),
            ("n_blocks", n(5.0)),
            ("crop_ratio", Auto),
        ],
        Variant::StstJepa => vec![("rec_weight", n(0.35))],
        Variant::Hepa => vec![("sigreg_weight", n(0.1)), ("n_pairs", n(4.0))],
        Variant::SubJepa => vec![("sigreg_weight", n(0.1)), ("subspace_dim", n(6.0))],
        Variant::Straight => vec![("curv_weight", n(0.1))],
        Variant::MotionJepa => vec![
            ("z_weight", n(0.25)),
            ("d_weight", n(2.0)),
            ("diff_weight", n(0.5)),
        ],
        Variant::NJepa => vec![
            ("p_mean", n(-1.2)),
            ("p_std", n(1.2)),
            ("denoise_weight", n(1.0)),
        ],
        Variant::GmmJepa => vec![
            ("n_components", n(32.0)),
            ("weight_start", n(1.0)),
            ("weight_end", n(0.01)),
            ("max_fit", n(10_000.0)),
        ],
        Variant::Variational => vec![("kl_weight", n(0.01)), ("target_std", n(0.1))],
        Variant::PhiJepa => vec![
            ("clean_weight", n(0.5)),
            ("p_corrupt", n(1.0)),
            ("gain_std", n(0.1)),
            ("noise_std", n(0.1)),
        ],
        Variant::HarJepa => vec![
            ("sim_weight", n(1.0)),
            ("var_weight", n(5.0)),
            ("cov_weight", n(0.2)),
            ("norm_weight", n(0.1)),
            ("gamma", n(0.5)),
            ("dispersion", n(0.3)),
        ],
        Variant::ScJepa => vec![
            ("n_codes", n(128.0)),
            ("temperature", n(0.1)),
            ("fine_weight", n(1.0)),
            ("coarse_weight", n(0.5)),
            ("mse_weight", n(0.1)),
            ("emb_weight", n(1.0)),
            ("com_weight", n(0.25)),
            ("ent_sample_weight", n(0.005)),
            ("ent_batch_weight", n(0.01)),
            ("rec_weight_start", n(0.5)),
            ("rec_weight_end", n(0.1)),
            ("instance_norm", Bool(true)),
        ],
        Variant::LindJepa => vec![
            ("lin_share", n(0.25)),
            ("var_weight", n(0.10)),
            ("corr_weight", n(0.01)),
            ("sigreg_weight", n(0.09)),
        ],
        Variant::SvReg => vec![
            ("reg_weight", n(10.0)),
            ("slow_weight", n(1.0)),
            ("slow_share", n(0.125)),
            ("gate_init", n(0.1)),
        ],
        Variant::Sadl => vec![
            ("sigreg_weight", n(0.03)),
            ("supply_weight", n(0.01)),
            ("alpha", n(0.5)),
            ("gamma", n(9.0)),
            ("rho", n(1e-3)),
            ("eps", n(1e-6)),
        ],
        Variant::HitsJepa => vec![
            ("spec_weight", n(0.1)),
            ("ac_weight", n(1.0)),
            ("huber_delta", n(1.0)),
        ],
        Variant::ReJepa => vec![
            ("context_weight", n(0.5)),
            ("var_weight", n(1e-3)),
            ("cov_weight", n(1e-4)),
            ("amp_weight", n(1.0)),
            ("phase_weight", n(1.0)),
            ("phase_cap", n(4.0)),
            ("warmup", n(0.025)),
            ("max_levels", n(4.0)),
        ],
        Variant::MadJepa => vec![
            ("stage_shares", List(vec![0.4, 0.5, 0.1])),
            ("weights", List(vec![0.45, 0.45, 0.10])),
            ("max_segments", n(3.0)),
            ("shift", List(vec![0.5, 2.0])),
        ],
        Variant::MidJepa => vec![("sigreg_weight", n(0.09)), ("hidden_mult", n(4.0))],
        Variant::Dpc => vec![
            ("noise_shift", n(13.0)),
            ("tau_min", n(0.05)),
            ("latent_weight", n(1.0)),
            ("skip_weight", n(1.0)),
            ("score_tau", n(1.0)),
        ],
        Variant::ScoreJepa => vec![
            ("n_levels", n(1000.0)),
            ("beta", List(vec![1e-4, 0.02])),
            ("max_context", n(3.0)),
            ("max_horizon", n(5.0)),
            ("high_from", n(0.7)),
            ("high_share", n(0.5)),
            ("hinge_weight", n(0.1)),
            ("score_levels", List(vec![500.0, 800.0])),
        ],
        Variant::Glimpse => vec![("signal_weight", n(1.0))],
        Variant::DecJepa => vec![
            ("recon_weight", n(1.0)),
            ("p_corrupt", n(0.5)),
            ("cutoff", List(vec![0.15, 0.4])),
            ("dec_layers", n(2.0)),
        ],
        Variant::StrokeJepa => vec![("var_weight", n(0.1)), ("gamma", n(0.5))],
        Variant::TdCare => vec![
            ("sigreg_weight", n(0.1)),
            ("temp_weight", n(8.0)),
            ("care_weight", n(1.0)),
            ("hard_share", n(0.3)),
            ("gap", Auto),
        ],
        Variant::Intact4Od => vec![
            ("sigreg_weight", n(0.02)),
            ("inv_weight", n(0.1)),
            ("goal_weight", n(0.05)),
            ("head_width", Auto),
            ("pred_score", Text("latent".into())),
        ],
        Variant::AdaJepa => vec![
            ("curv_weight", n(0.1)),
            ("adapt_lr", n(5e-4)),
            ("adapt_encoder_lr", n(1e-5)),
            ("adapt_steps", n(1.0)),
            ("buffer", n(5.0)),
            ("adapt_every", n(1.0)),
        ],
        Variant::ReWm => vec![("sigreg_weight", n(0.18)), ("backward_weight", n(1.0))],
        Variant::MigReg => vec![
            ("reg_weight", n(0.09)),
            ("subspace_dim", Auto),
            ("n_bases", n(4.0)),
        ],
        Variant::ApJepa => vec![("reg_weight", n(0.01)), ("pair_weight", n(1.0))],
        Variant::PhaseJepa => vec![
            ("pred_weight", n(0.1)),
            ("sigreg_weight", n(0.9)),
            ("freq_min", n(0.005)),
            ("freq_max", n(0.2)),
            ("max_gap", n(32.0)),
            ("n_pairs", n(4.0)),
            ("curriculum", n(0.5)),
            ("pred_score", Text("error".into())),
        ],
        Variant::PiReg => vec![("reg_weight", n(2.4)), ("cov_weight", n(1.0))],
        Variant::Atlas => vec![("reg_weight", n(3.0)), ("relational_weight", n(0.1))],
        Variant::L2Wm => vec![
            ("reg_weight", n(3.0)),
            ("rank", Auto),
            ("n_op_heads", n(4.0)),
            ("history", n(3.0)),
            ("rollout", n(5.0)),
        ],
        Variant::Ananke => vec![
            ("reg_weight", n(0.09)),
            ("ref_batch", n(128.0)),
            ("radial_weight", n(0.25)),
            ("rollout", n(4.0)),
        ],
    }
}

/// Build the network of `variant`, drawing the initial weights from `b`.
pub(crate) fn build(variant: Variant, s: &Spec, b: &mut Builder) -> Result<Box<dyn Version>> {
    use next_latent::Kind;
    Ok(match variant {
        Variant::LeJepa
        | Variant::VicReg
        | Variant::KerJepa
        | Variant::LpJepa
        | Variant::LambdaJepa
        | Variant::PiReg => Box::new(shared::SharedEncoder::new(variant, s, b)?),
        Variant::IJepa | Variant::VJepa => Box::new(ema::IJepa::new(variant, s, b)),
        Variant::CJepa => Box::new(ema::CJepa::new(s, b)),
        Variant::SJepa => Box::new(ema::SJepa::new(s, b)),
        Variant::NJepa => Box::new(ema::NJepa::new(s, b)),
        Variant::GmmJepa => Box::new(ema::GmmJepa::new(s, b)),
        Variant::Variational => Box::new(ema::Variational::new(s, b)),
        Variant::PhiJepa => Box::new(ema::PhiJepa::new(s, b)),
        Variant::HarJepa => Box::new(ema::HarJepa::new(s, b)),
        Variant::HitsJepa => Box::new(ema::HitsJepa::new(s, b)),
        Variant::Salt => Box::new(shared::Salt::new(s, b)),
        Variant::StstJepa => Box::new(shared::StstJepa::new(s, b)),
        Variant::TsJepa => Box::new(tsjepa::TsJepa::new(s, b)),
        Variant::TJepa => Box::new(tjepa::TJepa::new(s, b)),
        Variant::VJepa21 => Box::new(dense::VJepa21::new(s, b)),
        Variant::ReJepa => Box::new(dense::ReJepa::new(s, b)),
        Variant::LeNepa => Box::new(next_latent::LeNepa::new(s, b)),
        Variant::LeWm => Box::new(next_latent::NextLatent::new(Kind::LeWm, s, b)?),
        Variant::LogCosh => Box::new(next_latent::NextLatent::new(Kind::LogCosh, s, b)?),
        Variant::Straight => Box::new(next_latent::NextLatent::new(Kind::Straight, s, b)?),
        Variant::SubJepa => Box::new(next_latent::NextLatent::new(Kind::SubJepa, s, b)?),
        Variant::MotionJepa => Box::new(next_latent::NextLatent::new(Kind::Motion, s, b)?),
        Variant::LindJepa => Box::new(next_latent::NextLatent::new(Kind::Lind, s, b)?),
        Variant::SvReg => Box::new(next_latent::NextLatent::new(Kind::SvReg, s, b)?),
        Variant::Sadl => Box::new(next_latent::NextLatent::new(Kind::Sadl, s, b)?),
        Variant::Hepa => Box::new(hepa::Hepa::new(s, b)),
        Variant::CfJepa => Box::new(cfjepa::CfJepa::new(s, b)?),
        Variant::ScJepa => Box::new(scjepa::ScJepa::new(s, b)),
        Variant::MadJepa => Box::new(madjepa::MadJepa::new(s, b)),
        Variant::MidJepa => Box::new(midjepa::MidJepa::new(s, b)?),
        Variant::Dpc => Box::new(dpc::Dpc::new(s, b)),
        Variant::ScoreJepa => Box::new(scorejepa::ScoreJepa::new(s, b)),
        Variant::Glimpse => Box::new(late::Glimpse::new(s, b)),
        Variant::DecJepa => Box::new(late::DecJepa::new(s, b)?),
        Variant::StrokeJepa => Box::new(late::StrokeJepa::new(s, b)),
        Variant::TdCare => Box::new(next_latent::NextLatent::new(Kind::TdCare, s, b)?),
        Variant::Intact4Od => Box::new(next_latent::NextLatent::new(Kind::Intact, s, b)?),
        Variant::AdaJepa => Box::new(next_latent::NextLatent::new(Kind::Ada, s, b)?),
        Variant::ReWm => Box::new(next_latent::NextLatent::new(Kind::ReWm, s, b)?),
        Variant::MigReg => Box::new(next_latent::NextLatent::new(Kind::MigReg, s, b)?),
        Variant::ApJepa => Box::new(apjepa::ApJepa::new(s, b)),
        Variant::PhaseJepa => Box::new(phasejepa::PhaseJepa::new(s, b)?),
        Variant::Atlas => Box::new(next_latent::NextLatent::new(Kind::Atlas, s, b)?),
        Variant::L2Wm => Box::new(l2wm::L2Wm::new(s, b)?),
        Variant::Ananke => Box::new(ananke::Ananke::new(s, b)?),
    })
}
