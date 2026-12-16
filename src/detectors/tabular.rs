//! The two detectors for rows of features.

use super::{check_input, check_training, fit_state, Embeddings, Scale, Standardiser};
use crate::config::{
    check_heads, check_positive, check_range, invalid, Criterion, Progress, Result, Schedule,
    Score, TargetMode,
};
use crate::linalg::{mahalanobis, ridge_precision, scatter, Gaussian};
use crate::masks::{
    eval_masks, eval_tjepa_masks, sample_masks, sample_tjepa_masks, sample_tjepa_sizes,
    tjepa_size_ranges, MaskMode, MaskSet, SizeRanges,
};
use crate::nn::layers::StackSize;
use crate::nn::optim::{cosine_lr, Adam, Decay};
use crate::nn::{cpu, Builder, EmaPair, Graph, Store, TrainState};
use crate::regs::{l1, mse, sigreg};
use crate::rng::{batches_per_epoch, BatchSampler, TorchRng};
use crate::train::{on_few_threads, optimise, Diverged, Reporter, Scorer, Tokens};
use crate::variants::{JepaNet, Loss, NetSize, TJepaNet, TJepaSize, Target};
use burn::tensor::Tensor;
use pyod_rs::base::FitState;
use pyod_rs::{Detector, Matrix, OdError};
use serde::{Deserialize, Serialize};
use std::ops::Range;

/// Options of [`JepaOd`].
///
/// Fill in the rest from the default, as for
/// [`TsJepaConfig`](crate::TsJepaConfig).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct JepaConfig {
    /// Expected share of outliers, which sets the threshold.
    pub contamination: f64,
    /// Standardise the features with the mean and standard deviation of the
    /// training data.
    pub preprocessing: bool,
    /// Learning rate.
    pub lr: f64,
    /// Passes over the training rows. Zero keeps the untrained network.
    pub epochs: usize,
    /// Rows per training step.
    pub batch_size: usize,
    /// L2 penalty of the optimiser (Adam).
    pub weight_decay: f64,
    /// The loss between predicted and actual embeddings.
    pub criterion: Criterion,
    /// Width of the embeddings.
    pub d_model: usize,
    /// Attention heads of the encoder.
    pub n_heads: usize,
    /// Depth of the encoder.
    pub n_layers: usize,
    /// Depth of the predictor.
    pub pred_layers: usize,
    /// Dropout during training.
    pub dropout: f64,
    /// Upper limit of the number of tokens. More features are grouped.
    pub max_tokens: usize,
    /// Share of the tokens that is hidden.
    pub mask_ratio: f64,
    /// Which tokens are hidden.
    pub mask_mode: MaskMode,
    /// Masks that are averaged when scoring.
    pub n_mask_samples: usize,
    /// How the embeddings are kept from collapsing.
    pub target_mode: TargetMode,
    /// Weight of SIGReg.
    pub sigreg_weight: f64,
    /// Random projections of SIGReg.
    pub sigreg_slices: usize,
    /// Momentum of the target encoder at the start of training.
    pub ema_momentum: f64,
    /// Weight of an additional reconstruction of the features.
    pub recon_weight: f64,
    /// The anomaly score: [`Score::Pred`], [`Score::Embed`] or
    /// [`Score::Combined`].
    pub score: Score,
    /// Standardise the prediction errors of every token, so that features that
    /// nothing predicts do not dominate.
    pub error_norm: bool,
    /// Let the learning rate fall along a cosine.
    pub lr_schedule: bool,
    /// Largest norm of the gradient; `None` does not clip.
    pub grad_clip: Option<f64>,
    /// Normalised encoder output. Leave it off: it can invert the scores of
    /// extreme inputs.
    pub encoder_norm: bool,
    /// Seed of all random choices.
    pub random_state: u32,
}

impl Default for JepaConfig {
    fn default() -> Self {
        JepaConfig {
            contamination: 0.1,
            preprocessing: true,
            lr: 1e-3,
            epochs: 30,
            batch_size: 64,
            weight_decay: 1e-4,
            criterion: Criterion::Mse,
            d_model: 64,
            n_heads: 4,
            n_layers: 2,
            pred_layers: 1,
            dropout: 0.0,
            max_tokens: 64,
            mask_ratio: 0.3,
            mask_mode: MaskMode::Random,
            n_mask_samples: 8,
            target_mode: TargetMode::Sigreg,
            sigreg_weight: 0.05,
            sigreg_slices: 128,
            ema_momentum: 0.996,
            recon_weight: 0.0,
            score: Score::Combined,
            error_norm: true,
            lr_schedule: true,
            grad_clip: Some(1.0),
            encoder_norm: false,
            random_state: 42,
        }
    }
}

/// Options of [`TJepaOd`]. The defaults of the network and the masks are those
/// of the released T-JEPA code, the training budget is that of [`JepaConfig`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct TJepaConfig {
    /// Expected share of outliers, which sets the threshold.
    pub contamination: f64,
    /// Standardise the features with the mean and standard deviation of the
    /// training data.
    pub preprocessing: bool,
    /// Highest learning rate.
    pub lr: f64,
    /// Passes over the training rows. Zero keeps the untrained network.
    pub epochs: usize,
    /// Rows per training step.
    pub batch_size: usize,
    /// L2 penalty of the optimiser (Adam).
    pub weight_decay: f64,
    /// The loss between predicted and actual embeddings.
    pub criterion: Criterion,
    /// Width of the embeddings.
    pub d_model: usize,
    /// Attention heads of the encoder.
    pub n_heads: usize,
    /// Depth of the encoder.
    pub n_layers: usize,
    /// Width of the feed-forward layers of the encoder.
    pub dim_feedforward: usize,
    /// Dropout during training.
    pub dropout: f64,
    /// Width of the predictor.
    pub pred_dim: usize,
    /// Attention heads of the predictor.
    pub pred_heads: usize,
    /// Depth of the predictor.
    pub pred_layers: usize,
    /// Width of the feed-forward layers of the predictor.
    pub pred_feedforward: usize,
    /// Upper limit of the number of tokens. More features are grouped.
    pub max_tokens: usize,
    /// Smallest and largest share of the tokens that the context encoder sees.
    pub ctx_share: (f64, f64),
    /// Smallest and largest share of the tokens in a target mask.
    pub tgt_share: (f64, f64),
    /// Target masks per row in training.
    pub n_pred_masks: usize,
    /// Number of `[REG]` tokens.
    pub n_reg_tokens: usize,
    /// Momentum of the target encoder at the start of training.
    pub ema_momentum: f64,
    /// Epochs in which the learning rate rises linearly.
    pub warmup_epochs: usize,
    /// Masks that are averaged when scoring.
    pub n_mask_samples: usize,
    /// The anomaly score: [`Score::Pred`], [`Score::Embed`] or
    /// [`Score::Combined`].
    pub score: Score,
    /// Standardise the prediction errors of every token.
    pub error_norm: bool,
    /// Let the learning rate fall to zero along a cosine after the warm-up.
    pub lr_schedule: bool,
    /// Largest norm of the gradient; `None` does not clip.
    pub grad_clip: Option<f64>,
    /// True is T-JEPA as published, with a normalised encoder output.
    pub encoder_norm: bool,
    /// Seed of all random choices.
    pub random_state: u32,
}

impl Default for TJepaConfig {
    fn default() -> Self {
        TJepaConfig {
            contamination: 0.1,
            preprocessing: true,
            lr: 1e-3,
            epochs: 30,
            batch_size: 64,
            weight_decay: 0.0,
            criterion: Criterion::Mse,
            d_model: 64,
            n_heads: 8,
            n_layers: 4,
            dim_feedforward: 256,
            dropout: 0.1,
            pred_dim: 64,
            pred_heads: 4,
            pred_layers: 2,
            pred_feedforward: 256,
            max_tokens: 64,
            ctx_share: (0.2, 0.4),
            tgt_share: (0.2, 0.4),
            n_pred_masks: 4,
            n_reg_tokens: 1,
            ema_momentum: 0.996,
            warmup_epochs: 1,
            n_mask_samples: 8,
            score: Score::Combined,
            error_norm: true,
            lr_schedule: true,
            grad_clip: Some(1.0),
            encoder_norm: true,
            random_state: 42,
        }
    }
}

/// How the features are cut into tokens.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Layout {
    n_features: usize,
    n_tokens: usize,
    token_dim: usize,
}

impl Layout {
    fn new(n_features: usize, max_tokens: usize) -> Self {
        let token_dim = n_features.div_ceil(n_features.min(max_tokens));
        Layout {
            n_features,
            n_tokens: n_features.div_ceil(token_dim),
            token_dim,
        }
    }

    /// Standardised rows, filled up with zeros to whole tokens.
    fn tokens(&self, scaler: &Standardiser, x: &Matrix) -> Tokens {
        let width = self.n_tokens * self.token_dim;
        let mut values = Vec::with_capacity(x.len() * width);
        for row in scaler.apply(x).chunks_exact(self.n_features) {
            values.extend_from_slice(row);
            values.resize(values.len() + width - self.n_features, 0.0);
        }
        Tokens {
            values,
            n_tokens: self.n_tokens,
            token_dim: self.token_dim,
        }
    }
}

/// The two networks behind one interface.
#[derive(Debug, Clone)]
enum Net {
    Jepa(Box<JepaNet>),
    TJepa(Box<TJepaNet>),
}

impl Net {
    fn errors(&self, g: &Graph, x: Tensor<3>, masks: &MaskSet) -> (Tensor<3>, Tensor<3>) {
        match self {
            Net::Jepa(n) => n.errors(g, x, masks),
            Net::TJepa(n) => n.errors(g, x, masks),
        }
    }

    fn ema_pair(&self) -> Option<EmaPair> {
        match self {
            Net::Jepa(n) => Some(n.ema(Schedule::Linear)?.pairs.remove(0)),
            Net::TJepa(n) => Some(n.ema_pair()),
        }
    }
}

/// What the training loop needs from a configuration.
struct Plan<'a> {
    contamination: f64,
    /// Learning rate of a step, from the epoch, the step and the steps per
    /// epoch.
    schedule: &'a (dyn Fn(usize, usize, usize) -> f64 + Sync),
    /// Loss of a batch. It draws the masks from the generator it gets.
    loss: &'a (dyn Fn(&Net, &Graph, Tensor<3>, &mut TorchRng) -> Loss + Sync),
    epochs: usize,
    batch_size: usize,
    weight_decay: f64,
    grad_clip: Option<f64>,
    ema_momentum: f64,
    seed: u64,
}

/// Everything that fitting determines.
#[derive(Debug, Clone)]
pub(crate) struct TabularFitted {
    net: Net,
    masks: MaskSet,
    layout: Layout,
    batch_size: usize,
    error_norm: bool,
    pub store: Store,
    pub standardiser: Standardiser,
    /// Prediction error of every token on the training data.
    pub error_scales: Vec<Scale>,
    /// Mean embedding of every token and the precision matrix they share.
    pub gaussian: Gaussian,
    pub pred_scale: Scale,
    pub embed_scale: Scale,
    /// One state per score.
    pub states: Vec<(Score, FitState)>,
}

/// The prediction and the embedding score of every row.
struct Components {
    pred: Vec<f64>,
    embed: Vec<f64>,
}

/// The errors and embeddings of all training rows, one vector per row.
struct TrainRaw {
    errors: Vec<f32>,
    embeddings: Vec<f32>,
}

const SCORES: [Score; 3] = [Score::Pred, Score::Embed, Score::Combined];

impl TabularFitted {
    fn run(
        &self,
        data: &Tokens,
        mut sink: impl FnMut(Range<usize>, &[f32], &[f32]) -> Result<()>,
    ) -> Result<()> {
        let scorer = Scorer {
            bound: self.store.bind(&cpu(), |_| false),
            masks: &self.masks,
            errors: &|g, x, m| self.net.errors(g, x, m),
        };
        let l = data.n_tokens * data.token_dim;
        let rows = |r: Range<usize>| Tokens {
            values: data.values[r.start * l..r.end * l].to_vec(),
            ..*data
        };
        scorer.run(data.len(), self.batch_size, rows, |r, raw| {
            sink(r, &raw.errors, &raw.embeddings)
        })
    }

    fn dim(&self) -> usize {
        self.gaussian.precision.len().isqrt()
    }

    /// Both scores of rows from their errors (masks x hidden tokens values each)
    /// and embeddings.
    fn components(&self, errors: &[f32], embeddings: &[f32]) -> Components {
        let tgt = &self.masks.tgt.data;
        let pred = errors.chunks_exact(tgt.len()).map(|row| {
            let values = row.iter().zip(tgt).map(|(e, t)| {
                let e = f64::from(*e);
                if self.error_norm {
                    self.error_scales[*t].apply(e)
                } else {
                    e
                }
            });
            values.sum::<f64>() / tgt.len() as f64
        });
        let d = self.dim();
        let tokens = self.layout.n_tokens;
        let mut diff = vec![0.0; d];
        let embed = embeddings.chunks_exact(tokens * d).map(|row| {
            let parts = row.chunks_exact(d).zip(self.gaussian.mean.chunks_exact(d));
            let sum: f64 = parts
                .map(|(h, m)| {
                    for ((t, h), m) in diff.iter_mut().zip(h).zip(m) {
                        *t = f64::from(*h) - m;
                    }
                    mahalanobis(&diff, &self.gaussian.precision)
                })
                .sum();
            sum / tokens as f64
        });
        Components {
            pred: pred.collect(),
            embed: embed.collect(),
        }
    }

    fn combine(&self, c: &Components, score: Score) -> Vec<f64> {
        match score {
            Score::Pred => c.pred.clone(),
            Score::Embed => c.embed.clone(),
            _ => {
                let both = c.pred.iter().zip(&c.embed);
                both.map(|(p, e)| 0.5 * (self.pred_scale.apply(*p) + self.embed_scale.apply(*e)))
                    .collect()
            }
        }
    }

    /// Error statistics per token and the Gaussian of the embeddings, from the
    /// given rows.
    fn calibrate(&mut self, raw: &TrainRaw, rows: &[usize], d: usize) -> Result<()> {
        let tgt = &self.masks.tgt.data;
        let tokens = self.layout.n_tokens;
        let (mut s1, mut s2, mut count) = (vec![0.0; tokens], vec![0.0; tokens], vec![0.0; tokens]);
        for &r in rows {
            let row = &raw.errors[r * tgt.len()..(r + 1) * tgt.len()];
            for (e, &t) in row.iter().zip(tgt) {
                let e = f64::from(*e);
                s1[t] += e;
                s2[t] += e * e;
                count[t] += 1.0;
            }
        }
        // tokens that no scoring mask hides get the statistics of all tokens
        let n: f64 = count.iter().sum();
        let mean = s1.iter().sum::<f64>() / n;
        let std = (s2.iter().sum::<f64>() / n - mean * mean).max(1e-12).sqrt();
        self.error_scales = (0..tokens)
            .map(|t| {
                if count[t] == 0.0 {
                    return Scale { mean, std };
                }
                let m = s1[t] / count[t];
                let s = (s2[t] / count[t] - m * m).max(0.0).sqrt();
                Scale {
                    mean: m,
                    std: if s > 1e-8 { s } else { std.max(1e-8) },
                }
            })
            .collect();

        // the covariance is shared by the tokens, the means are not
        let width = tokens * d;
        let mut means = vec![0.0; width];
        for &r in rows {
            let row = &raw.embeddings[r * width..(r + 1) * width];
            means
                .iter_mut()
                .zip(row)
                .for_each(|(m, v)| *m += f64::from(*v));
        }
        means.iter_mut().for_each(|m| *m /= rows.len() as f64);
        let centred: Vec<f32> = rows
            .iter()
            .flat_map(|&r| {
                raw.embeddings[r * width..(r + 1) * width]
                    .iter()
                    .zip(&means)
            })
            .map(|(v, m)| (f64::from(*v) - m) as f32)
            .collect();
        let mut cov = scatter(&centred, d, &vec![0.0; d]);
        let scale = 1.0 / (rows.len() * tokens).saturating_sub(1).max(1) as f64;
        cov.iter_mut().for_each(|v| *v *= scale);
        self.gaussian = Gaussian {
            precision: ridge_precision(cov, d).map_err(Diverged::from)?,
            mean: means,
        };
        Ok(())
    }

    pub(crate) fn state(&self, score: Score) -> Option<&FitState> {
        self.states
            .iter()
            .find(|(s, _)| *s == score)
            .map(|(_, f)| f)
    }

    /// Returns the state with the generator as training leaves it.
    fn train(
        &mut self,
        data: &Tokens,
        global: TorchRng,
        plan: &Plan,
        mut report: Option<Reporter>,
    ) -> Result<TrainState> {
        let n = data.len();
        let device = cpu().autodiff();
        let drop_last = n >= plan.batch_size;
        let steps = (n / plan.batch_size).max(1);
        let total = (plan.epochs * steps).max(1);
        let state = TrainState::new(global);
        let mut rng = TorchRng::new(plan.seed);
        let mut optimiser = Adam::new(&self.store, Decay::L2(plan.weight_decay));
        let ema = self.net.ema_pair();
        let mut done = 0;
        for epoch in 0..plan.epochs {
            let mut batches = BatchSampler::from_global(
                &mut state.dropout.borrow_mut(),
                n,
                plan.batch_size,
                drop_last,
            );
            let mut sum = 0.0;
            while let Some(rows) = batches.next_batch(None) {
                let bound = self.store.bind(&device, |_| true);
                let x = data.select(&rows, &device);
                let value = (plan.loss)(&self.net, &Graph::training(&bound, &state), x, &mut rng);
                let lr = (plan.schedule)(epoch, done, steps);
                sum += optimise(
                    &mut self.store,
                    &bound,
                    &state,
                    value,
                    &mut optimiser,
                    lr,
                    plan.grad_clip,
                )?;
                if let Some(pair) = &ema {
                    let frac = (done as f64 / total as f64).min(1.0);
                    let m = Schedule::Linear.at(plan.ema_momentum, 1.0, frac);
                    self.store.ema(pair, m);
                }
                done += 1;
            }
            if let Some(report) = &mut report {
                report(&Progress {
                    stage: "train",
                    epoch: epoch + 1,
                    epochs: plan.epochs,
                    loss: sum / batches_per_epoch(n, plan.batch_size, drop_last).max(1) as f64,
                });
            }
        }
        Ok(state)
    }

    /// Train, calibrate and score the training data. `global` is the generator
    /// that drew the initial weights; it goes on with dropout and the order of
    /// the batches.
    fn fit(
        &mut self,
        data: &Tokens,
        global: TorchRng,
        plan: &Plan,
        report: Option<Reporter>,
    ) -> Result<()> {
        let n = data.len();
        let drop_last = n >= plan.batch_size;
        let state = on_few_threads(|| self.train(data, global, plan, report))?;

        // PyOD calibrates with the shuffling loader of the training: two epochs
        // of it, each without the rows of a last partial batch
        let epoch_rows = || {
            let mut global = state.dropout.borrow_mut();
            let mut batches = BatchSampler::from_global(&mut global, n, plan.batch_size, drop_last);
            let mut rows = Vec::with_capacity(n);
            while let Some(b) = batches.next_batch(None) {
                rows.extend(b);
            }
            rows
        };
        let mut raw = TrainRaw {
            errors: Vec::new(),
            embeddings: Vec::new(),
        };
        self.run(data, |_, errors, embeddings| {
            raw.errors.extend_from_slice(errors);
            raw.embeddings.extend_from_slice(embeddings);
            Ok(())
        })?;
        let d = raw.embeddings.len() / (n * data.n_tokens);
        self.calibrate(&raw, &epoch_rows(), d)?;
        let all = self.components(&raw.errors, &raw.embeddings);
        let rows = epoch_rows();
        self.pred_scale = Scale::of(rows.iter().map(|&r| all.pred[r]));
        self.embed_scale = Scale::of(rows.iter().map(|&r| all.embed[r]));
        let scored = vec![true; n];
        self.states = SCORES
            .map(|s| {
                (
                    s,
                    fit_state(self.combine(&all, s), &scored, plan.contamination),
                )
            })
            .to_vec();
        Ok(())
    }

    fn decision_function(&self, x: &Matrix, score: Score) -> Result<Vec<f64>> {
        let mut out = Vec::with_capacity(x.len());
        self.run(&self.tokens(x)?, |_, errors, embeddings| {
            out.extend(self.combine(&self.components(errors, embeddings), score));
            Ok(())
        })?;
        Ok(out)
    }

    fn tokens(&self, x: &Matrix) -> Result<Tokens> {
        let got = check_input(x)?;
        let expected = self.layout.n_features;
        if got != expected {
            return Err(OdError::DimensionMismatch { expected, got });
        }
        Ok(self.layout.tokens(&self.standardiser, x))
    }

    fn embeddings(&self, x: &Matrix) -> Result<Embeddings> {
        let mut values = Vec::new();
        self.run(&self.tokens(x)?, |_, _, embeddings| {
            values.extend_from_slice(embeddings);
            Ok(())
        })?;
        let tokens = self.layout.n_tokens;
        Ok(Embeddings {
            shape: [x.len(), tokens, values.len() / (x.len() * tokens)],
            values,
        })
    }
}

fn criterion(kind: Criterion, pred: Tensor<3>, target: Tensor<3>) -> Tensor<1> {
    match kind {
        Criterion::Mse => mse(pred, target),
        Criterion::Mae => l1(pred, target),
    }
}

fn check_tabular_score(score: Score) -> Result<()> {
    if SCORES.contains(&score) {
        return Ok(());
    }
    Err(invalid(format!(
        "the score {score:?} is for time series; use Pred, Embed or Combined"
    )))
}

fn check_layout(n_features: usize, max_tokens: usize) -> Result<Layout> {
    check_positive("max_tokens", max_tokens)?;
    let layout = Layout::new(n_features, max_tokens);
    if layout.n_tokens < 2 {
        return Err(invalid(
            "at least 2 features (and max_tokens >= 2) are needed to form a context and a target",
        ));
    }
    Ok(layout)
}

fn empty(
    net: Net,
    masks: MaskSet,
    layout: Layout,
    store: Store,
    batch: usize,
    norm: bool,
) -> TabularFitted {
    let unit = Scale {
        mean: 0.0,
        std: 1.0,
    };
    TabularFitted {
        net,
        masks,
        layout,
        batch_size: batch,
        error_norm: norm,
        store,
        standardiser: Standardiser::identity(layout.n_features),
        error_scales: vec![unit; layout.n_tokens],
        gaussian: Gaussian::default(),
        pred_scale: unit,
        embed_scale: unit,
        states: Vec::new(),
    }
}

impl JepaConfig {
    fn validate(&self) -> Result<()> {
        check_heads(self.d_model, self.n_heads)?;
        for (name, v) in [
            ("batch_size", self.batch_size),
            ("n_layers", self.n_layers),
            ("pred_layers", self.pred_layers),
            ("n_mask_samples", self.n_mask_samples),
            ("sigreg_slices", self.sigreg_slices),
        ] {
            check_positive(name, v)?;
        }
        check_training(self.contamination, self.lr, self.dropout, self.grad_clip)?;
        let unit = |v: f64| (0.0..=1.0).contains(&v);
        let share = self.mask_ratio > 0.0 && self.mask_ratio < 1.0;
        check_range("mask_ratio", self.mask_ratio, share, "in (0, 1)")?;
        check_range(
            "sigreg_weight",
            self.sigreg_weight,
            unit(self.sigreg_weight),
            "in [0, 1]",
        )?;
        check_range(
            "ema_momentum",
            self.ema_momentum,
            unit(self.ema_momentum),
            "in [0, 1]",
        )?;
        check_range(
            "recon_weight",
            self.recon_weight,
            self.recon_weight >= 0.0,
            "at least 0",
        )?;
        check_range(
            "weight_decay",
            self.weight_decay,
            self.weight_decay >= 0.0,
            "at least 0",
        )?;
        check_tabular_score(self.score)
    }

    /// The untrained detector and the state of the generator after the initial
    /// weights were drawn.
    pub(crate) fn skeleton(&self, n_features: usize) -> Result<(TabularFitted, TorchRng)> {
        self.validate()?;
        let layout = check_layout(n_features, self.max_tokens)?;
        let seed = u64::from(self.random_state);
        let encoder = StackSize {
            dim: self.d_model,
            heads: self.n_heads,
            layers: self.n_layers,
            feedforward: 2 * self.d_model,
            dropout: self.dropout,
        };
        let size = NetSize {
            n_tokens: layout.n_tokens,
            token_dim: layout.token_dim,
            encoder,
            predictor: encoder.narrow_predictor(self.pred_layers),
            encoder_norm: self.encoder_norm,
            reconstruct: self.recon_weight > 0.0,
        };
        let mode = match self.target_mode {
            TargetMode::Sigreg => Target::Shared,
            TargetMode::Ema => Target::Ema,
        };
        let mut b = Builder::new(TorchRng::new(seed));
        let net = Net::Jepa(Box::new(JepaNet::new(size, &mut b, mode)));
        let n_mask = self.n_mask(layout.n_tokens);
        let mut rng = TorchRng::new(seed + 1);
        let masks = eval_masks(
            layout.n_tokens,
            n_mask,
            self.mask_mode,
            Some(self.n_mask_samples),
            &mut rng,
        );
        let fitted = empty(
            net,
            masks,
            layout,
            b.store,
            self.batch_size,
            self.error_norm,
        );
        Ok((fitted, b.rng))
    }

    fn n_mask(&self, n_tokens: usize) -> usize {
        ((self.mask_ratio * n_tokens as f64).round_ties_even() as usize).clamp(1, n_tokens - 1)
    }
}

impl TJepaConfig {
    fn validate(&self) -> Result<()> {
        check_heads(self.d_model, self.n_heads)?;
        check_positive("pred_heads", self.pred_heads)?;
        check_positive("pred_dim", self.pred_dim)?;
        if !self.pred_dim.is_multiple_of(self.pred_heads) {
            return Err(invalid(format!(
                "pred_dim ({}) must be a multiple of pred_heads ({})",
                self.pred_dim, self.pred_heads
            )));
        }
        for (name, v) in [
            ("batch_size", self.batch_size),
            ("n_layers", self.n_layers),
            ("pred_layers", self.pred_layers),
            ("dim_feedforward", self.dim_feedforward),
            ("pred_feedforward", self.pred_feedforward),
            ("n_mask_samples", self.n_mask_samples),
            ("n_pred_masks", self.n_pred_masks),
        ] {
            check_positive(name, v)?;
        }
        check_training(self.contamination, self.lr, self.dropout, self.grad_clip)?;
        for (name, (lo, hi)) in [("ctx_share", self.ctx_share), ("tgt_share", self.tgt_share)] {
            if !(0.0 < lo && lo <= hi && hi < 1.0) {
                return Err(invalid(format!(
                    "{name} must be a smallest and a largest share in (0, 1), got ({lo}, {hi})"
                )));
            }
        }
        let momentum = (0.0..=1.0).contains(&self.ema_momentum);
        check_range("ema_momentum", self.ema_momentum, momentum, "in [0, 1]")?;
        check_range(
            "weight_decay",
            self.weight_decay,
            self.weight_decay >= 0.0,
            "at least 0",
        )?;
        check_tabular_score(self.score)
    }

    fn ranges(&self, n_tokens: usize) -> SizeRanges {
        tjepa_size_ranges(n_tokens, self.ctx_share, self.tgt_share)
    }

    pub(crate) fn skeleton(&self, n_features: usize) -> Result<(TabularFitted, TorchRng)> {
        self.validate()?;
        let layout = check_layout(n_features, self.max_tokens)?;
        let seed = u64::from(self.random_state);
        let size = TJepaSize {
            n_tokens: layout.n_tokens,
            token_dim: layout.token_dim,
            encoder: StackSize {
                dim: self.d_model,
                heads: self.n_heads,
                layers: self.n_layers,
                feedforward: self.dim_feedforward,
                dropout: self.dropout,
            },
            predictor: StackSize {
                dim: self.pred_dim,
                heads: self.pred_heads,
                layers: self.pred_layers,
                feedforward: self.pred_feedforward,
                dropout: self.dropout,
            },
            n_reg_tokens: self.n_reg_tokens,
            encoder_norm: self.encoder_norm,
        };
        let mut b = Builder::new(TorchRng::new(seed));
        let net = Net::TJepa(Box::new(TJepaNet::new(&size, &mut b)));
        // the scoring masks have the middle of the sizes used in training
        let r = self.ranges(layout.n_tokens);
        let middle = |(lo, hi): (usize, usize)| ((lo + hi) as f64 / 2.0).round_ties_even() as usize;
        let n_ctx = middle(r.ctx);
        let n_tgt = middle(r.tgt).min(layout.n_tokens - n_ctx);
        let mut rng = TorchRng::new(seed + 1);
        let masks = eval_tjepa_masks(layout.n_tokens, n_ctx, n_tgt, self.n_mask_samples, &mut rng);
        let fitted = empty(
            net,
            masks,
            layout,
            b.store,
            self.batch_size,
            self.error_norm,
        );
        Ok((fitted, b.rng))
    }
}

/// Outlier detector for rows of features.
///
/// Every feature is a token. A small Transformer embeds the visible tokens of a
/// row, a predictor guesses the embeddings of the hidden ones, and a row is an
/// outlier if the guess is bad or if its embeddings lie far from those of the
/// training data. The embeddings are kept from collapsing by SIGReg (LeJEPA) or
/// by a moving-average target encoder.
///
/// ```
/// use jepa_od_rs::{Detector, JepaConfig, JepaOd};
///
/// # fn main() -> Result<(), jepa_od_rs::OdError> {
/// // the third feature is the sum of the first two, except in the last row
/// let mut rows: Vec<Vec<f64>> = (0..200)
///     .map(|i| {
///         let (a, b) = ((i as f64 * 0.7).sin(), (i as f64 * 1.3).cos());
///         vec![a, b, a + b]
///     })
///     .collect();
/// rows.push(vec![5.0, 5.0, -5.0]);
///
/// let mut detector = JepaOd::new(JepaConfig { epochs: 3, ..JepaConfig::default() });
/// detector.fit(&rows)?;
/// assert_eq!(detector.labels()?[200], 1);
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone, Default)]
pub struct JepaOd {
    pub(crate) config: JepaConfig,
    pub(crate) fitted: Option<TabularFitted>,
}

/// Outlier detector for rows of features, trained with the recipe of T-JEPA
/// (Thimonier et al., ICLR 2025).
///
/// The scores are those of [`JepaOd`]. The network sees a small share of the
/// features and predicts several others, its targets come from a moving average
/// of the encoder, and a `[REG]` token keeps it from collapsing.
#[derive(Debug, Clone, Default)]
pub struct TJepaOd {
    pub(crate) config: TJepaConfig,
    pub(crate) fitted: Option<TabularFitted>,
}

impl JepaOd {
    fn fit_inner(&mut self, x: &Matrix, report: Option<Reporter>) -> Result<()> {
        let c = &self.config;
        c.validate()?;
        let d = check_input(x)?;
        let (mut fitted, rng) = c.skeleton(d)?;
        if c.preprocessing {
            fitted.standardiser = Standardiser::fit(x);
        }
        let data = fitted.layout.tokens(&fitted.standardiser, x);
        let tokens = fitted.layout.n_tokens;
        let n_mask = c.n_mask(tokens);
        let schedule = |epoch: usize, _: usize, _: usize| {
            if c.lr_schedule && c.epochs > 1 {
                cosine_lr(c.lr, c.lr * 0.05, epoch, c.epochs)
            } else {
                c.lr
            }
        };
        let loss = |net: &Net, g: &Graph, x: Tensor<3>, rng: &mut TorchRng| {
            let Net::Jepa(net) = net else {
                unreachable!("the skeleton of JepaOd holds a JEPA network")
            };
            let masks = sample_masks(x.dims()[0], tokens, n_mask, c.mask_mode, rng);
            let out = net.forward(g, x.clone(), &masks);
            let pred = criterion(c.criterion, out.pred, out.target.detach());
            let mut total = pred.clone();
            if c.target_mode == TargetMode::Sigreg {
                let reg = sigreg(g, out.h_all.clone().swap_dims(0, 1), c.sigreg_slices, rng);
                total = total * (1.0 - c.sigreg_weight) + reg * c.sigreg_weight;
            }
            if let Some(rec) = net.reconstruction_loss(g, out.h_all, x) {
                total = total + rec * c.recon_weight;
            }
            Loss { total, pred }
        };
        let plan = Plan {
            contamination: c.contamination,
            schedule: &schedule,
            loss: &loss,
            epochs: c.epochs,
            batch_size: c.batch_size,
            weight_decay: c.weight_decay,
            grad_clip: c.grad_clip,
            ema_momentum: c.ema_momentum,
            seed: u64::from(c.random_state),
        };
        fitted.fit(&data, rng, &plan, report)?;
        self.fitted = Some(fitted);
        Ok(())
    }
}

impl TJepaOd {
    fn fit_inner(&mut self, x: &Matrix, report: Option<Reporter>) -> Result<()> {
        let c = &self.config;
        c.validate()?;
        let d = check_input(x)?;
        let (mut fitted, rng) = c.skeleton(d)?;
        if c.preprocessing {
            fitted.standardiser = Standardiser::fit(x);
        }
        let data = fitted.layout.tokens(&fitted.standardiser, x);
        let tokens = fitted.layout.n_tokens;
        let ranges = c.ranges(tokens);
        let schedule = |_: usize, step: usize, steps: usize| {
            let warm = c.warmup_epochs * steps;
            if step < warm {
                return c.lr * (step + 1) as f64 / warm as f64;
            }
            if !c.lr_schedule {
                return c.lr;
            }
            let rest = (c.epochs * steps).saturating_sub(warm).max(1);
            let frac = ((step - warm) as f64 / rest as f64).min(1.0);
            c.lr * 0.5 * (1.0 + (std::f64::consts::PI * frac).cos())
        };
        let loss = |net: &Net, g: &Graph, x: Tensor<3>, rng: &mut TorchRng| {
            let Net::TJepa(net) = net else {
                unreachable!("the skeleton of TJepaOd holds a T-JEPA network")
            };
            let (n_ctx, n_tgt) = sample_tjepa_sizes(tokens, &ranges, rng);
            let masks = sample_tjepa_masks(x.dims()[0], tokens, n_ctx, n_tgt, c.n_pred_masks, rng);
            let (pred, target) = net.forward(g, x, &masks);
            Loss::only(criterion(c.criterion, pred, target))
        };
        let plan = Plan {
            contamination: c.contamination,
            schedule: &schedule,
            loss: &loss,
            epochs: c.epochs,
            batch_size: c.batch_size,
            weight_decay: c.weight_decay,
            grad_clip: c.grad_clip,
            ema_momentum: c.ema_momentum,
            seed: u64::from(c.random_state),
        };
        fitted.fit(&data, rng, &plan, report)?;
        self.fitted = Some(fitted);
        Ok(())
    }
}

macro_rules! tabular_detector {
    ($name:ident, $config:ident) => {
        impl $name {
            /// An unfitted detector. The options are checked by `fit`.
            pub fn new(config: $config) -> Self {
                $name {
                    config,
                    fitted: None,
                }
            }

            /// The options.
            pub fn config(&self) -> &$config {
                &self.config
            }

            /// Number of trained and frozen parameters, `None` before `fit`.
            pub fn n_parameters(&self) -> Option<usize> {
                self.fitted.as_ref().map(|f| f.store.n_parameters())
            }

            /// Read another score from now on. The threshold, the labels and the
            /// training scores change with it.
            ///
            /// # Errors
            ///
            /// For the scores that are for time series only.
            pub fn set_score(&mut self, score: Score) -> Result<()> {
                check_tabular_score(score)?;
                self.config.score = score;
                Ok(())
            }

            /// [`fit`](Detector::fit) that reports the training loss after every
            /// epoch.
            ///
            /// # Errors
            ///
            /// As for `fit`.
            pub fn fit_with_progress(
                &mut self,
                x: &Matrix,
                mut report: impl FnMut(&Progress) + Send,
            ) -> Result<()> {
                self.fit_inner(x, Some(&mut report))
            }

            /// Embeddings of all tokens of every row, for use by another
            /// detector. They are what [`Score::Embed`] is computed from.
            ///
            /// # Errors
            ///
            /// If the detector is not fitted or `x` does not fit to it.
            pub fn token_embeddings(&self, x: &Matrix) -> Result<Embeddings> {
                self.fitted
                    .as_ref()
                    .ok_or(OdError::NotFitted)?
                    .embeddings(x)
            }
        }

        impl Detector for $name {
            fn fit(&mut self, x: &Matrix) -> Result<()> {
                self.fit_inner(x, None)
            }

            fn decision_function(&self, x: &Matrix) -> Result<Vec<f64>> {
                let f = self.fitted.as_ref().ok_or(OdError::NotFitted)?;
                f.decision_function(x, self.config.score)
            }

            fn state(&self) -> Option<&FitState> {
                self.fitted.as_ref()?.state(self.config.score)
            }
        }
    };
}

tabular_detector!(JepaOd, JepaConfig);
tabular_detector!(TJepaOd, TJepaConfig);
