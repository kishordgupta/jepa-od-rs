//! The time-series detector.

use super::{check_input, check_training, fill, fit_state, Scale, Standardiser};
use crate::config::{
    check_heads, check_positive, check_range, invalid, Aggregation, ParamValue, Progress, Result,
    Score, Variant,
};
use crate::linalg::Gaussian;
use crate::masks::{eval_masks, MaskMode, MaskSet};
use crate::nn::{cpu, Builder, Store, TrainState};
use crate::rng::{NumpyRng, TorchRng};
use crate::train::{
    diverged, on_few_threads, Diverged, Raw, Reporter, Scorer, Tokens, TrainOptions, Trainer,
};
use crate::variants::{self, Params, Spec, Version};
use pyod_rs::base::FitState;
use pyod_rs::{Detector, Matrix, OdError};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::Arc;

/// Windows of the training series that the Gaussian of the window score is
/// fitted on, at most.
const MAX_CALIBRATION_WINDOWS: usize = 50_000;

/// Options of [`TsJepaOd`].
///
/// New options can be added in a minor release, so fill in the rest from the
/// default:
///
/// ```
/// use jepa_od_rs::{Score, TsJepaConfig, Variant};
///
/// let config = TsJepaConfig {
///     window_size: 60,
///     variant: Variant::LeWm,
///     score: Score::Combined,
///     ..TsJepaConfig::default()
/// };
/// # let _ = config;
/// ```
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct TsJepaConfig {
    /// Timestamps per window, a multiple of `patch_len`.
    pub window_size: usize,
    /// Timestamps per token.
    pub patch_len: usize,
    /// Distance between scoring windows.
    pub step: usize,
    /// Distance between training windows; `None` is `patch_len / 2`.
    pub train_step: Option<usize>,
    /// Upper limit of the number of training windows, drawn at random. With
    /// `epochs` it bounds the training time, and it keeps long contaminated
    /// series from being over-fitted.
    pub max_train_windows: usize,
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
    /// Which patches are hidden. Versions that predict forwards ignore it.
    pub mask_mode: MaskMode,
    /// Share of the patches that is hidden.
    pub mask_ratio: f64,
    /// Masks per window when scoring; `None` uses every block position.
    pub n_mask_samples: Option<usize>,
    /// The JEPA version that trains the network.
    pub variant: Variant,
    /// Constants of the version that differ from
    /// [`Variant::default_params`].
    pub variant_params: BTreeMap<String, ParamValue>,
    /// Weight of SIGReg in `lejepa`.
    pub sigreg_weight: f64,
    /// Random projections of the versions with a sliced regulariser.
    pub sigreg_slices: usize,
    /// Momentum of the target network at the start of training; `None` is the
    /// published value of the version.
    pub ema_momentum: Option<f64>,
    /// Weight of an additional reconstruction of the patches (`lejepa` and
    /// `ijepa` only).
    pub recon_weight: f64,
    /// The anomaly score. The default, [`Score::Multiscale`], allows all five
    /// scores to be read after the fit; `pred_score` of `intact-4od-jepa` and
    /// `phasejepa` and `score_levels` of `scorejepa` act on [`Score::Pred`]
    /// and [`Score::Combined`] only.
    pub score: Score,
    /// How overlapping scores are joined.
    pub score_aggregation: Aggregation,
    /// Passes over the training windows. Zero keeps the untrained network.
    pub epochs: usize,
    /// Learning rate at the start of the cosine schedule.
    pub lr: f64,
    /// Weight decay of AdamW.
    pub weight_decay: f64,
    /// Windows per training step.
    pub batch_size: usize,
    /// Largest norm of the gradient; `None` does not clip.
    pub grad_clip: Option<f64>,
    /// Normalised encoder output; `None` is the published form of the version.
    /// Leave it off for `lejepa`: it can invert the scores of extreme inputs.
    pub encoder_norm: Option<bool>,
    /// Seed of all random choices.
    pub random_state: u32,
    /// Expected share of anomalies, which sets the threshold.
    pub contamination: f64,
}

impl Default for TsJepaConfig {
    fn default() -> Self {
        TsJepaConfig {
            window_size: 100,
            patch_len: 10,
            step: 1,
            train_step: None,
            max_train_windows: 5000,
            d_model: 64,
            n_heads: 4,
            n_layers: 2,
            pred_layers: 1,
            dropout: 0.0,
            mask_mode: MaskMode::Block,
            mask_ratio: 0.3,
            n_mask_samples: None,
            variant: Variant::LeJepa,
            variant_params: BTreeMap::new(),
            sigreg_weight: 0.05,
            sigreg_slices: 128,
            ema_momentum: None,
            recon_weight: 0.0,
            score: Score::Multiscale,
            score_aggregation: Aggregation::Mean,
            epochs: 10,
            lr: 1e-3,
            weight_decay: 1e-4,
            batch_size: 64,
            grad_clip: Some(1.0),
            encoder_norm: None,
            random_state: 42,
            contamination: 0.1,
        }
    }
}

impl TsJepaConfig {
    /// Check all options and resolve the constants of the version.
    fn validate(&self) -> Result<Params> {
        check_positive("patch_len", self.patch_len)?;
        if !self.window_size.is_multiple_of(self.patch_len) {
            return Err(invalid(format!(
                "window_size ({}) must be a multiple of patch_len ({})",
                self.window_size, self.patch_len
            )));
        }
        if self.n_tokens() < 2 {
            return Err(invalid("window_size must hold at least 2 patches"));
        }
        for (name, v) in [
            ("step", self.step),
            ("train_step", self.train_step.unwrap_or(1)),
            ("max_train_windows", self.max_train_windows),
            ("n_layers", self.n_layers),
            ("pred_layers", self.pred_layers),
            ("n_mask_samples", self.n_mask_samples.unwrap_or(1)),
            ("sigreg_slices", self.sigreg_slices),
            ("batch_size", self.batch_size),
        ] {
            check_positive(name, v)?;
        }
        check_heads(self.d_model, self.n_heads)?;
        check_training(self.contamination, self.lr, self.dropout, self.grad_clip)?;
        let share = self.mask_ratio > 0.0 && self.mask_ratio < 1.0;
        check_range("mask_ratio", self.mask_ratio, share, "in (0, 1)")?;
        check_range(
            "weight_decay",
            self.weight_decay,
            self.weight_decay >= 0.0,
            "at least 0",
        )?;
        check_range(
            "recon_weight",
            self.recon_weight,
            self.recon_weight >= 0.0,
            "at least 0",
        )?;
        let weight = (0.0..=1.0).contains(&self.sigreg_weight);
        check_range("sigreg_weight", self.sigreg_weight, weight, "in [0, 1]")?;
        if let Some(m) = self.ema_momentum {
            check_range("ema_momentum", m, (0.0..=1.0).contains(&m), "in [0, 1]")?;
        }
        if self.recon_weight > 0.0 && !matches!(self.variant, Variant::LeJepa | Variant::IJepa) {
            return Err(invalid(
                "recon_weight is only available for lejepa and ijepa",
            ));
        }
        Params::resolve(self.variant, &self.variant_params)
    }

    fn n_tokens(&self) -> usize {
        self.window_size / self.patch_len
    }

    /// Shortest series that can be fitted.
    fn min_length(&self) -> usize {
        self.window_size + self.patch_len
    }

    fn n_mask(&self) -> usize {
        let p = self.n_tokens();
        ((self.mask_ratio * p as f64).round_ties_even() as usize).clamp(1, p - 1)
    }

    fn spec(&self, n_channels: usize, params: Params) -> Spec {
        Spec {
            n_tokens: self.n_tokens(),
            patch_len: self.patch_len,
            n_channels,
            d_model: self.d_model,
            n_heads: self.n_heads,
            n_layers: self.n_layers,
            pred_layers: self.pred_layers,
            dropout: self.dropout,
            encoder_norm: self
                .encoder_norm
                .unwrap_or(variants::published_defaults(self.variant).0),
            mask_mode: self.mask_mode,
            n_mask: self.n_mask(),
            sigreg_weight: self.sigreg_weight,
            sigreg_slices: self.sigreg_slices,
            recon_weight: self.recon_weight,
            seed: u64::from(self.random_state),
            params,
        }
    }

    /// The untrained network and the generator that PyTorch would go on with.
    fn build(&self, n_channels: usize) -> Result<(Arc<dyn Version>, Store, TorchRng)> {
        let spec = self.spec(n_channels, self.validate()?);
        let mut b = Builder::new(TorchRng::new(u64::from(self.random_state)));
        let net = variants::build(self.variant, &spec, &mut b)?;
        Ok((Arc::from(net), b.store, b.rng))
    }

    fn scoring_masks(&self, net: &dyn Version) -> MaskSet {
        net.fixed_masks().unwrap_or_else(|| {
            let mut rng = TorchRng::new(u64::from(self.random_state) + 1);
            eval_masks(
                self.n_tokens(),
                self.n_mask(),
                self.mask_mode,
                self.n_mask_samples,
                &mut rng,
            )
        })
    }
}

/// A standardised series and the windows that are cut from it.
struct Series<'a> {
    values: &'a [f32],
    channels: usize,
    config: &'a TsJepaConfig,
}

impl Series<'_> {
    fn len(&self) -> usize {
        self.values.len() / self.channels
    }

    fn n_windows(&self, step: usize) -> usize {
        (self.len() - self.config.window_size) / step + 1
    }

    /// The windows that start at the given timestamps, cut into patches.
    fn windows(&self, starts: impl Iterator<Item = usize>) -> Tokens {
        let (c, w) = (self.channels, self.config.window_size);
        Tokens {
            values: starts
                .flat_map(|s| &self.values[s * c..(s + w) * c])
                .copied()
                .collect(),
            n_tokens: self.config.n_tokens(),
            token_dim: self.config.patch_len * c,
        }
    }
}

/// Gaussian of whole windows, for the window score.
#[derive(Debug, Clone)]
pub(crate) struct WindowStats {
    pub gaussian: Gaussian,
    pub scale: Scale,
}

/// Everything that fitting determines.
#[derive(Debug, Clone)]
pub(crate) struct TsFitted {
    net: Arc<dyn Version>,
    masks: MaskSet,
    pub store: Store,
    pub standardiser: Standardiser,
    /// Prediction errors of the training windows.
    pub error_scale: Scale,
    /// Gaussian of the token embeddings.
    pub gaussian: Gaussian,
    /// The scores of single tokens on the training windows.
    pub pred_scale: Scale,
    pub embed_scale: Scale,
    pub windows: Option<WindowStats>,
    /// One state per score that can be read.
    pub states: Vec<(Score, FitState)>,
}

/// Outlier detector for univariate and multivariate time series.
///
/// A window slides over the series and is cut into patches; the patches are the
/// tokens of a Joint-Embedding Predictive Architecture. A timestamp is anomalous
/// if the embedding of its patch cannot be predicted from the other patches
/// ([`Score::Pred`]) or lies far from the embeddings of the training series
/// ([`Score::Embed`]). The input has one row per timestamp and one column per
/// channel, and every timestamp gets a score.
///
/// ```
/// use jepa_od_rs::{Detector, TsJepaConfig, TsJepaOd};
///
/// # fn main() -> Result<(), jepa_od_rs::OdError> {
/// let series: Vec<Vec<f64>> = (0..400).map(|t| vec![(t as f64 * 0.2).sin()]).collect();
/// let mut test = series.clone();
/// test[200][0] = 8.0;
///
/// let mut detector = TsJepaOd::new(TsJepaConfig {
///     window_size: 40,
///     patch_len: 5,
///     epochs: 2,
///     ..TsJepaConfig::default()
/// });
/// detector.fit(&series)?;
/// let scores = detector.decision_function(&test)?;
/// assert_eq!(scores.len(), 400);
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct TsJepaOd {
    pub(crate) config: TsJepaConfig,
    pub(crate) fitted: Option<TsFitted>,
}

impl Default for TsJepaOd {
    fn default() -> Self {
        Self::new(TsJepaConfig::default())
    }
}

/// Scores of the timestamps, one sum and count per score that is computed.
struct Accumulator {
    max: bool,
    value: Vec<f64>,
    count: Vec<u32>,
}

impl Accumulator {
    fn new(n: usize, how: Aggregation) -> Self {
        let max = how == Aggregation::Max;
        Accumulator {
            max,
            value: vec![if max { f64::NEG_INFINITY } else { 0.0 }; n],
            count: vec![0; n],
        }
    }

    fn add(&mut self, at: Range<usize>, v: f64) {
        for (value, count) in self.value[at.clone()].iter_mut().zip(&mut self.count[at]) {
            *value = if self.max { value.max(v) } else { *value + v };
            *count += 1;
        }
    }

    /// The joined score of every timestamp, `None` where nothing was added.
    fn finish(self) -> Vec<Option<f64>> {
        let max = self.max;
        let joined = self.value.into_iter().zip(self.count);
        joined
            .map(|(v, c)| (c > 0).then(|| if max { v } else { v / f64::from(c) }))
            .collect()
    }
}

/// Mean of two standardised scores, or the one that there is.
fn join(a: &[Option<f64>], sa: &Scale, b: &[Option<f64>], sb: &Scale) -> Vec<Option<f64>> {
    let pairs = a.iter().zip(b);
    pairs
        .map(|(a, b)| match (a, b) {
            (Some(a), Some(b)) => Some(0.5 * (sa.apply(*a) + sb.apply(*b))),
            (Some(a), None) => Some(sa.apply(*a)),
            (None, b) => b.map(|b| sb.apply(b)),
        })
        .collect()
}

impl TsFitted {
    /// Run the network over `n` rows of tokens.
    fn run(
        net: &dyn Version,
        store: &Store,
        masks: &MaskSet,
        config: &TsJepaConfig,
        n: usize,
        rows: impl Fn(Range<usize>) -> Tokens + Sync,
        sink: impl FnMut(Range<usize>, Raw) -> Result<()>,
    ) -> Result<()> {
        let scorer = Scorer {
            bound: store.bind(&cpu(), |_| false),
            masks,
            errors: &|g, x, m| net.errors(g, x, m),
        };
        scorer.run(n, config.batch_size.max(8), rows, sink)
    }

    /// The given scores of every timestamp of a standardised series.
    fn score(
        &self,
        config: &TsJepaConfig,
        series: &Series,
        wanted: &[Score],
    ) -> Result<Vec<Vec<Option<f64>>>> {
        let n = series.len();
        let needs = |parts: &[Score]| wanted.iter().any(|s| parts.contains(s));
        let want_pred = needs(&[Score::Pred, Score::Combined]);
        let want_embed = needs(&[Score::Embed, Score::Combined, Score::Multiscale]);
        let windows = self
            .windows
            .as_ref()
            .filter(|_| needs(&[Score::Window, Score::Multiscale]));
        let new = || Accumulator::new(n, config.score_aggregation);
        let (mut pred, mut embed, mut window) = (new(), new(), new());
        let (len, tokens) = (config.patch_len, config.n_tokens());

        let rows = |r: Range<usize>| series.windows(r.map(|i| i * config.step));
        let mut sink = |range: Range<usize>, raw: Raw| {
            let per_window = raw.errors.len() / range.len();
            let starts: Vec<usize> = range.map(|i| i * config.step).collect();
            if want_pred {
                for (start, errors) in starts.iter().zip(raw.errors.chunks_exact(per_window)) {
                    for (e, t) in errors.iter().zip(&self.masks.tgt.data) {
                        let at = start + t * len;
                        pred.add(at..at + len, self.error_scale.apply(f64::from(*e)));
                    }
                }
            }
            if want_embed {
                let d = self.gaussian.distances(&raw.embeddings);
                for (start, row) in starts.iter().zip(d.chunks_exact(tokens)) {
                    for (t, v) in row.iter().enumerate() {
                        embed.add(start + t * len..start + (t + 1) * len, *v);
                    }
                }
            }
            if let Some(w) = windows {
                let d = w.gaussian.distances(&raw.embeddings);
                for (start, v) in starts.iter().zip(d) {
                    window.add(*start..start + config.window_size, v);
                }
            }
            Ok(())
        };
        let count = series.n_windows(config.step);
        let net = &*self.net;
        match net.adapt_every() {
            None => Self::run(net, &self.store, &self.masks, config, count, rows, sink)?,
            // A version that keeps learning from the series: its windows are
            // read in the order of time, each is scored with the weights of
            // the moment, and after every so many new patches the newest
            // window gives an update. The fitted weights are not touched.
            Some(every) => {
                let stride = config.patch_len.div_ceil(config.step) * every;
                let mut store = self.store.clone();
                let mut at = 0;
                while at < count {
                    let n = (count - at).min(stride - at % stride);
                    let shifted = |r: Range<usize>| r.start + at..r.end + at;
                    Self::run(
                        net,
                        &store,
                        &self.masks,
                        config,
                        n,
                        |r| rows(shifted(r)),
                        |r, raw| sink(shifted(r), raw),
                    )?;
                    at += n;
                    if at.is_multiple_of(stride) {
                        net.adapt(&mut store, &rows(at - 1..at))?;
                    }
                }
            }
        }

        let (pred, embed, window) = (pred.finish(), embed.finish(), window.finish());
        let window_scale = windows.map_or(
            Scale {
                mean: 0.0,
                std: 1.0,
            },
            |w| w.scale,
        );
        Ok(wanted
            .iter()
            .map(|s| match s {
                Score::Pred => pred.clone(),
                Score::Embed => embed.clone(),
                Score::Window => window.clone(),
                Score::Combined => join(&pred, &self.pred_scale, &embed, &self.embed_scale),
                Score::Multiscale => join(&embed, &self.embed_scale, &window, &window_scale),
            })
            .collect())
    }

    /// Statistics of the prediction errors and token embeddings of the training
    /// windows.
    fn calibrate(&mut self, config: &TsJepaConfig, data: &Tokens) -> Result<()> {
        let (mut errors, mut embeddings, mut dim) = (Vec::new(), Vec::new(), 1);
        let rows = |r: Range<usize>| {
            let l = data.n_tokens * data.token_dim;
            Tokens {
                values: data.values[r.start * l..r.end * l].to_vec(),
                ..*data
            }
        };
        Self::run(
            &*self.net,
            &self.store,
            &self.masks,
            config,
            data.len(),
            rows,
            |_, raw| {
                errors.extend(raw.errors);
                embeddings.extend(raw.embeddings);
                dim = raw.dim;
                Ok(())
            },
        )?;
        self.error_scale = Scale::of(errors.iter().map(|v| f64::from(*v)));
        self.gaussian = Gaussian::fit(&embeddings, dim).map_err(Diverged::from)?;
        let scaled = errors.iter().map(|v| self.error_scale.apply(f64::from(*v)));
        self.pred_scale = Scale::of(scaled);
        self.embed_scale = Scale::of(self.gaussian.distances(&embeddings).iter().copied());
        Ok(())
    }

    /// The Gaussian of whole windows, fitted at the scoring step: the training
    /// windows alone would be few for so many dimensions.
    fn calibrate_windows(&mut self, config: &TsJepaConfig, series: &Series) -> Result<()> {
        let total = series.n_windows(config.step);
        let n = total.min(MAX_CALIBRATION_WINDOWS);
        let pick = |i: usize| {
            if n == total {
                i
            } else {
                (i as f64 * ((total - 1) as f64 / (n - 1) as f64)).round_ties_even() as usize
            }
        };
        let mut all = Vec::new();
        let rows = |r: Range<usize>| series.windows(r.map(|i| pick(i) * config.step));
        Self::run(
            &*self.net,
            &self.store,
            &self.masks,
            config,
            n,
            rows,
            |_, raw| {
                all.extend(raw.embeddings);
                Ok(())
            },
        )?;
        let gaussian = Gaussian::fit(&all, all.len() / n).map_err(Diverged::from)?;
        self.windows = Some(WindowStats {
            scale: Scale::of(gaussian.distances(&all).iter().copied()),
            gaussian,
        });
        Ok(())
    }

    /// The scores that a detector fitted with `score` can give.
    fn available(score: Score) -> Vec<Score> {
        let all = Score::ALL.into_iter().map(|(_, s)| s);
        all.filter(|s| score.needs_windows() || !s.needs_windows())
            .collect()
    }

    pub(crate) fn state(&self, score: Score) -> Option<&FitState> {
        self.states
            .iter()
            .find(|(s, _)| *s == score)
            .map(|(_, f)| f)
    }

    /// A fitted detector from stored parts; the network is built anew from the
    /// configuration and gets the stored tensors.
    ///
    /// Also returns the generator in the state in which it is after the initial
    /// weights were drawn.
    pub(crate) fn skeleton(config: &TsJepaConfig, n_channels: usize) -> Result<(Self, TorchRng)> {
        let (net, store, rng) = config.build(n_channels)?;
        let fitted = TsFitted {
            masks: config.scoring_masks(&*net),
            net,
            store,
            standardiser: Standardiser::default(),
            error_scale: Scale {
                mean: 0.0,
                std: 1.0,
            },
            gaussian: Gaussian::default(),
            pred_scale: Scale {
                mean: 0.0,
                std: 1.0,
            },
            embed_scale: Scale {
                mean: 0.0,
                std: 1.0,
            },
            windows: None,
            states: Vec::new(),
        };
        Ok((fitted, rng))
    }

    /// Width of the embeddings: the codes of SC-JEPA have their own, and so
    /// have the modes of PhaseJEPA.
    pub(crate) fn embedding_dim(&self, config: &TsJepaConfig) -> usize {
        if let Some(dim) = self.net.embedding_dim() {
            return dim;
        }
        let codes = self
            .store
            .entries
            .iter()
            .find(|e| e.name == "codebook.codes");
        codes.map_or(config.d_model, |e| e.shape[0])
    }
}

impl TsJepaOd {
    /// An unfitted detector. The options are checked by `fit`.
    pub fn new(config: TsJepaConfig) -> Self {
        TsJepaOd {
            config,
            fitted: None,
        }
    }

    /// The options.
    pub fn config(&self) -> &TsJepaConfig {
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
    /// The window scores need a fit with [`Score::Window`] or
    /// [`Score::Multiscale`]; a fit with either allows all five.
    pub fn set_score(&mut self, score: Score) -> Result<()> {
        if let Some(f) = &self.fitted {
            if f.state(score).is_none() {
                return Err(invalid(format!(
                    "the score {score:?} needs a fit with the score Window or Multiscale"
                )));
            }
        }
        self.config.score = score;
        Ok(())
    }

    /// [`fit`](Detector::fit) that reports the training loss after every epoch.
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

    fn fit_inner(&mut self, x: &Matrix, report: Option<Reporter>) -> Result<()> {
        let c = &self.config;
        c.validate()?;
        let channels = check_input(x)?;
        if x.len() < c.min_length() {
            return Err(invalid(format!(
                "the series has {} timestamps, fewer than the {} that window_size = {} needs",
                x.len(),
                c.min_length(),
                c.window_size
            )));
        }
        let (mut fitted, dropout) = TsFitted::skeleton(c, channels)?;
        fitted.standardiser = Standardiser::fit(x);
        let values = fitted.standardiser.apply(x);
        let series = Series {
            values: &values,
            channels,
            config: c,
        };

        let step = c.train_step.unwrap_or((c.patch_len / 2).max(1));
        let mut windows: Vec<usize> = (0..series.n_windows(step)).collect();
        if windows.len() > c.max_train_windows {
            windows = NumpyRng::new(c.random_state).permutation(windows.len());
            windows.truncate(c.max_train_windows);
            windows.sort_unstable();
        }
        let data = series.windows(windows.into_iter().map(|w| w * step));
        let mut trainer = Trainer {
            store: &mut fitted.store,
            data: &data,
            rng: TorchRng::new(u64::from(c.random_state)),
            options: TrainOptions {
                epochs: c.epochs,
                batch_size: c.batch_size,
                lr: c.lr,
                weight_decay: c.weight_decay,
                grad_clip: c.grad_clip,
                ema_momentum: c
                    .ema_momentum
                    .unwrap_or(variants::published_defaults(c.variant).1),
                mask_mode: c.mask_mode,
                n_mask: c.n_mask(),
            },
            state: TrainState::new(dropout),
            report,
        };
        let (net, masks) = (&*fitted.net, &fitted.masks);
        on_few_threads(|| trainer.train(net, masks))?;

        fitted.calibrate(c, &data)?;
        if c.score.needs_windows() {
            fitted.calibrate_windows(c, &series)?;
        }
        let available = TsFitted::available(c.score);
        let scores = fitted.score(c, &series, &available)?;
        for (kind, values) in available.into_iter().zip(scores) {
            let scored: Vec<bool> = values.iter().map(Option::is_some).collect();
            if !scored.contains(&true) {
                return Err(diverged());
            }
            let values = values.into_iter().map(|v| v.unwrap_or(0.0)).collect();
            fitted
                .states
                .push((kind, fit_state(values, &scored, c.contamination)));
        }
        self.fitted = Some(fitted);
        Ok(())
    }
}

impl Detector for TsJepaOd {
    fn fit(&mut self, x: &Matrix) -> Result<()> {
        self.fit_inner(x, None)
    }

    /// One score per timestamp. Timestamps that no hidden patch covers, such as
    /// the first patch of a version that predicts forwards, get the threshold.
    fn decision_function(&self, x: &Matrix) -> Result<Vec<f64>> {
        let f = self.fitted.as_ref().ok_or(OdError::NotFitted)?;
        let got = check_input(x)?;
        let expected = f.standardiser.mean.len();
        if got != expected {
            return Err(OdError::DimensionMismatch { expected, got });
        }
        if x.len() < self.config.window_size {
            return Err(invalid(format!(
                "the series has {} timestamps, fewer than window_size = {}",
                x.len(),
                self.config.window_size
            )));
        }
        let values = f.standardiser.apply(x);
        let series = Series {
            values: &values,
            channels: got,
            config: &self.config,
        };
        let scores = f
            .score(&self.config, &series, &[self.config.score])?
            .remove(0);
        let scored: Vec<bool> = scores.iter().map(Option::is_some).collect();
        let scores = scores.into_iter().map(|v| v.unwrap_or(0.0)).collect();
        Ok(fill(scores, &scored, self.threshold()?))
    }

    fn state(&self) -> Option<&FitState> {
        self.fitted.as_ref()?.state(self.config.score)
    }
}
