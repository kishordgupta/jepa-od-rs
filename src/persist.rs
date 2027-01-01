//! Storing fitted detectors.
//!
//! A detector is one [safetensors](https://github.com/huggingface/safetensors)
//! file: the tensors of the network under the names that the Python package
//! gives them, the statistics of the scores in double precision, and the options
//! as JSON in the metadata. Reading a file runs no code from it, and a file
//! that does not fit together is an error.

use crate::config::{invalid, ParamValue, Score, Variant};
use crate::detectors::{
    JepaConfig, JepaOd, Scale, Standardiser, TJepaConfig, TJepaOd, TabularFitted, TsFitted,
    TsJepaConfig, TsJepaOd, WindowStats,
};
use crate::linalg::Gaussian;
use crate::nn::Store;
use pyod_rs::base::FitState;
use pyod_rs::{Detector, Matrix, OdError};
use safetensors::tensor::TensorView;
use safetensors::{Dtype, SafeTensors};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::{fmt, fs, io};

/// Version of the file layout.
const FORMAT: u32 = 1;
const HEADER: &str = "jepa-od-rs";
/// Most patches of a window, and most cells of a mask table, of a stored
/// detector. Larger ones are refused before anything is allocated for them.
const MAX_TOKENS: usize = 8192;

/// Why a detector could not be stored or read.
#[derive(Debug)]
#[non_exhaustive]
pub enum ModelError {
    /// Reading or writing the file failed.
    Io(io::Error),
    /// The file does not hold a detector of this kind, or is damaged.
    Format(String),
    /// The detector is not fitted, or its options are not valid.
    Detector(OdError),
}

impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ModelError::Io(e) => write!(f, "{e}"),
            ModelError::Format(m) => write!(f, "not a valid detector file: {m}"),
            ModelError::Detector(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for ModelError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            ModelError::Io(e) => Some(e),
            ModelError::Detector(e) => Some(e),
            ModelError::Format(_) => None,
        }
    }
}

impl From<io::Error> for ModelError {
    fn from(e: io::Error) -> Self {
        ModelError::Io(e)
    }
}

impl From<OdError> for ModelError {
    fn from(e: OdError) -> Self {
        ModelError::Detector(e)
    }
}

type Result<T> = std::result::Result<T, ModelError>;

fn format_error(m: impl fmt::Display) -> ModelError {
    ModelError::Format(m.to_string())
}

/// Which detector a file holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
enum Kind {
    TimeSeries,
    Jepa,
    TJepa,
}

/// The metadata entry.
#[derive(Debug, Serialize, Deserialize)]
struct Header<C> {
    format: u32,
    kind: Kind,
    n_features: usize,
    config: C,
    /// Mean and deviation of the scores that are joined.
    scales: Vec<Scale>,
    states: Vec<StateHeader>,
}

/// A [`FitState`] without its training scores.
#[derive(Debug, Serialize, Deserialize)]
struct StateHeader {
    score: Score,
    threshold: f64,
    mu: f64,
    sigma: f64,
    contamination: f64,
}

/// The kind alone, whatever the options are.
#[derive(Deserialize)]
struct Peek {
    format: u32,
    kind: Kind,
}

// ----------------------------------------------------------------------
// writing
// ----------------------------------------------------------------------

#[derive(Default)]
struct Writer {
    tensors: BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)>,
}

impl Writer {
    fn doubles(&mut self, name: &str, values: &[f64]) {
        let bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.tensors
            .insert(name.to_string(), (Dtype::F64, vec![values.len()], bytes));
    }

    fn network(&mut self, store: &Store) {
        for e in &store.entries {
            let bytes = e.data.iter().flat_map(|v| v.to_le_bytes()).collect();
            self.tensors.insert(
                format!("net.{}", e.name),
                (Dtype::F32, e.shape.clone(), bytes),
            );
        }
    }

    fn states(&mut self, states: &[(Score, FitState)]) -> Vec<StateHeader> {
        let mut out = Vec::new();
        for (score, s) in states {
            self.doubles(&state_name(*score), &s.decision_scores);
            out.push(StateHeader {
                score: *score,
                threshold: s.threshold,
                mu: s.mu,
                sigma: s.sigma,
                contamination: s.contamination,
            });
        }
        out
    }

    fn finish<C: Serialize>(self, header: &Header<C>) -> Result<Vec<u8>> {
        let json = serde_json::to_string(header).map_err(format_error)?;
        let views = self
            .tensors
            .iter()
            .map(|(name, (dtype, shape, bytes))| {
                Ok((name, TensorView::new(*dtype, shape.clone(), bytes)?))
            })
            .collect::<std::result::Result<Vec<_>, safetensors::SafeTensorError>>()
            .map_err(format_error)?;
        let meta = HashMap::from([(HEADER.to_string(), json)]);
        safetensors::serialize(views, Some(meta)).map_err(format_error)
    }
}

fn state_name(score: Score) -> String {
    let name = Score::ALL
        .iter()
        .find(|(_, s)| *s == score)
        .map_or("", |(n, _)| n);
    format!("scores.{name}")
}

/// Write a file through a temporary one next to it, so that a crash leaves
/// either the old or the new detector.
fn write_file(path: &Path, bytes: &[u8]) -> Result<()> {
    let Some(name) = path.file_name() else {
        return Err(
            io::Error::new(io::ErrorKind::InvalidInput, "the path has no file name").into(),
        );
    };
    let mut temporary = name.to_os_string();
    temporary.push(format!(".{}.tmp", std::process::id()));
    let temporary = path.with_file_name(temporary);
    let written = fs::write(&temporary, bytes).and_then(|()| fs::rename(&temporary, path));
    if written.is_err() {
        let _ = fs::remove_file(&temporary);
    }
    Ok(written?)
}

// ----------------------------------------------------------------------
// reading
// ----------------------------------------------------------------------

struct Reader<'a> {
    tensors: SafeTensors<'a>,
    /// Values of all tensors of the network.
    n_values: usize,
}

fn header(bytes: &[u8]) -> Result<String> {
    let (_, meta) = SafeTensors::read_metadata(bytes).map_err(format_error)?;
    let json = meta.metadata().as_ref().and_then(|m| m.get(HEADER));
    json.cloned()
        .ok_or_else(|| format_error("it has no jepa-od-rs header"))
}

fn peek(bytes: &[u8]) -> Result<Kind> {
    let p: Peek = serde_json::from_str(&header(bytes)?).map_err(format_error)?;
    if p.format != FORMAT {
        return Err(format_error(format!(
            "its format is {}, this version reads {FORMAT}",
            p.format
        )));
    }
    Ok(p.kind)
}

impl<'a> Reader<'a> {
    fn open<C: DeserializeOwned>(bytes: &'a [u8], kind: Kind) -> Result<(Self, Header<C>)> {
        let found = peek(bytes)?;
        if found != kind {
            return Err(format_error(format!(
                "it holds a {found:?} detector, not {kind:?}"
            )));
        }
        let header: Header<C> = serde_json::from_str(&header(bytes)?).map_err(format_error)?;
        let tensors = SafeTensors::deserialize(bytes).map_err(format_error)?;
        let values = tensors.iter().filter(|(n, _)| n.starts_with("net."));
        let n_values = values.map(|(_, t)| t.data().len() / 4).sum();
        let finite = header
            .scales
            .iter()
            .all(|s| s.mean.is_finite() && s.std > 0.0);
        if !finite || header.n_features == 0 {
            return Err(format_error("its header holds impossible values"));
        }
        Ok((Reader { tensors, n_values }, header))
    }

    fn doubles(&self, name: &str, len: Option<usize>) -> Result<Vec<f64>> {
        let t = self.tensors.tensor(name).map_err(format_error)?;
        let (values, rest) = t.data().as_chunks::<8>();
        if t.dtype() != Dtype::F64 || !rest.is_empty() || len.is_some_and(|l| l != values.len()) {
            return Err(format_error(format!(
                "the tensor {name} has another type or size"
            )));
        }
        let values: Vec<f64> = values.iter().map(|b| f64::from_le_bytes(*b)).collect();
        if values.iter().any(|v| !v.is_finite()) {
            return Err(format_error(format!("the tensor {name} is not finite")));
        }
        Ok(values)
    }

    /// Fill a freshly built network.
    fn network(&self, store: &mut Store) -> Result<()> {
        let stored = self
            .tensors
            .names()
            .into_iter()
            .filter(|n| n.starts_with("net."));
        if stored.count() != store.len() {
            return Err(format_error("the network has another number of tensors"));
        }
        for e in &mut store.entries {
            let name = format!("net.{}", e.name);
            let t = self.tensors.tensor(&name).map_err(format_error)?;
            let (values, _) = t.data().as_chunks::<4>();
            if t.dtype() != Dtype::F32 || t.shape() != e.shape || values.len() != e.data.len() {
                return Err(format_error(format!(
                    "the tensor {name} has another type or shape"
                )));
            }
            for (v, b) in e.data.iter_mut().zip(values) {
                *v = f32::from_le_bytes(*b);
            }
            if e.data.iter().any(|v| !v.is_finite()) {
                return Err(format_error(format!("the tensor {name} is not finite")));
            }
        }
        Ok(())
    }

    fn gaussian(&self, name: &str, mean: usize, dim: usize) -> Result<Gaussian> {
        let cells = dim
            .checked_mul(dim)
            .ok_or_else(|| format_error("a matrix is too large"))?;
        Ok(Gaussian {
            mean: self.doubles(&format!("{name}.mean"), Some(mean))?,
            precision: self.doubles(&format!("{name}.precision"), Some(cells))?,
        })
    }

    fn standardiser(&self, d: usize) -> Result<Standardiser> {
        let std = self.doubles("input.std", Some(d))?;
        if std.iter().any(|s| *s <= 0.0) {
            return Err(format_error("a standard deviation is not positive"));
        }
        Ok(Standardiser {
            mean: self.doubles("input.mean", Some(d))?,
            std,
        })
    }

    fn states(&self, headers: &[StateHeader], wanted: Score) -> Result<Vec<(Score, FitState)>> {
        if !headers.iter().any(|h| h.score == wanted) {
            return Err(format_error("it has no state for its score"));
        }
        let twice = |(i, h): (usize, &StateHeader)| headers[..i].iter().any(|g| g.score == h.score);
        if headers.iter().enumerate().any(twice) {
            return Err(format_error("it has two states for one score"));
        }
        headers
            .iter()
            .map(|h| {
                let scores = self.doubles(&state_name(h.score), None)?;
                let state = FitState {
                    labels: scores.iter().map(|s| u8::from(*s > h.threshold)).collect(),
                    decision_scores: scores,
                    threshold: h.threshold,
                    mu: h.mu,
                    sigma: h.sigma,
                    contamination: h.contamination,
                };
                Ok((h.score, state))
            })
            .collect()
    }

    /// Refuse sizes that the stored tensors cannot have, before a network of
    /// these sizes is built.
    fn check_sizes(&self, products: &[(usize, usize)]) -> Result<()> {
        let fits = |&(a, b): &(usize, usize)| a.checked_mul(b).is_some_and(|n| n <= self.n_values);
        if products.iter().all(fits) {
            return Ok(());
        }
        Err(format_error("its options do not fit to its tensors"))
    }
}

fn check_masks(n_tokens: usize, samples: usize) -> Result<()> {
    let cells = n_tokens.saturating_mul(samples);
    if n_tokens > MAX_TOKENS || cells > MAX_TOKENS * MAX_TOKENS {
        return Err(format_error("its windows have too many tokens"));
    }
    Ok(())
}

fn scales<const N: usize>(all: &[Scale]) -> Result<[Scale; N]> {
    all.try_into()
        .map_err(|_| format_error("it has another number of scales"))
}

// ----------------------------------------------------------------------
// the detectors
// ----------------------------------------------------------------------

impl TsJepaOd {
    /// The fitted detector as the bytes of a safetensors file.
    ///
    /// # Errors
    ///
    /// If the detector is not fitted.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let f = self.fitted.as_ref().ok_or(OdError::NotFitted)?;
        let mut w = Writer::default();
        w.network(&f.store);
        w.doubles("input.mean", &f.standardiser.mean);
        w.doubles("input.std", &f.standardiser.std);
        w.doubles("token.mean", &f.gaussian.mean);
        w.doubles("token.precision", &f.gaussian.precision);
        let mut scales = vec![f.error_scale, f.pred_scale, f.embed_scale];
        if let Some(win) = &f.windows {
            w.doubles("window.mean", &win.gaussian.mean);
            w.doubles("window.precision", &win.gaussian.precision);
            scales.push(win.scale);
        }
        let states = w.states(&f.states);
        w.finish(&Header {
            format: FORMAT,
            kind: Kind::TimeSeries,
            n_features: f.standardiser.mean.len(),
            config: &self.config,
            scales,
            states,
        })
    }

    /// Read a detector that [`to_bytes`](Self::to_bytes) wrote.
    ///
    /// # Errors
    ///
    /// If the bytes are not such a detector.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let (r, h) = Reader::open::<TsJepaConfig>(bytes, Kind::TimeSeries)?;
        let c = h.config;
        if c.patch_len == 0 {
            return Err(invalid("patch_len must be at least 1").into());
        }
        let (d, n_tokens) = (c.d_model, c.window_size / c.patch_len);
        check_masks(n_tokens, c.n_mask_samples.unwrap_or(n_tokens))?;
        // what the input layer of every version holds at least
        let input = match c.variant {
            Variant::ScJepa => c.patch_len,
            Variant::CfJepa => h.n_features,
            Variant::TsJepa => h.n_features.max(c.patch_len / 3),
            // one channel at a time, after two convolutions of stride 2
            Variant::PhaseJepa => (c.patch_len / 4).max(1),
            _ => c.patch_len.saturating_mul(h.n_features),
        };
        let mut sizes = vec![(d, d), (h.n_features, 1), (input, d)];
        // the others have no Transformer of `n_layers` layers
        let flat = [
            Variant::MidJepa,
            Variant::CfJepa,
            Variant::ApJepa,
            Variant::PhaseJepa,
            Variant::L2Wm,
        ];
        if !flat.contains(&c.variant) {
            sizes.push((c.n_layers, d));
        }
        if c.variant.has_predictor() {
            sizes.push((c.pred_layers, d));
        }
        for (name, value) in &c.variant_params {
            if let ParamValue::Number(v) = value {
                let structural = [
                    "n_codes",
                    "n_components",
                    "latent_dim",
                    "hidden_mult",
                    "head_width",
                    "dec_layers",
                ];
                if c.variant == Variant::L2Wm && ["rank", "history"].contains(&name.as_str()) {
                    // layers of history * d_model inputs and of rank^2 outputs
                    let v = *v as usize;
                    sizes.push((v.saturating_mul(if name == "rank" { v } else { d }), d));
                } else if structural.contains(&name.as_str()) {
                    sizes.push((
                        *v as usize,
                        d.min(h.n_features.saturating_mul(c.patch_len)).max(1),
                    ));
                } else if *v > 1e7 {
                    return Err(format_error(format!("the constant {name} is too large")));
                }
            }
        }
        r.check_sizes(&sizes)?;

        let (mut f, _) = TsFitted::skeleton(&c, h.n_features)?;
        r.network(&mut f.store)?;
        f.standardiser = r.standardiser(h.n_features)?;
        let dim = f.embedding_dim(&c);
        f.gaussian = r.gaussian("token", dim, dim)?;
        if h.scales.len() == 4 {
            let width = dim * n_tokens;
            let [a, b, e, w] = scales(&h.scales)?;
            [f.error_scale, f.pred_scale, f.embed_scale] = [a, b, e];
            f.windows = Some(WindowStats {
                gaussian: r.gaussian("window", width, width)?,
                scale: w,
            });
        } else {
            [f.error_scale, f.pred_scale, f.embed_scale] = scales(&h.scales)?;
        }
        f.states = r.states(&h.states, c.score)?;
        if f.windows.is_none() && f.states.iter().any(|(s, _)| s.needs_windows()) {
            return Err(format_error("it lacks the statistics of the window score"));
        }
        Ok(TsJepaOd {
            config: c,
            fitted: Some(f),
        })
    }
}

fn tabular_bytes<C: Serialize>(f: &TabularFitted, kind: Kind, config: &C) -> Result<Vec<u8>> {
    let mut w = Writer::default();
    w.network(&f.store);
    w.doubles("input.mean", &f.standardiser.mean);
    w.doubles("input.std", &f.standardiser.std);
    w.doubles("token.mean", &f.gaussian.mean);
    w.doubles("token.precision", &f.gaussian.precision);
    let (mean, std): (Vec<f64>, Vec<f64>) = f.error_scales.iter().map(|s| (s.mean, s.std)).unzip();
    w.doubles("error.mean", &mean);
    w.doubles("error.std", &std);
    let states = w.states(&f.states);
    w.finish(&Header {
        format: FORMAT,
        kind,
        n_features: f.standardiser.mean.len(),
        config,
        scales: vec![f.pred_scale, f.embed_scale],
        states,
    })
}

fn fill_tabular<C>(
    r: &Reader,
    h: &Header<C>,
    f: &mut TabularFitted,
    d: usize,
    score: Score,
) -> Result<()> {
    r.network(&mut f.store)?;
    f.standardiser = r.standardiser(h.n_features)?;
    let tokens = f.error_scales.len();
    f.gaussian = r.gaussian("token", tokens * d, d)?;
    let mean = r.doubles("error.mean", Some(tokens))?;
    let std = r.doubles("error.std", Some(tokens))?;
    if std.iter().any(|s| *s <= 0.0) {
        return Err(format_error("a standard deviation is not positive"));
    }
    f.error_scales = mean
        .into_iter()
        .zip(std)
        .map(|(mean, std)| Scale { mean, std })
        .collect();
    [f.pred_scale, f.embed_scale] = scales(&h.scales)?;
    f.states = r.states(&h.states, score)?;
    Ok(())
}

impl JepaOd {
    /// The fitted detector as the bytes of a safetensors file.
    ///
    /// # Errors
    ///
    /// If the detector is not fitted.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let f = self.fitted.as_ref().ok_or(OdError::NotFitted)?;
        tabular_bytes(f, Kind::Jepa, &self.config)
    }

    /// Read a detector that [`to_bytes`](Self::to_bytes) wrote.
    ///
    /// # Errors
    ///
    /// If the bytes are not such a detector.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let (r, h) = Reader::open::<JepaConfig>(bytes, Kind::Jepa)?;
        let c = &h.config;
        check_masks(h.n_features.min(c.max_tokens), c.n_mask_samples)?;
        r.check_sizes(&[
            (c.d_model, c.d_model),
            (h.n_features, c.d_model),
            (c.n_layers, 1),
            (c.pred_layers, 1),
        ])?;
        let (mut f, _) = c.skeleton(h.n_features)?;
        fill_tabular(&r, &h, &mut f, c.d_model, c.score)?;
        Ok(JepaOd {
            config: h.config,
            fitted: Some(f),
        })
    }
}

impl TJepaOd {
    /// The fitted detector as the bytes of a safetensors file.
    ///
    /// # Errors
    ///
    /// If the detector is not fitted.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let f = self.fitted.as_ref().ok_or(OdError::NotFitted)?;
        tabular_bytes(f, Kind::TJepa, &self.config)
    }

    /// Read a detector that [`to_bytes`](Self::to_bytes) wrote.
    ///
    /// # Errors
    ///
    /// If the bytes are not such a detector.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let (r, h) = Reader::open::<TJepaConfig>(bytes, Kind::TJepa)?;
        let c = &h.config;
        check_masks(h.n_features.min(c.max_tokens), c.n_mask_samples)?;
        r.check_sizes(&[
            (c.d_model, c.d_model),
            (h.n_features, c.d_model),
            (c.dim_feedforward, c.d_model),
            (c.pred_dim, c.pred_dim),
            (c.pred_feedforward, c.pred_dim),
            (c.n_reg_tokens, c.d_model),
            (c.n_layers, 1),
            (c.pred_layers, 1),
        ])?;
        let (mut f, _) = c.skeleton(h.n_features)?;
        fill_tabular(&r, &h, &mut f, c.d_model, c.score)?;
        Ok(TJepaOd {
            config: h.config,
            fitted: Some(f),
        })
    }
}

macro_rules! files {
    ($($name:ident),*) => {$(
        impl $name {
            /// Store the fitted detector in a safetensors file.
            ///
            /// # Errors
            ///
            /// If the detector is not fitted or the file cannot be written.
            pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
                write_file(path.as_ref(), &self.to_bytes()?)
            }

            /// Read a detector from a file that [`save`](Self::save) wrote.
            ///
            /// # Errors
            ///
            /// If the file cannot be read or does not hold such a detector.
            pub fn load(path: impl AsRef<Path>) -> Result<Self> {
                Self::from_bytes(&fs::read(path)?)
            }
        }
    )*};
}

files!(TsJepaOd, JepaOd, TJepaOd);

/// A stored detector of any kind.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum AnyDetector {
    /// A time-series detector.
    TimeSeries(TsJepaOd),
    /// A tabular detector.
    Jepa(JepaOd),
    /// A tabular detector with the recipe of T-JEPA.
    TJepa(TJepaOd),
}

impl AnyDetector {
    /// Read whichever detector the bytes hold.
    ///
    /// # Errors
    ///
    /// If they hold none.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        Ok(match peek(bytes)? {
            Kind::TimeSeries => AnyDetector::TimeSeries(TsJepaOd::from_bytes(bytes)?),
            Kind::Jepa => AnyDetector::Jepa(JepaOd::from_bytes(bytes)?),
            Kind::TJepa => AnyDetector::TJepa(TJepaOd::from_bytes(bytes)?),
        })
    }

    /// Read whichever detector the file holds.
    ///
    /// # Errors
    ///
    /// If the file cannot be read or holds none.
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_bytes(&fs::read(path)?)
    }

    /// Store the detector.
    ///
    /// # Errors
    ///
    /// If the detector is not fitted or the file cannot be written.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        match self {
            AnyDetector::TimeSeries(d) => d.save(path),
            AnyDetector::Jepa(d) => d.save(path),
            AnyDetector::TJepa(d) => d.save(path),
        }
    }

    /// Read another score from now on, see [`TsJepaOd::set_score`].
    ///
    /// # Errors
    ///
    /// If the detector cannot give that score.
    pub fn set_score(&mut self, score: Score) -> std::result::Result<(), OdError> {
        match self {
            AnyDetector::TimeSeries(d) => d.set_score(score),
            AnyDetector::Jepa(d) => d.set_score(score),
            AnyDetector::TJepa(d) => d.set_score(score),
        }
    }
}

impl Detector for AnyDetector {
    fn fit(&mut self, x: &Matrix) -> std::result::Result<(), OdError> {
        match self {
            AnyDetector::TimeSeries(d) => d.fit(x),
            AnyDetector::Jepa(d) => d.fit(x),
            AnyDetector::TJepa(d) => d.fit(x),
        }
    }

    fn decision_function(&self, x: &Matrix) -> std::result::Result<Vec<f64>, OdError> {
        match self {
            AnyDetector::TimeSeries(d) => d.decision_function(x),
            AnyDetector::Jepa(d) => d.decision_function(x),
            AnyDetector::TJepa(d) => d.decision_function(x),
        }
    }

    fn state(&self) -> Option<&FitState> {
        match self {
            AnyDetector::TimeSeries(d) => d.state(),
            AnyDetector::Jepa(d) => d.state(),
            AnyDetector::TJepa(d) => d.state(),
        }
    }
}
