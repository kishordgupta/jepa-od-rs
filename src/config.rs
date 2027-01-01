//! Options shared by the detectors.

use pyod_rs::OdError;
use serde::{Deserialize, Serialize};
use std::fmt;
use std::str::FromStr;

pub(crate) type Result<T> = std::result::Result<T, OdError>;

pub(crate) fn invalid(msg: impl Into<String>) -> OdError {
    OdError::InvalidParameter(msg.into())
}

/// Look `s` up in a table of names; the error lists the names.
pub(crate) fn parse_name<T: Copy>(
    s: &str,
    table: &[(&'static str, T)],
    what: &str,
) -> std::result::Result<T, String> {
    table
        .iter()
        .find(|(n, _)| *n == s)
        .map(|(_, v)| *v)
        .ok_or_else(|| {
            let names: Vec<&str> = table.iter().map(|(n, _)| *n).collect();
            format!("unknown {what} {s:?}; known: {}", names.join(", "))
        })
}

/// Which anomaly score a detector returns.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Score {
    /// Latent prediction error of hidden tokens.
    Pred,
    /// Mahalanobis distance of every token embedding to the Gaussian of the
    /// training embeddings.
    Embed,
    /// Mean of `Pred` and `Embed` after standardising each.
    Combined,
    /// Mahalanobis distance of the embeddings of a whole window
    /// (time series only). It sees anomalies that last longer than a patch and
    /// is blunt on single points.
    Window,
    /// Mean of `Embed` and `Window` after standardising each (time series only).
    Multiscale,
}

impl Score {
    /// Every score with its name.
    pub const ALL: [(&'static str, Score); 5] = [
        ("pred", Score::Pred),
        ("embed", Score::Embed),
        ("combined", Score::Combined),
        ("window", Score::Window),
        ("multiscale", Score::Multiscale),
    ];

    /// True for the scores that look at whole windows and therefore need a
    /// fit that prepared them.
    pub fn needs_windows(self) -> bool {
        matches!(self, Score::Window | Score::Multiscale)
    }
}

impl FromStr for Score {
    type Err = String;
    fn from_str(s: &str) -> std::result::Result<Self, String> {
        parse_name(s, &Self::ALL, "score")
    }
}

/// How the scores of all windows and masks that cover a timestamp are joined.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Aggregation {
    /// Their mean.
    Mean,
    /// Their maximum.
    Max,
}

impl Aggregation {
    /// Both aggregations with their names.
    pub const ALL: [(&'static str, Aggregation); 2] =
        [("mean", Aggregation::Mean), ("max", Aggregation::Max)];
}

impl FromStr for Aggregation {
    type Err = String;
    fn from_str(s: &str) -> std::result::Result<Self, String> {
        parse_name(s, &Self::ALL, "aggregation")
    }
}

/// How a tabular detector keeps its embeddings from collapsing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TargetMode {
    /// One shared encoder and the SIGReg regulariser (LeJEPA).
    Sigreg,
    /// A target encoder that is a moving average of the online one (I-JEPA).
    Ema,
}

/// The loss between predicted and actual embeddings of a tabular detector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Criterion {
    /// Mean squared error.
    Mse,
    /// Mean absolute error.
    Mae,
}

/// The value of a constant of a JEPA version, see
/// [`TsJepaConfig::variant_params`](crate::TsJepaConfig::variant_params).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ParamValue {
    /// On or off.
    Bool(bool),
    /// A number; whole numbers are used for counts.
    Number(f64),
    /// Several numbers, for example a range.
    List(Vec<f64>),
    /// One of a few names, for example which quantity a score reads.
    Text(String),
    /// Chosen by the version from the sizes of the network.
    Auto,
}

impl From<f64> for ParamValue {
    fn from(v: f64) -> Self {
        ParamValue::Number(v)
    }
}
impl From<i32> for ParamValue {
    fn from(v: i32) -> Self {
        ParamValue::Number(v.into())
    }
}
impl From<bool> for ParamValue {
    fn from(v: bool) -> Self {
        ParamValue::Bool(v)
    }
}
impl From<&str> for ParamValue {
    fn from(v: &str) -> Self {
        ParamValue::Text(v.to_string())
    }
}
impl<const N: usize> From<[f64; N]> for ParamValue {
    fn from(v: [f64; N]) -> Self {
        ParamValue::List(v.to_vec())
    }
}

impl fmt::Display for ParamValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ParamValue::Bool(b) => write!(f, "{b}"),
            ParamValue::Number(v) => write!(f, "{v}"),
            ParamValue::List(v) => write!(f, "{v:?}"),
            ParamValue::Text(v) => write!(f, "{v}"),
            ParamValue::Auto => write!(f, "auto"),
        }
    }
}

impl FromStr for ParamValue {
    type Err = String;
    /// `true`, `false`, `auto`, a number, numbers separated by commas, or a
    /// name of letters.
    fn from_str(s: &str) -> std::result::Result<Self, String> {
        let number = |v: &str| {
            v.trim()
                .parse::<f64>()
                .map_err(|_| format!("not a number: {v:?}"))
        };
        match s {
            "true" => Ok(ParamValue::Bool(true)),
            "false" => Ok(ParamValue::Bool(false)),
            "auto" => Ok(ParamValue::Auto),
            _ if s.contains(',') => s
                .split(',')
                .map(number)
                .collect::<std::result::Result<_, _>>()
                .map(ParamValue::List),
            // `inf` and `nan` are numbers, which the checks of a constant refuse
            _ if number(s).is_err() && !s.is_empty() && s.chars().all(char::is_alphabetic) => {
                Ok(ParamValue::Text(s.to_string()))
            }
            _ => number(s).map(ParamValue::Number),
        }
    }
}

/// How the momentum of a target network changes during training.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Schedule {
    Linear,
    Cosine,
    Fixed,
}

impl Schedule {
    /// Momentum after a share `frac` of the training steps.
    pub fn at(self, start: f64, end: f64, frac: f64) -> f64 {
        match self {
            Schedule::Fixed => start,
            Schedule::Cosine => {
                end - (end - start) * 0.5 * (1.0 + (std::f64::consts::PI * frac).cos())
            }
            Schedule::Linear => start + (end - start) * frac,
        }
    }
}

macro_rules! variants {
    ($($(#[$doc:meta])* $id:ident = $name:literal),* $(,)?) => {
        /// The JEPA version that trains the network of
        /// [`TsJepaOd`](crate::TsJepaOd).
        ///
        /// A version brings its network, its target mechanism and its loss. The
        /// model sizes, the optimiser, the training budget and the scores are
        /// the detector's own and the same for every version.
        ///
        /// The Python package wrote every version from its paper, not from
        /// the authors' code, and this crate follows the Python package, not
        /// the papers. Several versions leave out or change a part of their
        /// paper (an action input, a planner, a term of a loss); the page
        /// `docs/variants.md` of the Python package says which, and the
        /// anomaly scores are the detector's, not the papers'.
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
        #[non_exhaustive]
        pub enum Variant {
            $($(#[$doc])* #[serde(rename = $name)] $id),*
        }

        impl Variant {
            /// Every version, in the order in which the Python package added them.
            pub const ALL: &'static [(&'static str, Variant)] = &[$(($name, Variant::$id)),*];

            /// The name used by the Python package.
            pub fn name(self) -> &'static str {
                match self { $(Variant::$id => $name),* }
            }
        }
    };
}

variants! {
    /// LeJEPA: one shared encoder with SIGReg, hidden patches predicted from
    /// visible ones. The default.
    LeJepa = "lejepa",
    /// I-JEPA: a moving-average target encoder with normalised targets.
    IJepa = "ijepa",
    /// TS-JEPA (arXiv:2509.25449): convolutional patch embedding, normalised
    /// encoder, absolute error.
    TsJepa = "tsjepa",
    /// T-JEPA (arXiv:2410.05016): a regularisation token and a post-norm encoder.
    TJepa = "tjepa",
    /// V-JEPA (arXiv:2404.08471): I-JEPA with an absolute-error loss.
    VJepa = "vjepa",
    /// V-JEPA 2.1 (arXiv:2603.14482): also predicts the visible patches, at
    /// several encoder depths.
    VJepa21 = "vjepa21",
    /// C-JEPA (arXiv:2410.19560): I-JEPA plus VICReg terms on the context.
    CJepa = "cjepa",
    /// Stochastic-latent JEPA (arXiv:2611.09302): a Gaussian latent for the
    /// predictor and a KL term.
    SJepa = "sjepa",
    /// SALT (arXiv:2509.24317): targets from a frozen teacher that was trained by
    /// masked reconstruction.
    Salt = "salt",
    /// LeJEPA with VICReg's variance and covariance terms (arXiv:2602.03604).
    VicReg = "vicreg",
    /// KerJEPA (arXiv:2512.19605): a closed-form kernel discrepancy.
    KerJepa = "kerjepa",
    /// Rectified LpJEPA (arXiv:2602.01456): non-negative, sparse embeddings.
    LpJepa = "lpjepa",
    /// lambda-JEPA (arXiv:2609.35288): a Gaussian divergence on the embeddings.
    LambdaJepa = "lambdajepa",
    /// LeNEPA (arXiv:2607.00958): a causal Transformer predicts the next patch.
    LeNepa = "lenepa",
    /// LeWorldModel (arXiv:2603.19312) without actions.
    LeWm = "lewm",
    /// CF-JEPA (arXiv:2606.07031): crops of the window as context, a
    /// convolutional encoder.
    CfJepa = "cfjepa",
    /// STST-JEPA (arXiv:2607.06629): targets from a copy of the tokenizer.
    StstJepa = "ststjepa",
    /// HEPA (arXiv:2605.11130): predictor conditioned on the horizon.
    Hepa = "hepa",
    /// Sub-JEPA (arXiv:2605.09241): SIGReg in frozen random subspaces.
    SubJepa = "subjepa",
    /// Temporal straightening (arXiv:2603.12231): a curvature term.
    Straight = "straight",
    /// MotionJEPA (arXiv:2609.23881): embeddings of patch differences.
    MotionJepa = "motionjepa",
    /// N-JEPA (arXiv:2507.15216): a second predictor with noisy mask tokens.
    NJepa = "njepa",
    /// GMM-anchored JEPA (arXiv:2602.09040): cluster posteriors of a frozen
    /// Gaussian mixture.
    GmmJepa = "gmmjepa",
    /// Variational JEPA (arXiv:2601.14354): the predictor returns a Gaussian.
    Variational = "variational",
    /// PhiJEPA (arXiv:2611.27516): prediction towards a corrupted and then the
    /// clean view.
    PhiJepa = "phijepa",
    /// HAR-JEPA (arXiv:2607.16350): VICReg and norm terms on the predictions.
    HarJepa = "harjepa",
    /// SC-JEPA, also MTS-JEPA (arXiv:2602.04643): distributions over a soft
    /// codebook, one variable at a time.
    ScJepa = "scjepa",
    /// ReJEPA (arXiv:2611.31910): LeWorldModel with a `log cosh` loss.
    LogCosh = "logcosh",
    /// LiND-JEPA (arXiv:2611.40543): a linear and a non-linear part.
    LindJepa = "lindjepa",
    /// Slow SVReg (arXiv:2611.35007): a floor on the spread, slow channels.
    SvReg = "svreg",
    /// SADL (arXiv:2611.21596): LeWorldModel with a supply regulariser.
    Sadl = "sadl",
    /// JEPA-HITS (arXiv:2611.02489): Huber loss and a spectral term.
    HitsJepa = "hitsjepa",
    /// Re-JEPA (arXiv:2611.27299): latent prediction plus reconstruction of the
    /// Fourier amplitudes and phases.
    ReJepa = "rejepa",
    /// MADJEPA (arXiv:2611.25194): I-JEPA, a distilled student and a classifier.
    MadJepa = "madjepa",
    /// Mid-JEPA (arXiv:2612.03235): the middle of an interval from its ends.
    MidJepa = "midjepa",
    /// Denoising Predictive Coding (arXiv:2612.07941), forecasting case.
    Dpc = "dpc",
    /// The S-JEPA of arXiv:2611.39990: a conditional denoiser as predictor.
    ScoreJepa = "scorejepa",
    /// GLIMPSE (arXiv:2612.22218): hidden samples are replaced at the input;
    /// latent prediction and reconstruction of the samples together.
    Glimpse = "glimpse",
    /// DecJEPA (arXiv:2612.18609): I-JEPA with a cosine loss, a context with
    /// some frequencies removed and a decoder of the window.
    DecJepa = "decjepa",
    /// Stroke-JEPA (arXiv:2612.18513), fine level only: a causal encoder
    /// predicts the next patch in a copy that reads the whole window.
    StrokeJepa = "strokejepa",
    /// LeWorldModel with temporal discrimination and difficulty prediction
    /// (arXiv:2612.16728).
    TdCare = "tdcare",
    /// INTACT (arXiv:2607.26056) carried over to series without actions: the
    /// change from one patch to the next stands in for the action. Not the
    /// paper's model.
    Intact4Od = "intact-4od-jepa",
    /// AdaJEPA (arXiv:2606.32026): trained like `straight`; keeps learning
    /// from the series while it scores it.
    AdaJepa = "adajepa",
    /// ReWorldModel (arXiv:2612.34388) without its planner: the predictor
    /// also predicts the previous patch.
    ReWm = "rewm",
    /// MIGReg (arXiv:2612.32733): LeWorldModel with a test in subspaces that
    /// do not overlap, along rotated orthonormal frames.
    MigReg = "migreg",
    /// AP-JEPA (arXiv:2612.24874): a diagonal predictor in closed form and
    /// PairSIGReg.
    ApJepa = "apjepa",
    /// PhaseJEPA (arXiv:2612.26644): complex latents per channel; the
    /// predictor is a rotation by learned frequencies.
    PhaseJepa = "phasejepa",
    /// Predictive isotropy (arXiv:2612.47036): LeJEPA with the test for a
    /// standard Gaussian moved from the embeddings to the predictions.
    PiReg = "pireg",
    /// ATLAS (arXiv:2609.36333) without actions: LeWorldModel with WEMReg, a
    /// Wasserstein distance to a Gaussian, and a term that keeps the pairwise
    /// distances of the hidden layer of the per-patch encoder.
    Atlas = "atlas",
    /// L2WM (arXiv:2612.39633) without actions: the next embedding is the
    /// present one plus an update of low rank whose directions depend on the
    /// last states. No Transformer.
    L2Wm = "l2wm",
    /// Ananke-WM (arXiv:2612.43483) without actions: the embedding of a patch
    /// is a set of points on hyperboloids, which a causal Transformer turns
    /// and boosts in closed form. `d_model` must be a multiple of 4.
    Ananke = "ananke",
}

impl Variant {
    /// The versions whose name, constants and scores change only with a notice
    /// in the changelog.
    pub fn stable() -> impl Iterator<Item = Variant> {
        Self::ALL.iter().map(|(_, v)| *v).filter(|v| v.is_stable())
    }

    /// The versions that may change or be removed in a minor release.
    pub fn experimental() -> impl Iterator<Item = Variant> {
        Self::ALL.iter().map(|(_, v)| *v).filter(|v| !v.is_stable())
    }

    /// Whether the stability policy covers this version.
    pub fn is_stable(self) -> bool {
        let position = Self::ALL.iter().position(|(_, v)| *v == self);
        position.is_some_and(|i| i < 16)
    }

    /// Whether the depth of the network depends on `pred_layers`: the versions
    /// that hide patches, SC-JEPA and Stroke-JEPA.
    pub(crate) fn has_predictor(self) -> bool {
        use Variant::{
            AdaJepa, Ananke, ApJepa, Atlas, CfJepa, Dpc, Hepa, Intact4Od, L2Wm, LeNepa, LeWm,
            LindJepa, LogCosh, MidJepa, MigReg, MotionJepa, PhaseJepa, ReWm, Sadl, ScoreJepa,
            Straight, SubJepa, SvReg, TdCare,
        };
        !matches!(
            self,
            CfJepa
                | Dpc
                | Hepa
                | LeNepa
                | LeWm
                | LindJepa
                | LogCosh
                | MidJepa
                | MotionJepa
                | Sadl
                | ScoreJepa
                | Straight
                | SubJepa
                | SvReg
                | TdCare
                | Intact4Od
                | AdaJepa
                | ReWm
                | MigReg
                | ApJepa
                | PhaseJepa
                | Atlas
                | L2Wm
                | Ananke
        )
    }

    /// The constants of this version and their published or chosen values.
    pub fn default_params(self) -> Vec<(&'static str, ParamValue)> {
        crate::variants::default_params(self)
    }
}

impl fmt::Display for Variant {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl FromStr for Variant {
    type Err = String;
    fn from_str(s: &str) -> std::result::Result<Self, String> {
        parse_name(s, Self::ALL, "variant")
    }
}

/// What a training loop reports after every epoch.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Progress {
    /// Name of the training stage; most versions have one, `"train"`.
    pub stage: &'static str,
    /// Finished epochs of the stage.
    pub epoch: usize,
    /// Epochs of the stage.
    pub epochs: usize,
    /// Mean latent prediction loss of the epoch.
    pub loss: f64,
}

pub(crate) fn check_range(name: &str, v: f64, ok: bool, rule: &str) -> Result<()> {
    if ok && v.is_finite() {
        return Ok(());
    }
    Err(invalid(format!("{name} must be {rule}, got {v}")))
}

pub(crate) fn check_positive(name: &str, v: usize) -> Result<()> {
    if v == 0 {
        return Err(invalid(format!("{name} must be at least 1")));
    }
    Ok(())
}

/// Checks of the sizes that every Transformer needs.
pub(crate) fn check_heads(d_model: usize, n_heads: usize) -> Result<()> {
    check_positive("n_heads", n_heads)?;
    check_positive("d_model", d_model)?;
    if !d_model.is_multiple_of(n_heads) {
        return Err(invalid(format!(
            "d_model ({d_model}) must be a multiple of n_heads ({n_heads})"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn variant_lists() {
        assert_eq!(Variant::ALL.len(), 51);
        assert_eq!(Variant::stable().count(), 16);
        assert_eq!(Variant::experimental().count(), 35);
        for (name, v) in Variant::ALL {
            assert_eq!(name.parse::<Variant>().unwrap(), *v);
            assert_eq!(serde_json::to_string(v).unwrap(), format!("{name:?}"));
        }
        let err = "jepa".parse::<Variant>().unwrap_err();
        assert!(err.contains("lejepa") && err.contains("phasejepa"));
    }

    #[test]
    fn momentum_schedules() {
        assert_eq!(Schedule::Linear.at(0.9, 1.0, 1.0), 1.0);
        assert_eq!(Schedule::Fixed.at(0.9, 1.0, 1.0), 0.9);
        assert!((Schedule::Cosine.at(0.9, 1.0, 0.0) - 0.9).abs() < 1e-12);
    }

    #[test]
    fn param_values_parse() {
        assert_eq!("0.5,2".parse(), Ok(ParamValue::List(vec![0.5, 2.0])));
        assert_eq!("3".parse(), Ok(ParamValue::Number(3.0)));
        assert_eq!("auto".parse(), Ok(ParamValue::Auto));
        assert_eq!("action".parse(), Ok(ParamValue::Text("action".into())));
        assert!("nan"
            .parse::<ParamValue>()
            .is_ok_and(|v| matches!(v, ParamValue::Number(_))));
        assert!("1x".parse::<ParamValue>().is_err());
        assert!("".parse::<ParamValue>().is_err());
        // a name survives the way through a stored detector
        let text = serde_json::to_string(&ParamValue::from("paper")).unwrap();
        assert_eq!(text, "\"paper\"");
        assert_eq!(
            serde_json::from_str::<ParamValue>(&text).unwrap(),
            "paper".into()
        );
    }
}
