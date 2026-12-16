//! Evaluation measures for the anomaly scores of a time series.
//!
//! The nine measures that the TSB-AD benchmark (Liu and Paparrizos, NeurIPS 2024)
//! reports for a score vector. Four need no threshold: the areas under the ROC
//! and the precision-recall curve and their volumes over a range of label
//! extensions (VUS). The other five are the best F1 of a kind over many
//! thresholds, that is, with a threshold chosen with the labels, as TSB-AD
//! reports them.
//!
//! The definitions, including their edge cases, follow TSB-AD's evaluation code
//! so that numbers can be compared with that benchmark.
//!
//! ```
//! use jepa_od_rs::metrics::{ts_metrics, Metric};
//!
//! # fn main() -> Result<(), jepa_od_rs::OdError> {
//! let labels = [0, 0, 0, 1, 1, 0, 0, 0];
//! let scores = [0.1, 0.2, 0.1, 0.9, 0.8, 0.3, 0.1, 0.2];
//! let values = ts_metrics(&labels, &scores, 2)?;
//! assert_eq!(values[&Metric::AucRoc], 1.0);
//! # Ok(())
//! # }
//! ```

use crate::config::{invalid, Result};
use rayon::prelude::*;
use std::collections::BTreeMap;
use std::fmt;

/// The measures of [`ts_metrics`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Metric {
    /// Volume under the precision-recall surface, the measure that TSB-AD ranks
    /// by.
    VusPr,
    /// Volume under the ROC surface.
    VusRoc,
    /// Average precision.
    AucPr,
    /// Area under the ROC curve.
    AucRoc,
    /// Best point-wise F1.
    StandardF1,
    /// Best F1 after point adjustment: an anomaly counts as found in full once
    /// one of its timestamps is flagged.
    PointAdjustedF1,
    /// Best F1 of event recall and point-wise precision.
    EventF1,
    /// Best range-based F1 (Tatbul et al., 2018).
    RangeF1,
    /// Best affiliation F1 (Huet et al., 2022).
    AffiliationF1,
}

impl Metric {
    /// All measures in the order of TSB-AD.
    pub const ALL: [Metric; 9] = [
        Metric::VusPr,
        Metric::VusRoc,
        Metric::AucPr,
        Metric::AucRoc,
        Metric::StandardF1,
        Metric::PointAdjustedF1,
        Metric::EventF1,
        Metric::RangeF1,
        Metric::AffiliationF1,
    ];

    /// The name that TSB-AD and the Python package use.
    pub fn name(self) -> &'static str {
        match self {
            Metric::VusPr => "VUS-PR",
            Metric::VusRoc => "VUS-ROC",
            Metric::AucPr => "AUC-PR",
            Metric::AucRoc => "AUC-ROC",
            Metric::StandardF1 => "Standard-F1",
            Metric::PointAdjustedF1 => "PA-F1",
            Metric::EventF1 => "Event-based-F1",
            Metric::RangeF1 => "R-based-F1",
            Metric::AffiliationF1 => "Affiliation-F",
        }
    }
}

impl fmt::Display for Metric {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Thresholds of the F measures, evenly spaced between the extreme scores.
const F_THRESHOLDS: usize = 100;
/// Thresholds of the volumes, at evenly spaced ranks of the scores.
const VUS_THRESHOLDS: usize = 250;

/// Labels and scores that belong together, with both classes present.
struct Data<'a> {
    label: &'a [u8],
    score: &'a [f64],
    /// First and last timestamp of every anomaly.
    events: Vec<(usize, usize)>,
    positives: usize,
}

impl<'a> Data<'a> {
    fn new(label: &'a [u8], score: &'a [f64]) -> Result<Self> {
        if label.len() != score.len() {
            return Err(invalid(format!(
                "{} labels do not fit to {} scores",
                label.len(),
                score.len()
            )));
        }
        if let Some(l) = label.iter().find(|l| **l > 1) {
            return Err(invalid(format!("labels must be 0 or 1, got {l}")));
        }
        if score.iter().any(|s| !s.is_finite()) {
            return Err(invalid("the scores must be finite"));
        }
        let positives = label.iter().filter(|l| **l == 1).count();
        if positives == 0 || positives == label.len() {
            return Err(invalid("the labels must hold both classes"));
        }
        Ok(Data {
            events: runs(label.iter().map(|l| *l == 1)),
            label,
            score,
            positives,
        })
    }

    /// Scores of the timestamps with the label `l` in ascending order.
    fn sorted(&self, l: u8) -> Vec<f64> {
        let mut v: Vec<f64> = self
            .label
            .iter()
            .zip(self.score)
            .filter(|(x, _)| **x == l)
            .map(|(_, s)| *s)
            .collect();
        v.sort_unstable_by(f64::total_cmp);
        v
    }

    fn thresholds(&self) -> Vec<f64> {
        let lo = self.score.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = self.score.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let step = (hi - lo) / (F_THRESHOLDS - 1) as f64;
        (0..F_THRESHOLDS)
            .map(|i| {
                if i + 1 == F_THRESHOLDS {
                    hi
                } else {
                    lo + i as f64 * step
                }
            })
            .collect()
    }

    fn highest(&self, first: usize, last: usize) -> f64 {
        self.score[first..=last]
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max)
    }
}

/// First and last index of every run of true values.
fn runs(values: impl Iterator<Item = bool>) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut start = None;
    let mut n = 0;
    for (i, v) in values.enumerate() {
        n = i + 1;
        match (v, start) {
            (true, None) => start = Some(i),
            (false, Some(s)) => {
                out.push((s, i - 1));
                start = None;
            }
            _ => {}
        }
    }
    if let Some(s) = start {
        out.push((s, n - 1));
    }
    out
}

/// Number of values strictly above `t` in an ascending slice.
fn count_above(sorted: &[f64], t: f64) -> usize {
    sorted.len() - sorted.partition_point(|v| *v <= t)
}

/// Number of values at or above `t` in an ascending slice.
fn count_from(sorted: &[f64], t: f64) -> usize {
    sorted.len() - sorted.partition_point(|v| *v < t)
}

/// The largest value; NaN only if the first one is NaN, as Python's `max` has
/// it.
fn best(values: impl IntoIterator<Item = f64>) -> f64 {
    let mut values = values.into_iter();
    let first = values.next().unwrap_or(f64::NAN);
    values.fold(first, |a, b| if b > a { b } else { a })
}

/// Numbers of flagged anomalous and normal timestamps after every distinct
/// score, from the highest score down.
fn curve(d: &Data) -> Vec<(f64, f64)> {
    let mut order: Vec<usize> = (0..d.score.len()).collect();
    order.sort_unstable_by(|&a, &b| d.score[b].total_cmp(&d.score[a]));
    let (mut tp, mut fp) = (0.0, 0.0);
    let mut out = Vec::new();
    for (k, &i) in order.iter().enumerate() {
        if d.label[i] == 1 {
            tp += 1.0;
        } else {
            fp += 1.0;
        }
        if order.get(k + 1).is_none_or(|&j| d.score[j] != d.score[i]) {
            out.push((tp, fp));
        }
    }
    out
}

/// Area under the ROC curve.
///
/// # Errors
///
/// As for [`ts_metrics`].
pub fn auc_roc(label: &[u8], score: &[f64]) -> Result<f64> {
    let d = Data::new(label, score)?;
    let mut area = 0.0;
    let mut last = (0.0, 0.0);
    for (tp, fp) in curve(&d) {
        area += (fp - last.1) * (tp + last.0) / 2.0;
        last = (tp, fp);
    }
    let p = d.positives as f64;
    Ok(area / (p * (label.len() as f64 - p)))
}

/// Average precision.
///
/// # Errors
///
/// As for [`ts_metrics`].
pub fn auc_pr(label: &[u8], score: &[f64]) -> Result<f64> {
    let d = Data::new(label, score)?;
    let mut last = 0.0;
    let mut sum = 0.0;
    for (tp, fp) in curve(&d) {
        sum += (tp - last) * tp / (tp + fp);
        last = tp;
    }
    Ok(sum / d.positives as f64)
}

/// VUS-ROC and VUS-PR, the volumes under the surfaces that the curves form when
/// the labels are extended by `0 ..= window` timestamps.
///
/// TSB-AD takes the dominant period of the series as the window, see
/// [`acf_window`].
///
/// # Errors
///
/// As for [`ts_metrics`].
pub fn vus(label: &[u8], score: &[f64], window: usize) -> Result<(f64, f64)> {
    let d = Data::new(label, score)?;
    let n = score.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| score[b].total_cmp(&score[a]));
    let mut ascending = score.to_vec();
    ascending.sort_unstable_by(f64::total_cmp);
    let thresholds: Vec<f64> = (0..VUS_THRESHOLDS)
        .map(|i| (i as f64 * ((n - 1) as f64 / (VUS_THRESHOLDS - 1) as f64)) as usize)
        .map(|rank| score[order[rank.min(n - 1)]])
        .collect();
    let flagged: Vec<usize> = thresholds
        .iter()
        .map(|t| count_from(&ascending, *t))
        .collect();
    // sum of the labels of the flagged timestamps, at every threshold
    let flagged_sum = |values: &dyn Fn(usize) -> f64| {
        let mut out = Vec::with_capacity(flagged.len());
        let (mut done, mut sum) = (0, 0.0);
        for &k in &flagged {
            order[done..k].iter().for_each(|&i| sum += values(i));
            done = k;
            out.push(sum);
        }
        out
    };
    let inside = flagged_sum(&|i| f64::from(label[i]));
    let (positives, total) = (d.positives as f64, n as f64);

    let areas: Vec<(f64, f64)> = (0..=window)
        .into_par_iter()
        .map(|w| {
            let extended = extend_labels(&d, w);
            let mut highest: Vec<f64> = extended_events(&d.events, w, n)
                .into_iter()
                .map(|(a, b)| {
                    if a <= b {
                        d.highest(a, b)
                    } else {
                        f64::NEG_INFINITY
                    }
                })
                .collect();
            highest.sort_unstable_by(f64::total_cmp);
            let tp = flagged_sum(&|i| extended[i]);
            let (mut roc, mut pr) = (0.0, 0.0);
            let (mut last_tpr, mut last_fpr) = (0.0, 0.0);
            for (i, t) in thresholds.iter().enumerate() {
                let found = count_from(&highest, *t) as f64;
                let p = (positives + tp[i] - inside[i] + positives) / 2.0;
                let tpr = (tp[i] / p).min(1.0) * found / highest.len() as f64;
                let fpr = (flagged[i] as f64 - tp[i]) / (total - p);
                roc += (fpr - last_fpr) * (tpr + last_tpr) / 2.0;
                pr += (tpr - last_tpr) * tp[i] / flagged[i] as f64;
                (last_tpr, last_fpr) = (tpr, fpr);
            }
            (roc + (1.0 - last_fpr) * (1.0 + last_tpr) / 2.0, pr)
        })
        .collect();
    let count = areas.len() as f64;
    let sum = areas.iter().fold((0.0, 0.0), |s, a| (s.0 + a.0, s.1 + a.1));
    Ok((sum.0 / count, sum.1 / count))
}

/// Labels with a square-root ramp of `window / 2` timestamps on both sides of
/// every anomaly, at most one.
fn extend_labels(d: &Data, window: usize) -> Vec<f64> {
    let mut out: Vec<f64> = d.label.iter().map(|l| f64::from(*l)).collect();
    for k in 1..=window / 2 {
        let ramp = (1.0 - k as f64 / window as f64).sqrt();
        for &(start, end) in &d.events {
            if let Some(v) = out.get_mut(end + k) {
                *v += ramp;
            }
            if start >= k {
                out[start - k] += ramp;
            }
        }
    }
    out.iter_mut().for_each(|v| *v = v.min(1.0));
    out
}

/// The anomalies widened by `window / 2` on both sides and merged where they
/// touch.
fn extended_events(events: &[(usize, usize)], window: usize, n: usize) -> Vec<(usize, usize)> {
    let half = window / 2;
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(events.len());
    let mut current = (events[0].0.saturating_sub(half), events[0].1);
    for &(start, end) in &events[1..] {
        if current.1 + half < start.saturating_sub(half) {
            out.push((current.0, current.1 + half));
            current.0 = start - half;
        }
        current.1 = end;
    }
    out.push((current.0, (current.1 + half).min(n - 1)));
    out
}

/// Best point-wise F1 over all thresholds.
///
/// # Errors
///
/// As for [`ts_metrics`].
pub fn standard_f1(label: &[u8], score: &[f64]) -> Result<f64> {
    let d = Data::new(label, score)?;
    let p = d.positives as f64;
    Ok(best(curve(&d).into_iter().map(|(tp, fp)| {
        let (precision, recall) = (tp / (tp + fp), tp / p);
        2.0 * precision * recall / (precision + recall + 0.00001)
    })))
}

/// Best F1 after point adjustment. As in TSB-AD, the first timestamp of the
/// series is not filled in when an anomaly starts there.
///
/// # Errors
///
/// As for [`ts_metrics`].
pub fn point_adjusted_f1(label: &[u8], score: &[f64]) -> Result<f64> {
    let d = Data::new(label, score)?;
    let normal = d.sorted(0);
    let events: Vec<(usize, f64)> = d
        .events
        .iter()
        .map(|&(a, b)| (b - a + 1, d.highest(a, b)))
        .collect();
    let values = d.thresholds().into_iter().map(|t| {
        let mut tp: usize = events.iter().filter(|e| e.1 > t).map(|e| e.0).sum();
        if d.events[0].0 == 0 && events[0].1 > t && score[0] <= t {
            tp -= 1;
        }
        if tp == 0 {
            return 0.0;
        }
        let wrong = count_above(&normal, t) + d.positives - tp;
        2.0 * tp as f64 / (2 * tp + wrong) as f64
    });
    Ok(best(values))
}

/// Best F1 of event recall (share of the anomalies with a flagged timestamp) and
/// point-wise precision. As in TSB-AD, an anomaly that reaches the end of the
/// series is looked at without its last timestamp.
///
/// # Errors
///
/// As for [`ts_metrics`].
pub fn event_f1(label: &[u8], score: &[f64]) -> Result<f64> {
    let d = Data::new(label, score)?;
    let (normal, anomalous) = (d.sorted(0), d.sorted(1));
    let highest: Vec<f64> = d
        .events
        .iter()
        .map(|&(a, b)| match b + 1 == label.len() {
            true if a == b => f64::NEG_INFINITY,
            true => d.highest(a, b - 1),
            false => d.highest(a, b),
        })
        .collect();
    let values = d.thresholds().into_iter().map(|t| {
        let recall = highest.iter().filter(|h| **h > t).count() as f64 / highest.len() as f64;
        let (tp, fp) = (count_above(&anomalous, t), count_above(&normal, t));
        let precision = if tp + fp > 0 {
            tp as f64 / (tp + fp) as f64
        } else {
            0.0
        };
        2.0 * recall * precision / (recall + precision + 1e-15)
    });
    Ok(best(values))
}

/// Cumulative counts of true values and of the starts of their runs, with a
/// leading zero.
struct Cumulative {
    ones: Vec<usize>,
    starts: Vec<usize>,
}

impl Cumulative {
    fn new(values: &[bool]) -> Self {
        let (mut ones, mut starts) = (vec![0], vec![0]);
        for (i, v) in values.iter().enumerate() {
            let start = *v && (i == 0 || !values[i - 1]);
            ones.push(ones[i] + usize::from(*v));
            starts.push(starts[i] + usize::from(start));
        }
        Cumulative { ones, starts }
    }
}

/// Range-based recall of Tatbul et al. with a flat positional bias and the
/// reciprocal cardinality factor.
fn range_recall(ranges: &[(usize, usize)], other: &[bool], c: &Cumulative, alpha: f64) -> f64 {
    if ranges.is_empty() {
        return 0.0;
    }
    let (mut existence, mut overlap) = (0.0, 0.0);
    for &(a, b) in ranges {
        let inside = c.ones[b + 1] - c.ones[a];
        let pieces = c.starts[b + 1] - c.starts[a + 1] + usize::from(other[a]);
        if inside > 0 {
            existence += 1.0;
        }
        if pieces > 0 {
            overlap += inside as f64 / (b - a + 1) as f64 / pieces as f64;
        }
    }
    (alpha * existence + (1.0 - alpha) * overlap) / ranges.len() as f64
}

/// Best range-based F1: the recall gives a weight of 0.2 to finding an anomaly
/// at all, the precision is the same formula with the roles swapped and without
/// that term.
///
/// # Errors
///
/// As for [`ts_metrics`].
pub fn range_f1(label: &[u8], score: &[f64]) -> Result<f64> {
    let d = Data::new(label, score)?;
    let real: Vec<bool> = label.iter().map(|l| *l == 1).collect();
    let real_counts = Cumulative::new(&real);
    let values: Vec<f64> = d
        .thresholds()
        .into_par_iter()
        .map(|t| {
            let pred: Vec<bool> = score.iter().map(|s| *s > t).collect();
            let recall = range_recall(&d.events, &pred, &Cumulative::new(&pred), 0.2);
            let precision = range_recall(&runs(pred.iter().copied()), &real, &real_counts, 0.0);
            if precision + recall == 0.0 {
                0.0
            } else {
                2.0 * recall * precision / (precision + recall)
            }
        })
        .collect();
    Ok(best(values))
}

/// The zone of the series that is closer to one anomaly than to any other, and
/// the anomaly as the half-open interval `[start, end)`.
#[derive(Debug, Clone, Copy)]
struct Zone {
    lo: f64,
    hi: f64,
    start: f64,
    end: f64,
}

impl Zone {
    /// Integral over `[a, b)`, outside of the anomaly, of the probability that a
    /// random point of the zone is at least as far from the anomaly.
    fn precision_outside(&self, a: f64, b: f64) -> f64 {
        let near = (a - self.end).max(self.start - b);
        let far = (b - self.end).max(self.start - a);
        let m = (self.start - self.lo).min(self.hi - self.end);
        let squares = far.min(m).powi(2) - near.min(m).powi(2);
        let line = far.max(m) - near.max(m);
        let covered = 0.5 * squares
            + m * line
            + 0.5 * (far * far - near * near)
            + (self.end - self.start) * (b - a);
        (b - a) - covered / (self.hi - self.lo)
    }

    fn precision(&self, a: f64, b: f64) -> f64 {
        let mut sum = (b.min(self.end) - a.max(self.start)).max(0.0);
        if a < self.start {
            sum += self.precision_outside(a, b.min(self.start));
        }
        if b > self.end {
            sum += self.precision_outside(a.max(self.end), b);
        }
        sum
    }

    /// Integral over the points `x` of `[lo, hi)`, all on one side of the edge
    /// `edge` of a prediction, of the probability that a random point of the
    /// zone is at least as far from `x` as the edge is.
    fn recall_beside(&self, lo: f64, hi: f64, edge: f64, before: bool) -> f64 {
        let hi = hi.max(lo);
        let centre = (0.5 * (self.lo + self.hi)).clamp(lo, hi);
        let m1 = (0.5 * (self.lo + edge)).clamp(lo, centre);
        let m2 = (0.5 * (self.hi + edge)).clamp(centre, hi);
        let sq = |a: f64, b: f64| b * b - a * a;
        let covered = if before {
            (edge - self.lo) * (m1 - lo) + 2.0 * edge * (centre - m1) - sq(m1, centre)
                + 2.0 * edge * (m2 - centre)
                - sq(centre, m2)
                + (self.hi + edge) * (hi - m2)
                - sq(m2, hi)
        } else {
            sq(lo, m1) - (self.lo + edge) * (m1 - lo) + sq(m1, centre) - 2.0 * edge * (centre - m1)
                + sq(centre, m2)
                - 2.0 * edge * (m2 - centre)
                + (self.hi - edge) * (hi - m2)
        };
        (hi - lo) - covered / (self.hi - self.lo)
    }

    /// Contribution of the prediction `[a, b)` to the recall, for the part
    /// `[u, v)` of the anomaly that is closest to it.
    fn recall(&self, u: f64, v: f64, a: f64, b: f64) -> f64 {
        if u >= v {
            return 0.0;
        }
        self.recall_beside(u, v.min(a), a, true)
            + self.recall_beside(u.max(b), v, b, false)
            + (v.min(b) - u.max(a)).max(0.0)
    }
}

/// Affiliation precision and recall of predicted half-open intervals.
fn affiliation(zones: &[Zone], predicted: &[(f64, f64)]) -> (f64, f64) {
    if predicted.is_empty() {
        return (f64::NAN, 0.0);
    }
    let (mut precision, mut hit, mut recall) = (0.0, 0, 0.0);
    let mut next = 0;
    for z in zones {
        // the predictions are in order; one can reach into several zones
        while next < predicted.len() && predicted[next].1 <= z.lo {
            next += 1;
        }
        let pieces: Vec<(f64, f64)> = predicted[next..]
            .iter()
            .take_while(|p| p.0 < z.hi)
            .map(|p| (p.0.max(z.lo), p.1.min(z.hi)))
            .collect();
        if pieces.is_empty() {
            continue;
        }
        let length: f64 = pieces.iter().map(|(a, b)| b - a).sum();
        precision += pieces.iter().map(|&(a, b)| z.precision(a, b)).sum::<f64>() / length;
        hit += 1;
        let mut sum = 0.0;
        for (i, &(a, b)) in pieces.iter().enumerate() {
            let left = if i > 0 {
                0.5 * (pieces[i - 1].1 + a)
            } else {
                z.lo
            };
            let right = pieces.get(i + 1).map_or(z.hi, |n| 0.5 * (b + n.0));
            sum += z.recall(z.start.max(left), z.end.min(right), a, b);
        }
        recall += sum / (z.end - z.start);
    }
    (precision / f64::from(hit), recall / zones.len() as f64)
}

/// Best affiliation F1. Every anomaly owns the zone of the series that is closer
/// to it than to any other; precision and recall are averaged over the zones.
///
/// # Errors
///
/// As for [`ts_metrics`].
pub fn affiliation_f1(label: &[u8], score: &[f64]) -> Result<f64> {
    let d = Data::new(label, score)?;
    let e = &d.events;
    let zones: Vec<Zone> = (0..e.len())
        .map(|i| Zone {
            lo: if i == 0 {
                0.0
            } else {
                0.5 * (e[i - 1].1 + 1 + e[i].0) as f64
            },
            hi: e
                .get(i + 1)
                .map_or(label.len() as f64, |n| 0.5 * (e[i].1 + 1 + n.0) as f64),
            start: e[i].0 as f64,
            end: (e[i].1 + 1) as f64,
        })
        .collect();
    let values: Vec<f64> = d
        .thresholds()
        .into_par_iter()
        .map(|t| {
            let predicted: Vec<(f64, f64)> = runs(score.iter().map(|s| *s > t))
                .into_iter()
                .map(|(a, b)| (a as f64, (b + 1) as f64))
                .collect();
            let (precision, recall) = affiliation(&zones, &predicted);
            2.0 * precision * recall / (precision + recall + 1e-15)
        })
        .collect();
    Ok(best(values))
}

/// Dominant period of a series, which TSB-AD uses as the window of the volumes:
/// the lag of the highest local maximum of the autocorrelation of the first
/// 20,000 values, from lag 3 on. 125 if it is above 300 or if there is none.
pub fn acf_window(x: &[f64]) -> usize {
    const BASE: usize = 3;
    const MAX_LAG: usize = 400;
    const DEFAULT: usize = 125;
    let x = &x[..x.len().min(20_000)];
    let n = x.len();
    if n == 0 {
        return DEFAULT;
    }
    let mean = x.iter().sum::<f64>() / n as f64;
    let d: Vec<f64> = x.iter().map(|v| v - mean).collect();
    let variance: f64 = d.iter().map(|v| v * v).sum();
    if variance <= 0.0 || !variance.is_finite() {
        return DEFAULT;
    }
    let acf: Vec<f64> = (BASE..=MAX_LAG.min(n - 1).max(BASE))
        .map(|lag| {
            d.iter()
                .zip(d.iter().skip(lag))
                .map(|(a, b)| a * b)
                .sum::<f64>()
                / variance
        })
        .collect();
    let mut peak: Option<(usize, f64)> = None;
    for i in 1..acf.len().saturating_sub(1) {
        let top = acf[i] > acf[i - 1] && acf[i] > acf[i + 1];
        if top && peak.is_none_or(|(_, v)| acf[i] >= v) {
            peak = Some((i, acf[i]));
        }
    }
    peak.map(|(i, _)| i + BASE)
        .filter(|p| *p <= 300)
        .unwrap_or(DEFAULT)
}

/// All nine measures of one score vector.
///
/// `label` is 1 at the anomalous timestamps, a higher `score` is more anomalous,
/// and `window` is the largest label extension of the volumes, see
/// [`acf_window`].
///
/// # Errors
///
/// If the lengths differ, a label is not 0 or 1, a score is not finite, or the
/// labels do not hold both classes.
pub fn ts_metrics(label: &[u8], score: &[f64], window: usize) -> Result<BTreeMap<Metric, f64>> {
    let (vus_roc, vus_pr) = vus(label, score, window)?;
    Ok(BTreeMap::from([
        (Metric::VusPr, vus_pr),
        (Metric::VusRoc, vus_roc),
        (Metric::AucPr, auc_pr(label, score)?),
        (Metric::AucRoc, auc_roc(label, score)?),
        (Metric::StandardF1, standard_f1(label, score)?),
        (Metric::PointAdjustedF1, point_adjusted_f1(label, score)?),
        (Metric::EventF1, event_f1(label, score)?),
        (Metric::RangeF1, range_f1(label, score)?),
        (Metric::AffiliationF1, affiliation_f1(label, score)?),
    ]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn perfect_scores() {
        let label = [0, 0, 1, 1, 1, 0, 0, 0, 1, 0];
        let score: Vec<f64> = label.iter().map(|l| f64::from(*l)).collect();
        for (m, v) in ts_metrics(&label, &score, 0).unwrap() {
            assert!((v - 1.0).abs() < 1e-4, "{m} {v}");
        }
    }

    #[test]
    fn unusable_input_is_an_error() {
        assert!(auc_roc(&[0, 1], &[0.0]).is_err());
        assert!(auc_roc(&[0, 0], &[0.0, 1.0]).is_err());
        assert!(auc_roc(&[0, 2], &[0.0, 1.0]).is_err());
        assert!(auc_roc(&[0, 1], &[0.0, f64::NAN]).is_err());
        assert!(ts_metrics(&[], &[], 3).is_err());
    }

    #[test]
    fn windows_of_degenerate_series() {
        assert_eq!(acf_window(&[]), 125);
        assert_eq!(acf_window(&[1.0]), 125);
        assert_eq!(acf_window(&[2.0; 500]), 125);
        assert_eq!(acf_window(&[1.0, 2.0, 1.5]), 125);
    }

    #[test]
    fn runs_at_the_edges() {
        let v = [true, true, false, true];
        assert_eq!(runs(v.into_iter()), [(0, 1), (3, 3)]);
        assert_eq!(runs(std::iter::empty()), []);
    }
}
