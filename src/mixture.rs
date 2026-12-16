//! A Gaussian mixture with diagonal covariances, fitted by
//! expectation-maximisation from a k-means start.

use crate::rng::TorchRng;

#[derive(Debug, Clone)]
pub(crate) struct DiagonalMixture {
    pub weights: Vec<f64>,
    pub means: Vec<f64>,
    pub variances: Vec<f64>,
}

fn distance(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum()
}

/// Index and squared distance of the centre next to `row`.
fn nearest(row: &[f64], centres: &[f64], dim: usize) -> (usize, f64) {
    let all = centres
        .chunks_exact(dim)
        .map(|c| distance(row, c))
        .enumerate();
    all.fold(
        (0, f64::INFINITY),
        |best, d| if d.1 < best.1 { d } else { best },
    )
}

/// Cluster of every row: k-means++ seeding and at most 100 Lloyd iterations.
fn k_means(x: &[f64], dim: usize, k: usize, rng: &mut TorchRng) -> Vec<usize> {
    let rows: Vec<&[f64]> = x.chunks_exact(dim).collect();
    let mut centres = rows[rng.randint(0, rows.len())].to_vec();
    while centres.len() < k * dim {
        let d: Vec<f64> = rows.iter().map(|r| nearest(r, &centres, dim).1).collect();
        let total: f64 = d.iter().sum();
        let mut target = f64::from(rng.uniform()) * total;
        let pick = d.iter().position(|v| {
            target -= v;
            target < 0.0
        });
        centres.extend_from_slice(rows[pick.unwrap_or(rows.len() - 1)]);
    }
    let mut labels = vec![usize::MAX; rows.len()];
    for _ in 0..100 {
        let new: Vec<usize> = rows.iter().map(|r| nearest(r, &centres, dim).0).collect();
        if new == labels {
            break;
        }
        labels = new;
        let mut sums = vec![0.0; k * dim];
        let mut counts = vec![0usize; k];
        for (row, &l) in rows.iter().zip(&labels) {
            counts[l] += 1;
            sums[l * dim..(l + 1) * dim]
                .iter_mut()
                .zip(*row)
                .for_each(|(s, v)| *s += v);
        }
        for c in (0..k).filter(|&c| counts[c] > 0) {
            for j in 0..dim {
                centres[c * dim + j] = sums[c * dim + j] / counts[c] as f64;
            }
        }
    }
    labels
}

impl DiagonalMixture {
    /// Fit `k` components to the rows of `x` (n, dim). `ridge` is added to every
    /// variance.
    pub fn fit(x: &[f64], dim: usize, k: usize, ridge: f64, max_iter: usize, seed: u64) -> Self {
        let n = x.len() / dim;
        let labels = k_means(x, dim, k, &mut TorchRng::new(seed));
        let mut resp = vec![0.0; n * k];
        for (i, l) in labels.into_iter().enumerate() {
            resp[i * k + l] = 1.0;
        }
        let mut model = Self::maximise(x, dim, k, &resp, ridge);
        let mut last = f64::NEG_INFINITY;
        for _ in 0..max_iter {
            let bound = model.expect(x, dim, &mut resp);
            model = Self::maximise(x, dim, k, &resp, ridge);
            if (bound - last).abs() < 1e-3 {
                break;
            }
            last = bound;
        }
        model
    }

    fn maximise(x: &[f64], dim: usize, k: usize, resp: &[f64], ridge: f64) -> Self {
        let mut mass = vec![10.0 * f64::EPSILON; k];
        let (mut sum, mut squares) = (vec![0.0; k * dim], vec![0.0; k * dim]);
        for (row, r) in x.chunks_exact(dim).zip(resp.chunks_exact(k)) {
            for c in (0..k).filter(|&c| r[c] > 0.0) {
                mass[c] += r[c];
                for j in 0..dim {
                    sum[c * dim + j] += r[c] * row[j];
                    squares[c * dim + j] += r[c] * row[j] * row[j];
                }
            }
        }
        let total: f64 = mass.iter().sum();
        let of = |v: &[f64], i: usize| v[i] / mass[i / dim];
        let means: Vec<f64> = (0..k * dim).map(|i| of(&sum, i)).collect();
        DiagonalMixture {
            variances: (0..k * dim)
                .map(|i| (of(&squares, i) - means[i] * means[i]).max(0.0) + ridge)
                .collect(),
            weights: mass.iter().map(|m| m / total).collect(),
            means,
        }
    }

    /// Fill in the responsibilities and return the mean log-likelihood.
    fn expect(&self, x: &[f64], dim: usize, resp: &mut [f64]) -> f64 {
        let k = self.weights.len();
        let constant: Vec<f64> = (0..k)
            .map(|c| {
                let v = &self.variances[c * dim..(c + 1) * dim];
                let log_det: f64 = v
                    .iter()
                    .map(|v| (2.0 * std::f64::consts::PI * v).ln())
                    .sum();
                self.weights[c].ln() - 0.5 * log_det
            })
            .collect();
        let mut total = 0.0;
        for (row, r) in x.chunks_exact(dim).zip(resp.chunks_exact_mut(k)) {
            for c in 0..k {
                let at = c * dim..(c + 1) * dim;
                let parts = row
                    .iter()
                    .zip(&self.means[at.clone()])
                    .zip(&self.variances[at]);
                let d: f64 = parts.map(|((x, m), v)| (x - m).powi(2) / v).sum();
                r[c] = constant[c] - 0.5 * d;
            }
            let max = r.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let sum: f64 = r.iter().map(|v| (v - max).exp()).sum();
            r.iter_mut().for_each(|v| *v = (*v - max).exp() / sum);
            total += max + sum.ln();
        }
        total / (x.len() / dim) as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_separate_clusters() {
        let noise = TorchRng::new(0).randn(600);
        let x: Vec<f64> = (0..600)
            .map(|i| f64::from(noise[i]) * 0.1 + if i / 2 % 2 == 0 { 3.0 } else { -3.0 })
            .collect();
        let m = DiagonalMixture::fit(&x, 2, 2, 1e-6, 50, 1);
        let mut firsts = [m.means[0], m.means[2]];
        firsts.sort_by(f64::total_cmp);
        assert!((firsts[0] + 3.0).abs() < 0.05 && (firsts[1] - 3.0).abs() < 0.05);
        assert!((m.weights[0] - 0.5).abs() < 1e-6);
        assert!(m.variances.iter().all(|v| (v.sqrt() - 0.1).abs() < 0.02));
    }
}
