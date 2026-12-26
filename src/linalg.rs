//! Small dense linear algebra in double precision on the host.

use rayon::prelude::*;

/// A square matrix could not be inverted: it is singular or holds NaN.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Singular;

/// Inverse and `log |det|` of a general (n, n) matrix, by Gauss-Jordan
/// elimination with partial pivoting.
pub(crate) fn inverse_logdet(a: &[f64], n: usize) -> Result<(Vec<f64>, f64), Singular> {
    let mut m = a.to_vec();
    let mut inv = vec![0.0; n * n];
    (0..n).for_each(|i| inv[i * n + i] = 1.0);
    let mut logdet = 0.0;
    for c in 0..n {
        let p = (c..n)
            .max_by(|&i, &j| m[i * n + c].abs().total_cmp(&m[j * n + c].abs()))
            .unwrap_or(c);
        let pivot = m[p * n + c];
        if pivot == 0.0 || !pivot.is_finite() {
            return Err(Singular);
        }
        logdet += pivot.abs().ln();
        if p != c {
            for j in 0..n {
                m.swap(p * n + j, c * n + j);
                inv.swap(p * n + j, c * n + j);
            }
        }
        let scale = 1.0 / pivot;
        m[c * n..(c + 1) * n].iter_mut().for_each(|v| *v *= scale);
        inv[c * n..(c + 1) * n].iter_mut().for_each(|v| *v *= scale);
        let m_row = m[c * n..(c + 1) * n].to_vec();
        let inv_row = inv[c * n..(c + 1) * n].to_vec();
        for i in (0..n).filter(|&i| i != c) {
            let f = m[i * n + c];
            if f != 0.0 {
                axpy(&mut m[i * n..(i + 1) * n], -f, &m_row);
                axpy(&mut inv[i * n..(i + 1) * n], -f, &inv_row);
            }
        }
    }
    Ok((inv, logdet))
}

fn axpy(y: &mut [f64], a: f64, x: &[f64]) {
    for (y, x) in y.iter_mut().zip(x) {
        *y += a * x;
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    // eight running sums let the compiler use vector instructions
    let mut acc = [0.0f64; 8];
    let ((ca, ra), (cb, rb)) = (a.as_chunks::<8>(), b.as_chunks::<8>());
    let tail: f64 = ra.iter().zip(rb).map(|(x, y)| x * y).sum();
    for (x, y) in ca.iter().zip(cb) {
        for i in 0..8 {
            acc[i] += x[i] * y[i];
        }
    }
    acc.iter().sum::<f64>() + tail
}

/// Inverse of a symmetric positive definite (n, n) matrix by its Cholesky
/// factor.
pub(crate) fn spd_inverse(a: &[f64], n: usize) -> Result<Vec<f64>, Singular> {
    let mut l = vec![0.0; n * n];
    for i in 0..n {
        let (done, rest) = l.split_at_mut(i * n);
        for j in 0..=i {
            let s = if j == i {
                dot(&rest[..j], &rest[..j])
            } else {
                dot(&rest[..j], &done[j * n..j * n + j])
            };
            let v = a[i * n + j] - s;
            rest[j] = if j == i {
                if v <= 0.0 || !v.is_finite() {
                    return Err(Singular);
                }
                v.sqrt()
            } else {
                v / done[j * n + j]
            };
        }
    }
    // rows of inv(L)' : column j of inv(L), by forward substitution
    let columns: Vec<Vec<f64>> = (0..n)
        .into_par_iter()
        .map(|j| {
            let mut x = vec![0.0; n];
            for i in j..n {
                let s = dot(&l[i * n + j..i * n + i], &x[j..i]);
                let e = if i == j { 1.0 } else { 0.0 };
                x[i] = (e - s) / l[i * n + i];
            }
            x
        })
        .collect();
    let mut inv = vec![0.0; n * n];
    inv.par_chunks_mut(n).enumerate().for_each(|(i, row)| {
        for (j, v) in row.iter_mut().enumerate() {
            let k = i.max(j);
            *v = dot(&columns[i][k..], &columns[j][k..]);
        }
    });
    Ok(inv)
}

/// Mean and precision matrix of a Gaussian fitted to embeddings.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct Gaussian {
    pub mean: Vec<f64>,
    pub precision: Vec<f64>,
}

/// Number of rows whose outer products are summed on one thread at a time.
/// Fixed, so that the rounding does not depend on the number of threads.
const BLOCK: usize = 1024;

/// Sum of `row' * row` over the rows of `x` (n, d) after subtracting `mean`.
pub(crate) fn scatter(x: &[f32], d: usize, mean: &[f64]) -> Vec<f64> {
    let blocks: Vec<Vec<f64>> = x
        .par_chunks(BLOCK * d)
        .map(|block| {
            // columns of the centred block, so that every entry is a dot
            // product of contiguous values
            let n = block.len() / d;
            let mut cols = vec![0.0; n * d];
            for (r, row) in block.chunks_exact(d).enumerate() {
                for (j, (v, m)) in row.iter().zip(mean).enumerate() {
                    cols[j * n + r] = f64::from(*v) - m;
                }
            }
            let mut s = vec![0.0; d * d];
            for i in 0..d {
                for j in 0..=i {
                    s[i * d + j] = dot(&cols[i * n..(i + 1) * n], &cols[j * n..(j + 1) * n]);
                }
            }
            s
        })
        .collect();
    let mut total = vec![0.0; d * d];
    for s in blocks {
        axpy(&mut total, 1.0, &s);
    }
    for i in 0..d {
        for j in 0..i {
            total[j * d + i] = total[i * d + j];
        }
    }
    total
}

/// Mean of the rows of `x` (n, d).
pub(crate) fn row_mean(x: &[f32], d: usize) -> Vec<f64> {
    let mut mean = vec![0.0; d];
    for row in x.chunks_exact(d) {
        for (m, v) in mean.iter_mut().zip(row) {
            *m += f64::from(*v);
        }
    }
    let n = (x.len() / d).max(1) as f64;
    mean.iter_mut().for_each(|m| *m /= n);
    mean
}

/// Add the ridge `1e-3 * mean variance` and invert.
pub(crate) fn ridge_precision(mut cov: Vec<f64>, d: usize) -> Result<Vec<f64>, Singular> {
    let trace: f64 = (0..d).map(|i| cov[i * d + i]).sum();
    let ridge = 1e-3 * (trace / d as f64).max(1e-6);
    (0..d).for_each(|i| cov[i * d + i] += ridge);
    spd_inverse(&cov, d)
}

impl Gaussian {
    /// Fit to the rows of `x` (n, d), with a small ridge on the covariance.
    pub fn fit(x: &[f32], d: usize) -> Result<Self, Singular> {
        let mean = row_mean(x, d);
        let n = x.len() / d;
        let mut cov = scatter(x, d, &mean);
        let scale = 1.0 / (n.saturating_sub(1)).max(1) as f64;
        cov.iter_mut().for_each(|v| *v *= scale);
        Ok(Gaussian {
            precision: ridge_precision(cov, d)?,
            mean,
        })
    }

    /// Squared Mahalanobis distance of every row of `x` (n, d) to `mean`.
    pub fn distances(&self, x: &[f32]) -> Vec<f64> {
        let d = self.mean.len();
        let mut out = vec![0.0; x.len() / d];
        out.par_chunks_mut(256)
            .zip(x.par_chunks(256 * d))
            .for_each(|(out, x)| {
                let mut diff = vec![0.0; d];
                for (o, row) in out.iter_mut().zip(x.chunks_exact(d)) {
                    for ((t, v), m) in diff.iter_mut().zip(row).zip(&self.mean) {
                        *t = f64::from(*v) - m;
                    }
                    *o = mahalanobis(&diff, &self.precision);
                }
            });
        out
    }
}

/// `diff' P diff`.
pub(crate) fn mahalanobis(diff: &[f64], precision: &[f64]) -> f64 {
    diff.iter()
        .zip(precision.chunks_exact(diff.len()))
        .map(|(v, row)| v * dot(row, diff))
        .sum()
}

/// The orthonormal factor (rows, cols) of a QR decomposition by Householder
/// reflections, with LAPACK's signs.
pub(crate) fn qr_q(a: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let a: Vec<f64> = a.iter().map(|&v| f64::from(v)).collect();
    let (q, _) = qr(&a, rows, cols);
    q.into_iter().map(|v| v as f32).collect()
}

/// QR decomposition of `a` (rows, cols) by Householder reflections as LAPACK
/// makes them: the orthonormal factor (rows, cols), the diagonal of the
/// triangular one, and the number of reflections (the determinant of a square
/// factor is -1 to that power).
pub(crate) fn qr(a: &[f64], rows: usize, cols: usize) -> (Vec<f64>, Diagonal) {
    let mut m = a.to_vec();
    let mut reflectors = Vec::with_capacity(cols);
    let mut diagonal = Diagonal {
        values: Vec::with_capacity(cols),
        reflections: 0,
    };
    for c in 0..cols {
        let alpha = m[c * cols + c];
        let below = (c + 1..rows).map(|r| m[r * cols + c].powi(2)).sum::<f64>();
        // LAPACK leaves a column alone that is zero below the diagonal
        if below == 0.0 {
            reflectors.push((Vec::new(), 0.0));
            diagonal.values.push(alpha);
            continue;
        }
        let norm = (alpha * alpha + below).sqrt();
        let beta = if alpha > 0.0 { -norm } else { norm };
        let mut v: Vec<f64> = (c..rows).map(|r| m[r * cols + c]).collect();
        v[0] -= beta;
        let vv = v.iter().map(|x| x * x).sum::<f64>();
        reflect(&mut m, cols, c, &v, vv);
        reflectors.push((v, vv));
        diagonal.values.push(beta);
        diagonal.reflections += 1;
    }
    let mut q = vec![0.0; rows * cols];
    (0..cols).for_each(|i| q[i * cols + i] = 1.0);
    for (c, (v, vv)) in reflectors.iter().enumerate().rev() {
        if *vv > 0.0 {
            reflect(&mut q, cols, c, v, *vv);
        }
    }
    (q, diagonal)
}

/// What [`qr`] says about the triangular factor.
pub(crate) struct Diagonal {
    pub values: Vec<f64>,
    pub reflections: usize,
}

/// Apply `I - 2 v v' / vv` to the rows of `m` from `start` on.
fn reflect(m: &mut [f64], cols: usize, start: usize, v: &[f64], vv: f64) {
    for j in 0..cols {
        let s: f64 = v
            .iter()
            .enumerate()
            .map(|(i, x)| x * m[(start + i) * cols + j])
            .sum();
        let f = 2.0 * s / vv;
        for (i, x) in v.iter().enumerate() {
            m[(start + i) * cols + j] -= f * x;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: &[f64], b: &[f64], tol: f64) {
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b) {
            assert!((x - y).abs() < tol, "{x} {y}");
        }
    }

    #[test]
    fn inverses_agree() {
        let n = 20;
        let x: Vec<f32> = crate::rng::TorchRng::new(0).randn(50 * n);
        let mut a = scatter(&x, n, &vec![0.0; n]);
        (0..n).for_each(|i| a[i * n + i] += 1.0);
        let spd = spd_inverse(&a, n).unwrap();
        let (gen, logdet) = inverse_logdet(&a, n).unwrap();
        close(&spd, &gen, 1e-10);
        let (_, inv_logdet) = inverse_logdet(&spd, n).unwrap();
        assert!((logdet + inv_logdet).abs() < 1e-9);
    }

    #[test]
    fn singular_matrices_are_reported() {
        assert_eq!(inverse_logdet(&[1.0, 2.0, 2.0, 4.0], 2), Err(Singular));
        assert_eq!(spd_inverse(&[1.0, 2.0, 2.0, 1.0], 2), Err(Singular));
        assert_eq!(spd_inverse(&[f64::NAN], 1), Err(Singular));
    }

    #[test]
    fn qr_has_the_signs_of_lapack() {
        // torch.linalg.qr of [[1, 2], [3, 4], [5, 6]]
        let q = qr_q(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 3, 2);
        let expected = [
            -0.1690309, 0.8970852, -0.5070926, 0.2760262, -0.8451543, -0.3450328,
        ];
        for (a, b) in q.iter().zip(expected) {
            assert!((a - b).abs() < 1e-6, "{a} {b}");
        }
    }

    #[test]
    fn distances_of_a_standard_gaussian() {
        let x = crate::rng::TorchRng::new(1).randn(4000 * 8);
        let g = Gaussian::fit(&x, 8).unwrap();
        let d = g.distances(&x);
        let mean = d.iter().sum::<f64>() / d.len() as f64;
        assert!((mean - 8.0).abs() < 0.1, "{mean}");
    }
}
