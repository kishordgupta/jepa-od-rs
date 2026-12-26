//! The frozen objects of MIGReg (arXiv:2612.32733): rotations drawn uniformly,
//! and the Rotated Orthogonal Frames, which PyTorch's L-BFGS makes.
//!
//! Matrices are row-major `f64` vectors.

use crate::linalg::qr;
use crate::rng::TorchRng;

/// The largest divisor of `d_model` that is at most 8.
pub(super) fn default_subspace_dim(d_model: usize) -> usize {
    (1..=d_model.min(8))
        .rev()
        .find(|d| d_model.is_multiple_of(*d))
        .unwrap_or(1)
}

fn matmul(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0; n * n];
    for i in 0..n {
        for k in 0..n {
            let v = a[i * n + k];
            for j in 0..n {
                out[i * n + j] += v * b[k * n + j];
            }
        }
    }
    out
}

fn transpose(a: &[f64], n: usize) -> Vec<f64> {
    (0..n * n).map(|i| a[(i % n) * n + i / n]).collect()
}

/// The matrix exponential: a Taylor series of the matrix scaled down, squared
/// back up.
fn expm(a: &[f64], n: usize) -> Vec<f64> {
    let norm = (0..n)
        .map(|j| (0..n).map(|i| a[i * n + j].abs()).sum::<f64>())
        .fold(0.0, f64::max);
    let halvings = if norm > 0.5 {
        (norm / 0.5).log2().ceil() as i32
    } else {
        0
    };
    let x: Vec<f64> = a.iter().map(|v| v * 0.5f64.powi(halvings)).collect();
    let mut sum = vec![0.0; n * n];
    (0..n).for_each(|i| sum[i * n + i] = 1.0);
    let mut term = sum.clone();
    for k in 1..=18 {
        term = matmul(&term, &x, n);
        term.iter_mut().for_each(|v| *v /= f64::from(k));
        sum.iter_mut().zip(&term).for_each(|(s, t)| *s += t);
    }
    for _ in 0..halvings {
        sum = matmul(&sum, &sum, n);
    }
    sum
}

/// Rotations of `R^d` from Gaussian matrices (d, d), one after the other in
/// `gauss`: the orthonormal factor with the signs of the diagonal of the
/// triangular one moved into it, and its first column flipped where the
/// determinant is -1. They follow the Haar measure on `SO(d)`.
fn rotations(gauss: &[f64], d: usize) -> Vec<Vec<f64>> {
    let one = |a: &[f64]| {
        let (mut q, diagonal) = qr(a, d, d);
        let mut det = if diagonal.reflections.is_multiple_of(2) {
            1.0
        } else {
            -1.0
        };
        for (j, v) in diagonal.values.iter().enumerate() {
            if *v < 0.0 {
                (0..d).for_each(|i| q[i * d + j] = -q[i * d + j]);
                det = -det;
            }
        }
        if det < 0.0 {
            (0..d).for_each(|i| q[i * d] = -q[i * d]);
        }
        q
    };
    gauss.chunks_exact(d * d).map(one).collect()
}

/// Sum of the fourth powers of the inner products of the columns of `a` and
/// `b`, and the matrix of their cubes.
fn quartic(a: &[f64], b: &[f64], d: usize) -> (f64, Vec<f64>) {
    let p = matmul(&transpose(a, d), b, d);
    let cubes: Vec<f64> = p.iter().map(|v| v * v * v).collect();
    (p.iter().zip(&cubes).map(|(v, c)| v * c).sum(), cubes)
}

/// Mean quartic alignment of the pairs of `bases`, and its gradient.
fn cross_quartic(bases: &[Vec<f64>], d: usize) -> (f64, Vec<Vec<f64>>) {
    let n = bases.len();
    let mut grads = vec![vec![0.0; d * d]; n];
    if n < 2 {
        return (0.0, grads);
    }
    let pairs = (n * (n - 1)) as f64;
    let mut total = 0.0;
    for r in 0..n {
        for s in 0..n {
            if r == s {
                continue;
            }
            let (q, cubes) = quartic(&bases[r], &bases[s], d);
            total += q;
            // the pair counts twice in the mean: as (r, s) and as (s, r)
            let slope = matmul(&bases[s], &transpose(&cubes, d), d);
            grads[r]
                .iter_mut()
                .zip(slope)
                .for_each(|(g, v)| *g += 8.0 * v / pairs);
        }
    }
    (total / pairs, grads)
}

/// The bases `exp(S_r - S_r') B_r` for the skew parts of `s`, the first basis
/// unmoved; with `gradient`, the value of [`cross_quartic`] and its gradient
/// with respect to `s`.
struct Moved<'a> {
    start: &'a [Vec<f64>],
    d: usize,
}

impl Moved<'_> {
    fn skew(&self, s: &[f64]) -> Vec<f64> {
        let st = transpose(s, self.d);
        s.iter().zip(st).map(|(a, b)| a - b).collect()
    }

    fn bases(&self, s: &[f64]) -> Vec<Vec<f64>> {
        let d = self.d;
        let mut out = vec![self.start[0].clone()];
        for (r, s) in s.chunks_exact(d * d).enumerate() {
            out.push(matmul(&expm(&self.skew(s), d), &self.start[r + 1], d));
        }
        out
    }

    fn evaluate(&self, s: &[f64]) -> (f64, Vec<f64>) {
        let d = self.d;
        let (value, grads) = cross_quartic(&self.bases(s), d);
        let mut out = Vec::with_capacity(s.len());
        for (r, s) in s.chunks_exact(d * d).enumerate() {
            // the derivative of the exponential, transposed: the upper right
            // block of the exponential of [[A', W], [0, A']]
            let w = matmul(&grads[r + 1], &transpose(&self.start[r + 1], d), d);
            let at = transpose(&self.skew(s), d);
            let n = 2 * d;
            let mut block = vec![0.0; n * n];
            for i in 0..d {
                for j in 0..d {
                    block[i * n + j] = at[i * d + j];
                    block[(i + d) * n + j + d] = at[i * d + j];
                    block[i * n + j + d] = w[i * d + j];
                }
            }
            let e = expm(&block, n);
            let l = |i: usize, j: usize| e[i * n + j + d];
            out.extend((0..d * d).map(|i| l(i / d, i % d) - l(i % d, i / d)));
        }
        (value, out)
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn max_abs(a: &[f64]) -> f64 {
    a.iter().fold(0.0, |m, v| m.max(v.abs()))
}

/// The minimum of the cubic through two points with their slopes, kept within
/// the bounds.
fn cubic_interpolate(p1: (f64, f64, f64), p2: (f64, f64, f64), bounds: Option<(f64, f64)>) -> f64 {
    let ((x1, f1, g1), (x2, f2, g2)) = (p1, p2);
    let (low, high) = bounds.unwrap_or(if x1 <= x2 { (x1, x2) } else { (x2, x1) });
    let d1 = g1 + g2 - 3.0 * (f1 - f2) / (x1 - x2);
    let d2_square = d1 * d1 - g1 * g2;
    if d2_square >= 0.0 {
        let d2 = d2_square.sqrt();
        let min_pos = if x1 <= x2 {
            x2 - (x2 - x1) * ((g2 + d2 - d1) / (g2 - g1 + 2.0 * d2))
        } else {
            x1 - (x1 - x2) * ((g1 + d2 - d1) / (g1 - g2 + 2.0 * d2))
        };
        // Python's min(max(.)): a NaN stays one
        let v = if low > min_pos { low } else { min_pos };
        if high < v {
            high
        } else {
            v
        }
    } else {
        (low + high) / 2.0
    }
}

/// A point of a line search: step, value, gradient and slope along the line.
#[derive(Clone)]
struct Point {
    t: f64,
    f: f64,
    g: Vec<f64>,
    gtd: f64,
}

/// The line search of `torch.optim.LBFGS` with the strong Wolfe conditions.
/// Returns the value, the gradient and the step found, and the number of
/// evaluations.
fn strong_wolfe(
    eval: &mut dyn FnMut(f64) -> (f64, Vec<f64>),
    mut t: f64,
    d: &[f64],
    start: (f64, &[f64], f64),
    max_ls: usize,
) -> (f64, Vec<f64>, f64, usize) {
    const C1: f64 = 1e-4;
    const C2: f64 = 0.9;
    const TOLERANCE_CHANGE: f64 = 1e-9;
    let (f, g, gtd) = start;
    let d_norm = max_abs(d);
    let point = |t: f64, (f, g): (f64, Vec<f64>)| Point {
        t,
        f,
        gtd: dot(&g, d),
        g,
    };
    let mut new = point(t, eval(t));
    let mut evals = 1;
    let mut prev = Point {
        t: 0.0,
        f,
        g: g.to_vec(),
        gtd,
    };
    let mut done = false;
    let mut ls_iter = 0;
    let mut bracket: Option<[Point; 2]> = None;
    while ls_iter < max_ls {
        if new.f > f + C1 * t * gtd || (ls_iter > 1 && new.f >= prev.f) {
            bracket = Some([prev.clone(), new.clone()]);
            break;
        }
        if new.gtd.abs() <= -C2 * gtd {
            done = true;
            break;
        }
        if new.gtd >= 0.0 {
            bracket = Some([prev.clone(), new.clone()]);
            break;
        }
        let min_step = t + 0.01 * (t - prev.t);
        let max_step = t * 10.0;
        let next = cubic_interpolate(
            (prev.t, prev.f, prev.gtd),
            (t, new.f, new.gtd),
            Some((min_step, max_step)),
        );
        prev = new;
        t = next;
        new = point(t, eval(t));
        evals += 1;
        ls_iter += 1;
    }
    let Some(mut bracket) = bracket else {
        // the conditions hold, or the evaluations ran out: PyTorch then takes
        // the better of the start and the last point
        if done || new.f < f {
            return (new.f, new.g, new.t, evals);
        }
        return (f, g.to_vec(), 0.0, evals);
    };
    let mut insufficient = false;
    let (mut low, mut high) = if bracket[0].f <= bracket[1].f {
        (0, 1)
    } else {
        (1, 0)
    };
    while !done && ls_iter < max_ls {
        let (lo_t, hi_t) = (
            bracket[0].t.min(bracket[1].t),
            bracket[0].t.max(bracket[1].t),
        );
        if (bracket[1].t - bracket[0].t).abs() * d_norm < TOLERANCE_CHANGE {
            break;
        }
        t = cubic_interpolate(
            (bracket[0].t, bracket[0].f, bracket[0].gtd),
            (bracket[1].t, bracket[1].f, bracket[1].gtd),
            None,
        );
        let eps = 0.1 * (hi_t - lo_t);
        if (hi_t - t).min(t - lo_t) < eps {
            if insufficient || t >= hi_t || t <= lo_t {
                t = if (t - hi_t).abs() < (t - lo_t).abs() {
                    hi_t - eps
                } else {
                    lo_t + eps
                };
                insufficient = false;
            } else {
                insufficient = true;
            }
        } else {
            insufficient = false;
        }
        new = point(t, eval(t));
        evals += 1;
        ls_iter += 1;
        if new.f > f + C1 * t * gtd || new.f >= bracket[low].f {
            bracket[high] = new.clone();
            (low, high) = if bracket[0].f <= bracket[1].f {
                (0, 1)
            } else {
                (1, 0)
            };
        } else {
            if new.gtd.abs() <= -C2 * gtd {
                done = true;
            } else if new.gtd * (bracket[high].t - bracket[low].t) >= 0.0 {
                bracket[high] = bracket[low].clone();
            }
            bracket[low] = new.clone();
        }
    }
    let best = bracket[low].clone();
    (best.f, best.g, best.t, evals)
}

/// A function to minimise: its value and its gradient at a point.
type Objective<'a> = dyn FnMut(&[f64]) -> (f64, Vec<f64>) + 'a;

/// One call of `torch.optim.LBFGS(lr=1, max_iter, line_search_fn='strong_wolfe')
/// .step`, from `x`.
fn lbfgs(mut x: Vec<f64>, max_iter: usize, eval: &mut Objective) -> Vec<f64> {
    const TOLERANCE_GRAD: f64 = 1e-7;
    const TOLERANCE_CHANGE: f64 = 1e-9;
    const HISTORY: usize = 100;
    let max_eval = max_iter * 5 / 4;
    let (mut loss, mut grad) = eval(&x);
    let mut evals = 1;
    if max_abs(&grad) <= TOLERANCE_GRAD {
        return x;
    }
    let mut d: Vec<f64> = Vec::new();
    let mut t = 0.0;
    let (mut old_dirs, mut old_steps, mut ro): (Vec<Vec<f64>>, Vec<Vec<f64>>, Vec<f64>) =
        (Vec::new(), Vec::new(), Vec::new());
    let mut h_diag = 1.0;
    let mut prev_grad: Vec<f64> = Vec::new();
    for n_iter in 1..=max_iter {
        if n_iter == 1 {
            d = grad.iter().map(|g| -g).collect();
        } else {
            let y: Vec<f64> = grad.iter().zip(&prev_grad).map(|(a, b)| a - b).collect();
            let s: Vec<f64> = d.iter().map(|v| v * t).collect();
            let ys = dot(&y, &s);
            if ys > 1e-10 {
                if old_dirs.len() == HISTORY {
                    old_dirs.remove(0);
                    old_steps.remove(0);
                    ro.remove(0);
                }
                h_diag = ys / dot(&y, &y);
                old_dirs.push(y);
                old_steps.push(s);
                ro.push(1.0 / ys);
            }
            let n = old_dirs.len();
            let mut al = vec![0.0; n];
            let mut q: Vec<f64> = grad.iter().map(|g| -g).collect();
            for i in (0..n).rev() {
                al[i] = dot(&old_steps[i], &q) * ro[i];
                q.iter_mut()
                    .zip(&old_dirs[i])
                    .for_each(|(q, y)| *q -= al[i] * y);
            }
            d = q.iter().map(|v| v * h_diag).collect();
            for i in 0..n {
                let be = dot(&old_dirs[i], &d) * ro[i];
                d.iter_mut()
                    .zip(&old_steps[i])
                    .for_each(|(r, s)| *r += (al[i] - be) * s);
            }
        }
        prev_grad.clone_from(&grad);
        let prev_loss = loss;
        t = if n_iter == 1 {
            (1.0 / grad.iter().map(|g| g.abs()).sum::<f64>()).min(1.0)
        } else {
            1.0
        };
        let gtd = dot(&grad, &d);
        if gtd > -TOLERANCE_CHANGE {
            break;
        }
        let mut along = |t: f64| {
            let at: Vec<f64> = x.iter().zip(&d).map(|(x, d)| x + t * d).collect();
            eval(&at)
        };
        let (f_new, g_new, t_new, ls_evals) =
            strong_wolfe(&mut along, t, &d, (loss, &grad, gtd), max_eval - evals);
        (loss, grad, t) = (f_new, g_new, t_new);
        x.iter_mut().zip(&d).for_each(|(x, d)| *x += t * d);
        evals += ls_evals;
        if n_iter == max_iter
            || evals >= max_eval
            || max_abs(&grad) <= TOLERANCE_GRAD
            || max_abs(&d) * t.abs() <= TOLERANCE_CHANGE
            || (loss - prev_loss).abs() < TOLERANCE_CHANGE
        {
            break;
        }
    }
    x
}

/// The frame of the Rotated Orthogonal Frames of MIGReg (section III-C):
/// `n_bases` orthonormal bases of `R^d` side by side, (d, n_bases * d).
///
/// The first basis is the identity. Each further one is the draw, among 256
/// rotations, with the smallest quartic alignment with the bases chosen so
/// far. All but the first are then moved on `SO(d)` by L-BFGS, so that the
/// mean alignment of all pairs gets smaller.
pub(super) fn rotated_orthogonal_frame(d: usize, n_bases: usize) -> Vec<f32> {
    const DRAWS: usize = 256;
    const MAX_ITER: usize = 200;
    let mut rng = TorchRng::new(0);
    let mut identity = vec![0.0; d * d];
    (0..d).for_each(|i| identity[i * d + i] = 1.0);
    let mut bases = vec![identity];
    for _ in 1..n_bases {
        let candidates = rotations(&rng.randn_f64(DRAWS * d * d), d);
        let cost = |c: &Vec<f64>| bases.iter().map(|b| quartic(b, c, d).0).sum::<f64>();
        let costs: Vec<f64> = candidates.iter().map(cost).collect();
        let best = (0..DRAWS).fold(0, |best, i| if costs[i] < costs[best] { i } else { best });
        bases.push(candidates[best].clone());
    }
    if n_bases > 1 && d > 1 {
        let moved = Moved { start: &bases, d };
        let s = lbfgs(vec![0.0; (n_bases - 1) * d * d], MAX_ITER, &mut |s| {
            moved.evaluate(s)
        });
        let end = moved.bases(&s);
        if cross_quartic(&end, d).0 <= cross_quartic(&bases, d).0 {
            bases = end;
        }
    }
    let width = n_bases * d;
    let frame = (0..d * width).map(|i| bases[(i % width) / d][(i / width) * d + i % d]);
    frame.map(|v| v as f32).collect()
}

/// The directions of one step of MIGReg, (D, K * R * d): every subspace turns
/// the frame (d, R * d) by a rotation of its own, drawn anew, and its basis
/// (d, D) maps the result into `R^D`. `subspaces` is (K, d, D).
pub(super) fn turned_directions(
    subspaces: &[f32],
    frame: &[f32],
    dim: usize,
    d: usize,
    rng: &mut TorchRng,
) -> Vec<f32> {
    let k = dim / d;
    let width = frame.len() / d;
    let gauss: Vec<f64> = rng.randn(k * d * d).into_iter().map(f64::from).collect();
    let turns = rotations(&gauss, d);
    let per = k * width;
    let mut out = vec![0.0f32; dim * per];
    for (s, turn) in turns.iter().enumerate() {
        // the frame as this subspace turns it, (d, R * d)
        let mut turned = vec![0.0f32; d * width];
        for i in 0..d {
            for j in 0..d {
                let v = turn[i * d + j] as f32;
                for m in 0..width {
                    turned[i * width + m] += v * frame[j * width + m];
                }
            }
        }
        for j in 0..d {
            let basis = &subspaces[(s * d + j) * dim..(s * d + j + 1) * dim];
            for (row, b) in basis.iter().enumerate() {
                let at = row * per + s * width;
                for m in 0..width {
                    out[at + m] += b * turned[j * width + m];
                }
            }
        }
    }
    out
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn exponential_of_a_rotation_generator() {
        // exp([[0, -a], [a, 0]]) is the rotation by a
        let a = 1.3f64;
        let e = expm(&[0.0, -a, a, 0.0], 2);
        let want = [a.cos(), -a.sin(), a.sin(), a.cos()];
        e.iter()
            .zip(want)
            .for_each(|(x, y)| assert!((x - y).abs() < 1e-14));
    }

    #[test]
    fn gradient_of_the_alignment() {
        let d = 3;
        let mut rng = TorchRng::new(5);
        let start = rotations(&rng.randn_f64(3 * d * d), d);
        let moved = Moved { start: &start, d };
        let s: Vec<f64> = rng.randn_f64(2 * d * d).iter().map(|v| 0.3 * v).collect();
        let (_, grad) = moved.evaluate(&s);
        for i in 0..s.len() {
            let mut up = s.clone();
            up[i] += 1e-6;
            let mut down = s.clone();
            down[i] -= 1e-6;
            let slope = (moved.evaluate(&up).0 - moved.evaluate(&down).0) / 2e-6;
            assert!((slope - grad[i]).abs() < 1e-7, "{slope} and {}", grad[i]);
        }
    }

    /// The frames that PyTorch's L-BFGS makes, stored by
    /// `scripts/make_parity_fixtures.py`.
    #[test]
    fn frames_of_the_python_package() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/late.safetensors"
        );
        let bytes = std::fs::read(path).unwrap();
        let stored = safetensors::SafeTensors::deserialize(&bytes).unwrap();
        for d in 1..=8 {
            for n_bases in [2, 4] {
                let t = stored.tensor(&format!("frame/{d}/{n_bases}")).unwrap();
                let want = t
                    .data()
                    .as_chunks()
                    .0
                    .iter()
                    .map(|b| f64::from_le_bytes(*b));
                let got = rotated_orthogonal_frame(d, n_bases);
                assert_eq!(got.len(), d * d * n_bases);
                let off = got
                    .iter()
                    .zip(want)
                    .map(|(a, b)| (f64::from(*a) - b).abs())
                    .fold(0.0, f64::max);
                assert!(off < 1e-6, "d = {d}, {n_bases} bases: off by {off:.1e}");
            }
        }
    }

    #[test]
    fn frames_are_orthonormal_bases() {
        for (d, n_bases) in [(1, 4), (3, 2), (8, 4)] {
            let frame = rotated_orthogonal_frame(d, n_bases);
            let width = n_bases * d;
            for r in 0..n_bases {
                for a in 0..d {
                    for b in 0..d {
                        let at = |i: usize, c: usize| frame[i * width + r * d + c];
                        let inner: f32 = (0..d).map(|i| at(i, a) * at(i, b)).sum();
                        let want = if a == b { 1.0 } else { 0.0 };
                        assert!((inner - want).abs() < 1e-5);
                    }
                }
            }
        }
    }
}
