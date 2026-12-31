//! Losses and the regularisers that keep the embeddings from collapsing.
//!
//! Embeddings come as (G, N, D): a term is computed over the N samples of every
//! group and averaged over the groups. With one group per token position every
//! position is pushed towards the target distribution on its own.

use crate::linalg;
use crate::nn::{to_vec, Graph};
use crate::rng::TorchRng;
use burn::tensor::{activation, Tensor, TensorData};

// ----------------------------------------------------------------------
// element-wise losses
// ----------------------------------------------------------------------

pub(crate) fn mse<const D: usize>(a: Tensor<D>, b: Tensor<D>) -> Tensor<1> {
    (a - b).square().mean()
}

pub(crate) fn l1<const D: usize>(a: Tensor<D>, b: Tensor<D>) -> Tensor<1> {
    (a - b).abs().mean()
}

/// Huber loss per element: quadratic up to `delta`, linear above. With
/// `delta = 1` it is PyTorch's smooth L1 loss.
pub(crate) fn huber_elements<const D: usize>(a: Tensor<D>, b: Tensor<D>, delta: f64) -> Tensor<D> {
    let r = (a - b).abs();
    let small = r.clone().clamp_max(delta);
    small.clone().square() * 0.5 + (r - small) * delta
}

pub(crate) fn smooth_l1<const D: usize>(a: Tensor<D>, b: Tensor<D>) -> Tensor<1> {
    huber_elements(a, b, 1.0).mean()
}

/// Element-wise `log cosh` in a form that does not overflow.
pub(crate) fn log_cosh<const D: usize>(u: Tensor<D>) -> Tensor<D> {
    let a = u.abs();
    a.clone() + activation::softplus(a * -2.0, 1.0) - std::f64::consts::LN_2
}

/// Euclidean norm over the last dimension, kept, at least `eps`. Its gradient is
/// zero below `eps`.
pub(crate) fn norm_last<const D: usize>(x: Tensor<D>, eps: f64) -> Tensor<D> {
    let tiny = (eps * eps).max(f64::from(f32::MIN_POSITIVE));
    x.square().sum_dim(D - 1).clamp_min(tiny).sqrt()
}

/// `F.normalize` over the last dimension.
pub(crate) fn normalize<const D: usize>(x: Tensor<D>, eps: f64) -> Tensor<D> {
    let n = norm_last(x.clone(), eps);
    x / n
}

/// Cosine similarity over the last dimension, which is kept with length one.
pub(crate) fn cosine<const D: usize>(u: Tensor<D>, v: Tensor<D>) -> Tensor<D> {
    let d = (u.clone() * v.clone()).sum_dim(D - 1);
    d / (norm_last(u, 1e-8) * norm_last(v, 1e-8))
}

// ----------------------------------------------------------------------
// gradients that are known in closed form
// ----------------------------------------------------------------------

/// A scalar with the given value whose gradient with respect to `x` is `grad`.
fn with_gradient<const D: usize>(x: Tensor<D>, value: Tensor<1>, grad: Tensor<D>) -> Tensor<1> {
    let grad = grad.detach();
    let here = (x.clone().detach() * grad.clone()).sum();
    (x * grad).sum() + (value.detach() - here)
}

fn host_matrix(m: &Tensor<2>) -> Vec<f64> {
    to_vec(m.clone().detach())
        .into_iter()
        .map(f64::from)
        .collect()
}

fn device_matrix(v: &[f64], shape: [usize; 2], like: &Tensor<2>) -> Tensor<2> {
    let v: Vec<f32> = v.iter().map(|&x| x as f32).collect();
    Tensor::from_data(TensorData::new(v, shape), &like.device())
}

fn nan(like: &Tensor<2>) -> Tensor<1> {
    Tensor::from_data(TensorData::new(vec![f32::NAN], [1]), &like.device())
}

/// `log |det M|`. NaN for a singular matrix, which the training loop reports.
fn logdet(m: Tensor<2>) -> Tensor<1> {
    let n = m.dims()[0];
    let Ok((inv, value)) = linalg::inverse_logdet(&host_matrix(&m), n) else {
        return nan(&m);
    };
    let value = Tensor::from_data(TensorData::new(vec![value as f32], [1]), &m.device());
    let grad = device_matrix(&inv, [n, n], &m).transpose();
    with_gradient(m, value, grad)
}

/// `A^-1 B` with gradients to both.
fn solve(a: Tensor<2>, b: Tensor<2>) -> Tensor<2> {
    let n = a.dims()[0];
    let Ok((inv, _)) = linalg::inverse_logdet(&host_matrix(&a), n) else {
        return b * f32::NAN;
    };
    let inv = device_matrix(&inv, [n, n], &a);
    let x = inv.clone().matmul(b.clone().detach());
    // d(A^-1 B) = A^-1 (dB - dA X)
    let change = a.clone() - a.detach();
    inv.matmul(b - change.matmul(x))
}

// ----------------------------------------------------------------------
// SIGReg
// ----------------------------------------------------------------------

/// `k` random unit directions of `R^dim`, as the columns of (dim, k).
fn unit_directions(g: &Graph, dim: usize, k: usize, rng: &mut TorchRng) -> Tensor<2> {
    let mut a = rng.randn(dim * k);
    for j in 0..k {
        let norm = (0..dim).map(|i| a[i * k + j].powi(2)).sum::<f32>().sqrt();
        (0..dim).for_each(|i| a[i * k + j] /= norm.max(1e-12));
    }
    g.tensor(a, [dim, k])
}

/// (G, N, D) times (D, K).
fn project(z: Tensor<3>, a: Tensor<2>) -> Tensor<3> {
    let [g, n, d] = z.dims();
    let k = a.dims()[1];
    z.reshape([g * n, d]).matmul(a).reshape([g, n, k])
}

/// Sketched Isotropic Gaussian Regularization of LeJEPA (arXiv:2511.08544): the
/// Epps-Pulley statistic `N * int |ecf(t) - exp(-t^2/2)|^2 exp(-t^2/2) dt` of
/// random 1-D projections against `N(0, 1)`, averaged over the projections and
/// groups.
///
/// The integral is the trapezoidal rule on 17 knots in [-5, 5]. The integrand is
/// even and zero at `t = 0`, so the eight positive knots are enough. They are
/// multiples of one angle, so their sines and cosines follow from one pair by
/// the addition theorems, and the gradient is summed in closed form on the way.
pub(crate) fn sigreg(g: &Graph, z: Tensor<3>, slices: usize, rng: &mut TorchRng) -> Tensor<1> {
    let d = z.dims()[2];
    epps_pulley(project(z, unit_directions(g, d, slices, rng)))
}

/// Half-width of the quadrature of the statistic and its knots on one side.
const T_MAX: f64 = 5.0;
const KNOTS: usize = 8;

/// The statistic of [`sigreg`] for projections (G, N, M) that are given.
pub(crate) fn epps_pulley(proj: Tensor<3>) -> Tensor<1> {
    let [groups, n, slices] = proj.dims();

    let dt = T_MAX / KNOTS as f64;
    let angle = proj.clone().detach() * dt;
    let (c1, s1) = (angle.clone().cos(), angle.sin());
    let (mut c, mut s) = (c1.clone(), s1.clone());
    let mut value: Option<Tensor<3>> = None;
    let mut grad: Option<Tensor<3>> = None;
    for k in 1..=KNOTS {
        let t = k as f64 * dt;
        let f = (-0.5 * t * t).exp();
        // both signs of t; the last knot has half the weight
        let w = 2.0 * dt * f * if k == KNOTS { 0.5 } else { 1.0 };
        let re = c.clone().mean_dim(1) - f;
        let im = s.clone().mean_dim(1);
        let term = (re.clone().square() + im.clone().square()) * w;
        let slope = (im * c.clone() - re * s.clone()) * (2.0 * w * t);
        value = Some(match value {
            Some(v) => v + term,
            None => term,
        });
        grad = Some(match grad {
            Some(v) => v + slope,
            None => slope,
        });
        if k < KNOTS {
            let next = c.clone() * c1.clone() - s.clone() * s1.clone();
            s = s * c1.clone() + c * s1.clone();
            c = next;
        }
    }
    let (Some(value), Some(grad)) = (value, grad) else {
        unreachable!("there is at least one knot")
    };
    let cells = (groups * slices) as f64;
    with_gradient(proj, value.sum() * (n as f64 / cells), grad * (1.0 / cells))
}

// ----------------------------------------------------------------------
// variance and covariance terms
// ----------------------------------------------------------------------

fn centred(z: Tensor<3>) -> Tensor<3> {
    z.clone() - z.mean_dim(1)
}

/// Sum of the squared off-diagonal entries of every matrix (G, D, D), averaged
/// over the groups.
fn off_diagonal(m: Tensor<3>) -> Tensor<1> {
    let [g, d, _] = m.dims();
    let keep = (0..d * d)
        .map(|i| if i / d == i % d { 0.0f32 } else { 1.0 })
        .collect::<Vec<_>>();
    let keep = Tensor::<3>::from_data(TensorData::new(keep, [1, d, d]), &m.device());
    (m * keep).square().sum() * (1.0 / g as f64)
}

/// VICReg's hinge on the standard deviation of every dimension.
pub(crate) fn variance_loss(z: Tensor<3>) -> Tensor<1> {
    variance_floor(z, 1.0)
}

/// [`variance_loss`] with the floor `gamma` on the standard deviation.
pub(crate) fn variance_floor(z: Tensor<3>, gamma: f64) -> Tensor<1> {
    let std = (z.var(1) + 1e-4).sqrt();
    activation::relu(std * -1.0 + gamma).mean()
}

/// `F.binary_cross_entropy_with_logits`, averaged; `target` holds zeros and
/// ones.
pub(crate) fn bce_logits<const D: usize>(logits: Tensor<D>, target: Tensor<D>) -> Tensor<1> {
    // log(1 + exp(x)) in a form that does not overflow
    let softplus = activation::relu(logits.clone()) + (logits.clone().abs() * -1.0).exp().log1p();
    (softplus - logits * target).mean()
}

// ----------------------------------------------------------------------
// AP-JEPA
// ----------------------------------------------------------------------

/// Prediction loss of AP-JEPA (arXiv:2612.24874, Eq. 7) for pairs of
/// consecutive embeddings (N, D): what a diagonal predictor with the
/// regression coefficients of the batch leaves, summed over the coordinates.
/// The gradient passes through the coefficients.
pub(crate) fn anisotropic_loss(y: Tensor<2>, y_next: Tensor<2>) -> Tensor<1> {
    let cross = (y.clone() * y_next.clone()).mean_dim(0);
    let r = cross.clone() / y.square().mean_dim(0).clamp_min(1e-8);
    (y_next.square().mean_dim(0) - cross * r).sum()
}

/// PairSIGReg of AP-JEPA (Eq. 9) for pairs of consecutive embeddings (N, D).
///
/// For each of the two: the squared norm of the mean and the squared distance
/// of the covariance from the identity. Then, at weight `pair_weight`, the
/// stacked pair is tested for joint Gaussianity along random directions: the
/// squared distance between the empirical characteristic function of a
/// projection and that of a Gaussian of the same variance, under the standard
/// normal density on the quadrature of [`sigreg`].
pub(crate) fn pair_sigreg(
    g: &Graph,
    y: Tensor<2>,
    y_next: Tensor<2>,
    pair_weight: f64,
    slices: usize,
    rng: &mut TorchRng,
) -> Tensor<1> {
    let [n, d] = y.dims();
    if n < 2 {
        return y.sum() * 0.0;
    }
    let eye = (0..d * d).map(|i| if i / d == i % d { 1.0f32 } else { 0.0 });
    let eye = g.tensor(eye.collect(), [d, d]);
    let mut moments: Option<Tensor<1>> = None;
    for w in [y.clone(), y_next.clone()] {
        let mean = w.clone().mean_dim(0);
        let c = w - mean.clone();
        let cov = c.clone().transpose().matmul(c) * (1.0 / (n - 1) as f64);
        let term = mean.square().sum() + (cov - eye.clone()).square().sum();
        moments = Some(match moments {
            Some(m) => m + term,
            None => term,
        });
    }
    let Some(moments) = moments else {
        unreachable!("there are two sets of embeddings")
    };
    let u = Tensor::cat(vec![y, y_next], 1);
    let u = u.clone() - u.mean_dim(0);
    let proj = u.matmul(unit_directions(g, 2 * d, slices, rng));
    let centred = proj.clone() - proj.clone().mean_dim(0);
    let var = centred.square().mean_dim(0);
    let dt = T_MAX / KNOTS as f64;
    let mut total: Option<Tensor<2>> = None;
    for k in 1..=KNOTS {
        let t = k as f64 * dt;
        let x = proj.clone() * t;
        let gauss = (var.clone() * (-0.5 * t * t)).exp();
        let gap = (x.clone().cos().mean_dim(0) - gauss).square() + x.sin().mean_dim(0).square();
        // both signs of t; the last knot has half the weight
        let density = (-0.5 * t * t).exp() / (2.0 * std::f64::consts::PI).sqrt();
        let w = 2.0 * dt * density * if k == KNOTS { 0.5 } else { 1.0 };
        total = Some(match total {
            Some(v) => v + gap * w,
            None => gap * w,
        });
    }
    let Some(total) = total else {
        unreachable!("there is at least one knot")
    };
    moments + total.mean() * pair_weight
}

/// VICReg's squared off-diagonal covariances, divided by `D`, or by
/// `D (D - 1)` if `pairwise`.
pub(crate) fn covariance_loss(z: Tensor<3>, pairwise: bool) -> Tensor<1> {
    let [_, n, d] = z.dims();
    let zc = centred(z);
    let cov = zc.clone().swap_dims(1, 2).matmul(zc) * (1.0 / (n.max(2) - 1) as f64);
    let cells = if pairwise { d * (d.max(2) - 1) } else { d };
    off_diagonal(cov) * (1.0 / cells as f64)
}

/// A matrix (N, D) as one group.
pub(crate) fn one_group(z: Tensor<3>) -> Tensor<3> {
    let [a, b, d] = z.dims();
    z.reshape([1, a * b, d])
}

/// Cramer-Wold MMD to `N(0, sigma^2 I)` in the closed form of KerJEPA
/// (arXiv:2512.19605), with Silverman's bandwidth.
pub(crate) fn cw_mmd(z: Tensor<3>, sigma: f64) -> Tensor<1> {
    let [g, n, d] = z.dims();
    if n < 2 {
        return z.sum() * 0.0;
    }
    let h = (4.0 / (3.0 * n as f64)).powf(0.2) * sigma;
    let gamma = 1.0 / (2.0 * h * h);
    let a = 4.0 * gamma / (2 * d).saturating_sub(3).max(1) as f64;
    let s = 1.0 + 2.0 * gamma * sigma * sigma;
    let sq = z.clone().square().sum_dim(2); // (G, N, 1)
    let cross = z.clone().matmul(z.swap_dims(1, 2));
    let d2 = (sq.clone() + sq.clone().swap_dims(1, 2) - cross * 2.0).clamp_min(0.0);
    let k = (d2 * a + 1.0).sqrt().recip();
    let off: Vec<f32> = (0..n * n)
        .map(|i| if i / n == i % n { 0.0 } else { 1.0 })
        .collect();
    let off = Tensor::<3>::from_data(TensorData::new(off, [1, n, n]), &k.device());
    let within = (k * off).sum() * (1.0 / (g * n * (n - 1)) as f64);
    let to_prior = (sq * (a / s) + 1.0).sqrt().recip().mean() * (1.0 / s.sqrt());
    within - to_prior * 2.0 + 1.0 / (1.0 + 4.0 * gamma * sigma * sigma).sqrt()
}

/// RDMReg of Rectified LpJEPA (arXiv:2602.01456): squared distance between the
/// sorted projections of the embeddings and of samples of a rectified
/// generalised Gaussian, Laplace for `p = 1` and normal for `p = 2`.
pub(crate) fn rdm_reg(
    g: &Graph,
    z: Tensor<3>,
    p: f64,
    shift: f64,
    slices: usize,
    rng: &mut TorchRng,
) -> Tensor<1> {
    let [groups, n, d] = z.dims();
    let a = unit_directions(g, d, slices, rng);
    let e: Vec<f32> = if p == 2.0 {
        rng.randn(groups * n * d)
    } else {
        rng.rand(groups * n * d)
            .into_iter()
            .map(|u| {
                let u = u.clamp(1e-7, 1.0 - 1e-7) - 0.5;
                let sign = if u > 0.0 {
                    1.0
                } else if u < 0.0 {
                    -1.0
                } else {
                    0.0
                };
                -sign * (-2.0 * u.abs()).ln_1p() / std::f32::consts::SQRT_2
            })
            .collect()
    };
    let y = e.into_iter().map(|v| (v + shift as f32).max(0.0)).collect();
    let ys = project(g.tensor(y, [groups, n, d]), a.clone()).sort(1);
    let zp = project(z, a);
    let order = zp.clone().detach().argsort(1);
    mse(zp.gather(1, order), ys)
}

/// SACReg of lambda-JEPA (arXiv:2609.35288): the divergence between the Gaussian
/// fitted to the rows of `z` (N, D) and `N(0, I)`, per dimension. Fewer than
/// `2 D` rows are first projected on `N / 2` random orthonormal directions.
pub(crate) fn sac_reg(g: &Graph, z: Tensor<2>, eps: f64, rng: &mut TorchRng) -> Tensor<1> {
    let [n, mut d] = z.dims();
    let mut z = z;
    if n < 2 {
        return z.sum() * 0.0;
    }
    if n < 2 * d {
        let k = (n / 2).max(1);
        let q = linalg::qr_q(&rng.randn(d * k), d, k);
        z = z.matmul(g.tensor(q, [d, k]));
        d = k;
    }
    let mu = z.clone().mean_dim(0);
    let zc = z - mu.clone();
    let cov = zc.clone().transpose().matmul(zc) * (1.0 / (n - 1) as f64);
    let cov = cov + Tensor::eye(d, g.device()) * eps;
    let trace = trace(cov.clone());
    (mu.square().sum() + trace - logdet(cov) - d as f64) * (0.5 / d as f64)
}

fn trace(m: Tensor<2>) -> Tensor<1> {
    let eye = Tensor::<2>::eye(m.dims()[0], &m.device());
    (m * eye).sum()
}

// ----------------------------------------------------------------------
// terms of the versions from papers of November 2026
// ----------------------------------------------------------------------

/// SVReg (arXiv:2611.35007): a floor on the standard deviation of the rows of
/// `z` (N, D) along random directions.
pub(crate) fn sliced_variance_floor(
    g: &Graph,
    z: Tensor<3>,
    slices: usize,
    rng: &mut TorchRng,
) -> Tensor<1> {
    let z = one_group(z);
    let [_, n, d] = z.dims();
    let a = unit_directions(g, d, slices, rng);
    if n < 2 {
        return z.sum() * 0.0;
    }
    let std = project(z, a).var(1).clamp_min(1e-24).sqrt();
    activation::relu(std * -1.0 + 1.0).square().mean()
}

/// Variance-normalised slowness of (B, T, d) (arXiv:2611.35007).
pub(crate) fn slowness(b: Tensor<3>) -> Tensor<1> {
    let [n, t, d] = b.dims();
    if t < 2 {
        return b.sum() * 0.0;
    }
    let step = b.clone().narrow(1, 1, t - 1) - b.clone().narrow(1, 0, t - 1);
    let step = step.square().sum() * (1.0 / (n * (t - 1)) as f64);
    let var = b.reshape([n * t, d]).var_bias(0).sum();
    step / (var.clamp_min(1e-8) * 2.0)
}

/// Variance term of LiND-JEPA (arXiv:2611.40543), over all rows.
pub(crate) fn squared_variance_hinge(z: Tensor<3>) -> Tensor<1> {
    let std = (one_group(z).var_bias(1) + 1e-4).sqrt();
    activation::relu(std * -1.0 + 1.0).square().mean()
}

/// Correlation term of LiND-JEPA (arXiv:2611.40543), per group.
pub(crate) fn correlation_loss(z: Tensor<3>) -> Tensor<1> {
    let [_, n, d] = z.dims();
    if d < 2 {
        return z.sum() * 0.0;
    }
    let std = z.clone().var_bias(1).clamp_min(1e-16).sqrt();
    let x = centred(z) / std;
    let corr = x.clone().swap_dims(1, 2).matmul(x) * (1.0 / n as f64);
    off_diagonal(corr) * (1.0 / (d * (d - 1)) as f64)
}

// ----------------------------------------------------------------------
// terms of the versions of jepa-od 0.14
// ----------------------------------------------------------------------

/// The error function, from the series
/// `erf(x) = 2/sqrt(pi) exp(-x^2) sum_k 2^k x^(2k+1) / (2k+1)!!`, whose terms
/// are all positive.
fn erf(x: f64) -> f64 {
    let a = x.abs();
    if a > 6.0 {
        return x.signum();
    }
    let (mut term, mut sum) = (a, a);
    let mut k = 0.0;
    while term > sum * 1e-17 {
        k += 1.0;
        term *= 2.0 * a * a / (2.0 * k + 1.0);
        sum += term;
    }
    x.signum() * (2.0 / std::f64::consts::PI.sqrt() * (-a * a).exp() * sum).min(1.0)
}

/// `Phi^-1(p)`, the quantile of a standard Gaussian, for `0 < p < 1`: Newton
/// steps on the distribution function, kept inside a bracket.
fn normal_quantile(p: f64) -> f64 {
    let cdf = |q: f64| 0.5 * (1.0 + erf(q / std::f64::consts::SQRT_2));
    let (mut low, mut high, mut q) = (-9.0f64, 9.0f64, 0.0f64);
    for _ in 0..200 {
        let gap = cdf(q) - p;
        if gap == 0.0 {
            return q;
        }
        if gap > 0.0 {
            high = q;
        } else {
            low = q;
        }
        let density = (-0.5 * q * q).exp() / (2.0 * std::f64::consts::PI).sqrt();
        let next = q - gap / density;
        let next = if next > low && next < high {
            next
        } else {
            0.5 * (low + high)
        };
        if (next - q).abs() <= 1e-15 * q.abs().max(1.0) {
            return next;
        }
        q = next;
    }
    q
}

/// The mean of a standard Gaussian over each of its `n` cells of equal
/// probability (ATLAS, arXiv:2609.36333, Lemma 4), `m_i = n (phi(q_(i-1)) -
/// phi(q_i))` with `q_i = Phi^-1(i / n)` and `phi` the density; and
/// `1 - mean_i m_i^2`.
fn gaussian_cell_means(n: usize) -> (Vec<f32>, f64) {
    let density = |i: usize| {
        if i == 0 || i == n {
            return 0.0;
        }
        let q = normal_quantile(i as f64 / n as f64);
        (-0.5 * q * q).exp() / (2.0 * std::f64::consts::PI).sqrt()
    };
    let edges: Vec<f64> = (0..=n).map(density).collect();
    let cells: Vec<f64> = (0..n)
        .map(|i| n as f64 * (edges[i] - edges[i + 1]))
        .collect();
    let rest = 1.0 - cells.iter().map(|m| m * m).sum::<f64>() / n.max(1) as f64;
    (cells.into_iter().map(|m| m as f32).collect(), rest)
}

/// WEMReg, Wasserstein embedding matching (ATLAS, arXiv:2609.36333, Eq. 2 and
/// Lemma 4): the squared Wasserstein-2 distance between the projections of the
/// `N` embeddings of a group (G, N, D) on a random unit direction and a
/// standard Gaussian, averaged over the directions and groups. In one
/// dimension it is a comparison of the sorted projections with the means of
/// the cells of the Gaussian.
pub(crate) fn wem_reg(g: &Graph, z: Tensor<3>, slices: usize, rng: &mut TorchRng) -> Tensor<1> {
    let [groups, n, d] = z.dims();
    let proj = project(z, unit_directions(g, d, slices, rng));
    let (cells, rest) = gaussian_cell_means(n);
    // the cell that every projection is compared with: that of its rank
    let values = to_vec(proj.clone().detach());
    let mut target = vec![0.0f32; values.len()];
    let mut order: Vec<usize> = (0..n).collect();
    for group in 0..groups {
        for m in 0..slices {
            let at = |i: usize| (group * n + i) * slices + m;
            order.sort_by(|a, b| values[at(*a)].total_cmp(&values[at(*b)]));
            for (rank, i) in order.iter().enumerate() {
                target[at(*i)] = cells[rank];
            }
        }
    }
    (proj - g.tensor(target, [groups, n, slices]))
        .square()
        .mean()
        + rest
}

/// (G, N, D) -> (G, N, N): Euclidean distances between the rows after every
/// coordinate is divided by its standard deviation over the rows, divided by
/// their mean over all pairs.
fn scaled_distances(x: Tensor<3>, eps: f64) -> Tensor<3> {
    let x = x.clone() / (x.var_bias(1).sqrt() + eps);
    let sq = x.clone().square().sum_dim(2);
    let d2 = sq.clone() + sq.swap_dims(1, 2) - x.clone().matmul(x.swap_dims(1, 2)) * 2.0;
    // the clamp has no gradient where it acts, so a pair of equal rows passes none
    let d = d2.clamp_min(1e-12).sqrt();
    let mean = d.clone().mean_dim(2).mean_dim(1).clamp_min(eps);
    d / mean
}

/// The relational term of ATLAS (arXiv:2609.36333, Eq. 3 and 9): the mean
/// squared difference between the scaled pairwise distances of the embeddings
/// (G, N, D) and those of an anchor representation (G, N, E) of the same
/// samples, which gets no gradient.
pub(crate) fn relational_loss(z: Tensor<3>, anchor: Tensor<3>) -> Tensor<1> {
    const EPS: f64 = 1e-8;
    if z.dims()[1] < 2 {
        return z.sum() * 0.0;
    }
    (scaled_distances(z, EPS) - scaled_distances(anchor.detach(), EPS))
        .square()
        .mean()
}

/// The directions of [`predictive_isotropy`], (dim + count, dim): the
/// coordinate axes, then `count` random unit vectors drawn from `seed`.
pub(crate) fn axes_and_random_directions(dim: usize, count: usize, seed: u64) -> Vec<f32> {
    let mut out = vec![0.0f32; dim * dim];
    (0..dim).for_each(|i| out[i * dim + i] = 1.0);
    let mut rows = TorchRng::new(seed).randn(count * dim);
    for row in rows.chunks_mut(dim.max(1)) {
        let norm = row.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
        row.iter_mut().for_each(|v| *v /= norm);
    }
    out.extend(rows);
    out
}

/// The regulariser of "On JEPA Isotropy" (arXiv:2612.47036, Eq. 4.3 and D.1)
/// on predictions `p` (N, D), which pushes them towards a standard Gaussian.
///
/// First term: the squared distance between the empirical characteristic
/// function of the centred predictions along each row of `directions` (M, D)
/// and that of a standard Gaussian, averaged over the frequencies 0.5, 1, 1.5
/// and 2 and over the directions. Second term, at weight `cov_weight`: the
/// mean square of the mean of the predictions plus the mean squared difference
/// between their covariance and the identity. The statistic is not multiplied
/// by the number of samples.
pub(crate) fn predictive_isotropy(
    p: Tensor<2>,
    directions: Tensor<2>,
    cov_weight: f64,
) -> Tensor<1> {
    const FREQUENCIES: [f64; 4] = [0.5, 1.0, 1.5, 2.0];
    let [n, d] = p.dims();
    if n < 2 {
        return p.sum() * 0.0;
    }
    let mean = p.clone().mean_dim(0);
    let centred = p - mean.clone();
    let proj = centred.clone().matmul(directions.transpose());
    let cells = (proj.dims()[1] * FREQUENCIES.len()) as f64;
    let mut gap: Option<Tensor<1>> = None;
    for t in FREQUENCIES {
        let angle = proj.clone() * t;
        let re = angle.clone().cos().mean_dim(0) - (-0.5 * t * t).exp();
        let im = angle.sin().mean_dim(0);
        let term = (re.square() + im.square()).sum();
        gap = Some(match gap {
            Some(v) => v + term,
            None => term,
        });
    }
    let Some(gap) = gap else {
        unreachable!("there are four frequencies")
    };
    let cov = centred.clone().transpose().matmul(centred) * (1.0 / (n - 1) as f64);
    let eye = (0..d * d).map(|i| f32::from(i / d == i % d)).collect();
    let eye = Tensor::<2>::from_data(TensorData::new(eye, [d, d]), &cov.device());
    let moments = mean.square().mean() + (cov - eye).square().mean();
    gap * (1.0 / cells) + moments * cov_weight
}

/// Constants of the supply term of SADL.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Supply {
    pub alpha: f64,
    pub gamma: f64,
    pub rho: f64,
    pub eps: f64,
}

impl Supply {
    /// Excitation capacity of the rows of `u`: 1 for isotropic rows, near 0 for
    /// rows on a line.
    fn excitation(&self, u: Tensor<2>) -> Tensor<1> {
        let [n, d] = u.dims();
        let uc = u.clone() - u.clone().mean_dim(0);
        let cov = uc.clone().transpose().matmul(uc) * (1.0 / n as f64);
        let e = (u.clone().square().sum() * (1.0 / (n * d) as f64)).clamp_min(self.eps);
        let m = d.min(n - 1).max(1) as f64;
        let eye = Tensor::<2>::eye(d, &u.device());
        logdet(eye + cov * self.gamma / e.unsqueeze())
            * (1.0 / (m * (1.0 + self.gamma * d as f64 / m).ln()))
    }

    /// Transmission capacity between the rows of `h` and `z`, from their
    /// regularised canonical correlations.
    fn transmission(&self, h: Tensor<2>, z: Tensor<2>) -> Tensor<1> {
        let [n, dh] = h.dims();
        let dz = z.dims()[1];
        let scale = 1.0 / n as f64;
        let hc = h.clone() - h.mean_dim(0);
        let zc = z.clone() - z.mean_dim(0);
        let s_h = hc.clone().transpose().matmul(hc.clone()) * scale;
        let s_z = zc.clone().transpose().matmul(zc.clone()) * scale;
        let s_hz = hc.transpose().matmul(zc) * scale;
        let ridge = |s: Tensor<2>, d: usize| {
            let tau = (trace(s.clone()) * (1.0 / d as f64)).clamp_min(self.eps);
            let eye = Tensor::<2>::eye(d, &s.device());
            s + eye * (tau * self.rho).unsqueeze()
        };
        let inner = s_hz.clone().transpose().matmul(solve(ridge(s_h, dh), s_hz));
        let eye = Tensor::<2>::eye(dz, &inner.device());
        let m = dh.min(dz).min(n - 1).max(1) as f64;
        logdet(eye + solve(ridge(s_z, dz), inner) * self.gamma)
            * (1.0 / (m * (1.0 + self.gamma).ln()))
    }

    /// The supply regulariser of SADL (arXiv:2611.21596): how far the capacity
    /// that the encoder output `h` supplies falls short of what the projected
    /// embedding `z` demands.
    pub fn loss(&self, h: Tensor<2>, z: Tensor<2>, demand_ratio: f64) -> Tensor<1> {
        let z = z.detach();
        let q_reg = (1.0 - demand_ratio).clamp(0.0, 1.0);
        let q_exc = f64::from(crate::nn::scalar(&self.excitation(z.clone()))).max(0.0);
        let q = ((1.0 - self.alpha) * (q_reg + self.eps).ln()
            + self.alpha * (q_exc + self.eps).ln())
        .exp();
        let k = self.excitation(h.clone()).min_pair(self.transmission(h, z));
        let gap = (k.clamp_min(0.0) + self.eps).log() * -1.0 + (q + self.eps).ln();
        activation::relu(gap).square()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::{scalar, Bound, Store};
    use burn::tensor::Device;

    fn bound() -> Bound {
        Store::default().bind(&Device::flex().autodiff(), |_| true)
    }

    fn leaf(g: &Graph, shape: [usize; 3], seed: u64) -> Tensor<3> {
        let n = shape.iter().product();
        g.tensor(TorchRng::new(seed).randn(n), shape).require_grad()
    }

    /// Compare the gradient of `f` with central differences.
    fn check_gradient(shape: [usize; 3], tol: f32, f: impl Fn(&Graph, Tensor<3>) -> Tensor<1>) {
        let bound = bound();
        let g = Graph::eval(&bound);
        let x = leaf(&g, shape, 5);
        let grads = f(&g, x.clone()).backward();
        let grad = to_vec(x.grad(&grads).expect("a gradient"));
        let base = to_vec(x);
        let step = 1e-2f32;
        for i in (0..base.len()).step_by(base.len() / 7 + 1) {
            let at = |delta: f32| {
                let mut v = base.clone();
                v[i] += delta;
                scalar(&f(&g, g.tensor(v, shape)))
            };
            let numeric = (at(step) - at(-step)) / (2.0 * step);
            assert!(
                (grad[i] - numeric).abs() < tol,
                "entry {i}: {} {numeric}",
                grad[i]
            );
        }
    }

    #[test]
    fn gaussian_cells() {
        assert!((erf(0.5) - 0.520_499_877_813_046_5).abs() < 1e-15);
        assert!((erf(-2.0) + 0.995_322_265_018_952_7).abs() < 1e-15);
        assert!((normal_quantile(0.975) - 1.959_963_984_540_054).abs() < 1e-13);
        assert!((normal_quantile(0.001) + 3.090_232_306_167_813).abs() < 1e-12);
        assert_eq!(normal_quantile(0.5), 0.0);
        // two cells: the means of the two halves, -+ sqrt(2 / pi)
        let (cells, rest) = gaussian_cell_means(2);
        let half = (2.0 / std::f64::consts::PI).sqrt();
        assert!((f64::from(cells[1]) - half).abs() < 1e-7 && cells[0] == -cells[1]);
        assert!((rest - (1.0 - half * half)).abs() < 1e-14);
        // the cells have mean zero and nearly the variance of the Gaussian
        let (cells, rest) = gaussian_cell_means(500);
        assert!(cells.iter().sum::<f32>().abs() < 1e-3);
        assert!(cells.windows(2).all(|w| w[0] < w[1]));
        assert!(rest > 0.0 && rest < 0.02);
    }

    #[test]
    fn terms_of_the_newest_versions_have_right_gradients() {
        check_gradient([3, 9, 4], 2e-2, |g, z| {
            wem_reg(g, z, 6, &mut TorchRng::new(3))
        });
        check_gradient([2, 7, 5], 2e-2, |g, z| {
            let anchor = g.tensor(TorchRng::new(9).randn(2 * 7 * 3), [2, 7, 3]);
            relational_loss(z, anchor)
        });
        check_gradient([1, 12, 4], 2e-2, |g, z| {
            let directions = g.tensor(axes_and_random_directions(4, 5, 1), [9, 4]);
            predictive_isotropy(z.reshape([12, 4]), directions, 1.0)
        });
    }

    #[test]
    fn fixed_directions_are_axes_and_unit_vectors() {
        let d = axes_and_random_directions(3, 20, 4);
        assert_eq!(d.len(), 23 * 3);
        assert_eq!(&d[..9], &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
        for row in d.chunks(3) {
            assert!((row.iter().map(|v| v * v).sum::<f32>() - 1.0).abs() < 1e-5);
        }
        assert_eq!(axes_and_random_directions(2, 0, 0), [1.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn sigreg_gradient() {
        check_gradient([3, 8, 4], 2e-3, |g, z| {
            sigreg(g, z, 16, &mut TorchRng::new(1))
        });
    }

    #[test]
    fn sigreg_prefers_gaussian_embeddings() {
        let bound = bound();
        let g = Graph::eval(&bound);
        let z = leaf(&g, [1, 2000, 8], 0);
        let value = |z| scalar(&sigreg(&g, z, 64, &mut TorchRng::new(1)));
        let good = value(z.clone());
        assert!(good < 3.0, "{good}");
        assert!(value(z.clone() * 0.1) > 100.0 * good);
        assert!(value(z + 2.0) > 100.0 * good);
    }

    #[test]
    fn closed_form_gradients() {
        check_gradient([1, 12, 4], 5e-3, |_, z| logdet_of_covariance(z));
        let supply = Supply {
            alpha: 0.5,
            gamma: 9.0,
            rho: 1e-3,
            eps: 1e-6,
        };
        check_gradient([1, 30, 4], 5e-2, move |g, z| {
            let h = z.squeeze_dim::<2>(0);
            let other = h.clone().detach() * 0.3 + g.tensor(TorchRng::new(9).randn(120), [30, 4]);
            supply.transmission(h, other)
        });
    }

    fn logdet_of_covariance(z: Tensor<3>) -> Tensor<1> {
        let z = z.squeeze_dim::<2>(0);
        let d = z.dims()[1];
        let eye = Tensor::<2>::eye(d, &z.device());
        logdet(z.clone().transpose().matmul(z) * 0.1 + eye)
    }
}
