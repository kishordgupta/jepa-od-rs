//! Ananke-WM (arXiv:2612.43483) without its action input: states on a product
//! of hyperboloids.
//!
//! The per-patch encoder gives `d_model` numbers, cut into `K = d_model / 4`
//! blocks of four. A block becomes a point on the unit hyperboloid `H^3`
//! (three spatial coordinates `X`; the time coordinate is `sqrt(1 + |X|^2)`)
//! and a log radius (Eq. 4 to 6). A causal Transformer reads the points of the
//! patches so far through their logarithm at the origin and gives for every
//! block a rotation and a boost, each a vector of three numbers that is
//! bounded in length. The next point is the present one turned and then
//! boosted, in closed form; the next log radius is the present one times
//! `exp(-beta)` with a learned rate per block. The layer that gives the
//! rotations and boosts starts at zero, so the untrained predictor leaves every
//! point where it is.
//!
//! The loss of a predicted state is the squared chordal dissimilarity of the
//! points, averaged over the blocks, plus `radial_weight` times the mean
//! squared difference of the log radii (Eq. 18). That loss of the one-step
//! prediction is the `pred` score of a patch. The embedding of a patch is the
//! vector that the Transformer reads, followed by the log radii.

use super::next_latent::{whole, Backbone};
use super::{forward_split, Loss, Spec, Step, Version};
use crate::config::{invalid, Result};
use crate::masks::MaskSet;
use crate::nn::layers::{Activation, Linear, Mlp};
use crate::nn::{Builder, Graph, Id};
use crate::regs::sigreg;
use burn::tensor::{activation, Tensor};
use std::f64::consts::PI;

// constants of the lift and of the step (Eq. 4 to 10)
const C_MAX: f64 = 6.0;
const LIFT_EPS: f64 = 1e-4;
const BETA_MIN: f64 = 0.05;
const BETA_START: f32 = 0.5;
const BOOST_MAX: f64 = 0.9;
const CLIP: f64 = 20.0;
/// Below this squared radius the logarithm at the origin is its series.
const LOG_SMALL: f64 = 1e-5;
/// Below this squared argument the functions of the step are their Taylor
/// series of fourth order.
const SERIES_BELOW: f64 = 1e-2;

// the Taylor series of the even functions of the step, up to the fourth order:
// the coefficients of 1, x^2 and x^4
const TANH_RATIO: [f64; 3] = [1.0, -1.0 / 3.0, 2.0 / 15.0]; // tanh(x) / x
const ASINH_RATIO: [f64; 3] = [1.0, -1.0 / 6.0, 3.0 / 40.0]; // asinh(x) / x
const COS: [f64; 3] = [1.0, -0.5, 1.0 / 24.0];
const SIN_RATIO: [f64; 3] = [1.0, -1.0 / 6.0, 1.0 / 120.0]; // sin(x) / x
const COS_GAP: [f64; 3] = [0.5, -1.0 / 24.0, 1.0 / 720.0]; // (1 - cos(x)) / x^2
const SINH_RATIO: [f64; 3] = [1.0, 1.0 / 6.0, 1.0 / 120.0]; // sinh(x) / x
const COSH_GAP: [f64; 3] = [0.5, 1.0 / 24.0, 1.0 / 720.0]; // (cosh(x) - 1) / x^2

/// `log(1 + exp(x))` in a form that does not overflow.
fn softplus<const D: usize>(x: Tensor<D>) -> Tensor<D> {
    activation::relu(x.clone()) + (x.abs() * -1.0).exp().log1p()
}

/// An even function of `x`, evaluated from `x2 = x^2`: `exact(x)` away from
/// zero and `c[0] + c[1] x^2 + c[2] x^4` near it. Its gradient is finite at
/// zero, where that of the square root is not.
fn even(
    x2: Tensor<2>,
    exact: impl Fn(Tensor<2>) -> Tensor<2>,
    c: [f64; 3],
    below: f64,
) -> Tensor<2> {
    let small = x2.clone().lower_elem(below);
    let x = x2.clone().mask_fill(small.clone(), 1.0).sqrt();
    let series = (x2.clone() * c[2] + c[1]) * x2 + c[0];
    exact(x).mask_where(small, series)
}

/// Sum of the squares of every row, (N, 3) -> (N, 1).
fn squared_length(x: Tensor<2>) -> Tensor<2> {
    x.square().sum_dim(1)
}

fn dot(a: Tensor<2>, b: Tensor<2>) -> Tensor<2> {
    (a * b).sum_dim(1)
}

/// The cross product of the rows of (N, 3).
fn cross(a: Tensor<2>, b: Tensor<2>) -> Tensor<2> {
    let col = |m: &Tensor<2>, i: usize| m.clone().narrow(1, i, 1);
    let term = |i: usize, j: usize| col(&a, i) * col(&b, j) - col(&a, j) * col(&b, i);
    Tensor::cat(vec![term(1, 2), term(2, 0), term(0, 1)], 1)
}

/// `b_a(x) = a tanh(|x| / a) x / |x|` for the rows of (N, 3): a vector is
/// shortened to a length below `limit`, its direction kept.
fn bounded(x: Tensor<2>, limit: f64) -> Tensor<2> {
    let u2 = squared_length(x.clone()) / (limit * limit);
    let shrink = |u: Tensor<2>| u.clone().tanh() / u;
    x * even(u2, shrink, TANH_RATIO, SERIES_BELOW)
}

/// Spatial coordinates (N, 3) of points on the unit hyperboloid -> their
/// logarithm at the origin, times `sqrt(3)` (Eq. 12).
fn tangent_coordinates(points: Tensor<2>) -> Tensor<2> {
    let r2 = squared_length(points.clone());
    let ratio = |r: Tensor<2>| r.clone().asinh() / r;
    let psi = even(r2, ratio, ASINH_RATIO, LOG_SMALL);
    psi * 3f64.sqrt() * points
}

/// One step of the directions (Eq. 7 to 10). `points` (N, 3) are the spatial
/// coordinates of points on the unit hyperboloid, `raw` (N, 6) the boost and
/// the rotation of every point before they are bounded. The point is turned
/// (Rodrigues' formula), then boosted, and its coordinates are clipped.
fn lorentz_step(points: Tensor<2>, raw: Tensor<2>) -> Tensor<2> {
    let phi = bounded(raw.clone().narrow(1, 0, 3), BOOST_MAX);
    let theta = bounded(raw.narrow(1, 3, 3), PI);
    let p2 = squared_length(phi.clone());
    let t2 = squared_length(theta.clone());
    let u0 = (squared_length(points.clone()) + 1.0).sqrt();
    let below = SERIES_BELOW;
    let cos = even(t2.clone(), Tensor::cos, COS, below);
    let sinc = even(t2.clone(), |t| t.clone().sin() / t, SIN_RATIO, below);
    let cos_gap = |t: Tensor<2>| (t.clone().cos() * -1.0 + 1.0) / t.square();
    let cosc = even(t2, cos_gap, COS_GAP, below);
    let turned = cos * points.clone()
        + sinc * cross(theta.clone(), points.clone())
        + cosc * dot(theta.clone(), points) * theta;
    let sinhc = even(p2.clone(), |p| p.clone().sinh() / p, SINH_RATIO, below);
    let cosh_gap = |p: Tensor<2>| (p.clone().cosh() - 1.0) / p.square();
    let coshc = even(p2, cosh_gap, COSH_GAP, below);
    let moved = turned.clone() + (u0 * sinhc + coshc * dot(phi.clone(), turned)) * phi;
    moved.clamp(-CLIP, CLIP)
}

/// Squared chordal dissimilarity of points on the unit hyperboloid (Eq. 17),
/// from their spatial coordinates (N, 3): `-2 <u, v> - 2` in the form that
/// does not subtract two nearly equal time coordinates. (N, 1).
fn chordal(a: Tensor<2>, b: Tensor<2>) -> Tensor<2> {
    let a0 = (squared_length(a.clone()) + 1.0).sqrt();
    let b0 = (squared_length(b.clone()) + 1.0).sqrt();
    let diff = a.clone() - b.clone();
    let time = dot(diff.clone(), a + b) / (a0 + b0);
    (squared_length(diff) - time.square()).clamp_min(0.0)
}

/// The states of the patches of a batch.
struct States {
    /// Spatial coordinates of the points, (B, T, K, 3).
    points: Tensor<4>,
    /// Log radii, (B, T, K).
    radii: Tensor<3>,
    /// What the Transformer reads, (B, T, 3 K).
    seen: Tensor<3>,
}

#[derive(Debug, Clone)]
pub(super) struct Ananke {
    tokenizer: Mlp,
    backbone: Backbone,
    inp: Linear,
    head: Linear,
    /// The rates of the log radii before the softplus, (2, K): of the encoder
    /// and of the predictor.
    beta: Id,
    n_tokens: usize,
    blocks: usize,
    /// Steps of the rollout at the end of a window.
    steps: usize,
    slices: usize,
    radial_weight: f64,
    reg_weight: f64,
    ref_batch: f64,
}

impl Ananke {
    pub fn new(s: &Spec, b: &mut Builder) -> Result<Self> {
        let (d, p) = (s.d_model, &s.params);
        if !d.is_multiple_of(4) {
            return Err(invalid(format!(
                "d_model must be a multiple of 4 for the ananke version, got {d}"
            )));
        }
        let rollout = whole(p, "rollout", 1)?;
        let blocks = d / 4;
        let tokenizer = Mlp::new(b, "tokenizer", [s.token_dim(), d, d], Activation::Gelu);
        // the head of LeWorldModel is made first and then replaced
        b.discard(|b| Linear::new(b, "head", d, d));
        let backbone = Backbone::new(b, s);
        let inp = Linear::new(b, "inp", 3 * blocks, d);
        let head = Linear::new(b, "head", d, 6 * blocks);
        for id in [head.weight, head.bias] {
            b.store.entries[id.0].data.fill(0.0);
        }
        Ok(Ananke {
            tokenizer,
            backbone,
            inp,
            head,
            beta: b.constant("beta", &[2, blocks], BETA_START),
            n_tokens: s.n_tokens,
            blocks,
            steps: rollout.min(s.n_tokens.saturating_sub(1)),
            slices: s.sigreg_slices,
            radial_weight: p.num("radial_weight"),
            reg_weight: p.num("reg_weight"),
            ref_batch: p.num("ref_batch"),
        })
    }

    /// What a log radius is multiplied with: `exp(-rate)` of the encoder
    /// (`which = 0`) or of the predictor (1), (1, 1, K).
    fn decay(&self, g: &Graph, which: usize) -> Tensor<3> {
        let rates = softplus(g.get::<2>(self.beta)) + BETA_MIN;
        (rates.narrow(0, which, 1) * -1.0)
            .exp()
            .reshape([1, 1, self.blocks])
    }

    fn encode(&self, g: &Graph, x: Tensor<3>) -> States {
        let [b, t, _] = x.dims();
        let k = self.blocks;
        let v = self.tokenizer.forward(g, x).reshape([b * t * k, 4]);
        let r0 = (softplus(v.clone().narrow(1, 0, 1)).square() + LIFT_EPS).sqrt();
        let points = (v.narrow(1, 1, 3) / C_MAX).tanh() * C_MAX / r0.clone();
        States {
            radii: r0.log().reshape([b, t, k]) * self.decay(g, 0),
            seen: tangent_coordinates(points.clone()).reshape([b, t, 3 * k]),
            points: points.reshape([b, t, k, 3]),
        }
    }

    /// The window as the Transformer reads it (B, T, 3 K) -> the boosts and
    /// rotations before they are bounded, (B, T, 6 K).
    fn updates(&self, g: &Graph, seen: Tensor<3>) -> Tensor<3> {
        let hidden = self.backbone.forward(g, self.inp.forward(g, seen));
        self.head.forward(g, hidden)
    }

    /// The loss of predicted states against observed ones (Eq. 18), one value
    /// per state: points (N K, 3) and log radii (N, K) -> (N, 1).
    fn state_loss(
        &self,
        points: Tensor<2>,
        radii: Tensor<2>,
        seen_points: Tensor<2>,
        seen_radii: Tensor<2>,
    ) -> Tensor<2> {
        let n = radii.dims()[0];
        let apart = chordal(points, seen_points).reshape([n, self.blocks]);
        apart.mean_dim(1) + (radii - seen_radii).square().mean_dim(1) * self.radial_weight
    }

    /// The loss of the states of the patches `1 .. T-1`, each predicted from
    /// the patches before it: (B (T-1), 1).
    fn one_step(&self, g: &Graph, s: &States) -> Tensor<2> {
        let [b, t, k, _] = s.points.dims();
        let n = b * (t - 1);
        let flat = |p: Tensor<4>| p.reshape([n * k, 3]);
        let raw = self.updates(g, s.seen.clone()).narrow(1, 0, t - 1);
        let moved = lorentz_step(
            flat(s.points.clone().narrow(1, 0, t - 1)),
            raw.reshape([n * k, 6]),
        );
        let shrunk = s.radii.clone().narrow(1, 0, t - 1) * self.decay(g, 1);
        self.state_loss(
            moved,
            shrunk.reshape([n, k]),
            flat(s.points.clone().narrow(1, 1, t - 1)),
            s.radii.clone().narrow(1, 1, t - 1).reshape([n, k]),
        )
    }

    /// The last `steps` patches of a window, predicted one after the other
    /// from the patches before them: each predicted state takes the place of
    /// the observed one in what the Transformer reads. The mean of the losses
    /// of the steps.
    fn rollout_loss(&self, g: &Graph, s: &States) -> Tensor<1> {
        let [b, t, k, _] = s.points.dims();
        let first = t - self.steps - 1; // the last patch that is observed
        let points_at = |i: usize| s.points.clone().narrow(1, i, 1).reshape([b * k, 3]);
        let radii_at = |i: usize| s.radii.clone().narrow(1, i, 1).reshape([b, k]);
        let decay = self.decay(g, 1).reshape([1, k]);
        let (mut points, mut radii, mut seen) = (points_at(first), radii_at(first), s.seen.clone());
        let mut total: Option<Tensor<1>> = None;
        for h in 0..self.steps {
            let i = first + h;
            // the causal mask keeps the patches after i out of the update at i
            let raw = self.updates(g, seen.clone()).narrow(1, i, 1);
            points = lorentz_step(points, raw.reshape([b * k, 6]));
            radii = radii * decay.clone();
            let loss = self
                .state_loss(
                    points.clone(),
                    radii.clone(),
                    points_at(i + 1),
                    radii_at(i + 1),
                )
                .mean();
            total = Some(match total {
                Some(v) => v + loss,
                None => loss,
            });
            if h + 1 < self.steps {
                let guess = tangent_coordinates(points.clone()).reshape([b, 1, 3 * k]);
                let before = seen.clone().narrow(1, 0, i + 1);
                let after = seen.narrow(1, i + 2, t - i - 2);
                seen = Tensor::cat(vec![before, guess, after], 1);
            }
        }
        let Some(total) = total else {
            unreachable!("a window has two patches or more, so the rollout has a step")
        };
        total * (1.0 / self.steps as f64)
    }
}

impl Version for Ananke {
    fn loss(&self, g: &Graph, x: Tensor<3>, step: &mut Step) -> Loss {
        let batch = x.dims()[0];
        let s = self.encode(g, x);
        let pred = self.one_step(g, &s).mean();
        let rollout = self.rollout_loss(g, &s);
        // the regulariser of the paper's learned embedding: SIGReg on the
        // logarithms of the points, over the batch at every patch position,
        // plus half the mean square of the log radii
        let reg = sigreg(g, s.seen.swap_dims(0, 1), self.slices, step.rng)
            + s.radii.square().mean() * 0.5;
        let weight = self.reg_weight * self.ref_batch / batch as f64;
        Loss {
            total: pred.clone() * 0.5 + rollout * 0.5 + reg * weight,
            pred,
        }
    }

    fn errors(&self, g: &Graph, x: Tensor<3>, _: &MaskSet) -> (Tensor<3>, Tensor<3>) {
        let [b, t, _] = x.dims();
        let s = self.encode(g, x);
        let errors = self.one_step(g, &s).reshape([b, 1, t - 1]);
        (errors, Tensor::cat(vec![s.seen, s.radii], 2))
    }

    fn fixed_masks(&self) -> Option<MaskSet> {
        Some(forward_split(1, self.n_tokens))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::{to_vec, Store};
    use crate::rng::TorchRng;
    use burn::tensor::Device;

    fn rows(g: &Graph, n: usize, width: usize, seed: u64, scale: f32) -> Tensor<2> {
        let v = TorchRng::new(seed).randn(n * width);
        g.tensor(v.into_iter().map(|x| x * scale).collect(), [n, width])
    }

    /// Minkowski product of the lifts of two points, from their spatial
    /// coordinates.
    fn minkowski(a: &[f32], b: &[f32]) -> f64 {
        let f = |v: &[f32]| -> Vec<f64> { v.iter().map(|x| f64::from(*x)).collect() };
        let (a, b) = (f(a), f(b));
        let time = |v: &[f64]| (1.0 + v.iter().map(|x| x * x).sum::<f64>()).sqrt();
        a.iter().zip(&b).map(|(x, y)| x * y).sum::<f64>() - time(&a) * time(&b)
    }

    #[test]
    fn a_step_is_an_isometry_of_the_hyperboloid() {
        let bound = Store::default().bind(&Device::flex().autodiff(), |_| true);
        let g = Graph::eval(&bound);
        let (a, b) = (rows(&g, 40, 3, 1, 1.0), rows(&g, 40, 3, 2, 1.0));
        // small and large rotations and boosts: both branches of every function
        let mut raw = to_vec(rows(&g, 40, 6, 3, 1.0));
        raw[..120].iter_mut().for_each(|v| *v *= 0.01);
        let raw = g.tensor(raw, [40, 6]);
        let moved_a = to_vec(lorentz_step(a.clone(), raw.clone()));
        let moved_b = to_vec(lorentz_step(b.clone(), raw.clone()));
        let (a, b) = (to_vec(a), to_vec(b));
        for i in 0..40 {
            let at = |v: &[f32]| v[3 * i..3 * i + 3].to_vec();
            let before = minkowski(&at(&a), &at(&b));
            let after = minkowski(&at(&moved_a), &at(&moved_b));
            assert!(
                (before - after).abs() < 2e-4 * before.abs(),
                "{i}: {before} {after}"
            );
        }
        // no rotation and no boost: every point stays
        let still = lorentz_step(
            g.tensor(a.clone(), [40, 3]),
            Tensor::zeros([40, 6], g.device()),
        );
        assert_eq!(to_vec(still), a);
    }

    #[test]
    fn chordal_dissimilarity() {
        let bound = Store::default().bind(&Device::flex().autodiff(), |_| true);
        let g = Graph::eval(&bound);
        let (a, b) = (rows(&g, 30, 3, 5, 2.0), rows(&g, 30, 3, 6, 2.0));
        let got = to_vec(chordal(a.clone(), b.clone()));
        let (va, vb) = (to_vec(a.clone()), to_vec(b));
        for i in 0..30 {
            let want = -2.0 * minkowski(&va[3 * i..3 * i + 3], &vb[3 * i..3 * i + 3]) - 2.0;
            assert!(
                (f64::from(got[i]) - want).abs() < 1e-4 * want.max(1.0),
                "{i}"
            );
        }
        assert!(to_vec(chordal(a.clone(), a)).iter().all(|v| *v == 0.0));
    }

    #[test]
    fn the_series_meet_the_functions() {
        let bound = Store::default().bind(&Device::flex().autodiff(), |_| true);
        let g = Graph::eval(&bound);
        // every series against its function, where the fourth order still counts
        type Exact = fn(f64) -> f64;
        let cases: [(Exact, [f64; 3]); 7] = [
            (|x| x.tanh() / x, TANH_RATIO),
            (|x| x.asinh() / x, ASINH_RATIO),
            (f64::cos, COS),
            (|x| x.sin() / x, SIN_RATIO),
            (|x| (1.0 - x.cos()) / (x * x), COS_GAP),
            (|x| x.sinh() / x, SINH_RATIO),
            (|x| (x.cosh() - 1.0) / (x * x), COSH_GAP),
        ];
        for (i, (exact, c)) in cases.into_iter().enumerate() {
            let x2 = 0.005f64;
            let series = c[0] + x2 * (c[1] + c[2] * x2);
            assert!((series - exact(x2.sqrt())).abs() < 1e-8, "series {i}");
            // without its last term a series is further off than that
            assert!(
                (c[0] + x2 * c[1] - exact(x2.sqrt())).abs() > 3e-8,
                "series {i}"
            );
        }
        // the series below the limit, the function above it
        for x2 in [0.0099f32, 0.0101] {
            let at = g.tensor(vec![x2], [1, 1]);
            let got = to_vec(even(at, |x| x.clone().tanh() / x, TANH_RATIO, SERIES_BELOW))[0];
            let x = f64::from(x2).sqrt();
            assert!((f64::from(got) - x.tanh() / x).abs() < 2e-7);
        }
        // the logarithm at the origin of a point near it is the point itself
        let near = g.tensor(vec![1e-3, -2e-3, 5e-4], [1, 3]);
        let log = to_vec(tangent_coordinates(near.clone()));
        for (l, p) in log.iter().zip(to_vec(near)) {
            assert!((l - 3f32.sqrt() * p).abs() < 1e-8);
        }
    }

    #[test]
    fn gradients_are_finite_at_zero() {
        let bound = Store::default().bind(&Device::flex().autodiff(), |_| true);
        let g = Graph::eval(&bound);
        let raw = Tensor::<2>::zeros([4, 6], g.device()).require_grad();
        let points = rows(&g, 4, 3, 8, 1.0).require_grad();
        let target = rows(&g, 4, 3, 9, 1.0);
        let moved = lorentz_step(points.clone(), raw.clone());
        let loss = chordal(moved.clone(), target).sum() + tangent_coordinates(moved).square().sum();
        let grads = loss.backward();
        for leaf in [raw, points] {
            let grad = to_vec(leaf.grad(&grads).expect("a gradient"));
            assert!(grad.iter().all(|v| v.is_finite()));
            assert!(grad.iter().any(|v| *v != 0.0));
        }
    }
}
