//! Adam and AdamW with the arithmetic of PyTorch, gradient clipping and the
//! cosine learning-rate schedule.

use super::{Bound, Store};
use burn::tensor::Gradients;

/// How weight decay enters an Adam step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Decay {
    /// Added to the gradient (`torch.optim.Adam`).
    L2(f64),
    /// Taken off the parameter (`torch.optim.AdamW`).
    Decoupled(f64),
}

#[derive(Debug, Clone, Default)]
struct Moments {
    m: Vec<f32>,
    v: Vec<f32>,
    step: i32,
}

#[derive(Debug, Clone)]
pub(crate) struct Adam {
    decay: Decay,
    state: Vec<Moments>,
}

const BETA1: f64 = 0.9;
const BETA2: f64 = 0.999;
const EPS: f64 = 1e-8;

/// Gradients on the host, `None` where a parameter took no part in the loss.
pub(crate) type HostGrads = Vec<Option<Vec<f32>>>;

pub(crate) fn host_gradients(bound: &Bound, grads: &mut Gradients) -> HostGrads {
    bound
        .leaves
        .iter()
        .map(|leaf| {
            if !leaf.is_require_grad() {
                return None;
            }
            leaf.grad_remove(grads).map(super::to_vec)
        })
        .collect()
}

/// `torch.nn.utils.clip_grad_norm_`.
pub(crate) fn clip_grad_norm(grads: &mut HostGrads, max_norm: f64) {
    let total: f64 = grads
        .iter()
        .flatten()
        .map(|g| g.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>())
        .sum::<f64>()
        .sqrt();
    let coef = (max_norm / (total + 1e-6)).min(1.0) as f32;
    if coef < 1.0 {
        for g in grads.iter_mut().flatten() {
            g.iter_mut().for_each(|v| *v *= coef);
        }
    }
}

impl Adam {
    pub fn new(store: &Store, decay: Decay) -> Self {
        Adam {
            decay,
            state: vec![Moments::default(); store.len()],
        }
    }

    pub fn step(&mut self, store: &mut Store, grads: &HostGrads, lr: f64) {
        for ((entry, st), grad) in store.entries.iter_mut().zip(&mut self.state).zip(grads) {
            let Some(grad) = grad else { continue };
            if st.m.is_empty() {
                st.m = vec![0.0; grad.len()];
                st.v = vec![0.0; grad.len()];
            }
            st.step += 1;
            let shrink = match self.decay {
                Decay::Decoupled(w) => (1.0 - lr * w) as f32,
                Decay::L2(_) => 1.0,
            };
            let l2 = match self.decay {
                Decay::L2(w) => w as f32,
                Decay::Decoupled(_) => 0.0,
            };
            let step_size = (lr / (1.0 - BETA1.powi(st.step))) as f32;
            let root = (1.0 - BETA2.powi(st.step)).sqrt() as f32;
            let (w1, b2, w2, eps) = (
                (1.0 - BETA1) as f32,
                BETA2 as f32,
                (1.0 - BETA2) as f32,
                EPS as f32,
            );
            let params = entry.data.iter_mut().zip(grad);
            for ((p, g), (m, v)) in params.zip(st.m.iter_mut().zip(&mut st.v)) {
                *p *= shrink;
                let g = g + l2 * *p;
                *m += w1 * (g - *m);
                *v = *v * b2 + w2 * g * g;
                *p -= step_size * *m / (v.sqrt() / root + eps);
            }
        }
    }
}

/// `CosineAnnealingLR(t_max, eta_min)` after `epoch` epochs.
pub(crate) fn cosine_lr(lr: f64, eta_min: f64, epoch: usize, t_max: usize) -> f64 {
    let x = std::f64::consts::PI * epoch as f64 / t_max.max(1) as f64;
    eta_min + (lr - eta_min) * 0.5 * (1.0 + x.cos())
}
