//! MADJEPA (arXiv:2611.25194), built for anomaly detection: I-JEPA, then a
//! student distilled from the target encoder, then a classifier of
//! pseudo-abnormal windows. The score is the weighted sum of the three parts.

use super::core::{JepaNet, Target, TokenEncoder};
use super::{take_tokens, Ema, Loss, Params, Spec, Step, Version};
use crate::config::{Result, Schedule};
use crate::masks::MaskSet;
use crate::nn::layers::{Activation, Mlp};
use crate::nn::{to_vec, Builder, Graph, Id};
use crate::regs::{mse, smooth_l1};
use crate::rng::TorchRng;
use crate::train::Trainer;
use burn::tensor::{activation, Tensor};

#[derive(Debug, Clone)]
pub(super) struct MadJepa {
    net: JepaNet,
    student: TokenEncoder,
    student_run: std::ops::Range<usize>,
    classifier: Mlp,
    classifier_run: std::ops::Range<usize>,
    /// Mean and standard deviation of the three parts on the training windows.
    stats: [Id; 2],
    weights: [f64; 3],
    patch_len: usize,
    params: Params,
}

impl MadJepa {
    pub fn new(s: &Spec, b: &mut Builder) -> Self {
        let net = JepaNet::new(s.into(), b, Target::Ema);
        let (student, student_run) =
            b.tracked(|b| TokenEncoder::new(b, "student", s, (s.n_layers / 2).max(1)));
        let (classifier, classifier_run) =
            b.tracked(|b| Mlp::new(b, "classifier", [s.d_model, 128, 1], Activation::Gelu));
        let w = s.params.list("weights");
        let sum = w.iter().sum::<f64>().max(1e-12);
        MadJepa {
            net,
            student,
            student_run,
            classifier,
            classifier_run,
            stats: [
                b.buffer("comp_mean", &[3], vec![0.0; 3]),
                b.buffer("comp_std", &[3], vec![1.0; 3]),
            ],
            weights: [w[0] / sum, w[1] / sum, w[2] / sum],
            patch_len: s.patch_len,
            params: s.params.clone(),
        }
    }

    /// Epochs of the three stages.
    fn stages(&self, epochs: usize) -> [usize; 3] {
        if epochs == 0 {
            return [0; 3];
        }
        let shares = self.params.list("stage_shares");
        let part = |s: f64| ((epochs as f64 * s).round_ties_even().max(1.0)) as usize;
        let (first, third) = (part(shares[0]), part(shares[2]));
        [first, epochs.saturating_sub(first + third).max(1), third]
    }

    fn embeddings(&self, g: &Graph, x: Tensor<3>) -> Tensor<3> {
        self.net.encode_target(g, self.net.embed(g, x)).detach()
    }

    /// Logits (N, 1) for mean-pooled embeddings.
    fn classify(&self, g: &Graph, h_all: Tensor<3>) -> Tensor<2> {
        self.classifier
            .forward2(g, h_all.mean_dim(1).squeeze_dim(1))
    }

    /// The three parts of the score, each (B, K, m), and the embeddings.
    fn components(&self, g: &Graph, x: Tensor<3>, masks: &MaskSet) -> ([Tensor<3>; 3], Tensor<3>) {
        let (err, h_all) = self.net.errors(g, x.clone(), masks);
        let [b, k, m] = err.dims();
        let kd = (self.student.forward(g, x, None) - h_all.clone())
            .square()
            .mean_dim(2);
        let t = kd.dims()[1];
        let kd = take_tokens(g, kd.reshape([b, t]), &masks.tgt);
        let cls = activation::sigmoid(self.classify(g, h_all.clone()));
        ([err, kd, cls.reshape([b, 1, 1]).expand([b, k, m])], h_all)
    }

    /// Windows in which random segments hold the values of another window of the
    /// batch, moved by a level shift.
    fn pseudo_anomalies(&self, x: &[f32], b: usize, rng: &mut TorchRng) -> Vec<f32> {
        let per_row = x.len() / b;
        let tokens = self.net.n_tokens();
        let len = tokens * self.patch_len;
        let c = per_row / len;
        let max = self.params.count("max_segments");
        let shift = self.params.list("shift");
        let (lo, hi) = (self.patch_len, (self.patch_len + 1).max(len / 4 + 1));
        let count: Vec<usize> = (0..b).map(|_| rng.randint(1, max + 1)).collect();
        let mut replaced = vec![false; b * len];
        for s in 0..max {
            let length: Vec<usize> = (0..b).map(|_| rng.randint(lo, hi)).collect();
            let u = rng.rand(b);
            for r in (0..b).filter(|&r| count[r] > s) {
                let room = (len + 1).saturating_sub(length[r]).max(1);
                let start = (u[r] * room as f32) as usize;
                let end = (start + length[r]).min(len);
                replaced[r * len + start..r * len + end].fill(true);
            }
        }
        let other = rng.randperm(b);
        let size = rng.rand(b);
        let sign = rng.rand(b);
        let mut out = x.to_vec();
        for r in 0..b {
            let level = shift[0] as f32 + (shift[1] - shift[0]) as f32 * size[r];
            let level = if sign[r] < 0.5 { -level } else { level };
            for t in (0..len).filter(|t| replaced[r * len + t]) {
                for j in 0..c {
                    out[r * per_row + t * c + j] = x[other[r] * per_row + t * c + j] + level;
                }
            }
        }
        out
    }
}

/// Binary cross-entropy of logits for rows that are 0 first and 1 after `zeros`.
fn two_class_loss(g: &Graph, logits: Tensor<2>, zeros: usize) -> Tensor<1> {
    let n = logits.dims()[0];
    let labels = (0..n).map(|i| if i < zeros { 0.0 } else { 1.0 }).collect();
    (activation::softplus(logits.clone(), 1.0) - logits * g.tensor(labels, [n, 1])).mean()
}

impl Version for MadJepa {
    fn loss(&self, g: &Graph, x: Tensor<3>, step: &mut Step) -> Loss {
        let out = self.net.forward(g, x, step.masks());
        Loss::only(smooth_l1(out.pred, out.target))
    }

    fn errors(&self, g: &Graph, x: Tensor<3>, masks: &MaskSet) -> (Tensor<3>, Tensor<3>) {
        let (parts, h_all) = self.components(g, x, masks);
        let [mean, std] = self.stats.map(|i| g.running(i));
        let parts = parts.into_iter().enumerate();
        let scaled = parts.map(|(i, p)| (p - mean[i]) * (self.weights[i] / f64::from(std[i])));
        let sum = scaled.reduce(|a, b| a + b).expect("there are three parts");
        (sum, h_all)
    }

    fn ema(&self) -> Option<Ema> {
        self.net.ema(Schedule::Linear)
    }

    fn main_epochs(&self, epochs: usize) -> usize {
        self.stages(epochs)[0]
    }

    fn finish(&self, t: &mut Trainer, eval_masks: &MaskSet) -> Result<()> {
        let [_, distill, classify] = self.stages(t.options.epochs);
        let run = self.student_run.clone();
        t.run(
            "distillation",
            distill,
            false,
            &|i| run.contains(&i),
            None,
            &mut |g, x, _| {
                let target = self.embeddings(g, x.clone());
                Loss::only(mse(self.student.forward(g, x, None), target))
            },
        )?;
        let run = self.classifier_run.clone();
        t.run(
            "classifier",
            classify,
            false,
            &|i| run.contains(&i),
            None,
            &mut |g, x, step| {
                let shape @ [b, _, _] = x.dims();
                let fake = self.pseudo_anomalies(&to_vec(x.clone()), b, step.rng);
                let both = Tensor::cat(vec![x, g.tensor(fake, shape)], 0);
                let logits = self.classify(g, self.embeddings(g, both));
                Loss::only(two_class_loss(g, logits, b))
            },
        )?;

        let (mut sum, mut squares, mut count) = ([0.0f64; 3], [0.0f64; 3], 0usize);
        t.visit(&mut |g, x| {
            let (parts, _) = self.components(g, x, eval_masks);
            for (i, p) in parts.into_iter().enumerate() {
                let values = to_vec(p);
                if i == 0 {
                    count += values.len();
                }
                for v in values {
                    sum[i] += f64::from(v);
                    squares[i] += f64::from(v) * f64::from(v);
                }
            }
        });
        let n = count.max(1) as f64;
        for i in 0..3 {
            let mean = sum[i] / n;
            let var = (squares[i] / n - mean * mean).max(0.0);
            t.store.entries[self.stats[0].0].data[i] = mean as f32;
            t.store.entries[self.stats[1].0].data[i] = (var.sqrt() as f32).max(1e-8);
        }
        Ok(())
    }
}
