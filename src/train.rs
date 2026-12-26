//! The training loop and the scoring passes, on patches or feature tokens.

use crate::config::{Progress, Result};
use crate::linalg::Singular;
use crate::masks::{sample_masks, MaskMode, MaskSet};
use crate::nn::optim::{clip_grad_norm, cosine_lr, host_gradients, Adam, Decay};
use crate::nn::{cpu, scalar, to_vec, Bound, Graph, Store, TrainState};
use crate::rng::{batches_per_epoch, BatchSampler, TorchRng};
use crate::variants::{Ema, Loss, Step, Version};
use burn::tensor::{Device, Tensor, TensorData};
use pyod_rs::OdError;
use rayon::prelude::*;

/// Rows of tokens: (n, n_tokens, token_dim).
#[derive(Debug, Clone)]
pub(crate) struct Tokens {
    pub values: Vec<f32>,
    pub n_tokens: usize,
    pub token_dim: usize,
}

impl Tokens {
    fn row_len(&self) -> usize {
        self.n_tokens * self.token_dim
    }

    pub fn len(&self) -> usize {
        self.values.len() / self.row_len()
    }

    fn tensor(&self, values: Vec<f32>, device: &Device) -> Tensor<3> {
        let n = values.len() / self.row_len();
        Tensor::from_data(
            TensorData::new(values, [n, self.n_tokens, self.token_dim]),
            device,
        )
    }

    pub fn select(&self, rows: &[usize], device: &Device) -> Tensor<3> {
        let l = self.row_len();
        let values = rows
            .iter()
            .flat_map(|&r| &self.values[r * l..(r + 1) * l])
            .copied();
        self.tensor(values.collect(), device)
    }
}

/// Settings of the optimiser and the loop.
#[derive(Debug, Clone)]
pub(crate) struct TrainOptions {
    pub epochs: usize,
    pub batch_size: usize,
    pub lr: f64,
    pub weight_decay: f64,
    pub grad_clip: Option<f64>,
    pub ema_momentum: f64,
    pub mask_mode: MaskMode,
    pub n_mask: usize,
}

/// Receives a report after every epoch.
pub(crate) type Reporter<'a> = &'a mut (dyn FnMut(&Progress) + Send + 'a);

/// The loss of one training step.
pub(crate) type LossFn<'a> = dyn FnMut(&Graph, Tensor<3>, &mut Step) -> Loss + 'a;

/// State of a training run.
pub(crate) struct Trainer<'a, 'r> {
    pub store: &'a mut Store,
    pub data: &'a Tokens,
    /// The generator of the run: batch order, masks, projections and noise.
    pub rng: TorchRng,
    pub options: TrainOptions,
    pub state: TrainState,
    pub report: Option<Reporter<'r>>,
}

/// Run a training on a few threads.
///
/// The matrices of a training step are small, and splitting them over many
/// threads costs more than it gives. The number of threads does not change the
/// result.
pub(crate) fn on_few_threads<T: Send>(train: impl FnOnce() -> T + Send) -> T {
    const THREADS: usize = 4;
    if rayon::current_num_threads() <= THREADS {
        return train();
    }
    match rayon::ThreadPoolBuilder::new().num_threads(THREADS).build() {
        Ok(pool) => pool.install(train),
        Err(_) => train(), // no threads to be had: go on with those there are
    }
}

pub(crate) fn diverged() -> OdError {
    OdError::Unsupported(
        "training diverged: the loss or the embeddings are not finite; \
         lower the learning rate or check the scale of the data"
            .into(),
    )
}

impl From<Singular> for Diverged {
    fn from(_: Singular) -> Self {
        Diverged
    }
}

/// A statistic of the fitted network could not be computed.
pub(crate) struct Diverged;

impl From<Diverged> for OdError {
    fn from(_: Diverged) -> Self {
        diverged()
    }
}

/// Forward, backward, clipping and one optimiser step. Returns the latent
/// prediction loss.
pub(crate) fn optimise(
    store: &mut Store,
    bound: &Bound,
    state: &TrainState,
    loss: Loss,
    optimiser: &mut Adam,
    lr: f64,
    clip: Option<f64>,
) -> Result<f64> {
    let pred = f64::from(scalar(&loss.pred));
    if !pred.is_finite() || !scalar(&loss.total).is_finite() {
        return Err(diverged());
    }
    let mut grads = loss.total.backward();
    let mut grads = host_gradients(bound, &mut grads);
    if let Some(max) = clip {
        clip_grad_norm(&mut grads, max);
    }
    optimiser.step(store, &grads, lr);
    state.apply(store);
    Ok(pred)
}

impl Trainer<'_, '_> {
    /// Whether the last, smaller batch of an epoch is left out.
    pub fn drop_last(&self) -> bool {
        self.data.len() >= self.options.batch_size
    }

    /// One training stage with its own optimiser and learning-rate schedule.
    ///
    /// `masked` stages get one mask per row; `trained` says which tensors get
    /// gradients.
    pub fn run(
        &mut self,
        stage: &'static str,
        epochs: usize,
        masked: bool,
        trained: &dyn Fn(usize) -> bool,
        ema: Option<&Ema>,
        loss: &mut LossFn,
    ) -> Result<()> {
        let o = self.options.clone();
        let n = self.data.len();
        let device = cpu().autodiff();
        let mut optimiser = Adam::new(self.store, Decay::Decoupled(o.weight_decay));
        let drop_last = self.drop_last();
        let total = (epochs * batches_per_epoch(n, o.batch_size, drop_last)).max(1);
        let mut done = 0;
        for epoch in 0..epochs {
            let lr = cosine_lr(o.lr, o.lr * 0.05, epoch, epochs);
            let mut batches = BatchSampler::new(&mut self.rng, n, o.batch_size, drop_last);
            let (mut sum, mut count) = (0.0, 0);
            while let Some(rows) = batches.next_batch(Some(&mut self.rng)) {
                let masks = masked.then(|| {
                    sample_masks(
                        rows.len(),
                        self.data.n_tokens,
                        o.n_mask,
                        o.mask_mode,
                        &mut self.rng,
                    )
                });
                let frac = (done as f64 / total as f64).min(1.0);
                let mut step = Step {
                    rng: &mut self.rng,
                    masks,
                    frac,
                    epoch,
                    epochs,
                };
                let bound = self.store.bind(&device, trained);
                let x = self.data.select(&rows, &device);
                let value = loss(&Graph::training(&bound, &self.state), x, &mut step);
                sum += optimise(
                    self.store,
                    &bound,
                    &self.state,
                    value,
                    &mut optimiser,
                    lr,
                    o.grad_clip,
                )?;
                if let Some(ema) = ema {
                    let m = ema.schedule.at(o.ema_momentum, ema.end, frac);
                    ema.pairs.iter().for_each(|p| self.store.ema(p, m));
                }
                done += 1;
                count += 1;
            }
            if let Some(report) = &mut self.report {
                report(&Progress {
                    stage,
                    epoch: epoch + 1,
                    epochs,
                    loss: sum / f64::from(count.max(1)),
                });
            }
        }
        Ok(())
    }

    /// Show every batch of one shuffled epoch to `f`, without training.
    pub fn visit(&mut self, f: &mut dyn FnMut(&Graph, Tensor<3>)) {
        let bound = self.store.bind(&cpu(), |_| false);
        let drop_last = self.drop_last();
        let mut batches = BatchSampler::new(
            &mut self.rng,
            self.data.len(),
            self.options.batch_size,
            drop_last,
        );
        while let Some(rows) = batches.next_batch(Some(&mut self.rng)) {
            f(&Graph::eval(&bound), self.data.select(&rows, &cpu()));
        }
    }

    /// Train a JEPA version from start to finish.
    pub fn train(&mut self, net: &dyn Version, eval_masks: &MaskSet) -> Result<()> {
        net.prepare(self)?;
        let ema = net.ema();
        let epochs = net.main_epochs(self.options.epochs);
        let masked = net.fixed_masks().is_none();
        self.run(
            "train",
            epochs,
            masked,
            &|_| true,
            ema.as_ref(),
            &mut |g, x, step| net.loss(g, x, step),
        )?;
        net.finish(self, eval_masks)
    }
}

/// Prediction errors and embeddings of all rows.
#[derive(Debug, Clone)]
pub(crate) struct Raw {
    /// (n, masks, hidden tokens) as one vector.
    pub errors: Vec<f32>,
    /// (n, n_tokens, dim) as one vector.
    pub embeddings: Vec<f32>,
    /// Width of an embedding.
    pub dim: usize,
}

/// Prediction errors and embeddings of a batch, see [`Version::errors`].
pub(crate) type ErrorFn<'a> =
    dyn Fn(&Graph, Tensor<3>, &MaskSet) -> (Tensor<3>, Tensor<3>) + Sync + 'a;

/// A network ready to score.
pub(crate) struct Scorer<'a> {
    pub bound: Bound,
    pub masks: &'a MaskSet,
    pub errors: &'a ErrorFn<'a>,
}

impl Scorer<'_> {
    /// Score `n` rows that `rows` makes a batch at a time, and hand the results
    /// of every batch to `sink` in order. Batches run in parallel;
    /// the result does not depend on the number of threads.
    pub fn run(
        &self,
        n: usize,
        batch: usize,
        rows: impl Fn(std::ops::Range<usize>) -> Tokens + Sync,
        mut sink: impl FnMut(std::ops::Range<usize>, Raw) -> Result<()>,
    ) -> Result<()> {
        let one = |start: usize| {
            let range = start..(start + batch).min(n);
            let t = rows(range.clone());
            let x = t.tensor(t.values.clone(), &self.bound.device);
            let (errors, embeddings) = (self.errors)(&Graph::eval(&self.bound), x, self.masks);
            let dim = embeddings.dims()[2];
            let raw = Raw {
                errors: to_vec(errors),
                embeddings: to_vec(embeddings),
                dim,
            };
            (range, raw)
        };
        let starts: Vec<usize> = (0..n).step_by(batch).collect();
        // a few batches per thread at a time, so that memory stays bounded
        for group in starts.chunks(4 * rayon::current_num_threads().max(1)) {
            let done: Vec<_> = group.par_iter().map(|&s| one(s)).collect();
            for (range, raw) in done {
                if raw
                    .errors
                    .iter()
                    .chain(&raw.embeddings)
                    .any(|v| !v.is_finite())
                {
                    return Err(diverged());
                }
                sink(range, raw)?;
            }
        }
        Ok(())
    }
}
