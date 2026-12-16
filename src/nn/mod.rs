//! Parameters, their binding to an autodiff graph, and the layers of the
//! networks.
//!
//! Parameters live on the host as plain `f32` vectors with the names and shapes
//! of the Python package's `state_dict`. For a forward pass they are *bound*:
//! copied to the device, as leaves of the autodiff graph when they are trained.
//! Optimiser, gradient clipping and moving averages are loops over host
//! vectors, so a fitted detector is an ordinary `Send + Sync + Clone` value
//! that does not depend on a device.

pub(crate) mod layers;
pub(crate) mod optim;

use crate::rng::TorchRng;
use burn::tensor::{Device, Int, Tensor, TensorData};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::ops::Range;

/// The processor that everything is computed on.
///
/// The networks are small: a GPU takes several times as long for them, since it
/// spends its time on starting thousands of short computations.
pub(crate) fn cpu() -> Device {
    Device::flex()
}

/// What a stored tensor is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Role {
    /// Weight matrix of a linear layer (what T-JEPA's initialiser redraws).
    LinearWeight,
    /// Bias of a linear layer.
    LinearBias,
    /// Any other parameter.
    Param,
    /// State that no optimiser touches: running statistics, frozen tables.
    Buffer,
}

#[derive(Debug, Clone)]
pub(crate) struct Entry {
    pub name: String,
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
    pub role: Role,
    /// False for target networks and other parameters without a gradient.
    pub trainable: bool,
}

/// Index of a tensor in its [`Store`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Id(pub usize);

/// All tensors of a network, in the order in which they were created.
#[derive(Debug, Clone, Default)]
pub(crate) struct Store {
    pub entries: Vec<Entry>,
}

impl Store {
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn n_parameters(&self) -> usize {
        self.entries
            .iter()
            .filter(|e| e.role != Role::Buffer)
            .map(|e| e.data.len())
            .sum()
    }

    /// Exponential moving average `target <- m * target + (1 - m) * online`;
    /// buffers are copied.
    pub fn ema(&mut self, pair: &EmaPair, momentum: f64) {
        let (m, rest) = (momentum as f32, (1.0 - momentum) as f32);
        for i in pair.online.clone() {
            let (a, b) = self
                .entries
                .split_at_mut(pair.target_start + i - pair.online.start);
            let (online, target) = (&a[i], &mut b[0]);
            if online.role == Role::Buffer {
                target.data.copy_from_slice(&online.data);
            } else {
                for (t, o) in target.data.iter_mut().zip(&online.data) {
                    *t = *t * m + rest * o;
                }
            }
        }
    }

    /// Copy every tensor to `device`. Trainable ones for which `grad` is true
    /// become leaves of the graph.
    pub fn bind(&self, device: &Device, grad: impl Fn(usize) -> bool) -> Bound {
        let leaves = self
            .entries
            .iter()
            .enumerate()
            .map(|(i, e)| {
                let t =
                    Tensor::<1>::from_data(TensorData::new(e.data.clone(), [e.data.len()]), device);
                if e.trainable && e.role != Role::Buffer && grad(i) {
                    t.require_grad()
                } else {
                    t
                }
            })
            .collect();
        Bound {
            leaves,
            shapes: self.entries.iter().map(|e| e.shape.clone()).collect(),
            device: device.clone(),
        }
    }
}

/// A target network that follows an online network: both are runs of entries
/// with the same layout.
#[derive(Debug, Clone)]
pub(crate) struct EmaPair {
    pub online: Range<usize>,
    pub target_start: usize,
}

/// The tensors of a [`Store`] on a device.
#[derive(Debug)]
pub(crate) struct Bound {
    pub leaves: Vec<Tensor<1>>,
    shapes: Vec<Vec<usize>>,
    pub device: Device,
}

/// State of a training pass: the generator of dropout and the new values of
/// the running statistics.
#[derive(Debug)]
pub(crate) struct TrainState {
    pub dropout: RefCell<TorchRng>,
    running: RefCell<BTreeMap<usize, Vec<f32>>>,
}

impl TrainState {
    pub fn new(dropout: TorchRng) -> Self {
        TrainState {
            dropout: RefCell::new(dropout),
            running: RefCell::default(),
        }
    }

    /// Write the collected running statistics back.
    pub fn apply(&self, store: &mut Store) {
        for (i, v) in self.running.take() {
            store.entries[i].data = v;
        }
    }
}

/// What a layer needs for a forward pass.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Graph<'a> {
    bound: &'a Bound,
    /// Added to every id: a network evaluated with the offset of its copy is
    /// the copy.
    offset: usize,
    /// `None` outside training: no dropout, running statistics are used.
    pub train: Option<&'a TrainState>,
}

impl<'a> Graph<'a> {
    pub fn eval(bound: &'a Bound) -> Self {
        Graph {
            bound,
            offset: 0,
            train: None,
        }
    }

    pub fn training(bound: &'a Bound, state: &'a TrainState) -> Self {
        Graph {
            bound,
            offset: 0,
            train: Some(state),
        }
    }

    /// The same layers with the parameters of the copy made by
    /// [`Builder::frozen_copy`].
    pub fn copy(&self, copy: Copied) -> Self {
        Graph {
            offset: self.offset + copy.0,
            ..*self
        }
    }

    pub fn device(&self) -> &Device {
        &self.bound.device
    }

    /// Index of `id` in the store, with the offset of this graph.
    pub fn index(&self, id: Id) -> usize {
        id.0 + self.offset
    }

    pub fn get<const D: usize>(&self, id: Id) -> Tensor<D> {
        let i = self.index(id);
        let shape: [usize; D] = self.bound.shapes[i][..]
            .try_into()
            .expect("the rank of a stored tensor is fixed by its layer");
        self.bound.leaves[i].clone().reshape(shape)
    }

    /// Current value of a running statistic. A network that runs twice in one
    /// training step sees the value that the first pass left.
    pub fn running(&self, id: Id) -> Vec<f32> {
        let i = self.index(id);
        let updated = self.train.and_then(|t| t.running.borrow().get(&i).cloned());
        updated.unwrap_or_else(|| to_vec(self.bound.leaves[i].clone()))
    }

    /// Move a running statistic towards `new` by a share `rate`, in training.
    pub fn update_running(&self, id: Id, new: &[f32], rate: f32) {
        let Some(train) = self.train else { return };
        let mut value = self.running(id);
        for (v, n) in value.iter_mut().zip(new) {
            *v = *v * (1.0 - rate) + n * rate;
        }
        train.running.borrow_mut().insert(self.index(id), value);
    }

    pub fn tensor<const D: usize>(&self, data: Vec<f32>, shape: [usize; D]) -> Tensor<D> {
        Tensor::from_data(TensorData::new(data, shape), self.device())
    }

    pub fn ints(&self, data: Vec<i64>) -> Tensor<1, Int> {
        let n = data.len();
        Tensor::from_data(TensorData::new(data, [n]), self.device())
    }
}

/// Distance between a sub-network and its frozen copy.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Copied(usize);

impl Copied {
    pub fn pair(&self, online: Range<usize>) -> EmaPair {
        EmaPair {
            target_start: online.start + self.0,
            online,
        }
    }
}

/// Creates the tensors of a network, drawing their initial values in PyTorch's
/// order.
#[derive(Debug)]
pub(crate) struct Builder {
    pub store: Store,
    pub rng: TorchRng,
    scope: Vec<String>,
}

impl Builder {
    pub fn new(rng: TorchRng) -> Self {
        Builder {
            store: Store::default(),
            rng,
            scope: Vec::new(),
        }
    }

    /// Run `f` with `name` added to the prefix of all tensor names.
    pub fn scoped<T>(&mut self, name: &str, f: impl FnOnce(&mut Self) -> T) -> T {
        self.scope.push(name.to_string());
        let out = f(self);
        self.scope.pop();
        out
    }

    /// Run `f` and return the run of entries it created as well.
    pub fn tracked<T>(&mut self, f: impl FnOnce(&mut Self) -> T) -> (T, Range<usize>) {
        let start = self.store.len();
        let out = f(self);
        (out, start..self.store.len())
    }

    /// Run `f` for the random numbers it draws and forget its tensors: what
    /// happens in Python when a module is replaced after its creation.
    pub fn discard<T>(&mut self, f: impl FnOnce(&mut Self) -> T) {
        let n = self.store.len();
        f(self);
        self.store.entries.truncate(n);
    }

    fn full_name(&self, name: &str) -> String {
        let mut parts = self.scope.clone();
        parts.push(name.to_string());
        parts.join(".")
    }

    pub fn add(&mut self, name: &str, shape: &[usize], data: Vec<f32>, role: Role) -> Id {
        debug_assert_eq!(shape.iter().product::<usize>(), data.len());
        self.store.entries.push(Entry {
            name: self.full_name(name),
            shape: shape.to_vec(),
            data,
            role,
            trainable: role != Role::Buffer,
        });
        Id(self.store.len() - 1)
    }

    /// `nn.Parameter(torch.randn(shape) * scale)`.
    pub fn randn(&mut self, name: &str, shape: &[usize], scale: f32) -> Id {
        let data = self.rng.randn(shape.iter().product());
        let data = data.into_iter().map(|v| v * scale).collect();
        self.add(name, shape, data, Role::Param)
    }

    pub fn constant(&mut self, name: &str, shape: &[usize], value: f32) -> Id {
        self.add(
            name,
            shape,
            vec![value; shape.iter().product()],
            Role::Param,
        )
    }

    pub fn buffer(&mut self, name: &str, shape: &[usize], data: Vec<f32>) -> Id {
        self.add(name, shape, data, Role::Buffer)
    }

    /// Append a copy of `source` whose names start with the current prefix and
    /// `name` instead of `prefix`.
    fn copy_run(
        &mut self,
        source: Range<usize>,
        prefix: &str,
        name: &str,
        trainable: bool,
    ) -> Copied {
        let offset = self.store.len() - source.start;
        let from = self.full_name(prefix);
        let to = self.full_name(name);
        for i in source {
            let mut e = self.store.entries[i].clone();
            let rest = e
                .name
                .strip_prefix(&from)
                .expect("a copied run has one prefix")
                .to_string();
            e.name = format!("{to}{rest}");
            e.trainable = trainable && e.role != Role::Buffer;
            self.store.entries.push(e);
        }
        Copied(offset)
    }

    /// `copy.deepcopy(module)` with `requires_grad_(False)`: the target network
    /// of an EMA version.
    pub fn frozen_copy(&mut self, source: Range<usize>, prefix: &str, name: &str) -> Copied {
        self.copy_run(source, prefix, name, false)
    }

    /// A trained copy with the same initial values (how PyTorch repeats the
    /// layers of a Transformer).
    pub fn trained_copy(&mut self, source: Range<usize>, prefix: &str, name: &str) -> Copied {
        self.copy_run(source, prefix, name, true)
    }

    /// `module.apply(_init_weights)` of T-JEPA and TS-JEPA: every linear weight
    /// from a normal distribution of standard deviation 0.02, every bias zero.
    /// (The published initialiser truncates at 100 standard deviations.)
    pub fn redraw_linears(&mut self) {
        for e in &mut self.store.entries {
            match e.role {
                Role::LinearWeight => {
                    e.data = self.rng.randn(e.data.len());
                    e.data.iter_mut().for_each(|v| *v *= 0.02);
                }
                Role::LinearBias => e.data.fill(0.0),
                _ => {}
            }
        }
    }
}

/// Values of a tensor on the host.
pub(crate) fn to_vec<const D: usize>(t: Tensor<D>) -> Vec<f32> {
    t.into_data()
        .try_into_vec::<f32>()
        .expect("the networks compute in f32")
}

/// Value of a one-element tensor.
pub(crate) fn scalar(t: &Tensor<1>) -> f32 {
    to_vec(t.clone().detach())[0]
}
