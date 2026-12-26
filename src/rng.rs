//! The random streams of PyTorch and NumPy, reproduced bit for bit.
//!
//! Every random decision of the Python package (initial weights, mini-batch
//! order, masks, projection directions, dropout) comes from a PyTorch CPU
//! generator, and the sub-sampling of training windows from a NumPy
//! `RandomState`. Both are a Mersenne Twister (MT19937) that differ in how they
//! turn its 32-bit outputs into numbers. Drawing the same numbers here is what
//! makes a detector of this crate return the scores of its Python counterpart
//! for the same `random_state`.
//!
//! None of this is meant for cryptography.

use std::f64::consts::PI;

const N: usize = 624;
const M: usize = 397;

/// The MT19937 generator with the seeding of Knuth that PyTorch and NumPy's
/// legacy `RandomState` share.
#[derive(Debug, Clone)]
struct Mt19937 {
    state: [u32; N],
    /// The outputs that belong to `state`.
    output: [u32; N],
    index: usize,
}

impl Mt19937 {
    fn new(seed: u32) -> Self {
        let mut state = [0u32; N];
        state[0] = seed;
        for i in 1..N {
            let prev = state[i - 1];
            state[i] = 1_812_433_253u32
                .wrapping_mul(prev ^ (prev >> 30))
                .wrapping_add(i as u32);
        }
        Mt19937 {
            state,
            output: [0; N],
            index: N,
        }
    }

    fn refill(&mut self) {
        // split where the indices wrap around, which lets the compiler
        // vectorise the loops
        let twist = |a: u32, b: u32, c: u32| {
            let y = (a & 0x8000_0000) | (b & 0x7fff_ffff);
            c ^ (y >> 1) ^ ((y & 1).wrapping_neg() & 0x9908_b0df)
        };
        let s = &mut self.state;
        for i in 0..N - M {
            s[i] = twist(s[i], s[i + 1], s[i + M]);
        }
        for i in N - M..N - 1 {
            s[i] = twist(s[i], s[i + 1], s[i + M - N]);
        }
        s[N - 1] = twist(s[N - 1], s[0], s[M - 1]);
        for (out, s) in self.output.iter_mut().zip(&self.state) {
            let mut y = *s;
            y ^= y >> 11;
            y ^= (y << 7) & 0x9d2c_5680;
            y ^= (y << 15) & 0xefc6_0000;
            *out = y ^ (y >> 18);
        }
        self.index = 0;
    }

    #[inline]
    fn next_u32(&mut self) -> u32 {
        if self.index >= N {
            self.refill();
        }
        self.index += 1;
        self.output[self.index - 1]
    }
}

/// A `torch.Generator` on the CPU.
#[derive(Debug, Clone)]
pub struct TorchRng {
    mt: Mt19937,
    /// Second value of the last Box-Muller pair of the scalar normal sampler.
    cached_normal: Option<f64>,
}

impl TorchRng {
    /// `torch.Generator().manual_seed(seed)`.
    pub fn new(seed: u64) -> Self {
        TorchRng {
            mt: Mt19937::new((seed & 0xffff_ffff) as u32),
            cached_normal: None,
        }
    }

    fn u32(&mut self) -> u32 {
        self.mt.next_u32()
    }

    fn u64(&mut self) -> u64 {
        let hi = u64::from(self.u32());
        let lo = u64::from(self.u32());
        (hi << 32) | lo
    }

    /// One draw of `torch.rand` (24 random bits).
    pub fn uniform(&mut self) -> f32 {
        (self.u32() & 0x00ff_ffff) as f32 * (1.0 / 16_777_216.0)
    }

    /// One double-precision uniform draw (53 random bits).
    fn uniform_f64(&mut self) -> f64 {
        (self.u64() & ((1u64 << 53) - 1)) as f64 * (1.0 / 9_007_199_254_740_992.0)
    }

    /// `torch.rand(n)`.
    pub fn rand(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.uniform()).collect()
    }

    /// `tensor.uniform_(lo, hi)` on `n` elements.
    pub fn uniform_range(&mut self, n: usize, lo: f64, hi: f64) -> Vec<f32> {
        let (lo, hi) = (lo as f32, hi as f32);
        (0..n).map(|_| self.uniform() * (hi - lo) + lo).collect()
    }

    /// `torch.randn(n)`.
    ///
    /// Sixteen values or more are made in blocks of sixteen from 32-bit
    /// uniforms, fewer one at a time from 64-bit uniforms, as PyTorch does.
    pub fn randn(&mut self, n: usize) -> Vec<f32> {
        if n < 16 {
            return (0..n).map(|_| self.normal_f64() as f32).collect();
        }
        let mut data = self.rand(n);
        let mut start = 0;
        while start + 16 <= n {
            box_muller_block(&mut data[start..start + 16]);
            start += 16;
        }
        if !n.is_multiple_of(16) {
            let tail = &mut data[n - 16..];
            for v in tail.iter_mut() {
                *v = self.uniform();
            }
            box_muller_block(tail);
        }
        data
    }

    /// `torch.randn(n, dtype=torch.float64)`.
    pub fn randn_f64(&mut self, n: usize) -> Vec<f64> {
        if n < 16 {
            return (0..n).map(|_| self.normal_f64()).collect();
        }
        let mut data: Vec<f64> = (0..n).map(|_| self.uniform_f64()).collect();
        let mut start = 0;
        while start + 16 <= n {
            box_muller_block_f64(&mut data[start..start + 16]);
            start += 16;
        }
        if !n.is_multiple_of(16) {
            let tail = &mut data[n - 16..];
            for v in tail.iter_mut() {
                *v = self.uniform_f64();
            }
            box_muller_block_f64(tail);
        }
        data
    }

    fn normal_f64(&mut self) -> f64 {
        if let Some(v) = self.cached_normal.take() {
            return v;
        }
        let u1 = self.uniform_f64();
        let u2 = self.uniform_f64();
        let r = (-2.0 * (-u2).ln_1p()).sqrt();
        let theta = 2.0 * PI * u1;
        self.cached_normal = Some(r * theta.sin());
        r * theta.cos()
    }

    /// One draw of `torch.randint(low, high, ...)`, the upper end excluded.
    pub fn randint(&mut self, low: usize, high: usize) -> usize {
        debug_assert!(high > low);
        low + (u64::from(self.u32()) % (high - low) as u64) as usize
    }

    /// `torch.randperm(n)`.
    pub fn randperm(&mut self, n: usize) -> Vec<usize> {
        let mut r: Vec<usize> = (0..n).collect();
        for i in 0..n.saturating_sub(1) {
            let z = (u64::from(self.u32()) % (n - i) as u64) as usize;
            r.swap(i, i + z);
        }
        r
    }

    /// `n` values that are `kept` with probability `p` and zero otherwise, from
    /// the draws of `tensor.bernoulli_(p)`.
    pub fn bernoulli(&mut self, n: usize, p: f64, kept: f32) -> Vec<f32> {
        (0..n)
            .map(|_| if self.uniform_f64() < p { kept } else { 0.0 })
            .collect()
    }

    /// `torch.empty((), dtype=torch.int64).random_()`: what a `DataLoader`
    /// draws to seed its sampler and its workers.
    pub fn random_i64(&mut self) -> u64 {
        self.u64() & (i64::MAX as u64)
    }
}

/// Box-Muller on sixteen uniforms: the first eight give the radii, the last
/// eight the angles (PyTorch's `normal_fill_16`).
fn box_muller_block(data: &mut [f32]) {
    for j in 0..8 {
        let u1 = 1.0 - data[j];
        let u2 = data[j + 8];
        let radius = (-2.0 * u1.ln()).sqrt();
        let theta = (2.0 * PI * f64::from(u2)) as f32;
        data[j] = radius * theta.cos();
        data[j + 8] = radius * theta.sin();
    }
}

fn box_muller_block_f64(data: &mut [f64]) {
    for j in 0..8 {
        let u1 = 1.0 - data[j];
        let u2 = data[j + 8];
        let radius = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * PI * u2;
        data[j] = radius * theta.cos();
        data[j + 8] = radius * theta.sin();
    }
}

/// A NumPy `RandomState`.
#[derive(Debug, Clone)]
pub struct NumpyRng {
    mt: Mt19937,
}

impl NumpyRng {
    /// `numpy.random.RandomState(seed)`.
    pub fn new(seed: u32) -> Self {
        NumpyRng {
            mt: Mt19937::new(seed),
        }
    }

    /// Uniform integer in `[0, max]` by masked rejection.
    fn interval(&mut self, max: u32) -> u32 {
        if max == 0 {
            return 0;
        }
        let mask = u32::MAX >> max.leading_zeros();
        loop {
            let v = self.mt.next_u32() & mask;
            if v <= max {
                return v;
            }
        }
    }

    /// `permutation(n)`.
    pub fn permutation(&mut self, n: usize) -> Vec<usize> {
        let mut r: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            let j = self.interval(i as u32) as usize;
            r.swap(i, j);
        }
        r
    }
}

/// The order in which a shuffling PyTorch `DataLoader` visits `n` rows in one
/// epoch, together with the draws it takes from its generator on the way.
#[derive(Debug)]
pub struct BatchSampler {
    order: Vec<usize>,
    position: usize,
    batch_size: usize,
    drop_last: bool,
    exhausted: bool,
}

impl BatchSampler {
    /// Start an epoch. The generator gives the seed of the (unused) workers
    /// first and the permutation second.
    pub fn new(rng: &mut TorchRng, n: usize, batch_size: usize, drop_last: bool) -> Self {
        let _worker_seed = rng.random_i64();
        BatchSampler {
            order: rng.randperm(n),
            position: 0,
            batch_size: batch_size.max(1),
            drop_last,
            exhausted: false,
        }
    }

    /// Start an epoch of a loader without a generator of its own: the sampler
    /// is then seeded from the global generator.
    pub fn from_global(rng: &mut TorchRng, n: usize, batch_size: usize, drop_last: bool) -> Self {
        let _worker_seed = rng.random_i64();
        let mut own = TorchRng::new(rng.random_i64());
        BatchSampler {
            order: own.randperm(n),
            position: 0,
            batch_size: batch_size.max(1),
            drop_last,
            exhausted: false,
        }
    }

    /// The next batch of row indices. `rng` is the generator of the loader; the
    /// sampler draws a second, unused permutation from it when it runs out.
    pub fn next_batch(&mut self, rng: Option<&mut TorchRng>) -> Option<Vec<usize>> {
        let n = self.order.len();
        let end = (self.position + self.batch_size).min(n);
        let batch = self.order[self.position..end].to_vec();
        self.position = end;
        if batch.len() < self.batch_size && !self.exhausted {
            self.exhausted = true;
            if let Some(rng) = rng {
                rng.randperm(n);
            }
        }
        if batch.is_empty() || (self.drop_last && batch.len() < self.batch_size) {
            return None;
        }
        Some(batch)
    }
}

/// Number of batches of one epoch.
pub fn batches_per_epoch(n: usize, batch_size: usize, drop_last: bool) -> usize {
    let bs = batch_size.max(1);
    if drop_last {
        n / bs
    } else {
        n.div_ceil(bs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Reference values: PyTorch 2.15.0 and NumPy 2.5.5.

    #[test]
    fn torch_streams() {
        let mut g = TorchRng::new(42);
        assert_eq!(
            g.rand(5),
            [0.88226926, 0.91500396, 0.38286376, 0.95930564, 0.3904482]
        );
        assert_eq!(
            g.randn(5),
            [0.32575187, -0.86762816, 1.5231339, 0.66466486, -1.0324477]
        );
        // the cached half of the last pair is used first
        assert_eq!(g.randn(3), [-0.2770332, -0.16713426, -0.10789635]);
        let block = g.randn(40);
        let expected = [1.0783176, 0.8008005, 1.6806206, 0.3558598];
        for (a, b) in block.iter().zip(expected) {
            assert!((a - b).abs() < 1e-6, "{a} {b}");
        }
        assert!((block[35] - -0.17219082).abs() < 1e-6);
        assert_eq!(g.randperm(10), [7, 9, 5, 3, 2, 6, 1, 8, 0, 4]);
        let ints: Vec<usize> = (0..6).map(|_| g.randint(3, 17)).collect();
        assert_eq!(ints, [16, 15, 14, 8, 8, 14]);
        assert_eq!(g.random_i64(), 5_750_054_393_249_989_629);
        g.uniform_range(4, -0.3, 0.3);
        assert_eq!(
            g.randperm(1000)[..8],
            [861, 189, 630, 966, 301, 210, 67, 175]
        );
        assert_eq!(g.rand(2), [0.90993816, 0.71350795]);
    }

    #[test]
    fn torch_bernoulli() {
        let kept = TorchRng::new(1).bernoulli(12, 0.7, 1.0);
        assert_eq!(kept.iter().position(|k| *k == 0.0), Some(7));
        assert_eq!(kept.iter().sum::<f32>(), 11.0);
    }

    #[test]
    fn numpy_permutation() {
        assert_eq!(
            NumpyRng::new(42).permutation(5321)[..10],
            [1878, 5035, 3753, 4724, 555, 5095, 530, 4144, 333, 4256]
        );
    }

    #[test]
    fn sampler_covers_every_row_once() {
        for (n, drop_last) in [(10, false), (10, true), (12, false), (12, true)] {
            let mut g = TorchRng::new(0);
            let mut s = BatchSampler::new(&mut g, n, 4, drop_last);
            let mut seen = Vec::new();
            let mut batches = 0;
            while let Some(b) = s.next_batch(Some(&mut g)) {
                seen.extend(b);
                batches += 1;
            }
            assert_eq!(batches, batches_per_epoch(n, 4, drop_last));
            seen.sort_unstable();
            seen.dedup();
            assert_eq!(seen.len(), if drop_last { n / 4 * 4 } else { n });
        }
    }
}
