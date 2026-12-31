use aixr_core::{Error, Result};

/// Explicit deterministic SplitMix64 PRNG. State is part of the checkpoint,
/// so dropout and minibatch ordering continue without relying on OS RNG.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SeededRng {
    state: u64,
}

impl SeededRng {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn from_state(state: u64) -> Self {
        Self { state }
    }

    pub fn state(&self) -> u64 {
        self.state
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform f64 in [0,1), using the high 53 random bits.
    pub fn uniform01(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0)
    }

    /// Unbiased index in [0,upper) by rejection sampling, avoiding modulo
    /// bias even when the upper bound is not a power of two.
    pub fn index(&mut self, upper: usize) -> Result<usize> {
        if upper == 0 {
            return Err(Error::InvalidArgument(
                "random index requires positive upper bound".into(),
            ));
        }
        let upper = u64::try_from(upper).map_err(|_| Error::Overflow)?;
        let threshold = upper.wrapping_neg() % upper;
        loop {
            let value = self.next_u64();
            if value >= threshold {
                return usize::try_from(value % upper).map_err(|_| Error::Overflow);
            }
        }
    }

    /// In-place Fisher–Yates shuffle. Empty/singleton slices do not consume RNG.
    pub fn shuffle<T>(&mut self, data: &mut [T]) -> Result<()> {
        for end in (1..data.len()).rev() {
            let other = self.index(end.checked_add(1).ok_or(Error::Overflow)?)?;
            data.swap(end, other);
        }
        Ok(())
    }
}
