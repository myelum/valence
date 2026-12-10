//! Unit-amplitude 64-channel FHRR wave accumulators and 16K deduplication bitset.

use crate::math::CHANNELS;

/// Seed XORed with the 14-bit codebook slot before 8 `splitmix64` phase draws.
pub const PHASOR_SEED: u64 = 0x5150_494E_4F52_0000;

/// Bitmask selecting one of `16_384` unit-amplitude codebook slots.
pub const CODEBOOK_MASK: u64 = 0x3FFF;

/// Stack-resident 16,384-bit (`2 KiB`) deduplication bitset for unit-amplitude waves.
#[derive(Clone, Debug)]
pub struct Bitset16K {
    words: [u64; 256],
}

impl Bitset16K {
    pub const fn new() -> Self {
        Self { words: [0u64; 256] }
    }

    pub fn clear(&mut self) {
        self.words.fill(0);
    }

    /// Marks `slot` present; returns `true` iff `slot` was not previously set.
    #[inline]
    pub fn insert(&mut self, slot: u16) -> bool {
        let idx = (slot as usize) & (CODEBOOK_MASK as usize);
        let word = idx >> 6;
        let bit = 1u64 << (idx & 63);
        let was_set = (self.words[word] & bit) != 0;
        self.words[word] |= bit;
        !was_set
    }
}

impl Default for Bitset16K {
    fn default() -> Self {
        Self::new()
    }
}

/// Per-file 64-channel complex wave with Q7 phasor coordinates accumulated in `i32`.
#[repr(align(32))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Wave64 {
    pub re: [i32; CHANNELS],
    pub im: [i32; CHANNELS],
}

impl Wave64 {
    pub const ZERO: Self = Self {
        re: [0; CHANNELS],
        im: [0; CHANNELS],
    };

    #[inline]
    pub fn norm2_i128(&self) -> i128 {
        self.dot_i128(self)
    }

    #[inline]
    pub fn dot_i128(&self, other: &Self) -> i128 {
        let mut acc: i128 = 0;
        for k in 0..CHANNELS {
            acc += i128::from(self.re[k]) * i128::from(other.re[k])
                + i128::from(self.im[k]) * i128::from(other.im[k]);
        }
        acc
    }
}

impl Default for Wave64 {
    fn default() -> Self {
        Self::ZERO
    }
}

/// Commit-level 64-channel complex wave accumulator in `i64`.
#[repr(align(32))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Wave64Sum {
    pub re: [i64; CHANNELS],
    pub im: [i64; CHANNELS],
}

impl Wave64Sum {
    pub const ZERO: Self = Self {
        re: [0; CHANNELS],
        im: [0; CHANNELS],
    };

    #[inline]
    pub fn add_wave(&mut self, w: &Wave64) {
        for k in 0..CHANNELS {
            self.re[k] += i64::from(w.re[k]);
            self.im[k] += i64::from(w.im[k]);
        }
    }

    #[inline]
    pub fn dot_i128(&self, other: &Self) -> i128 {
        let mut acc: i128 = 0;
        for k in 0..CHANNELS {
            acc += i128::from(self.re[k]) * i128::from(other.re[k])
                + i128::from(self.im[k]) * i128::from(other.im[k]);
        }
        acc
    }
}

impl Default for Wave64Sum {
    fn default() -> Self {
        Self::ZERO
    }
}
