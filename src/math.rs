//! Pure-integer Q12/Q10 math, FNV-1a/Murmur3 hashing, SplitMix64, and Q7 trig LUT.
//!
//! Zero floating-point types/operations, zero `unsafe`, bit-exact with VALENCE v1.0.

/// Number of complex FHRR phasor channels (`64`).
pub const CHANNELS: usize = 64;

/// Fixed-point unity (`1.0 == 4096`) used across `CoreGeo` and FHRR wave energies.
pub const Q12: i32 = 4096;

/// Energy normalization constant for unit-amplitude 64-channel Q7 phasors: `127 * 127 * 64`.
pub const SCALE_UNIT: i128 = 127 * 127 * 64;

const LN2_Q20: u64 = 726_817;
/// Standard 64-bit FNV-1a offset basis.
pub const FNV_OFFSET_BASIS: u64 = 0xCBF2_9CE4_8422_2325;
pub(crate) const FNV_PRIME: u64 = 0x0100_0000_01B3;
const MURMUR_FIN: u64 = 0xFF51_AFD7_ED55_8CCD;

const QUADRANT_0: [i16; 65] = [
    127, 127, 127, 127, 126, 126, 126, 125, 125, 124, 123, 122, 122, 121, 120, 118, 117, 116, 115,
    113, 112, 111, 109, 107, 106, 104, 102, 100, 98, 96, 94, 92, 90, 88, 85, 83, 81, 78, 76, 73,
    71, 68, 65, 63, 60, 57, 54, 51, 49, 46, 43, 40, 37, 34, 31, 28, 25, 22, 19, 16, 12, 9, 6, 3, 0,
];

const fn build_cos_lut() -> [i16; 256] {
    let mut lut = [0i16; 256];
    let mut k = 0usize;
    while k < 256 {
        lut[k] = if k <= 64 {
            QUADRANT_0[k]
        } else if k <= 128 {
            -QUADRANT_0[128 - k]
        } else if k <= 192 {
            -QUADRANT_0[k - 128]
        } else {
            QUADRANT_0[256 - k]
        };
        k += 1;
    }
    lut
}

/// 256-entry Q7 cosine lookup table.
pub const COS_LUT: [i16; 256] = build_cos_lut();

#[inline]
pub const fn cos_u8(theta: u8) -> i32 {
    COS_LUT[theta as usize] as i32
}

#[inline]
pub const fn sin_u8(theta: u8) -> i32 {
    COS_LUT[theta.wrapping_sub(64) as usize] as i32
}

#[inline]
pub const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// `round(16384 * ln(1 + j / 256))` for `j in 0..=256`.
const LN_MANTISSA_Q14: [u16; 257] = [
    0, 64, 128, 191, 254, 317, 380, 442, 504, 566, 628, 689, 751, 812, 872, 933, 993, 1053, 1113,
    1173, 1232, 1292, 1351, 1410, 1468, 1527, 1585, 1643, 1701, 1758, 1816, 1873, 1930, 1987, 2043,
    2100, 2156, 2212, 2268, 2323, 2379, 2434, 2489, 2544, 2599, 2653, 2707, 2762, 2816, 2869, 2923,
    2976, 3030, 3083, 3136, 3189, 3241, 3294, 3346, 3398, 3450, 3502, 3553, 3605, 3656, 3707, 3758,
    3809, 3860, 3910, 3960, 4011, 4061, 4110, 4160, 4210, 4259, 4308, 4358, 4407, 4455, 4504, 4553,
    4601, 4649, 4697, 4745, 4793, 4841, 4888, 4936, 4983, 5030, 5077, 5124, 5171, 5218, 5264, 5310,
    5357, 5403, 5449, 5494, 5540, 5586, 5631, 5677, 5722, 5767, 5812, 5857, 5901, 5946, 5990, 6035,
    6079, 6123, 6167, 6211, 6255, 6298, 6342, 6385, 6428, 6472, 6515, 6558, 6600, 6643, 6686, 6728,
    6771, 6813, 6855, 6897, 6939, 6981, 7023, 7064, 7106, 7147, 7189, 7230, 7271, 7312, 7353, 7394,
    7434, 7475, 7515, 7556, 7596, 7636, 7677, 7717, 7756, 7796, 7836, 7876, 7915, 7955, 7994, 8033,
    8072, 8111, 8150, 8189, 8228, 8267, 8305, 8344, 8382, 8420, 8459, 8497, 8535, 8573, 8611, 8649,
    8686, 8724, 8761, 8799, 8836, 8874, 8911, 8948, 8985, 9022, 9059, 9095, 9132, 9169, 9205, 9242,
    9278, 9314, 9351, 9387, 9423, 9459, 9495, 9530, 9566, 9602, 9637, 9673, 9708, 9744, 9779, 9814,
    9849, 9884, 9919, 9954, 9989, 10024, 10058, 10093, 10128, 10162, 10196, 10231, 10265, 10299,
    10333, 10367, 10401, 10435, 10469, 10503, 10536, 10570, 10603, 10637, 10670, 10704, 10737,
    10770, 10803, 10836, 10869, 10902, 10935, 10968, 11001, 11033, 11066, 11099, 11131, 11163,
    11196, 11228, 11260, 11292, 11324, 11357,
];

/// `round(16384 * log2(1 + j / 256))` for `j in 0..=256`.
const LOG2_MANTISSA_Q14: [u16; 257] = [
    0, 92, 184, 275, 366, 457, 548, 638, 727, 817, 906, 994, 1083, 1171, 1259, 1346, 1433, 1520,
    1606, 1692, 1778, 1864, 1949, 2034, 2118, 2202, 2286, 2370, 2453, 2537, 2619, 2702, 2784, 2866,
    2948, 3029, 3110, 3191, 3271, 3352, 3432, 3511, 3591, 3670, 3749, 3828, 3906, 3984, 4062, 4140,
    4217, 4294, 4371, 4448, 4524, 4600, 4676, 4752, 4827, 4902, 4977, 5052, 5126, 5200, 5274, 5348,
    5422, 5495, 5568, 5641, 5714, 5786, 5858, 5930, 6002, 6073, 6145, 6216, 6287, 6357, 6428, 6498,
    6568, 6638, 6707, 6777, 6846, 6915, 6984, 7053, 7121, 7189, 7257, 7325, 7393, 7460, 7527, 7594,
    7661, 7728, 7794, 7861, 7927, 7993, 8059, 8124, 8189, 8255, 8320, 8385, 8449, 8514, 8578, 8642,
    8706, 8770, 8834, 8897, 8960, 9023, 9086, 9149, 9212, 9274, 9337, 9399, 9461, 9522, 9584, 9646,
    9707, 9768, 9829, 9890, 9950, 10011, 10071, 10132, 10192, 10252, 10311, 10371, 10430, 10490,
    10549, 10608, 10667, 10726, 10784, 10843, 10901, 10959, 11017, 11075, 11133, 11190, 11248,
    11305, 11362, 11419, 11476, 11533, 11589, 11646, 11702, 11758, 11814, 11870, 11926, 11982,
    12037, 12093, 12148, 12203, 12258, 12313, 12368, 12423, 12477, 12532, 12586, 12640, 12694,
    12748, 12802, 12855, 12909, 12962, 13016, 13069, 13122, 13175, 13228, 13280, 13333, 13385,
    13438, 13490, 13542, 13594, 13646, 13698, 13750, 13801, 13853, 13904, 13955, 14006, 14057,
    14108, 14159, 14209, 14260, 14311, 14361, 14411, 14461, 14511, 14561, 14611, 14661, 14710,
    14760, 14809, 14858, 14908, 14957, 15006, 15055, 15103, 15152, 15201, 15249, 15298, 15346,
    15394, 15442, 15490, 15538, 15586, 15634, 15681, 15729, 15776, 15823, 15871, 15918, 15965,
    16012, 16059, 16105, 16152, 16199, 16245, 16291, 16338, 16384,
];

#[inline]
const fn interp_mantissa_q22(v: u64, bit_pos: u32, table: &[u16; 257]) -> u64 {
    let frac = v - (1u64 << bit_pos);
    let scaled = if bit_pos >= 16 {
        frac >> (bit_pos - 16)
    } else {
        frac << (16 - bit_pos)
    };
    let idx = (scaled >> 8) as usize;
    let rem = scaled & 0xFF;
    let y0 = table[idx] as u64;
    let y1 = table[idx + 1] as u64;
    (y0 << 8) + (y1 - y0) * rem
}

/// Computes `round(4096 * ln(1 + x_q12 / 4096))` in pure integer arithmetic (`<= 1 LSB` error).
#[inline]
pub const fn log1p_q12(x_q12: u64) -> i32 {
    let v = x_q12.saturating_add(Q12 as u64);
    let bit_pos = 63 - v.leading_zeros();
    let exp = (bit_pos - 12) as u64;
    let mant_q22 = interp_mantissa_q22(v, bit_pos, &LN_MANTISSA_Q14);
    let sum_q22 = ((exp * LN2_Q20) << 2) + mant_q22;
    ((sum_q22 + (1 << 9)) >> 10) as i32
}

/// Computes `round(1024 * ln(1 + x_q12 / 4096))` directly from `Q22` without double rounding.
#[inline]
pub const fn log1p_q10(x_q12: u64) -> i32 {
    let v = x_q12.saturating_add(Q12 as u64);
    let bit_pos = 63 - v.leading_zeros();
    let exp = (bit_pos - 12) as u64;
    let mant_q22 = interp_mantissa_q22(v, bit_pos, &LN_MANTISSA_Q14);
    let sum_q22 = ((exp * LN2_Q20) << 2) + mant_q22;
    ((sum_q22 + (1 << 11)) >> 12) as i32
}

/// Computes `round(4096 * ln(1 + n))` for an integer count `n`.
#[inline]
pub const fn log1p_count_q12(n: u64) -> i32 {
    log1p_q12(n.saturating_mul(Q12 as u64))
}

/// Computes `round(1024 * ln(1 + n))` for an integer count `n` without double rounding.
#[inline]
pub const fn log1p_count_q10(n: u64) -> i32 {
    log1p_q10(n.saturating_mul(Q12 as u64))
}

/// Computes `round(4096 * log2(n))` for `n > 1`, returning `0` for `n <= 1`.
#[inline]
pub const fn log2_count_q12(n: u64) -> i32 {
    if n <= 1 {
        return 0;
    }
    let bit_pos = 63 - n.leading_zeros();
    let mant_q22 = interp_mantissa_q22(n, bit_pos, &LOG2_MANTISSA_Q14);
    let mant_q12 = (mant_q22 + (1 << 9)) >> 10;
    (((bit_pos as u64) << 12) + mant_q12) as i32
}

/// Exact integer Shannon entropy `H = log2(tot) - (1/tot) * sum(c * log2(c))` in `Q12`.
pub fn shannon_entropy_q12(counts: &[u32]) -> i32 {
    let mut tot: u64 = 0;
    for &c in counts {
        tot = tot.saturating_add(u64::from(c));
    }
    if tot <= 1 {
        return 0;
    }
    let log2_tot = u128::from(log2_count_q12(tot) as u64);
    let mut sum_c_log2: u128 = 0;
    for &c in counts {
        if c > 1 {
            let lg = u128::from(log2_count_q12(u64::from(c)) as u64);
            sum_c_log2 = sum_c_log2.saturating_add(u128::from(c) * lg);
        }
    }
    let tot_u128 = u128::from(tot);
    let avg_log2 = (sum_c_log2 + (tot_u128 >> 1)) / tot_u128;
    log2_tot.saturating_sub(avg_log2).min(i32::MAX as u128) as i32
}

#[inline]
pub(crate) const fn fnv64_byte(h: u64, byte: u8) -> u64 {
    (h ^ (byte as u64)).wrapping_mul(FNV_PRIME)
}

/// Feeds a byte slice into a running FNV-1a 64-bit state.
#[inline]
pub const fn fnv64_step(mut h: u64, bytes: &[u8]) -> u64 {
    let mut i = 0;
    while i < bytes.len() {
        h = fnv64_byte(h, bytes[i]);
        i += 1;
    }
    h
}

/// Applies the Murmur3 64-bit avalanche finalizer to an FNV-1a state.
#[inline]
pub const fn fnv64_finish(mut h: u64) -> u64 {
    h ^= h >> 33;
    h = h.wrapping_mul(MURMUR_FIN);
    h ^ (h >> 33)
}

/// FNV-1a 64-bit hash with Murmur3 avalanche finalizer.
#[inline]
pub const fn fnv64_mix(bytes: &[u8]) -> u64 {
    fnv64_finish(fnv64_step(FNV_OFFSET_BASIS, bytes))
}

/// FNV-1a 64-bit hash over `prefix || b':' || token` with Murmur3 finalizer.
#[inline]
pub const fn fnv64_pair(prefix: &[u8], token: &[u8]) -> u64 {
    let h = fnv64_step(FNV_OFFSET_BASIS, prefix);
    let h = fnv64_byte(h, b':');
    fnv64_finish(fnv64_step(h, token))
}
