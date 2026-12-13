//! Embedded frozen VALENCE v1.0 and v1.1 Polyglot weight blobs, lazy cached decoding, and zero-dep SHA-256 verification.

use std::sync::OnceLock;

use crate::ValenceProfile;
use crate::codec::{ValenceError, decode_model};
use crate::model::ValenceModel;

/// Frozen VALENCE v1.0 Small (51.6 KiB, MLP 184x32 ReLU2 + 512x6 ODT) binary blob.
pub const SMALL_WEIGHTS_BYTES: &[u8] =
    include_bytes!("../weights/valence_small_zv_fulldev9.valence1");

/// Frozen VALENCE v1.0 Nano (7.6 KiB, MLP 184x32 ReLU2, zero ODT) binary blob.
pub const NANO_WEIGHTS_BYTES: &[u8] =
    include_bytes!("../weights/valence_nano_7kb_fulldev9.valence1");

/// VALENCE v1.1 Polyglot Small (51.6 KiB, MLP 184x32 ReLU2 + 512x6 ODT, `FLAG_FEATSET_V11`) binary blob.
pub const SMALL_V11_WEIGHTS_BYTES: &[u8] =
    include_bytes!("../weights/valence_v11_polyglot_small.valence1");

/// VALENCE v1.1 Polyglot Nano (7.6 KiB, MLP 184x32 ReLU2, `FLAG_FEATSET_V11`) binary blob.
pub const NANO_V11_WEIGHTS_BYTES: &[u8] =
    include_bytes!("../weights/valence_v11_polyglot_nano.valence1");

/// Expected lowercase hex SHA-256 of [`SMALL_WEIGHTS_BYTES`].
pub const SMALL_WEIGHTS_SHA256: &str =
    "12282c4da2e75a29b43f193c82ed93b0d188cd775ea90e5894ff1272af38424e";

/// Expected lowercase hex SHA-256 of [`NANO_WEIGHTS_BYTES`].
pub const NANO_WEIGHTS_SHA256: &str =
    "caa302e6977ed28ee5bd32b121a38c83cefbba7f368c7e22516bca3bf4b1fd8f";

/// Expected lowercase hex SHA-256 of [`SMALL_V11_WEIGHTS_BYTES`].
pub const SMALL_V11_WEIGHTS_SHA256: &str =
    "d7b6cfd596fed1733915f43ae9076ae6d7be9e3e8b86384cb0651b521373ed71";

/// Expected lowercase hex SHA-256 of [`NANO_V11_WEIGHTS_SHA256`].
pub const NANO_V11_WEIGHTS_SHA256: &str =
    "7a1077314ef8e21c3395b359ca16bfb34dd3cb1636384ef0c188e2dae2917c4d";

static SMALL_MODEL: OnceLock<Result<ValenceModel, ValenceError>> = OnceLock::new();
static NANO_MODEL: OnceLock<Result<ValenceModel, ValenceError>> = OnceLock::new();
static SMALL_V11_MODEL: OnceLock<Result<ValenceModel, ValenceError>> = OnceLock::new();
static NANO_V11_MODEL: OnceLock<Result<ValenceModel, ValenceError>> = OnceLock::new();

/// Returns the raw embedded `.valence1` bytes for `profile`.
#[must_use]
pub const fn embedded_weight_bytes(profile: ValenceProfile) -> &'static [u8] {
    match profile {
        ValenceProfile::Small => SMALL_WEIGHTS_BYTES,
        ValenceProfile::Nano => NANO_WEIGHTS_BYTES,
        ValenceProfile::SmallV11 => SMALL_V11_WEIGHTS_BYTES,
        ValenceProfile::NanoV11 => NANO_V11_WEIGHTS_BYTES,
    }
}

/// Returns the expected lowercase hex SHA-256 digest for `profile`.
#[must_use]
pub const fn expected_weight_sha256(profile: ValenceProfile) -> &'static str {
    match profile {
        ValenceProfile::Small => SMALL_WEIGHTS_SHA256,
        ValenceProfile::Nano => NANO_WEIGHTS_SHA256,
        ValenceProfile::SmallV11 => SMALL_V11_WEIGHTS_SHA256,
        ValenceProfile::NanoV11 => NANO_V11_WEIGHTS_SHA256,
    }
}

/// Decodes and caches the embedded [`ValenceModel`] for `profile` without panicking.
pub fn embedded_model(profile: ValenceProfile) -> Result<&'static ValenceModel, ValenceError> {
    let slot = match profile {
        ValenceProfile::Small => &SMALL_MODEL,
        ValenceProfile::Nano => &NANO_MODEL,
        ValenceProfile::SmallV11 => &SMALL_V11_MODEL,
        ValenceProfile::NanoV11 => &NANO_V11_MODEL,
    };
    let res = slot.get_or_init(|| decode_model(embedded_weight_bytes(profile)));
    res.as_ref().map_err(Clone::clone)
}

const SHA256_K: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

fn sha256_compress(state: &mut [u32; 8], block: &[u8; 64]) {
    let mut w = [0u32; 64];
    for (i, &chunk) in block.as_chunks::<4>().0.iter().enumerate() {
        w[i] = u32::from_be_bytes(chunk);
    }
    for i in 16..64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16]
            .wrapping_add(s0)
            .wrapping_add(w[i - 7])
            .wrapping_add(s1);
    }
    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    for i in 0..64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ ((!e) & g);
        let t1 = h
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(SHA256_K[i])
            .wrapping_add(w[i]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let t2 = s0.wrapping_add(maj);
        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(t1);
        d = c;
        c = b;
        b = a;
        a = t1.wrapping_add(t2);
    }
    for (slot, delta) in state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
        *slot = slot.wrapping_add(delta);
    }
}

/// Pure-Rust zero-dependency FIPS 180-4 SHA-256 hex digest (for embedded weight integrity checks).
#[must_use]
pub fn sha256_hex(data: &[u8]) -> String {
    let mut state: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];
    let (blocks, rem) = data.as_chunks::<64>();
    for block in blocks {
        sha256_compress(&mut state, block);
    }
    let mut tail = [0u8; 64];
    tail[..rem.len()].copy_from_slice(rem);
    tail[rem.len()] = 0x80;
    if rem.len() >= 56 {
        sha256_compress(&mut state, &tail);
        tail = [0u8; 64];
    }
    let bit_len = (data.len() as u64).wrapping_mul(8);
    tail[56..64].copy_from_slice(&bit_len.to_be_bytes());
    sha256_compress(&mut state, &tail);

    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for word in state {
        for byte in word.to_be_bytes() {
            out.push(HEX[(byte >> 4) as usize] as char);
            out.push(HEX[(byte & 0x0f) as usize] as char);
        }
    }
    out
}
