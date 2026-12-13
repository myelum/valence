// VALENCE v1.0 Native CUDA sm_89 (Ada Lovelace / L4) Pure-Integer Inference Kernel
// Bit-exact by construction with Rust `src/valence/inference.rs` & `src/valence/codec.rs`.
// Uses __dp4a exact full-range i16xi8 splits + branchless depth-D ODT + 256-entry u16 LUT.
// Build: nvcc -O3 -arch=sm_89 -std=c++17 cuda/valence_sm89.cu -o valence_sm89

#include <cuda_runtime.h>
#include <algorithm>
#include <cerrno>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <limits.h>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#if defined(__BYTE_ORDER__) && (__BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__)
#error "valence_sm89 requires a little-endian host (VALENCE1 and ScoreRecord are little-endian)"
#endif

static constexpr int MAX_FEATURES = 1024;
static constexpr int MAX_MLP_LAYERS = 4;
static constexpr int MAX_MLP_HIDDEN = 512;
static constexpr int MAX_ODT_TREES = 8192;
static constexpr int MAX_ODT_DEPTH = 8;
static constexpr size_t MAX_MODEL_BYTES = 64ULL * 1024ULL * 1024ULL;
static constexpr size_t MAX_MATRIX_BYTES = 256ULL * 1024ULL * 1024ULL;
static constexpr int MAX_BATCH_ROWS = 2097152;

#define CUDA_CHECK(call)                                                                     \
    do {                                                                                     \
        cudaError_t err__ = (call);                                                          \
        if (err__ != cudaSuccess) {                                                          \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,               \
                         cudaGetErrorString(err__));                                         \
            std::exit(1);                                                                    \
        }                                                                                    \
    } while (0)

struct FusionQ16 {
    int32_t bias_q16, mlp_mu_q16, mlp_w_q16, odt_mu_q16, odt_w_q16, voc_mu_q16, voc_w_q16;
};

struct CalibLut256 {
    int32_t lo_q16, span_q16;
    uint16_t lut_u16[256];
};

struct MlpLayerHost {
    uint16_t in_dim, out_dim;
    uint8_t act_mode, req_shift;
    int32_t req_mul;
    std::vector<int32_t> w4_padded; // out_dim * ((in_dim + 3) / 4)
    std::vector<int32_t> b_i32;
};

struct ValenceHostModel {
    uint32_t flags = 0;
    uint16_t n_features = 0;
    FusionQ16 fusion{};
    CalibLut256 calib{};
    bool has_mlp = false, has_odt = false;
    // MLP
    uint8_t mlp_out_shift = 0;
    int32_t mlp_out_mul = 0, mlp_out_b = 0;
    std::vector<int16_t> mu_q10;
    std::vector<int32_t> inv_sd_q16;
    std::vector<MlpLayerHost> layers;
    std::vector<int32_t> out_w4_padded;
    // ODT
    uint16_t odt_trees = 0;
    uint8_t odt_depth = 0, odt_scale_shift = 0;
    int32_t odt_base_q16 = 0, odt_scale_mul = 0;
    std::vector<uint16_t> odt_fcols;
    std::vector<int16_t> odt_thr_q10;
    std::vector<int8_t> odt_leaves_i8;
};

struct __attribute__((packed)) ScoreRecord {
    int32_t mlp_raw_i32;
    int32_t mlp_q16;
    int32_t odt_raw_i32;
    int32_t odt_q16;
    int32_t total_q16;
    uint16_t prob_u16;
    uint8_t buggy;
    uint8_t pad;
};
static_assert(sizeof(ScoreRecord) == 24, "ScoreRecord must be 24 bytes");

struct DevLayerMeta {
    int in_dim, out_dim, n_words, act_mode, req_shift, req_mul;
    const int32_t* w4;
    const int32_t* b_i32;
};

struct DevModel {
    int n_features;
    int has_mlp, has_odt, calib_mode;
    FusionQ16 fusion;
    CalibLut256 calib;
    const int16_t* mu_q10;
    const int32_t* inv_sd_q16;
    int n_layers;
    DevLayerMeta layers[MAX_MLP_LAYERS];
    int out_words, out_shift, out_mul, out_b;
    const int32_t* out_w4;
    int odt_trees, odt_depth, odt_scale_shift, odt_base_q16, odt_scale_mul;
    const uint16_t* odt_fcols;
    const int16_t* odt_thr_q10;
    const int8_t* odt_leaves_i8;
};

struct ByteReader {
    const uint8_t* p;
    size_t n, pos = 0;
    void need(size_t k) const {
        if (k > n || pos > n - k) {
            std::fprintf(stderr, "error: truncated VALENCE1 model (need %zu, rem %zu)\n", k, n - pos);
            std::exit(2);
        }
    }
    template <typename T>
    T read_le() {
        need(sizeof(T));
        T v{};
        std::memcpy(&v, p + pos, sizeof(T));
        pos += sizeof(T);
        return v;
    }
    void read_bytes(void* dst, size_t k) {
        need(k);
        std::memcpy(dst, p + pos, k);
        pos += k;
    }
};

static int parse_positive_int(const char* s, const char* name, int max_val) {
    if (!s || *s == '\0') {
        std::fprintf(stderr, "error: empty %s\n", name);
        std::exit(2);
    }
    errno = 0;
    char* end = nullptr;
    long long v = std::strtoll(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0' || v < 1 || v > max_val) {
        std::fprintf(stderr, "error: invalid %s '%s' (must be 1..%d)\n", name, s, max_val);
        std::exit(2);
    }
    return static_cast<int>(v);
}

static std::vector<int32_t> pack_i8_rows_to_i32(const std::vector<int8_t>& w, int rows, int cols) {
    int nw = (cols + 3) / 4;
    std::vector<int32_t> out((size_t)rows * (size_t)nw, 0);
    for (int r = 0; r < rows; ++r) {
        for (int g = 0; g < nw; ++g) {
            uint32_t pk = 0;
            for (int m = 0; m < 4; ++m) {
                int c = g * 4 + m;
                uint8_t b = (c < cols) ? static_cast<uint8_t>(w[(size_t)r * cols + c]) : 0u;
                pk |= (uint32_t(b) << (8 * m));
            }
            out[(size_t)r * nw + g] = static_cast<int32_t>(pk);
        }
    }
    return out;
}

static std::vector<uint8_t> read_file_exact_bounded(const std::string& path, size_t max_bytes) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        std::fprintf(stderr, "error: cannot open %s\n", path.c_str());
        std::exit(2);
    }
    std::streampos pos = f.tellg();
    if (pos < 0) {
        std::fprintf(stderr, "error: cannot determine size of %s\n", path.c_str());
        std::exit(2);
    }
    size_t sz = static_cast<size_t>(pos);
    if (sz > max_bytes) {
        std::fprintf(stderr, "error: %s size %zu exceeds limit %zu\n", path.c_str(), sz, max_bytes);
        std::exit(2);
    }
    f.seekg(0);
    std::vector<uint8_t> buf(sz);
    if (sz > 0) {
        f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(sz));
        if (!f || static_cast<size_t>(f.gcount()) != sz) {
            std::fprintf(stderr, "error: short read on %s (got %lld of %zu)\n",
                         path.c_str(), (long long)f.gcount(), sz);
            std::exit(2);
        }
    }
    return buf;
}

static ValenceHostModel load_valence1(const std::string& path) {
    std::vector<uint8_t> buf = read_file_exact_bounded(path, MAX_MODEL_BYTES);
    ByteReader r{buf.data(), buf.size(), 0};
    char magic[8];
    r.read_bytes(magic, 8);
    if (std::memcmp(magic, "VALENCE1", 8) != 0) {
        std::fprintf(stderr, "error: invalid VALENCE1 magic\n");
        std::exit(2);
    }
    uint32_t ver = r.read_le<uint32_t>();
    if (ver != 1) {
        std::fprintf(stderr, "error: unsupported VALENCE1 version %u\n", ver);
        std::exit(2);
    }
    ValenceHostModel m;
    m.flags = r.read_le<uint32_t>();
    if ((m.flags & ~15u) != 0) {
        std::fprintf(stderr, "error: unknown VALENCE1 flags 0x%x\n", m.flags);
        std::exit(2);
    }
    if ((m.flags & 4u) != 0) {
        std::fprintf(stderr, "error: valence_sm89 batch-i16 does not support vocabulary models (flags & 0x4)\n");
        std::exit(2);
    }
    m.n_features = r.read_le<uint16_t>();
    uint16_t reserved = r.read_le<uint16_t>();
    if (m.n_features == 0 || m.n_features > MAX_FEATURES || reserved != 0) {
        std::fprintf(stderr, "error: invalid VALENCE1 header dims/reserved\n");
        std::exit(2);
    }
    m.fusion.bias_q16 = r.read_le<int32_t>();
    m.fusion.mlp_mu_q16 = r.read_le<int32_t>();
    m.fusion.mlp_w_q16 = r.read_le<int32_t>();
    m.fusion.odt_mu_q16 = r.read_le<int32_t>();
    m.fusion.odt_w_q16 = r.read_le<int32_t>();
    m.fusion.voc_mu_q16 = r.read_le<int32_t>();
    m.fusion.voc_w_q16 = r.read_le<int32_t>();
    m.calib.lo_q16 = r.read_le<int32_t>();
    m.calib.span_q16 = r.read_le<int32_t>();
    if (m.calib.span_q16 <= 0) {
        std::fprintf(stderr, "error: invalid calib span_q16\n");
        std::exit(2);
    }
    for (int i = 0; i < 256; ++i) m.calib.lut_u16[i] = r.read_le<uint16_t>();
    for (int i = 1; i < 256; ++i) {
        if (m.calib.lut_u16[i - 1] > m.calib.lut_u16[i]) {
            std::fprintf(stderr, "error: non-monotone calib lut at %d (%u > %u)\n",
                         i, unsigned(m.calib.lut_u16[i - 1]), unsigned(m.calib.lut_u16[i]));
            std::exit(2);
        }
    }
    m.has_mlp = (m.flags & 1u) != 0;
    m.has_odt = (m.flags & 2u) != 0;
    if (m.has_mlp) {
        uint16_t in_dim = r.read_le<uint16_t>();
        uint8_t n_layers = r.read_le<uint8_t>();
        m.mlp_out_shift = r.read_le<uint8_t>();
        m.mlp_out_mul = r.read_le<int32_t>();
        m.mlp_out_b = r.read_le<int32_t>();
        if (in_dim != m.n_features || n_layers == 0 || n_layers > MAX_MLP_LAYERS || m.mlp_out_shift > 31) {
            std::fprintf(stderr, "error: invalid MLP header\n");
            std::exit(2);
        }
        m.mu_q10.resize(in_dim);
        m.inv_sd_q16.resize(in_dim);
        for (int i = 0; i < in_dim; ++i) m.mu_q10[i] = r.read_le<int16_t>();
        for (int i = 0; i < in_dim; ++i) m.inv_sd_q16[i] = r.read_le<int32_t>();
        uint16_t prev = in_dim;
        for (int li = 0; li < n_layers; ++li) {
            MlpLayerHost ly;
            ly.in_dim = r.read_le<uint16_t>();
            ly.out_dim = r.read_le<uint16_t>();
            ly.act_mode = r.read_le<uint8_t>();
            ly.req_shift = r.read_le<uint8_t>();
            ly.req_mul = r.read_le<int32_t>();
            if (ly.in_dim != prev || ly.out_dim == 0 || ly.out_dim > MAX_MLP_HIDDEN ||
                ly.act_mode > 1 || ly.req_shift > 31) {
                std::fprintf(stderr, "error: invalid MLP layer dims\n");
                std::exit(2);
            }
            std::vector<int8_t> w_raw((size_t)ly.in_dim * ly.out_dim);
            r.read_bytes(w_raw.data(), w_raw.size());
            ly.w4_padded = pack_i8_rows_to_i32(w_raw, ly.out_dim, ly.in_dim);
            ly.b_i32.resize(ly.out_dim);
            for (int j = 0; j < ly.out_dim; ++j) ly.b_i32[j] = r.read_le<int32_t>();
            prev = ly.out_dim;
            m.layers.push_back(std::move(ly));
        }
        std::vector<int8_t> ow(prev);
        r.read_bytes(ow.data(), ow.size());
        m.out_w4_padded = pack_i8_rows_to_i32(ow, 1, prev);
    }
    if (m.has_odt) {
        m.odt_trees = r.read_le<uint16_t>();
        m.odt_depth = r.read_le<uint8_t>();
        m.odt_scale_shift = r.read_le<uint8_t>();
        m.odt_base_q16 = r.read_le<int32_t>();
        m.odt_scale_mul = r.read_le<int32_t>();
        if (m.odt_trees == 0 || m.odt_trees > MAX_ODT_TREES || m.odt_depth == 0 ||
            m.odt_depth > MAX_ODT_DEPTH || m.odt_scale_shift > 31) {
            std::fprintf(stderr, "error: invalid ODT header\n");
            std::exit(2);
        }
        int n_leaves = 1 << m.odt_depth;
        m.odt_fcols.resize((size_t)m.odt_trees * m.odt_depth);
        m.odt_thr_q10.resize((size_t)m.odt_trees * m.odt_depth);
        m.odt_leaves_i8.resize((size_t)m.odt_trees * n_leaves);
        for (int t = 0; t < m.odt_trees; ++t) {
            for (int lv = 0; lv < m.odt_depth; ++lv) {
                uint16_t fc = r.read_le<uint16_t>();
                if (fc >= m.n_features) {
                    std::fprintf(stderr, "error: ODT fcol %u >= %u\n", fc, m.n_features);
                    std::exit(2);
                }
                m.odt_fcols[(size_t)t * m.odt_depth + lv] = fc;
            }
            for (int lv = 0; lv < m.odt_depth; ++lv) {
                m.odt_thr_q10[(size_t)t * m.odt_depth + lv] = r.read_le<int16_t>();
            }
            r.read_bytes(m.odt_leaves_i8.data() + (size_t)t * n_leaves, (size_t)n_leaves);
        }
    }
    if (r.pos != r.n) {
        std::fprintf(stderr, "error: trailing %zu bytes in VALENCE1\n", r.n - r.pos);
        std::exit(2);
    }
    return m;
}

__host__ __device__ __forceinline__ int32_t clamp_i32(int64_t v) {
    if (v < (int64_t)INT32_MIN) return INT32_MIN;
    if (v > (int64_t)INT32_MAX) return INT32_MAX;
    return (int32_t)v;
}

__host__ __device__ __forceinline__ uint16_t calib_lookup_q16(
    const CalibLut256& c, int32_t score_q16, int calib_mode
) {
    if (c.span_q16 <= 0) return c.lut_u16[128];
    const int64_t lo = c.lo_q16;
    const int64_t span = c.span_q16;
    const int64_t hi = lo + span;
    const int64_t s = score_q16;
    if (calib_mode == 0) {
        int64_t cl = (s < lo) ? lo : ((s > hi) ? hi : s);
        int64_t idx = ((cl - lo) * 255LL) / span;
        if (idx < 0) idx = 0;
        if (idx > 255) idx = 255;
        return c.lut_u16[idx];
    }
    const int64_t first = c.lut_u16[0];
    const int64_t last = c.lut_u16[255];
    const int64_t k = (span / 8LL) > 1LL ? (span / 8LL) : 1LL;
    if (s >= hi) {
        const int64_t cap = (last + 65535LL) / 2LL;
        const int64_t d = s - hi;
        return static_cast<uint16_t>(last + ((cap - last) * d) / (d + k));
    }
    if (s <= lo) {
        const int64_t floor_v = first / 2LL;
        const int64_t d = lo - s;
        return static_cast<uint16_t>(first - ((first - floor_v) * d) / (d + k));
    }
    const int64_t num = (s - lo) * 255LL;
    const int64_t idx = num / span;
    const int64_t x0 = lo + (idx * span + 254LL) / 255LL;
    const int64_t x1 = lo + ((idx + 1LL) * span + 254LL) / 255LL;
    const int64_t dx = (x1 - x0) > 1LL ? (x1 - x0) : 1LL;
    int64_t ds = s - x0;
    if (ds < 0) ds = 0;
    if (ds > dx) ds = dx;
    const int64_t a = c.lut_u16[idx];
    const int64_t b = c.lut_u16[idx + 1];
    return static_cast<uint16_t>(a + ((b - a) * ds + (dx >> 1)) / dx);
}

// Fast 2-part split: exact for all i16 in [-16384, +16383] (standardized Q8 in [-2048,2047] & hidden [0,255]).
__device__ __forceinline__ void pack_i16_split_hi_lo(
    const int16_t* src, int len, int32_t* hi4, int32_t* lo4
) {
    int nw = (len + 3) >> 2;
    for (int g = 0; g < nw; ++g) {
        uint32_t hpk = 0, lpk = 0;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            int k = (g << 2) + m;
            int16_t v = (k < len) ? src[k] : 0;
            int8_t lo = static_cast<int8_t>(v & 0x7F);
            int8_t hi = static_cast<int8_t>(v >> 7);
            hpk |= (uint32_t(static_cast<uint8_t>(hi)) << (8 * m));
            lpk |= (uint32_t(static_cast<uint8_t>(lo)) << (8 * m));
        }
        hi4[g] = static_cast<int32_t>(hpk);
        lo4[g] = static_cast<int32_t>(lpk);
    }
}

// Full-range 3-part split: hi*4096 + mid*64 + lo == v identically for EVERY i16 in [-32768, +32767].
// hi in [-8, 7], mid in [0, 63], lo in [0, 63]: zero int8 narrowing loss and zero dp4a overflow.
__device__ __forceinline__ void pack_i16_split_full(
    const int16_t* src, int len, int32_t* hi4, int32_t* mid4, int32_t* lo4
) {
    int nw = (len + 3) >> 2;
    for (int g = 0; g < nw; ++g) {
        uint32_t hpk = 0, mpk = 0, lpk = 0;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            int k = (g << 2) + m;
            int16_t v = (k < len) ? src[k] : 0;
            int8_t lo = static_cast<int8_t>(v & 0x3F);
            int8_t mid = static_cast<int8_t>((v >> 6) & 0x3F);
            int8_t hi = static_cast<int8_t>(v >> 12);
            hpk |= (uint32_t(static_cast<uint8_t>(hi)) << (8 * m));
            mpk |= (uint32_t(static_cast<uint8_t>(mid)) << (8 * m));
            lpk |= (uint32_t(static_cast<uint8_t>(lo)) << (8 * m));
        }
        hi4[g] = static_cast<int32_t>(hpk);
        mid4[g] = static_cast<int32_t>(mpk);
        lo4[g] = static_cast<int32_t>(lpk);
    }
}

__global__ void valence_score_kernel(
    DevModel m,
    const int16_t* __restrict__ x_q10,
    const int16_t* __restrict__ x_std_opt,
    int n_rows,
    ScoreRecord* __restrict__ out
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n_rows) return;
    const int d = m.n_features;
    const int16_t* xrow = x_q10 + (size_t)row * d;

    int32_t mlp_raw = 0, mlp_q16 = 0;
    if (m.has_mlp) {
        int16_t cur[MAX_FEATURES];
        int16_t nxt[MAX_MLP_HIDDEN];
        int32_t hi4[(MAX_FEATURES + 3) / 4];
        int32_t mid4[(MAX_FEATURES + 3) / 4];
        int32_t lo4[(MAX_FEATURES + 3) / 4];
        const bool use_full_first = (x_std_opt != nullptr);
        if (use_full_first) {
            const int16_t* xs = x_std_opt + (size_t)row * d;
            for (int i = 0; i < d; ++i) cur[i] = xs[i];
        } else {
            for (int i = 0; i < d; ++i) {
                int64_t diff = (int64_t)xrow[i] - (int64_t)__ldg(m.mu_q10 + i);
                int64_t prod = diff * (int64_t)__ldg(m.inv_sd_q16 + i);
                int64_t r = (prod + (1LL << 17)) >> 18;
                cur[i] = (int16_t)(r < -2048 ? -2048 : (r > 2047 ? 2047 : r));
            }
        }
        int cur_len = d;
        for (int li = 0; li < m.n_layers; ++li) {
            const DevLayerMeta& ly = m.layers[li];
            const bool full3 = (li == 0 && use_full_first);
            if (full3) {
                pack_i16_split_full(cur, cur_len, hi4, mid4, lo4);
            } else {
                pack_i16_split_hi_lo(cur, cur_len, hi4, lo4);
            }
            int64_t half = (ly.req_shift > 0) ? (1LL << (ly.req_shift - 1)) : 0LL;
            for (int j = 0; j < ly.out_dim; ++j) {
                const int32_t* wrow = ly.w4 + (size_t)j * ly.n_words;
                uint32_t acc_u = static_cast<uint32_t>(__ldg(ly.b_i32 + j));
                if (full3) {
                    int32_t acc_hi = 0, acc_mid = 0, acc_lo = 0;
                    for (int g = 0; g < ly.n_words; ++g) {
                        int32_t wv = __ldg(wrow + g);
                        acc_hi = __dp4a(hi4[g], wv, acc_hi);
                        acc_mid = __dp4a(mid4[g], wv, acc_mid);
                        acc_lo = __dp4a(lo4[g], wv, acc_lo);
                    }
                    acc_u += (static_cast<uint32_t>(acc_hi) << 12) +
                             (static_cast<uint32_t>(acc_mid) << 6) +
                             static_cast<uint32_t>(acc_lo);
                } else {
                    int32_t acc_hi = 0, acc_lo = 0;
                    for (int g = 0; g < ly.n_words; ++g) {
                        int32_t wv = __ldg(wrow + g);
                        acc_hi = __dp4a(hi4[g], wv, acc_hi);
                        acc_lo = __dp4a(lo4[g], wv, acc_lo);
                    }
                    acc_u += (static_cast<uint32_t>(acc_hi) << 7) +
                             static_cast<uint32_t>(acc_lo);
                }
                int32_t acc = static_cast<int32_t>(acc_u);
                int64_t relu = acc > 0 ? (int64_t)acc : 0LL;
                int64_t sc = (relu * (int64_t)ly.req_mul + half) >> ly.req_shift;
                int16_t q = (int16_t)(sc < 0 ? 0 : (sc > 255 ? 255 : sc));
                if (ly.act_mode == 1) {
                    int32_t sq = ((int32_t)q * (int32_t)q) >> 8;
                    q = (int16_t)(sq < 0 ? 0 : (sq > 255 ? 255 : sq));
                }
                nxt[j] = q;
            }
            cur_len = ly.out_dim;
            for (int j = 0; j < cur_len; ++j) cur[j] = nxt[j];
        }
        pack_i16_split_hi_lo(cur, cur_len, hi4, lo4);
        int32_t o_hi = 0, o_lo = 0;
        for (int g = 0; g < m.out_words; ++g) {
            int32_t wv = __ldg(m.out_w4 + g);
            o_hi = __dp4a(hi4[g], wv, o_hi);
            o_lo = __dp4a(lo4[g], wv, o_lo);
        }
        mlp_raw = static_cast<int32_t>(
            static_cast<uint32_t>(m.out_b) +
            (static_cast<uint32_t>(o_hi) << 7) +
            static_cast<uint32_t>(o_lo)
        );
        int64_t half_o = (m.out_shift > 0) ? (1LL << (m.out_shift - 1)) : 0LL;
        mlp_q16 = clamp_i32(((int64_t)mlp_raw * (int64_t)m.out_mul + half_o) >> m.out_shift);
    }

    int32_t odt_raw = 0, odt_q16 = 0;
    if (m.has_odt) {
        const int dp = m.odt_depth;
        const int nl = 1 << dp;
        for (int t = 0; t < m.odt_trees; ++t) {
            const uint16_t* fc = m.odt_fcols + (size_t)t * dp;
            const int16_t* th = m.odt_thr_q10 + (size_t)t * dp;
            uint32_t leaf = 0;
            for (int lv = 0; lv < dp; ++lv) {
                int16_t val = xrow[__ldg(fc + lv)];
                leaf = (leaf << 1) | static_cast<uint32_t>(val > __ldg(th + lv));
            }
            odt_raw += static_cast<int32_t>(__ldg(m.odt_leaves_i8 + (size_t)t * nl + leaf));
        }
        int64_t half_t = (m.odt_scale_shift > 0) ? (1LL << (m.odt_scale_shift - 1)) : 0LL;
        int64_t sc_t = ((int64_t)odt_raw * (int64_t)m.odt_scale_mul + half_t) >> m.odt_scale_shift;
        odt_q16 = clamp_i32((int64_t)m.odt_base_q16 + sc_t);
    }

    int64_t t_mlp = (((int64_t)mlp_q16 - (int64_t)m.fusion.mlp_mu_q16) * (int64_t)m.fusion.mlp_w_q16) >> 16;
    int64_t t_odt = (((int64_t)odt_q16 - (int64_t)m.fusion.odt_mu_q16) * (int64_t)m.fusion.odt_w_q16) >> 16;
    int64_t t_voc = ((0LL - (int64_t)m.fusion.voc_mu_q16) * (int64_t)m.fusion.voc_w_q16) >> 16;
    int32_t total_q16 = clamp_i32((int64_t)m.fusion.bias_q16 + t_mlp + t_odt + t_voc);

    uint16_t prob = calib_lookup_q16(m.calib, total_q16, m.calib_mode);

    out[row] = ScoreRecord{mlp_raw, mlp_q16, odt_raw, odt_q16, total_q16, prob, uint8_t(prob >= 32768), 0};
}

static uint64_t fnv64_mix(const uint8_t* data, size_t n) {
    uint64_t h = 0xCBF29CE484222325ULL;
    for (size_t i = 0; i < n; ++i) {
        h ^= data[i];
        h *= 0x0100000001B3ULL;
    }
    h ^= h >> 33;
    h *= 0xFF51AFD7ED558CCDULL;
    return h ^ (h >> 33);
}

static std::vector<int16_t> load_i16_bin(const std::string& path, size_t elems) {
    if (elems > MAX_MATRIX_BYTES / 2) {
        std::fprintf(stderr, "error: requested %zu i16 elements exceeds matrix limit\n", elems);
        std::exit(2);
    }
    size_t want_bytes = elems * 2;
    std::vector<uint8_t> raw = read_file_exact_bounded(path, want_bytes);
    if (raw.size() != want_bytes) {
        std::fprintf(stderr, "error: %s size %zu != expected %zu\n", path.c_str(), raw.size(), want_bytes);
        std::exit(2);
    }
    std::vector<int16_t> v(elems);
    if (want_bytes > 0) {
        std::memcpy(v.data(), raw.data(), want_bytes);
    }
    return v;
}

static void verify_dirfd_chain_trusted(int leaf_dfd, uid_t my_uid, const std::string& label) {
    struct stat cur_st{};
    if (::fstat(leaf_dfd, &cur_st) != 0 || !S_ISDIR(cur_st.st_mode)) {
        ::close(leaf_dfd);
        std::fprintf(stderr, "error: fstat failed for output dir %s\n", label.c_str());
        std::exit(2);
    }
    int cur_fd = leaf_dfd;
    bool is_leaf = true;
    for (int depth = 0; depth < 256; ++depth) {
        bool other_w = (cur_st.st_mode & (S_IWGRP | S_IWOTH)) != 0;
        bool sticky = (cur_st.st_mode & S_ISVTX) != 0;
        bool owner_ok = is_leaf
            ? (cur_st.st_uid == my_uid || (cur_st.st_uid == 0 && sticky))
            : (cur_st.st_uid == 0 || cur_st.st_uid == my_uid);
        if (!owner_ok || (other_w && !sticky)) {
            if (cur_fd != leaf_dfd) ::close(cur_fd);
            ::close(leaf_dfd);
            std::fprintf(stderr, "error: refusing atomic write in untrusted directory chain for %s\n", label.c_str());
            std::exit(2);
        }
        int parent_fd = ::openat(cur_fd, "..", O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        if (parent_fd < 0) {
            int err = errno;
            if (cur_fd != leaf_dfd) ::close(cur_fd);
            ::close(leaf_dfd);
            std::fprintf(stderr, "error: failed to traverse parent dir for %s: %s\n", label.c_str(), std::strerror(err));
            std::exit(2);
        }
        struct stat parent_st{};
        if (::fstat(parent_fd, &parent_st) != 0 || !S_ISDIR(parent_st.st_mode)) {
            ::close(parent_fd);
            if (cur_fd != leaf_dfd) ::close(cur_fd);
            ::close(leaf_dfd);
            std::fprintf(stderr, "error: fstat failed on parent dir for %s\n", label.c_str());
            std::exit(2);
        }
        if (cur_fd != leaf_dfd) ::close(cur_fd);
        if (parent_st.st_dev == cur_st.st_dev && parent_st.st_ino == cur_st.st_ino) {
            ::close(parent_fd);
            return;
        }
        cur_fd = parent_fd;
        cur_st = parent_st;
        is_leaf = false;
    }
    if (cur_fd != leaf_dfd) ::close(cur_fd);
    ::close(leaf_dfd);
    std::fprintf(stderr, "error: output directory ancestor depth exceeded limit for %s\n", label.c_str());
    std::exit(2);
}

// Crash-safe dirfd-pinned atomic write (open dir -> verify_dirfd_chain_trusted -> openat -> fsync -> renameat -> fsync dir).
// Propagates parent directory fsync errors (note: renameat may already have occurred).
static void atomic_write_file(const std::string& out_p, const uint8_t* data, size_t len) {
    size_t slash = out_p.find_last_of('/');
    std::string dir = (slash == std::string::npos) ? "." : out_p.substr(0, slash == 0 ? 1 : slash);
    std::string base = (slash == std::string::npos) ? out_p : out_p.substr(slash + 1);
    if (base.empty() || base == "." || base == "..") {
        std::fprintf(stderr, "error: invalid output filename %s\n", out_p.c_str());
        std::exit(2);
    }
    int dfd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dfd < 0) {
        std::fprintf(stderr, "error: failed to open output dir %s: %s\n", dir.c_str(), std::strerror(errno));
        std::exit(2);
    }
    verify_dirfd_chain_trusted(dfd, ::geteuid(), dir);
    uint64_t seed = static_cast<uint64_t>(::getpid()) ^ (reinterpret_cast<uintptr_t>(data) * 0x9e3779b97f4a7c15ULL);
    int fd = -1;
    std::string tmp_name;
    for (uint64_t attempt = 0; attempt < 64; ++attempt) {
        uint64_t tag = fnv64_mix(reinterpret_cast<const uint8_t*>(&seed), sizeof(seed)) ^ (attempt * 0x517cc1b727220a95ULL);
        char hex[24];
        std::snprintf(hex, sizeof(hex), "%016llx", (unsigned long long)tag);
        tmp_name = "." + base + ".tmp." + std::to_string(::getpid()) + "." + hex;
        fd = ::openat(dfd, tmp_name.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
        if (fd >= 0) break;
        if (errno != EEXIST) {
            int err = errno;
            ::close(dfd);
            std::fprintf(stderr, "error: openat temp failed for %s: %s\n", out_p.c_str(), std::strerror(err));
            std::exit(2);
        }
    }
    if (fd < 0) {
        ::close(dfd);
        std::fprintf(stderr, "error: could not allocate unique temp file for %s\n", out_p.c_str());
        std::exit(2);
    }
    size_t written = 0;
    while (written < len) {
        ssize_t n = ::write(fd, data + written, len - written);
        if (n < 0) {
            if (errno == EINTR) continue;
            int err = errno;
            ::close(fd);
            ::unlinkat(dfd, tmp_name.c_str(), 0);
            ::close(dfd);
            std::fprintf(stderr, "error: write failed for %s: %s\n", out_p.c_str(), std::strerror(err));
            std::exit(2);
        }
        written += static_cast<size_t>(n);
    }
    bool sync_ok = (::fsync(fd) == 0);
    int sync_err = sync_ok ? 0 : errno;
    if (::close(fd) != 0) {
        if (sync_ok) sync_err = errno;
        sync_ok = false;
    }
    if (!sync_ok) {
        ::unlinkat(dfd, tmp_name.c_str(), 0);
        ::close(dfd);
        std::fprintf(stderr, "error: fsync/close failed for %s: %s\n", out_p.c_str(), std::strerror(sync_err));
        std::exit(2);
    }
    if (::renameat(dfd, tmp_name.c_str(), dfd, base.c_str()) != 0) {
        int err = errno;
        ::unlinkat(dfd, tmp_name.c_str(), 0);
        ::close(dfd);
        std::fprintf(stderr, "error: renameat failed for %s: %s\n", out_p.c_str(), std::strerror(err));
        std::exit(2);
    }
    if (::fsync(dfd) != 0) {
        int err = errno;
        ::close(dfd);
        std::fprintf(stderr, "error: output %s replaced, but parent dir fsync failed: %s\n", out_p.c_str(), std::strerror(err));
        std::exit(2);
    }
    ::close(dfd);
}

template <typename T>
static T* upload_vec(const std::vector<T>& v) {
    if (v.empty()) return nullptr;
    T* d = nullptr;
    CUDA_CHECK(cudaMalloc(&d, v.size() * sizeof(T)));
    CUDA_CHECK(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: valence_sm89 <model.valence1> <x_q10.i16> <n_rows> [--calib step|interp] [--x-std <p>] [--out <p>] [--bench-iters N]\n");
        return 2;
    }
    std::string model_p = argv[1], xq_p = argv[2];
    int n_rows = parse_positive_int(argv[3], "n_rows", MAX_BATCH_ROWS);
    std::string xstd_p, out_p;
    int bench_iters = 50;
    int calib_mode = 0;
    for (int i = 4; i < argc; i += 2) {
        if (i + 1 >= argc) {
            std::fprintf(stderr, "error: missing value for flag %s\n", argv[i]);
            return 2;
        }
        std::string fl = argv[i];
        if (fl == "--calib") {
            std::string cm = argv[i + 1];
            if (cm == "step") calib_mode = 0;
            else if (cm == "interp") calib_mode = 1;
            else {
                std::fprintf(stderr, "error: invalid --calib '%s' (expected 'step' or 'interp')\n", cm.c_str());
                return 2;
            }
        } else if (fl == "--x-std") xstd_p = argv[i + 1];
        else if (fl == "--out") out_p = argv[i + 1];
        else if (fl == "--bench-iters") bench_iters = parse_positive_int(argv[i + 1], "--bench-iters", 100000);
        else {
            std::fprintf(stderr, "error: unknown flag %s\n", argv[i]);
            return 2;
        }
    }
    ValenceHostModel hm = load_valence1(model_p);
    if ((uint64_t)n_rows > (MAX_MATRIX_BYTES / 2ULL) / (uint64_t)hm.n_features) {
        std::fprintf(stderr, "error: n_rows * n_features exceeds matrix size limit\n");
        return 2;
    }
    size_t total_elems = (size_t)n_rows * hm.n_features;
    std::vector<int16_t> x_q10 = load_i16_bin(xq_p, total_elems);
    std::vector<int16_t> x_std;
    if (!xstd_p.empty()) x_std = load_i16_bin(xstd_p, total_elems);

    size_t free_before = 0, total_vram = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_before, &total_vram));

    DevModel dm{};
    dm.n_features = hm.n_features;
    dm.has_mlp = hm.has_mlp ? 1 : 0;
    dm.has_odt = hm.has_odt ? 1 : 0;
    dm.calib_mode = calib_mode;
    dm.fusion = hm.fusion;
    dm.calib = hm.calib;
    std::vector<void*> allocs;
    auto track = [&](auto* ptr) { if (ptr) allocs.push_back(ptr); return ptr; };
    if (hm.has_mlp) {
        dm.mu_q10 = track(upload_vec(hm.mu_q10));
        dm.inv_sd_q16 = track(upload_vec(hm.inv_sd_q16));
        dm.n_layers = (int)hm.layers.size();
        for (int i = 0; i < dm.n_layers; ++i) {
            dm.layers[i] = DevLayerMeta{
                hm.layers[i].in_dim, hm.layers[i].out_dim, (hm.layers[i].in_dim + 3) / 4,
                hm.layers[i].act_mode, hm.layers[i].req_shift, hm.layers[i].req_mul,
                track(upload_vec(hm.layers[i].w4_padded)), track(upload_vec(hm.layers[i].b_i32))
            };
        }
        dm.out_words = (int)hm.out_w4_padded.size();
        dm.out_shift = hm.mlp_out_shift;
        dm.out_mul = hm.mlp_out_mul;
        dm.out_b = hm.mlp_out_b;
        dm.out_w4 = track(upload_vec(hm.out_w4_padded));
    }
    if (hm.has_odt) {
        dm.odt_trees = hm.odt_trees;
        dm.odt_depth = hm.odt_depth;
        dm.odt_scale_shift = hm.odt_scale_shift;
        dm.odt_base_q16 = hm.odt_base_q16;
        dm.odt_scale_mul = hm.odt_scale_mul;
        dm.odt_fcols = track(upload_vec(hm.odt_fcols));
        dm.odt_thr_q10 = track(upload_vec(hm.odt_thr_q10));
        dm.odt_leaves_i8 = track(upload_vec(hm.odt_leaves_i8));
    }
    int16_t* d_xq = track(upload_vec(x_q10));
    int16_t* d_xs = x_std.empty() ? nullptr : track(upload_vec(x_std));
    ScoreRecord* d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_out, (size_t)n_rows * sizeof(ScoreRecord)));
    allocs.push_back(d_out);

    size_t free_after = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_after, &total_vram));
    double vram_mb = (free_before > free_after) ? double(free_before - free_after) / (1024.0 * 1024.0) : 0.0;

    constexpr uint64_t threads = 128;
    uint64_t blocks_u64 = ((uint64_t)n_rows + threads - 1ULL) / threads;
    if (blocks_u64 > (uint64_t)INT_MAX) {
        std::fprintf(stderr, "error: grid block count overflow\n");
        return 2;
    }
    int blocks = static_cast<int>(blocks_u64);
    for (int w = 0; w < 5; ++w) {
        valence_score_kernel<<<blocks, (int)threads>>>(dm, d_xq, d_xs, n_rows, d_out);
        CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> ms_list(bench_iters);
    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    for (int it = 0; it < bench_iters; ++it) {
        CUDA_CHECK(cudaEventRecord(ev0));
        valence_score_kernel<<<blocks, (int)threads>>>(dm, d_xq, d_xs, n_rows, d_out);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        CUDA_CHECK(cudaEventElapsedTime(&ms_list[it], ev0, ev1));
    }
    std::sort(ms_list.begin(), ms_list.end());
    float p50 = ms_list[bench_iters / 2];
    size_t p99_idx = std::min<size_t>(bench_iters - 1, ((uint64_t)bench_iters * 99ULL) / 100ULL);
    float p99 = ms_list[p99_idx];
    double commits_per_sec = (double)n_rows / (p50 * 1e-3);

    std::vector<ScoreRecord> h_out(n_rows);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, (size_t)n_rows * sizeof(ScoreRecord), cudaMemcpyDeviceToHost));
    size_t out_bytes = (size_t)n_rows * sizeof(ScoreRecord);
    uint64_t cksum = fnv64_mix(reinterpret_cast<const uint8_t*>(h_out.data()), out_bytes);
    int n_buggy = 0;
    for (const auto& s : h_out) n_buggy += s.buggy;
    if (!out_p.empty()) {
        atomic_write_file(out_p, reinterpret_cast<const uint8_t*>(h_out.data()), out_bytes);
    }
    std::printf(
        "cuda_sm89 rows=%d iters=%d p50_ms=%.4f p99_ms=%.4f commits_per_sec=%.0f vram_mb=%.2f buggy=%d fnv64=0x%016llx\n",
        n_rows, bench_iters, p50, p99, commits_per_sec, vram_mb, n_buggy, (unsigned long long)cksum
    );
    for (int i = 0; i < std::min(5, n_rows); ++i) {
        const auto& s = h_out[i];
        std::printf(
            "row[%d] mlp_raw=%d mlp_q16=%d odt_raw=%d odt_q16=%d total_q16=%d prob_u16=%u buggy=%u\n",
            i, s.mlp_raw_i32, s.mlp_q16, s.odt_raw_i32, s.odt_q16, s.total_q16, s.prob_u16, s.buggy
        );
    }
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    for (void* p : allocs) cudaFree(p);
    return 0;
}
