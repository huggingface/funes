// The kernels of the CUDA backend (src/inference/cuda.rs): everything an encoder does besides its
// matmuls, which cuBLAS runs. scripts/cuda-kernels.sh compiles this file to kernels.ptx, which the
// build embeds. Edit this file, then run the script.
//
// Hidden states are rows of h values, one per token, row-major: a sequence's l rows follow each
// other, padding included. The residual stream is f32 and what a matmul reads is f16. The row
// kernels give each row to one warp, which holds it in registers, h/32 values a lane.

#include <cuda_fp16.h>

// Warps per block in the row kernels.
#define WARPS 4
// The most values a lane holds: h/32 for h up to 768.
#define PER_LANE 24

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ float gelu(float v) {
    return 0.5f * v * (1.0f + erff(v * 0.70710678118654752f));
}

// Layer-normalize the row the warp holds (v[k] is column lane + 32k), scale it by gamma and shift
// it by beta where there is one, and write it at `at` into out32 and out16, either of which may be
// null.
__device__ __forceinline__ void normalize(
    float* v, int lane, int h, size_t at, const float* gamma, const float* beta, float eps,
    float* out32, __half* out16) {
    int per = h / 32;
    float s = 0.0f;
#pragma unroll
    for (int k = 0; k < PER_LANE; ++k)
        if (k < per) s += v[k];
    float mean = warp_sum(s) / h;
    float q = 0.0f;
#pragma unroll
    for (int k = 0; k < PER_LANE; ++k)
        if (k < per) {
            float d = v[k] - mean;
            q += d * d;
        }
    float inv = rsqrtf(warp_sum(q) / h + eps);
#pragma unroll
    for (int k = 0; k < PER_LANE; ++k)
        if (k < per) {
            int c = lane + 32 * k;
            float y = (v[k] - mean) * inv * gamma[c] + (beta ? beta[c] : 0.0f);
            if (out32) out32[at + c] = y;
            if (out16) out16[at + c] = __float2half(y);
        }
}

// Each token's row of `table` at its id, plus its position's row of `pos` and token type 0's row
// where `pos` is given (BERT), layer-normalized into x and x16.
extern "C" __global__ void embed(
    const int* ids, const __half* table, const __half* pos, const __half* type0, const float* gamma,
    const float* beta, float eps, float* x, __half* x16, int rows, int l, int h) {
    int row = blockIdx.x * WARPS + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= rows) return;
    int per = h / 32;
    const __half* e = table + (size_t)ids[row] * h;
    const __half* p = pos ? pos + (size_t)(row % l) * h : nullptr;
    float v[PER_LANE];
#pragma unroll
    for (int k = 0; k < PER_LANE; ++k)
        if (k < per) {
            int c = lane + 32 * k;
            v[k] = __half2float(e[c]);
            if (p) v[k] += __half2float(p[c]) + __half2float(type0[c]);
        }
    normalize(v, lane, h, (size_t)row * h, gamma, beta, eps, x, x16);
}

// Each row of x, plus bias where there is one, layer-normalized into out32 and out16. Either may
// be null, and out32 may be x: a warp reads its whole row before it writes any of it.
extern "C" __global__ void layer_norm(
    const float* x, const float* bias, const float* gamma, const float* beta, float eps, float* out32,
    __half* out16, int rows, int h) {
    int row = blockIdx.x * WARPS + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= rows) return;
    int per = h / 32;
    size_t at = (size_t)row * h;
    float v[PER_LANE];
#pragma unroll
    for (int k = 0; k < PER_LANE; ++k)
        if (k < per) {
            int c = lane + 32 * k;
            v[k] = x[at + c] + (bias ? bias[c] : 0.0f);
        }
    normalize(v, lane, h, at, gamma, beta, eps, out32, out16);
}

// y += bias, y being rows of n.
extern "C" __global__ void add_bias(__half* y, const float* bias, long long total, int n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) y[i] = __float2half(__half2float(y[i]) + bias[i % n]);
}

// y = GELU(y + bias), the exact GELU: 0.5·v·(1 + erf(v/√2)). y is rows of n.
extern "C" __global__ void gelu_bias(__half* y, const float* bias, long long total, int n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) y[i] = __float2half(gelu(__half2float(y[i]) + bias[i % n]));
}

// GeGLU: act = GELU(the first ffn columns of each row of inter) times its last ffn columns.
extern "C" __global__ void geglu(const __half* inter, __half* act, long long total, int ffn) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const __half* row = inter + (i / ffn) * 2 * ffn;
    int c = i % ffn;
    act[i] = __float2half(gelu(__half2float(row[c])) * __half2float(row[ffn + c]));
}

// RoPE on the q and k of qkv, rows of [q | k | v] each h wide: dims i and i + hd/2 of a head turn
// together, by the i-th angle of the row's position. cos and sin are [position][hd/2].
extern "C" __global__ void rope(__half* qkv, const float* cos, const float* sin, int rows, int l, int h, int hd) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)rows * h) return;
    int half = hd / 2;
    int row = i / h, pair = i % h;  // h pairs a row: h/2 in q, h/2 in k
    int part = pair / (h / 2), within = pair % (h / 2);
    int head = within / half, d = within % half;
    __half* x = qkv + (size_t)row * 3 * h + part * h + head * hd;
    size_t angle = (size_t)(row % l) * half + d;
    float u = __half2float(x[d]), w = __half2float(x[d + half]), c = cos[angle], s = sin[angle];
    x[d] = __float2half(u * c - w * s);
    x[d + half] = __float2half(w * c + u * s);
}

// Softmax over each row of one head's attention scores, in place: s holds rows of l scores, one row
// per query position, a sequence's l rows after another's. A query at position i sees the keys
// before its sequence's length and within `window` positions of i. The others get no weight, and a
// row that sees no key is all zero. l is at most 512.
extern "C" __global__ void softmax(__half* s, const int* lens, int rows, int l, int window) {
    int row = blockIdx.x * WARPS + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= rows) return;
    int i = row % l, len = lens[row / l];
    __half* r = s + (size_t)row * l;
    float v[16];
    float mx = -INFINITY;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        int j = lane + 32 * k;
        if (j < l) {
            bool seen = j < len && abs(i - j) <= window;
            v[k] = seen ? __half2float(r[j]) : -INFINITY;
            mx = fmaxf(mx, v[k]);
        }
    }
    mx = warp_max(mx);
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < 16; ++k)
        if (lane + 32 * k < l) {
            v[k] = v[k] == -INFINITY ? 0.0f : __expf(v[k] - mx);
            sum += v[k];
        }
    sum = warp_sum(sum);
    float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        int j = lane + 32 * k;
        if (j < l) r[j] = __float2half(v[k] * inv);
    }
}

// Each sequence's pooled row: its first one (CLS), or the mean of its real ones when `mean` is set.
// One block per sequence.
extern "C" __global__ void pool(const float* x, const int* lens, float* out, int l, int h, int mean) {
    int b = blockIdx.x, len = lens[b];
    const float* seq = x + (size_t)b * l * h;
    for (int c = threadIdx.x; c < h; c += blockDim.x) {
        float acc = seq[c];
        if (mean) {
            for (int t = 1; t < len; ++t) acc += seq[(size_t)t * h + c];
            acc /= len;
        }
        out[(size_t)b * h + c] = acc;
    }
}
