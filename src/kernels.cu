// Fused f32 kernels for Cohere Transcribe 2. Compiled to PTX by build.rs.
// Row-major everywhere; "rows" are time steps / tokens.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

// Store to an f32 or f16 buffer.
__device__ __forceinline__ void st(void* o, size_t i, float v, int f16) {
    if (f16) reinterpret_cast<__half*>(o)[i] = __float2half(v);
    else reinterpret_cast<float*>(o)[i] = v;
}

__device__ __forceinline__ float silu(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }

// Block-wide sum; `red` is >= 32 floats of shared memory. Every thread gets the result.
__device__ float block_sum(float v, float* red) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = (blockDim.x + 31) >> 5;
    __syncthreads();
    if (l == 0) red[w] = v;
    __syncthreads();
    v = l < nw ? red[l] : 0.0f;
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}

__device__ float block_max(float v, float* red) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = (blockDim.x + 31) >> 5;
    __syncthreads();
    if (l == 0) red[w] = v;
    __syncthreads();
    v = l < nw ? red[l] : -INFINITY;
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
    return v;
}

// ---------------------------------------------------------------- subsampling
// Stage 0: Conv2d(1 -> C, 3x3, stride 2, pad 1) + bias + SiLU.
// mel [F][L] (freq-major, as the frontend emits it); image is (H = time, W = freq).
// out [C][H1][W1].
extern "C" __global__ void conv0_silu(const float* mel, const float* w, const float* b, float* out,
                                      int L, int F, int C, int H1, int W1) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= C * H1 * W1) return;
    const int f = idx % W1, t = (idx / W1) % H1, c = idx / (W1 * H1);
    float acc = b[c];
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int tt = 2 * t + i - 1;
        if (tt < 0 || tt >= L) continue;
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int ff = 2 * f + j - 1;
            if (ff < 0 || ff >= F) continue;
            acc += w[c * 9 + i * 3 + j] * mel[ff * L + tt];
        }
    }
    out[idx] = silu(acc);
}

// Depthwise Conv2d(C, 3x3, stride 2, pad 1, groups C) + bias. in [C][H][W] -> out [C][H1][W1].
extern "C" __global__ void dwconv2d_s2(const float* in, const float* w, const float* b, float* out,
                                       int C, int H, int W, int H1, int W1) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= C * H1 * W1) return;
    const int f = idx % W1, t = (idx / W1) % H1, c = idx / (W1 * H1);
    const float* x = in + (size_t)c * H * W;
    float acc = b[c];
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int tt = 2 * t + i - 1;
        if (tt < 0 || tt >= H) continue;
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int ff = 2 * f + j - 1;
            if (ff < 0 || ff >= W) continue;
            acc += w[c * 9 + i * 3 + j] * x[tt * W + ff];
        }
    }
    out[idx] = acc;
}

// x [C][N] in place: silu(x + b[c]).
extern "C" __global__ void bias_silu_rows(float* x, const float* b, int C, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= C * N) return;
    x[idx] = silu(x[idx] + b[idx / N]);
}

// [C][T][F] -> [T][C*F] (torch transpose(1, 2).reshape(T, C * F)).
extern "C" __global__ void sub_flatten(const float* in, void* out, int C, int T, int F, int f16) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= C * T * F) return;
    const int f = idx % F, t = (idx / F) % T, c = idx / (F * T);
    st(out, (size_t)t * C * F + c * F + f, in[idx], f16);
}

// ---------------------------------------------------------------- residual + norm
// One block per row:
//   y != 0: x = x + scale * (y + yb)      y == 0: x = x + yb   (yb nullable)
//   w != 0: h = x * rsqrt(mean(x^2) + eps) * w
extern "C" __global__ void add_rms(float* x, const float* y, const float* yb, float scale,
                                   const float* w, float* h, __half* h16, int d, float eps) {
    __shared__ float red[32];
    const size_t r = blockIdx.x;
    float* xr = x + r * d;
    const float* yr = y ? y + r * d : nullptr;
    float ss = 0.0f;
    for (int k = threadIdx.x; k < d; k += blockDim.x) {
        float v = xr[k];
        if (yr) v += scale * (yr[k] + (yb ? yb[k] : 0.0f));
        else if (yb) v += yb[k];
        xr[k] = v;
        ss += v * v;
    }
    if (!w) return;
    ss = block_sum(ss, red);
    const float inv = rsqrtf(ss / d + eps);
    for (int k = threadIdx.x; k < d; k += blockDim.x) {
        const float v = xr[k] * inv * w[k];
        if (h) h[r * d + k] = v;
        if (h16) h16[r * d + k] = __float2half(v);
    }
}

// Embedding gather + RMSNorm: x[r] = table[ids[r]], h[r] = rms(x[r]) * w.
extern "C" __global__ void embed_rms(const float* table, const unsigned* ids, float* x, const float* w,
                                     float* h, int d, float eps) {
    __shared__ float red[32];
    const size_t r = blockIdx.x;
    const float* src = table + (size_t)ids[r] * d;
    float ss = 0.0f;
    for (int k = threadIdx.x; k < d; k += blockDim.x) {
        const float v = src[k];
        x[r * d + k] = v;
        ss += v * v;
    }
    ss = block_sum(ss, red);
    const float inv = rsqrtf(ss / d + eps);
    for (int k = threadIdx.x; k < d; k += blockDim.x) h[r * d + k] = x[r * d + k] * inv * w[k];
}

// ---------------------------------------------------------------- FFN
// out [n][F] = silu(g + gb) * (u + ub); g / u rows have strides gs / us (packed gate||up ok).
extern "C" __global__ void swiglu(const float* g, int gs, const float* u, int us, const float* gb,
                                  const float* ub, void* out, int n, int F, int f16) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * F) return;
    const int r = idx / F, c = idx % F;
    const float gv = g[(size_t)r * gs + c] + (gb ? gb[c] : 0.0f);
    const float uv = u[(size_t)r * us + c] + (ub ? ub[c] : 0.0f);
    st(out, idx, silu(gv) * uv, f16);
}

// ---------------------------------------------------------------- conv module
// in [T][2d] (pointwise1 without bias), b1 [2d]: GLU -> depthwise Conv1d(k, pad (k-1)/2) + bias
// -> BatchNorm (x * alpha + beta) -> SiLU. w [K][d]. out [T][d].
extern "C" __global__ void glu_dwconv_bn_silu(const float* in, const float* b1, const float* w,
                                              const float* dwb, const float* alpha, const float* beta,
                                              void* out, int T, int d, int K, int f16) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * d) return;
    const int t = idx / d, c = idx % d, kp = (K - 1) / 2;
    const float ba = b1[c], bg = b1[d + c];
    float acc = 0.0f;
    for (int j = 0; j < K; ++j) {
        const int tt = t + j - kp;
        if (tt < 0 || tt >= T) continue;
        const float* row = in + (size_t)tt * 2 * d;
        acc += (row[c] + ba) * sigm(row[d + c] + bg) * w[j * d + c];
    }
    const float y = (acc + dwb[c]) * alpha[c] + beta[c];
    st(out, idx, silu(y), f16);
}

// ---------------------------------------------------------------- attention
// Heads out of a projection: src rows [n][src_stride], head hh at column hh * hd.
// Optional per-head RMSNorm (nw) and NEOX RoPE (cos / sin [pos][hd/2], position pos0 + i).
// dst [nh][dst_cap][hd], row dst_pos0 + i. grid (n, nh), block >= hd (<= 256).
extern "C" __global__ void head_prep(const float* src, int src_stride, int hd, const float* nw, float eps,
                                     const float* cs, const float* sn, int pos0, float* dst, int dst_cap,
                                     int dst_pos0, const int* posp, int posp_dst) {
    if (posp) {
        pos0 += *posp;
        if (posp_dst) dst_pos0 += *posp;
    }
    __shared__ float red[32];
    __shared__ float buf[256];
    const int i = blockIdx.x, hh = blockIdx.y, k = threadIdx.x;
    float v = k < hd ? src[(size_t)i * src_stride + hh * hd + k] : 0.0f;
    if (nw) {
        const float ss = block_sum(v * v, red);
        if (k < hd) v = v * rsqrtf(ss / hd + eps) * nw[k];
    }
    float o = v;
    if (cs) {
        if (k < hd) buf[k] = v;
        __syncthreads();
        if (k < hd) {
            const int half = hd / 2;
            const size_t p = (size_t)(pos0 + i) * half;
            o = k < half ? buf[k] * cs[p + k] - buf[k + half] * sn[p + k]
                         : buf[k] * cs[p + k - half] + buf[k - half] * sn[p + k - half];
        }
    }
    if (k < hd) dst[((size_t)hh * dst_cap + dst_pos0 + i) * hd + k] = o;
}

// q [nh][nq][hd]; k, v [nkv][cap][hd] (first kv_len rows valid); out [nq][nh * hd]. hd % 4 == 0.
// causal_past >= 0: query i sees keys <= causal_past + i. grid (nq, nh), any blockDim (multiple of 32).
// dyn smem: hd + kv_len + (blockDim / (hd / 4)) * hd floats.
// Scores: one thread per key (float4 over hd). P*V: thread groups of hd/4 lanes (float4 each)
// stride over keys, then the groups' partial sums are reduced in shared memory.
extern "C" __global__ void attention(const float* q, const float* k, const float* v, void* out, int nq,
                                     int nh, int nkv, int hd, int cap, int kv_len, int causal_past,
                                     float scale, const int* posp, int f16) {
    if (posp) {
        kv_len += *posp;
        causal_past += *posp;
    }
    extern __shared__ float4 sm4[];
    __shared__ float red[32];
    float* sm = reinterpret_cast<float*>(sm4);
    float* qs = sm;              // [hd]
    float* sc = sm + hd;         // [kv_len]
    float* part = sc + ((kv_len + 3) & ~3);  // [groups][hd]
    const int i = blockIdx.x, h = blockIdx.y, kh = h / (nh / nkv), tid = threadIdx.x;
    const int hd4 = hd / 4;
    for (int d = tid; d < hd; d += blockDim.x) qs[d] = q[((size_t)h * nq + i) * hd + d];
    __syncthreads();
    const int lim = causal_past >= 0 ? min(kv_len, causal_past + i + 1) : kv_len;
    const float4* kb = reinterpret_cast<const float4*>(k + (size_t)kh * cap * hd);
    const float4* vb = reinterpret_cast<const float4*>(v + (size_t)kh * cap * hd);
    const float4* q4 = reinterpret_cast<const float4*>(qs);
    // scores: one warp per key, lane l holds float4s l, l + 32, ... of the head dim
    const int warp = tid >> 5, lane = tid & 31, nwarps = blockDim.x >> 5;
    const float4 ql = lane < hd4 ? q4[lane] : make_float4(0.f, 0.f, 0.f, 0.f);
    float m = -INFINITY;
    for (int j = warp; j < lim; j += nwarps) {
        float s = 0.0f;
        if (lane < hd4) {
            const float4 b = kb[(size_t)j * hd4 + lane];
            s = ql.x * b.x + ql.y * b.y + ql.z * b.z + ql.w * b.w;
        }
        for (int l = lane + 32; l < hd4; l += 32) {  // hd > 128 (the full model's encoder: 160)
            const float4 a = q4[l], b = kb[(size_t)j * hd4 + l];
            s += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
        }
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffff, s, o);
        s *= scale;
        if (lane == 0) sc[j] = s;
        m = fmaxf(m, s);
    }
    m = block_max(m, red);
    float sum = 0.0f;
    for (int j = tid; j < lim; j += blockDim.x) {
        const float e = expf(sc[j] - m);
        sc[j] = e;
        sum += e;
    }
    sum = block_sum(sum, red);  // syncs: sc complete
    const int groups = blockDim.x / hd4, g = tid / hd4, l = tid % hd4;
    if (g < groups) {
        float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int j = g; j < lim; j += groups) {
            const float p = sc[j];
            const float4 vv = vb[(size_t)j * hd4 + l];
            acc.x += p * vv.x; acc.y += p * vv.y; acc.z += p * vv.z; acc.w += p * vv.w;
        }
        reinterpret_cast<float4*>(part + g * hd)[l] = acc;
    }
    __syncthreads();
    const float inv = 1.0f / sum;
    for (int d = tid; d < hd; d += blockDim.x) {
        float acc = 0.0f;
        for (int gg = 0; gg < groups; ++gg) acc += part[gg * hd + d];
        st(out, (size_t)i * nh * hd + h * hd + d, acc * inv, f16);
    }
}

// ---------------------------------------------------------------- graph decode bookkeeping
// Greedy pick over logits [V] (lowest index on ties); token -> tok[0] and hist[*posp - n0 + 1]
// (hist[i] = i-th generated token), then *posp += 1. One block.
extern "C" __global__ void argmax_step(const float* logits, int V, unsigned* tok, unsigned* hist, int* posp, int n0) {
    __shared__ float bv[32];
    __shared__ int bi[32];
    float best = -INFINITY;
    int idx = 0x7fffffff;
    for (int j = threadIdx.x; j < V; j += blockDim.x) {
        const float v = logits[j];
        if (v > best) { best = v; idx = j; }
    }
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffff, best, o);
        const int oi = __shfl_xor_sync(0xffffffff, idx, o);
        if (ov > best || (ov == best && oi < idx)) { best = ov; idx = oi; }
    }
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    if (l == 0) { bv[w] = best; bi[w] = idx; }
    __syncthreads();
    if (w == 0) {
        const int nw = blockDim.x >> 5;
        best = l < nw ? bv[l] : -INFINITY;
        idx = l < nw ? bi[l] : 0x7fffffff;
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffff, best, o);
            const int oi = __shfl_xor_sync(0xffffffff, idx, o);
            if (ov > best || (ov == best && oi < idx)) { best = ov; idx = oi; }
        }
        if (l == 0) {
            const int p = *posp;
            if (idx < 0 || idx >= V) idx = 0;  // all-NaN logits: never index out of bounds
            tok[0] = idx;
            hist[p - n0 + 1] = idx;
            *posp = p + 1;
        }
    }
}

// After prefill: tok = hist[0] = the prefill's last pick, *posp = n0.
extern "C" __global__ void seed(const unsigned* last, unsigned* tok, unsigned* hist, int* posp, int n0) {
    tok[0] = last[0];
    hist[0] = last[0];
    *posp = n0;
}

