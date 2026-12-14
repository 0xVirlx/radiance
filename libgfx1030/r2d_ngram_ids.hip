// r2d_ngram_ids.hip -- the hashed row ids of Qwen4-Exp's Per-Layer Embedding (gfx1030).
//
// Overrides libgeneric's ngram_ids_i32 with shared-memory table caching, fast 64-bit
// modulus (ng_floor_mod_fast), and coalesced int4 LDS-to-global writes.

#include "r2d.h"
#include "r2d_args.h"
#include "r2d_emit.h"
#include "r2d_common.h"
#include "r2d_chain.h"

#include <hip/hip_runtime.h>
#include <cstdint>

namespace {

__device__ __forceinline__ long long ng_wrap_mul(long long a, long long b) {
    return (long long)((unsigned long long)a * (unsigned long long)b);
}
__device__ __forceinline__ long long ng_floor_mod(long long a, long long b) {
    const long long r = a % b;
    return r < 0 ? r + b : r;
}
__device__ __forceinline__ long long ng_floor_mod_fast(
    long long a, long long dv, uint64_t r32, uint64_t inv2) {
    if (inv2 == 0ULL) return ng_floor_mod(a, dv);
    const uint64_t d = (uint64_t)dv;
    const uint64_t u = (a < 0) ? ((uint64_t)(-(a + 1LL)) + 1ULL) : (uint64_t)a;
    const uint64_t t = (u >> 32) * r32 + (u & 0xFFFFFFFFULL);
    const uint64_t q = __umul64hi(t, inv2);
    uint64_t r = t - q * d;
    if (r >= d) r -= d;
    if (r >= d) r -= d;
    return (a < 0) ? (r == 0ULL ? 0LL : (long long)(d - r)) : (long long)r;
}

enum { kNgMaxShift = 8, kNgThreads = 256 };

#define NGRAM_IDS_PARAMS                                                                        \
    const int32_t* __restrict__ tok, int32_t* __restrict__ state,                               \
    const int32_t* __restrict__ cu, const long long* __restrict__ mult,                         \
    const long long* __restrict__ vsz, const long long* __restrict__ off,                       \
    const int32_t* __restrict__ sidx, const int32_t* __restrict__ hini,                         \
    const int32_t* __restrict__ nacc, int32_t* __restrict__ ids, uint32_t heads,                \
    uint32_t ngram, uint32_t per, uint32_t W, long long eos, uint32_t ids_ld,                   \
    int32_t* __restrict__ ahead, uint32_t n_ahead, uint32_t ahead_ld

__device__ __forceinline__ void ngram_ids_body(NGRAM_IDS_PARAMS) {
    const uint32_t s   = blockIdx.y;
    const uint32_t bos = (uint32_t)cu[s];
    const uint32_t eot = (uint32_t)cu[s + 1];
    const uint32_t ctx = ngram - 1u;
    if (eot <= bos) return;
    const int32_t slot = sidx ? sidx[s] : (int32_t)s;
    if (slot < 0) return;

    const uint32_t slen = eot - bos;
    const bool warm = !hini || hini[s] != 0;
    const long long o = nacc ? (long long)nacc[s] - 1 : 0;
    const uint32_t lt = blockIdx.x * kNgThreads + threadIdx.x;

    __shared__ long long s_mult[kNgMaxShift];
    __shared__ long long s_vsz[32];
    __shared__ long long s_off[32];
    __shared__ uint64_t s_r32[32];
    __shared__ uint64_t s_inv2[32];
    __shared__ int32_t s_out[kNgThreads * 16];

    if (threadIdx.x < ngram && threadIdx.x < kNgMaxShift) s_mult[threadIdx.x] = mult[threadIdx.x];
    if (heads <= 32u && threadIdx.x < heads) {
        const long long dv = vsz[threadIdx.x];
        s_vsz[threadIdx.x] = dv;
        s_off[threadIdx.x] = off[threadIdx.x];
        if (dv > 1LL && (uint64_t)dv < (1ULL << 30)) {
            const uint64_t d = (uint64_t)dv;
            s_r32[threadIdx.x] = (1ULL << 32) % d;
            s_inv2[threadIdx.x] = ((1ULL << 63) / d) << 1;
        } else {
            s_inv2[threadIdx.x] = 0ULL;
        }
    }
    __syncthreads();

    const bool coalesce = (heads <= 16u && (heads & 3u) == 0u && ids_ld == heads &&
                           (!ahead || ahead_ld == heads) &&
                           (((uintptr_t)ids & 15u) == 0u) &&
                           (!ahead || ((uintptr_t)ahead & 15u) == 0u));

    const uint32_t reach = slen + ((ahead && s + 1u == gridDim.y) ? n_ahead : 0u);
    if (lt < reach) {
        const uint32_t t = bos + lt;
        long long prev[kNgMaxShift];
        for (uint32_t i = 0; i < ctx; ++i)
            prev[i] = warm ? (long long)state[(long long)slot * W + o + i] : eos;

        const uint32_t p = ctx + lt;
        long long sh[kNgMaxShift];
        sh[0] = (long long)tok[t];
        bool cut = false;
        for (uint32_t k = 1; k < ngram; ++k) {
            if (cut || sh[k - 1] == eos) { cut = true; sh[k] = eos; continue; }
            const uint32_t q = p - k;
            sh[k] = q < ctx ? prev[q] : (long long)tok[bos + (q - ctx)];
        }

        long long mixed = 0;
        int blk = -1;
        for (uint32_t k = 0; k < ngram; ++k) {
            const long long mk = (k < kNgMaxShift) ? s_mult[k] : mult[k];
            const long long term = ng_wrap_mul(sh[k], mk);
            mixed = k == 0 ? term : (mixed ^ term);
            if (k == 0) continue;
            ++blk;
            int32_t* const row = coalesce ? (s_out + threadIdx.x * heads)
                                          : (lt < slen ? ids + (long long)t * ids_ld
                                                       : ahead + (long long)(lt - slen) * ahead_ld);
            for (uint32_t j = 0; j < per; ++j) {
                const uint32_t h = (uint32_t)blk * per + j;
                if (heads <= 32u) {
                    row[h] = (int32_t)(ng_floor_mod_fast(mixed, s_vsz[h], s_r32[h], s_inv2[h]) + s_off[h]);
                } else {
                    row[h] = (int32_t)(ng_floor_mod(mixed, vsz[h]) + off[h]);
                }
            }
        }
    }

    if (coalesce) {
        __syncthreads();
        const uint32_t base_lt = blockIdx.x * kNgThreads;
        const uint32_t vec_per_row = heads >> 2;
        if (base_lt < slen) {
            const uint32_t n_in = min((uint32_t)kNgThreads, slen - base_lt);
            const uint32_t total_v = n_in * vec_per_row;
            int4* const dst = (int4*)(ids + (long long)(bos + base_lt) * ids_ld);
            const int4* const src = (const int4*)s_out;
            for (uint32_t i = threadIdx.x; i < total_v; i += kNgThreads) dst[i] = src[i];
        }
        if (ahead && s + 1u == gridDim.y && base_lt + kNgThreads > slen && base_lt < reach) {
            const uint32_t a_start = (slen > base_lt) ? (slen - base_lt) : 0u;
            const uint32_t a_end = min((uint32_t)kNgThreads, reach - base_lt);
            const uint32_t n_ah = a_end - a_start;
            const uint32_t total_v = n_ah * vec_per_row;
            int4* const dst = (int4*)(ahead + (long long)(base_lt + a_start - slen) * ahead_ld);
            const int4* const src = (const int4*)(s_out + a_start * heads);
            for (uint32_t i = threadIdx.x; i < total_v; i += kNgThreads) dst[i] = src[i];
        }
    }

    __syncthreads();
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    int32_t* const win = state + (long long)slot * W;
    if (nacc) {
        for (uint32_t k = 0; k + 1 < ctx; ++k)
            win[k] = warm ? win[o + k + 1] : (int32_t)eos;
        for (uint32_t t = 0; t < slen && ctx - 1u + t < W; ++t) win[ctx - 1u + t] = tok[bos + t];
        return;
    }
    long long keep[kNgMaxShift];
    for (uint32_t k = 0; k < ctx; ++k) {
        const long long src = (long long)slen - (long long)ctx + (long long)k;
        keep[k] = src >= 0 ? (long long)tok[bos + src]
                           : (warm ? (long long)win[o + src + ctx] : eos);
    }
    for (uint32_t k = 0; k < ctx; ++k) win[k] = (int32_t)keep[k];
}

template <class CH>
__global__ __launch_bounds__(kNgThreads)
void ngram_ids_kernel(NGRAM_IDS_PARAMS) {
    if (CH::on) r2d_chain_wait();
    ngram_ids_body(tok, state, cu, mult, vsz, off, sidx, hini, nacc, ids, heads, ngram, per, W, eos,
                   ids_ld, ahead, n_ahead, ahead_ld);
    if (CH::on) r2d_chain_done();
}
#undef NGRAM_IDS_PARAMS

}  // namespace

enum { NG_TOK = 0, NG_STATE, NG_CU, NG_MULT, NG_VSZ, NG_OFF, NG_CIDX, NG_HINIT, NG_NACC, NG_IDS,
       NG_AHEAD };

extern "C" int r2d_rad_ngram_ids(const RadArgs* a, RadStream stream) {
    const RadTensor* tok  = r2d_opt(a, NG_TOK);
    const RadTensor* st   = r2d_opt(a, NG_STATE);
    const RadTensor* cu   = r2d_opt(a, NG_CU);
    const RadTensor* mult = r2d_opt(a, NG_MULT);
    const RadTensor* vsz  = r2d_opt(a, NG_VSZ);
    const RadTensor* off  = r2d_opt(a, NG_OFF);
    const RadTensor* cidx = r2d_opt(a, NG_CIDX);
    const RadTensor* hini = r2d_opt(a, NG_HINIT);
    const RadTensor* nacc = r2d_opt(a, NG_NACC);
    const RadTensor* ids  = r2d_opt(a, NG_IDS);
    const RadTensor* ahd  = r2d_opt(a, NG_AHEAD);
    if (!tok || !st || !cu || !mult || !vsz || !off || !ids) return R2D_NO(RAD_E_INVAL);
    if (tok->dtype != RAD_I32 || st->dtype != RAD_I32 || ids->dtype != RAD_I32)
        return R2D_NO(RAD_E_DTYPE);
    if (cu->dtype != RAD_I32) return R2D_NO(RAD_E_DTYPE);
    if (mult->dtype != RAD_I64 || vsz->dtype != RAD_I64 || off->dtype != RAD_I64)
        return R2D_NO(RAD_E_DTYPE);
    if (!r2d_contig(tok) || !r2d_contig(st) || !r2d_contig(cu)) return R2D_NO(RAD_E_STRIDE);

    const long long M     = r2d_geti_or(a, "M", 0);
    const long long heads = r2d_geti_or(a, "heads", 0);
    const long long ngram = r2d_geti_or(a, "ngram", 0);
    const long long eos   = r2d_geti_or(a, "eos", -1);
    if (M <= 0 || heads <= 0 || ngram < 2 || eos < 0) return R2D_NO(RAD_E_SHAPE);
    if (ngram > kNgMaxShift) return R2D_NO(RAD_E_UNSUPPORTED);
    if (heads % (ngram - 1)) return R2D_NO(RAD_E_SHAPE);
    const long long per = heads / (ngram - 1), ctx = ngram - 1;

    long long rows = 0;
    const long long ids_ld = r2d_rows_pitch(ids, heads, &rows);
    if (ids_ld < 0 || rows <= 0) return R2D_NO(RAD_E_STRIDE);
    const long long T = rows;
    long long A = 0, ahead_ld = heads;
    if (ahd) {
        if (ahd->dtype != RAD_I32) return R2D_NO(RAD_E_DTYPE);
        ahead_ld = r2d_rows_pitch(ahd, heads, &A);
        if (ahead_ld < 0) return R2D_NO(RAD_E_STRIDE);
    }
    if (r2d_numel(tok) < T + A) return R2D_NO(RAD_E_SHAPE);
    if (r2d_numel(mult) < ngram || r2d_numel(vsz) < heads || r2d_numel(off) < heads)
        return R2D_NO(RAD_E_SHAPE);

    const long long N = r2d_numel(cu) - 1;
    if (N <= 0) return R2D_NO(RAD_E_SHAPE);
    const long long W = st->rank >= 2 ? r2d_dim(st, (int)st->rank - 1) : ctx;
    if (W < ctx) return R2D_NO(RAD_E_SHAPE);

    const uint32_t tiles = (uint32_t)((T + A + kNgThreads - 1) / kNgThreads);
#define R2D_NGI(CH_)                                                                             \
    R2D_EMIT(stream, ngram_ids_kernel<CH_>, dim3(tiles, (uint32_t)N), dim3(kNgThreads),         \
             0,                                                                                  \
             (const int32_t*)r2d_addr(tok), (int32_t*)r2d_addr(st),                              \
             (const int32_t*)r2d_addr(cu), (const long long*)r2d_addr(mult),                     \
             (const long long*)r2d_addr(vsz), (const long long*)r2d_addr(off),                   \
             cidx ? (const int32_t*)r2d_addr(cidx) : nullptr,                                    \
             hini ? (const int32_t*)r2d_addr(hini) : nullptr,                                    \
             nacc ? (const int32_t*)r2d_addr(nacc) : nullptr,                                    \
             (int32_t*)r2d_addr(ids), (uint32_t)heads, (uint32_t)ngram,                          \
             (uint32_t)per, (uint32_t)W, eos, (uint32_t)ids_ld,                                  \
             A > 0 ? (int32_t*)r2d_addr(ahd) : nullptr, (uint32_t)A,                             \
             (uint32_t)ahead_ld)
    const int rc = r2d_geti_or(a, "chain", 0) != 0 && T <= 64 ? R2D_NGI(r4dchain)
                                                               : R2D_NGI(R2dUnchained);
#undef R2D_NGI
    return rc;
}
