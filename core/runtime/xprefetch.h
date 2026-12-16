/* xprefetch.h -- next-layer expert prefetch at decode: what the host half (xprefetch.cpp) and the
 * kernels (xprefetch.hip) share.
 *
 * Under expert-tiered placement, a routed layer's GEMMs read off-card experts from the pinned host
 * pool across the link. A layer's router input predicts the next routed layer's choice well, so at
 * each routed layer the prefetch applies the next layer's router to this layer's router input,
 * copies the likeliest pinned-pool experts onto the card with the DMA engine, and points the next
 * layer's weight tables at the copies just before its GEMMs.
 *
 * Results never change: a copy holds the bytes of the pool slot it came from, and an entry is
 * redirected only where it still names that slot (compare-and-swap; a heat-engine move wins) and
 * only once the copy has landed. Late copies go unused; nothing waits for them.
 *
 * Pieces, per routed layer l predicting l+1:
 *   - at l's router input (Ctx::xp_predict): on its own stream, riding behind the compute dispatch
 *     that reads the input, xp_logits applies l+1's router and xp_plan writes the chosen copies to
 *     a mailbox in pinned host memory;
 *   - after l's routed down GEMM (Ctx::xp_mark): a ride on the compute stream that the DMA list
 *     polls, so the copies cross the link under l+1's attention, not under l's streamed experts;
 *   - a host thread hands each mailbox to the prefetch DMA queue: wait for the mark, copy, then
 *     write the request number to the group's done word;
 *   - before l+1's routed GEMMs (Ctx::xp_step, compute stream): restore the previous layer's
 *     entries (its GEMMs are earlier in the stream) and redirect l+1's if the done word matches.
 * The ring holds kXpGroups layers of kXpSlots copies; a group is reused three layers later, after
 * the step that restored its entries. */
#pragma once
#include <cstdint>

namespace rad {

constexpr int kXpSlots    = 2;    /* copies a layer: the link fits about two units between the marks */
constexpr int kXpGroups   = 3;
constexpr int kXpMaxRows  = 16;   /* decode passes; a wider pass makes no prediction */
constexpr int kXpMaxK     = 16;
constexpr int kXpMaxNe    = 512;
constexpr int kXpMaxPools = 4;
constexpr int kXpParts    = 4;    /* the weights one expert's unit is made of */

/* One copied unit: its table entries, what they held and what they hold while patched, and where
 * the layer's routing counts say whether the step used it. */
struct XpRec {
    void**  ent[kXpParts];
    void*   oldv[kXpParts];
    void*   newv[kXpParts];
    int32_t place;
    int32_t pad;
};
struct XpJob {
    uint64_t src, dst, bytes, tag;    /* tag: the request's number, written after the rest */
};
/* A group's mailbox, in pinned host memory: xp_plan writes the jobs, then `seq`. */
struct XpBox {
    XpJob             jobs[kXpSlots];
    int32_t           n;
    volatile uint32_t seq;
};
struct XpPools {
    uint64_t lo[kXpMaxPools], hi[kXpMaxPools], stride[kXpMaxPools];
    int32_t  n;
};
/* Real prefetch accounting: `stepped` counts table-entry compare-and-swap transitions the step
 * applied (patches that landed and matched), `hit` counts those whose expert the layer routed;
 * `planned` counts units planned. A dropped or late copy and a failed CAS are never stepped. */
struct XpStats {
    unsigned int stepped, hit, planned, pad;
};

#if defined(__HIPCC__)
#define RAD_XP_HD __host__ __device__
#else
#define RAD_XP_HD
#endif

/* Accounting for one xp_step patch: `prior` is what its compare-and-swap returned and `expected`
 * what it tried to replace. A successful CAS applied the patch; it is a hit only when the current
 * routing-counts row says the layer routed the expert. */
struct XpCasAccount {
    bool stepped;
    bool hit;
};
RAD_XP_HD inline XpCasAccount xp_cas_account(unsigned long long prior, unsigned long long expected,
                                   const int32_t* cnt, int32_t place) {
    XpCasAccount a{prior == expected, false};
    a.hit = a.stepped && cnt && place >= 0 && cnt[place] > 0;
    return a;
}

/* Whether xp_step may patch this layer: the DMA list wrote the request number after its copies,
 * so a late or dropped copy leaves `done` behind and no patch is applied. */
RAD_XP_HD inline bool xp_patches_ready(uint32_t done, uint32_t seq) { return done == seq; }

/* One payoff window: the counters moved since the previous snapshot, whether the window is judged,
 * and whether its hit share falls under `min_use`. A window with no stepped entries never rests
 * (there is no division by zero, and fewer than `min_judged` patches is not judged). */
struct XpWindowJudge {
    uint32_t stepped = 0, hit = 0;
    bool     judged = false, rest = false;
    double   use = 0.0;
};
inline XpWindowJudge xp_judge_window(uint32_t stepped, uint32_t prev_stepped, uint32_t hit,
                                     uint32_t prev_hit, bool judge, uint32_t min_judged,
                                     double min_use) {
    XpWindowJudge w;
    w.stepped = stepped - prev_stepped;
    w.hit = hit - prev_hit;
    w.judged = judge && w.stepped > 0 && w.stepped >= min_judged;
    if (w.judged) {
        w.use = (double)w.hit / (double)w.stepped;
        w.rest = (double)w.hit < min_use * (double)w.stepped;
    }
    return w;
}

/* Device bytes the prefetch takes for `layers` routed layers with largest expert unit `unit` bytes:
 * the ring and its side buffers (exactly what Ctx::xp_open allocates), each rounded to the card's
 * 2 MiB allocation grain. */
inline int64_t xp_device_bytes(int64_t unit, int64_t layers) {
    constexpr int64_t kGrain = (int64_t)2 << 20;
    auto grains = [](int64_t b) { return (b + kGrain - 1) / kGrain * kGrain; };
    const int64_t ring  = (int64_t)kXpGroups * kXpSlots * unit;
    const int64_t small = (int64_t)sizeof(XpRec) * kXpGroups * kXpSlots + 4 * kXpGroups + (int64_t)sizeof(XpStats) +
                          4 * (int64_t)kXpGroups * kXpMaxRows * kXpMaxNe + layers * kXpMaxNe * kXpParts * 8 +
                          layers * kXpMaxNe * 4;
    return grains(ring) + grains(small);
}

}  /* namespace rad */

extern "C" int rad_xp_logits_launch(const uint16_t* h, const uint16_t* w, float* logits, uint32_t rows,
                                    uint32_t n_embd, uint32_t ne, void* stream);
extern "C" int rad_xp_plan_launch(const float* logits, uint32_t rows, uint32_t ne, uint32_t k,
                                  void** const* map, const int32_t* place, const int32_t* cnt,
                                  rad::XpPools pools, uint64_t ring, uint64_t ring_stride, rad::XpRec* rec,
                                  int32_t* nrec, rad::XpBox* box, uint32_t seq, rad::XpStats* stats,
                                  void* stream);
extern "C" int rad_xp_step_launch(const rad::XpRec* rrec, const int32_t* rn, const rad::XpRec* prec,
                                  const int32_t* pn, const uint32_t* done, uint32_t seq,
                                  const int32_t* cnt, rad::XpStats* stats, void* stream);
