/* xprefetch_test.cpp -- the expert prefetch's real accounting (stepped/hit CAS outcomes) and its
 * payoff judge, on the host. The kernel calls the same inline decision helpers in
 * core/runtime/xprefetch.h; this file drives them over table entries and routing-count rows the
 * way xp_step and xp_judge do. */
#include "rad_test.h"

#include "runtime/xprefetch.h"

#include <atomic>
#include <cstdint>
#include <deque>
#include <vector>

using namespace rad;

namespace {

static_assert(sizeof(void*) == 8, "xp_step's table patches hold 64-bit pointers");

/* Small mirror of xp_plan's record layout for one layer: `vals` are the table entries and each
 * XpRec's ent[q] points into them. A plan copies from oldv to newv only for non-null entries. */
static void* xp_ptr(uint64_t v) { return reinterpret_cast<void*>(static_cast<uintptr_t>(v)); }
static uint64_t xp_val(const void* p) { return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p)); }

struct StepFixture {
    std::deque<void*>    vals;   /* stable addresses for the records' ent pointers */
    std::vector<XpRec>   rec;

    /* Adds a unit whose `n_parts` non-null entries hold `oldv` and are planned to become `newv`. */
    int add(int n_parts, const uint64_t* oldv, const uint64_t* newv, int32_t place) {
        const int r = (int)rec.size();
        rec.push_back(XpRec{});
        for (int q = 0; q < kXpParts; ++q) {
            if (q >= n_parts) {
                rec[(size_t)r].ent[q] = nullptr;
                rec[(size_t)r].oldv[q] = nullptr;
                rec[(size_t)r].newv[q] = nullptr;
                continue;
            }
            vals.push_back(xp_ptr(oldv[q]));
            rec[(size_t)r].ent[q] = &vals.back();
            rec[(size_t)r].oldv[q] = xp_ptr(oldv[q]);
            rec[(size_t)r].newv[q] = xp_ptr(newv[q]);
        }
        rec[(size_t)r].place = place;
        rec[(size_t)r].pad = 0;
        return r;
    }
};

/* Host run of one xp_step patch pass: gated by done/seq, then each non-null entry does the same
 * compare-and-swap as the kernel and accounts through xp_cas_account. */
void run_step(StepFixture& f, uint32_t done, uint32_t seq, const int32_t* cnt, XpStats& stats) {
    if (!xp_patches_ready(done, seq)) return;
    for (const XpRec& r : f.rec) {
        for (int q = 0; q < kXpParts; ++q) {
            if (!r.ent[q]) continue;
            void* expected = r.oldv[q];
            void* prior = expected;
            __atomic_compare_exchange_n(r.ent[q], &prior, r.newv[q], false, __ATOMIC_SEQ_CST,
                                        __ATOMIC_SEQ_CST);
            const XpCasAccount a = xp_cas_account(xp_val(prior), xp_val(expected), cnt, r.place);
            if (a.stepped) ++stats.stepped;
            if (a.hit) ++stats.hit;
        }
    }
}

}  /* namespace */

/* A successful CAS is a stepped entry; only a stepped entry whose expert the layer routed is a
 * hit. A failed CAS (the entry moved under the plan) is neither and leaves the winner in place;
 * null entries are untouched. */
TEST(xp_step_accounts_real_cas_hits_and_failures_per_entry) {
    StepFixture f;
    const uint64_t a_old[2] = { 0x100, 0x200 }, a_new[2] = { 0x900, 0xa00 };
    const uint64_t b_old[1] = { 0x300 }, b_new[1] = { 0xb00 };
    const uint64_t c_old[2] = { 0x400, 0x500 }, c_new[2] = { 0xc00, 0xd00 };
    const int32_t cnt[4] = { 0, 3, 0, 1 };   /* places: 0 unrouted, 1 routed, 2 unrouted, 3 routed */

    /* Unit a: two entries, expert routed -> two stepped, two hit. */
    f.add(2, a_old, a_new, 1);
    /* Unit b: one entry, expert unrouted -> one stepped, no hit. */
    f.add(1, b_old, b_new, 0);
    /* Unit c: entry 0 already moved by a heat-engine move, entry 1 still oldv, expert routed.
     * Only entry 1 applies: one stepped, one hit; entry 0 keeps the mover's value. */
    const int c = f.add(2, c_old, c_new, 3);
    /* Point c's first table entry at a live winning value through its own slot. */
    void* winner = xp_ptr(0x777);
    f.rec[(size_t)c].ent[0] = &winner;

    XpStats stats{};
    run_step(f, 7, 7, cnt, stats);
    CHECK_EQ(stats.stepped, 4u);
    CHECK_EQ(stats.hit, 3u);
    CHECK_EQ(xp_val(*f.rec[0].ent[0]), 0x900ull);
    CHECK_EQ(xp_val(*f.rec[0].ent[1]), 0xa00ull);
    CHECK_EQ(xp_val(*f.rec[1].ent[0]), 0xb00ull);
    CHECK_EQ(xp_val(winner), 0x777ull);
    CHECK_EQ(xp_val(*f.rec[(size_t)c].ent[1]), 0xd00ull);
}

/* No current routing row, a negative place or a zero/negative count still steps a successful CAS
 * but cannot be a hit. Multiple table entries of one routed expert each count as their own CAS. */
TEST(xp_step_hit_needs_a_routed_place_in_the_current_counts_row) {
    const uint64_t oldv[1] = { 0x10 }, newv[1] = { 0x20 };

    XpStats no_row{};
    StepFixture f0;
    f0.add(1, oldv, newv, 0);
    run_step(f0, 1, 1, nullptr, no_row);
    CHECK_EQ(no_row.stepped, 1u);
    CHECK_EQ(no_row.hit, 0u);

    const int32_t row[2] = { 0, 0 };
    XpStats negative_place{};
    StepFixture f1;
    f1.add(1, oldv, newv, -1);
    run_step(f1, 1, 1, row, negative_place);
    CHECK_EQ(negative_place.stepped, 1u);
    CHECK_EQ(negative_place.hit, 0u);

    XpStats zero_count{};
    StepFixture f2;
    f2.add(1, oldv, newv, 1);
    run_step(f2, 1, 1, row, zero_count);
    CHECK_EQ(zero_count.stepped, 1u);
    CHECK_EQ(zero_count.hit, 0u);

    const int32_t neg[1] = { -2 };
    XpStats negative_count{};
    StepFixture f4;
    f4.add(1, oldv, newv, 0);
    run_step(f4, 1, 1, neg, negative_count);
    CHECK_EQ(negative_count.stepped, 1u);
    CHECK_EQ(negative_count.hit, 0u);

    const int32_t routed[1] = { 2 };
    XpStats per_entry{};
    StepFixture f3;
    const uint64_t old2[2] = { 0x30, 0x40 }, new2[2] = { 0x50, 0x60 };
    f3.add(2, old2, new2, 0);
    run_step(f3, 1, 1, routed, per_entry);
    CHECK_EQ(per_entry.stepped, 2u);
    CHECK_EQ(per_entry.hit, 2u);
}

/* A dropped or late copy leaves `done` behind the request number, so no table entry changes and
 * neither stepped nor hit moves, even when every entry still matches and the expert was routed. */
TEST(xp_step_dropped_and_late_copies_do_not_step_or_hit) {
    const int32_t cnt[1] = { 5 };
    const uint64_t oldv[2] = { 0x100, 0x200 }, newv[2] = { 0x900, 0xa00 };
    StepFixture f;
    f.add(2, oldv, newv, 0);

    XpStats dropped{};
    run_step(f, 6, 7, cnt, dropped);   /* a previous request's done word */
    CHECK_EQ(dropped.stepped, 0u);
    CHECK_EQ(dropped.hit, 0u);
    CHECK_EQ(xp_val(*f.rec[0].ent[0]), oldv[0]);
    CHECK_EQ(xp_val(*f.rec[0].ent[1]), oldv[1]);

    XpStats late{};
    run_step(f, 0, 7, cnt, late);      /* request never landed before this step */
    CHECK_EQ(late.stepped, 0u);
    CHECK_EQ(late.hit, 0u);
    CHECK_EQ(xp_val(*f.rec[0].ent[1]), oldv[1]);

    /* The same seq with done equal to zero is ready, and then the patch applies. */
    CHECK(xp_patches_ready(0, 0));
    XpStats zero_seq{};
    run_step(f, 0, 0, cnt, zero_seq);
    CHECK_EQ(zero_seq.stepped, 2u);
    CHECK_EQ(zero_seq.hit, 2u);
    CHECK_EQ(xp_val(*f.rec[0].ent[1]), newv[1]);
}

/* The judge measures hits over stepped entries in the window, ignores windows below the minimum,
 * does not judge the fresh window after a rest, and treats a zero stepped delta as no judgement. */
TEST(xp_judge_window_boundaries_rest_and_zero_cases) {
    /* Below kXpMinJudged (512): not judged even with zero hits. */
    XpWindowJudge low = xp_judge_window(511, 0, 0, 0, true, 512, 0.30);
    CHECK(!low.judged);
    CHECK(!low.rest);
    CHECK_EQ(low.stepped, 511u);
    CHECK_EQ(low.use, 0.0);

    /* Exactly the minimum: 153/512 is under 30%, 154/512 is over it. */
    XpWindowJudge rest = xp_judge_window(512, 0, 153, 0, true, 512, 0.30);
    CHECK(rest.judged);
    CHECK(rest.rest);
    CHECK_EQ(rest.stepped, 512u);
    CHECK_EQ(rest.hit, 153u);
    CHECK(rest.use < 0.30);

    XpWindowJudge keep = xp_judge_window(512, 0, 154, 0, true, 512, 0.30);
    CHECK(keep.judged);
    CHECK(!keep.rest);
    CHECK(keep.use > 0.30);

    /* Exactly the threshold (30%) is not under it. */
    XpWindowJudge exact = xp_judge_window(1000, 0, 300, 0, true, 512, 0.30);
    CHECK(exact.judged);
    CHECK(!exact.rest);
    CHECK_EQ(exact.use, 0.30);

    /* The first fresh window after a rest is not judged; the next one may rest. */
    XpWindowJudge fresh = xp_judge_window(2048, 0, 0, 0, false, 512, 0.30);
    CHECK(!fresh.judged);
    CHECK(!fresh.rest);
    XpWindowJudge after = xp_judge_window(2048, 0, 0, 0, true, 512, 0.30);
    CHECK(after.judged);
    CHECK(after.rest);

    /* Deltas measure only the window since the previous snapshot. */
    XpWindowJudge delta = xp_judge_window(1512, 1000, 353, 200, true, 512, 0.30);
    CHECK(delta.judged);
    CHECK(delta.rest);
    CHECK_EQ(delta.stepped, 512u);
    CHECK_EQ(delta.hit, 153u);

    /* Zero stepped delta is never judged or rested, including with min_judged = 0. */
    XpWindowJudge zero = xp_judge_window(1000, 1000, 200, 200, true, 0, 0.30);
    CHECK(!zero.judged);
    CHECK(!zero.rest);
    CHECK_EQ(zero.stepped, 0u);
    CHECK_EQ(zero.use, 0.0);
}

/* The judge's denominator is real stepped entries: dropped/late copies and failed CASes leave it
 * out. A window of 511 applied entries stays unjudged; 512 applied entries with 30% routed do not
 * rest, and 153/512 does. */
TEST(xp_judge_ignores_dropped_late_and_failed_cas_entries) {
    const int32_t routed[1] = { 1 };
    const uint64_t oldv[1] = { 0x10 }, newv[1] = { 0x20 };

    /* One planned record whose copy is dropped (done behind seq) steps nothing. */
    StepFixture dropped;
    dropped.add(1, oldv, newv, 0);
    XpStats stats{};
    run_step(dropped, 9, 10, routed, stats);
    CHECK_EQ(stats.stepped, 0u);
    CHECK_EQ(stats.hit, 0u);

    /* 511 applied routed entries plus the dropped one are still below the 512 judge minimum. */
    StepFixture applied;
    for (int i = 0; i < 511; ++i) applied.add(1, oldv, newv, 0);
    run_step(applied, 10, 10, routed, stats);
    CHECK_EQ(stats.stepped, 511u);
    CHECK_EQ(stats.hit, 511u);
    XpWindowJudge under = xp_judge_window(stats.stepped, 0, stats.hit, 0, true, 512, 0.30);
    CHECK(!under.judged);
    CHECK(!under.rest);

    /* 512 applied entries, only 140 of them routed (27.3%, below 30%), plus 200 entries whose
     * CAS fails because a heat-engine move won. The failures are neither stepped nor hit: the
     * real window rests, while counting planned copies and their routed old values would have
     * reported 340/712 and kept going. */
    StepFixture mixed_failed;
    void* moved[200];
    for (int i = 0; i < 200; ++i) moved[i] = xp_ptr(0x999);
    for (int i = 0; i < 200; ++i) {
        mixed_failed.add(1, oldv, newv, 0);
        mixed_failed.rec.back().ent[0] = &moved[i];
    }
    XpStats mixed_stats{};
    StepFixture mixed_routed, mixed_not;
    for (int i = 0; i < 140; ++i) mixed_routed.add(1, oldv, newv, 0);
    const int32_t zero[1] = { 0 };
    for (int i = 0; i < 372; ++i) mixed_not.add(1, oldv, newv, 0);
    run_step(mixed_routed, 1, 1, routed, mixed_stats);
    run_step(mixed_not, 1, 1, zero, mixed_stats);
    /* The 200 failed CASes see the routed row but change neither counter nor moved[i]. */
    run_step(mixed_failed, 1, 1, routed, mixed_stats);
    CHECK_EQ(mixed_stats.stepped, 512u);
    CHECK_EQ(mixed_stats.hit, 140u);
    for (int i = 0; i < 200; ++i) CHECK_EQ(xp_val(moved[i]), 0x999ull);
    XpWindowJudge rest = xp_judge_window(mixed_stats.stepped, 0, mixed_stats.hit, 0, true, 512, 0.30);
    CHECK(rest.judged);
    CHECK(rest.rest);
    CHECK(rest.use < 0.30);
}

/* The counters are unsigned 32-bit; a window that spans a wrap-around still measures the true
 * delta by unsigned subtraction (e.g. 100 steps before wrap and 600 after gives 700, judged). */
TEST(xp_judge_window_unsigned_counter_wrap_around) {
    XpWindowJudge w = xp_judge_window(600, 0xffffff9cu, 250, 0xffffff9cu, true, 512, 0.30);
    CHECK_EQ(w.stepped, 700u);
    CHECK_EQ(w.hit, 350u);
    CHECK(w.judged);
    CHECK(!w.rest);
    CHECK(w.use > 0.49 && w.use < 0.51);

    XpWindowJudge low = xp_judge_window(1, 0xfffffff0u, 0, 0xfffffff0u, true, 512, 0.30);
    CHECK_EQ(low.stepped, 17u);
    CHECK(!low.judged);
}
