# Measuring a win smaller than the rig's own noise

This file is **parked**: it records a protocol that is designed but not run. Read it before
spending GPU hours to prove a change worth a few percent, and read §2 before believing any A/B
number this project has produced from a single ordered pair.

## 1. The floor this rig has

F8 pair2 (Qwen4-35B-A3B IQ4R-V4 DFlash2 on gfx1030 16 GB, 6 balanced AB/BA pairs, 12 arms, same
image pair, same config, 30 s cooldown) put `decodeMean` at 135.16 tok/s median for base against
127.44 for the change. The paired deltas are +21.83, -21.19, -12.23, +1.66, +0.16, -6.36 tok/s: mean
-2.69, SD 14.7, SE 5.99. **1.96 SE is 8.7% of the base median** (2 SE is 8.9%), and the t(5)
95% CI is +/-12.0 tok/s, also 8.9% of it. That is the resolution of a 6-pair design on this card,
and it is why that run's verdict is "no detectable difference; inconclusive under ~8.7%", not
"tie".

Two consequences:

- A change whose expected effect is under that floor cannot be settled by repeating the same
  design. More pairs, not more care, is what buys resolution: SE falls as `1/sqrt(pairs)`.
- A change that pays in a quantity you can count instead of in tok/s (bytes moved, slots starved,
  MiB resident) does not need a timing experiment. F11 was decided that way: H2D 779 -> 71 MiB and
  759 -> 36 MiB on the two idle cells with TTFT -10.8% and -22.7%, both A cells and the control
  cell unchanged. That is a mechanism with its cost named, not a 5% that needs 5 hours.

## 2. The order bias: why one AB and one BA is not a pair

In the same F8 run the arm that ran **second** in each pair was faster in 6 of 6 pairs: +10.6 tok/s
on average (t = 2.74, df = 5; sign test 6/6, p = 0.031). That is the size of the effect being
looked for, and the run cannot separate it from the change: an unbalanced design can manufacture a
win out of nothing, and a balanced one with 3 pairs an order cannot be trusted under ~10%.

The covariate does not rescue it either. In F8 `slab_slots` rose monotonically through the suite,
so it tracked position rather than arm, and an ANCOVA on it (F8's: `is_main` = -5.39 +/- 9.76
tok/s, t = -1.25, ns, R2 = 0.738 with `slab_slots`) is adjusting something collinear with the term
it cannot fit. A design under ~10% must therefore measure position explicitly: `A B B A` inside one
pair, not `A B` and `B A` across two.

## 3. The protocol, when a 5% is worth 5 hours

- **Pair**: `A B B A`, four consecutive arms, fresh container each, same image/config, 30 s
  cooldown between arms, active GPU watchdog (ring timeout, GPU reset, VM fault abort the suite),
  and the desktop's VRAM read before each arm.
- **Cells**: the F8 five (chat #1/#2, code #1/#2, prefill #1); no new prompts mid-suite.
- **Pairs**: the block contrast is second-position minus first-position within a pair, and arm
  within the pair, so a pair yields both terms with no model to argue about. 12 such pairs
  (48 arms) halve F8's paired SE and put the floor at about 6%. That still does not resolve 5%:
  the arithmetic for a 5% floor is `pairs = (8.7/5)^2 x 6` = 18 pairs, 72 arms, about 7.2 h.
  Run 12 when a 6% answer is enough and 18 for the 5%.
- **Statistics**: report the per-cell paired median and mean delta with its t-CI, W/L, and the
  permutation p; the second-position contrast beside the arm contrast; and, if a covariate is
  wanted, fit it on the raw per-arm response (`y ~ arm + order + slab_slots` with a per-pair
  intercept), never on the paired delta, where `arm` is constant by construction.
- **Counters**: `/stats` before and after every arm (H2D/D2H, promotions/demotions, dispatches,
  `starved_slab`, flex MiB), dmesg tail and peak junction per arm.
- **Cost**: 48 arms at an estimated ~6 min each (container start, model load, five cells) is
  **~4.8 h of GPU**, plus ~30 min of analysis. For scale: F8's lighter 12-arm design took 11.5 min
  end to end (f8-driver.log, 22:40:53Z to 22:52:26Z, 30 s cooldowns included), so the cost is the
  arm count and the model loads, not the decode work.

## 4. The gate

Run it only when both hold: the expected effect is at least the floor the chosen pair count buys,
and the answer changes whether the change merges. If the mechanism already shows the win and its
cost, say so and stop: a design that cannot move a decision is hours of thermal cycles. If the
effect is under the floor and the mechanism is plausible but unproven, record it as **inconclusive
under the floor, decided by mechanism**, name the missing measurement, and do not buy a verdict
with an experiment that cannot reach it.
