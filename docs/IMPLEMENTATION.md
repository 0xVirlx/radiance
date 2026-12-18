# Radiance: implementation brief

`spec.md` is the design and it is binding; read it first. This file covers the mechanical part:
where things live, how they build, and the conventions every component follows.

## The host backend is a primary target

Everything except the device kernels builds, tests and runs through the host device backend:
`cmake` with no ROCm must configure, build, test and run, and `RAD_HIP_FOUND` gates only the HIP
backend and the device kernels. A machine with no card is a complete development environment for
the core, the tools, the architecture plugins and `libref`, and the suite runs in full there.

## Layout

```
abi/              the ABI, and all a plugin compiles against. Frozen: change it deliberately
core/rad_internal.h   shared internals: logging, Geometry, constraint matching
core/util/        logging, error strings, dtype arithmetic, tensor helpers
core/device/      device backends: host, and aql (HSA queues the engine writes; HIP for memory)
core/plugin/      plugin loader, kernel registry, op schemas, selector, bucket tables
core/build/       the declare phase: builder, weight manifest, buffer plan, graph dump
core/runtime/     the run phase: RadCtx, rad_issue, the arena
core/mem/         pools, slab, KV block manager, prefix cache
core/kvstream/    streamed KV: the host mirror, the VRAM ring and its bring-up (docs/KV-STREAMING.md)
core/lora/        LoRA adapters loaded beside the base model
core/sched/       scheduler, RadBatch construction, request lifecycle
core/place/       placement planner, the mover, the heat engine
core/sample/      device sampler dispatch, the host reference chain, grammar bitmask
core/text/        tokeniser, chat template, tool parsing, detokenisation
core/mm/          image and video decoding, and the processor that turns frames into patches
core/gen/         image generation: the request and the pass driver
core/format/      the .rad reader and writer, safetensors, recipes, the imatrix, the tune cache
core/server/      HTTP: the OpenAI, Anthropic and llama-server endpoints, /metrics, the dashboard
core/server/adapters/  model/product-specific API adapters (clef, laya, mica, nemotron35, readout, systemone)
core/diag/        the startup report
core/fleet/       the YAML file `radiance --config` reads: levels, defaults, the flag table's keys
core/kld.*        the KL mode: the kld-record / kld-ref keys
core/engine*      the engine that ties them together (bringup, kv, server, draft, lora, mm, etc.); core/main.cpp is `radiance`
kernelcommon/     shared GPU kernel headers (all-reduce shims, layouts, tiling, fusion, row macros)
libref/           every op, naively and correctly, host domain: the oracle and last resort
libgeneric/       hardware-neutral HIP kernels (^gfx) loaded behind every GPU kernel library
libr4d/           the RDNA4 (gfx12xx) kernel library: kernels, rows, layouts, fusion claims
libr3d/           the RDNA3 (gfx11xx) kernel library (shares common wave32/gfx11 units with libhalo)
libr2d/           the RDNA2 (gfx103x) wave32 VALU kernel library
libhalo/          the RDNA3.5 / Strix Halo (^gfx115) WMMA kernel library
libv20/           the Vega 20 / MI60 (^gfx906) kernel library (opt-in via RAD_GPU_TARGETS)
libcdna/          the CDNA1 / MI100 (^gfx908) MFMA kernel library (opt-in via RAD_GPU_TARGETS)
libavx/           the same vocabulary in x86 SIMD, host domain: the production host kernels,
                  built on every x86-64 build because the engine refuses to serve an op that
                  resolves only to libref (without debug-accept-reference-kernels)
libquant/         the built-in quantisers rad-convert's recipes name: grids, transforms, rtn, gptq
plugin/spechub/   the draft-coupling ops (`mtp_couple_propose`, `mtp_couple_verify`, `mtp_trav_verify`,
                  `dflash_couple_propose`, `draft-coupling: on`): schemas and shapes on the host,
                  launches on the card and in a host reference
plugin/glm/       GLM-5.3-Flash's fused kernels, ops only glm5next issues
arch/<id>/        one architecture plugin per directory
tools/            rad-info, rad-convert, rad-sidecar, rad-export, rad-kbench, rad-tune,
                  rad-schemas, rad-tokcheck, rad-yaml, rad-pdf, rad-chatparse, rad-gbnf-check
cmake/            rad_add_plugin, and the package config an out-of-tree plugin find_package()s
scripts/          general-purpose harnesses and utilities (`scripts/experiments/` holds model/rig harnesses)
dashboard/        the page the engine serves at `/` (React, built by Vite into
                  core/server/dashboard_page.h)
docker/           the image build (`docker/build.sh`) and its licence collection
deploy/           compose files, chat templates, Grafana dashboards
integrations/     clients of the HTTP API (ComfyUI nodes)
data/             kernels.rkb and kernels_moe.rkb: recorded references rad-kbench replays with
                  no model. Two, because no one container declares the whole vocabulary.
                  fixtures/: per-model .rkb fixtures; recipes/: quantisation recipes;
                  vectors/: shipped control vectors, keyed <arch>-<n_embd>-<n_layers>; files may
                           lead with the model name (qwen4exp 2560x48, 2048x40; inkling2 2304x24)
docs/KERNELS.md   shipped kernel libraries and how to run rad-kbench verification/benchmarks
vendor/           llama.cpp and cpp-httplib lifts tracked in vendor/UPSTREAM (chat/jinja
                  maintained in place; remaining diffs in vendor/patches/)
tests/            ctest (`tests/gen/` holds manual offline golden generators)
```

Each directory has its own `CMakeLists.txt` and builds only what is inside it. A new top-level
directory adds its `add_subdirectory` line to the root `CMakeLists.txt`; `arch/CMakeLists.txt`
adds every architecture directory itself.

## Build

```sh
cmake -S . -B build -G Ninja           # host backend; no ROCm required
cmake --build build -j
ctest --test-dir build --output-on-failure
```

A change is done when its directory compiles and its tests pass.

## Conventions

**No Python in the engine runtime or core C++ build.** The `radiance` server binary and C++ tools
have no Python dependency (`spec.md`). Core tests are C++ and CTest; Python is restricted to
offline helpers (`scripts/`, `tools/pad_tp.py`, `tools/rad-export`, `tests/gen/`) and a small set
of opt-in CTest script checks (`tests/CMakeLists.txt`).

**C ABI at plugin boundaries, C++20 inside.** `abi/` is C and must stay compilable as C.
Everything under `core/` is C++20 and may use the standard library freely.

**Errors are values.** Return `RAD_OK` or a negative `RAD_E_*`. Do not throw across a function
that a plugin or the run phase can call. `fatal()` is for broken invariants only.

**Nothing unimplemented returns success.** An unwritten function returns `RAD_E_UNSUPPORTED` and
logs once at Warn with its own name. A stub that returns 0 produces fluent wrong output with no way
to bisect it (`spec.md` §17).

**No allocation and no synchronisation on the step path.** The arena is sized at declare. A
`malloc` needed inside `rad_arch_step` or the scheduler's per-step work is a declare-phase bug.

**Kernel scratch is per lane, each region sized by what its lane may issue.** In-order launch lets
every op on one stream share one scratch region; a second lane is a second stream and gets a second
region once the architecture names any buffer to `rad_buf_concurrent` (`Program::scratch_regions`).
Region 0 holds the program's largest device scratch (`Program::scratch_bytes`). Region 1 holds the
largest device scratch of an op the second lane may issue (`Program::scratch_bytes_lane1`, computed
in `Builder::finish_buffer_liveness`): by `Ctx::lane1_`'s rule 3 such an op touches only
concurrent buffers, so an op with any other transient buffer never runs there, and one with no
transient buffer counts. `Arena::init` takes both sizes, `arena_plan_bytes` charges both to the VRAM
budget, and startup prints them (`arena: ... device + ... scratch + ... for the second lane = ...`).
A lane-1 request larger than region 1 comes from an op that breaks rule 3 in its buffers too, so
`Ctx::issue` fails the step naming the kernel (`RAD_E_SCRATCH`) rather than let it overrun the
region. On Qwen3.8-27B with its DFlash2 drafter region 1 is 0 B against region 0's 50 MiB a card
at speculation 7 (17 MiB without speculation).

**`rad_memset_async` refuses `RAD_MEM_HOST` on a card; the host backend cannot reproduce that.**
`RAD_MEM_HOST` is pageable memory the GPU has never been shown, so the device backend returns
`RAD_E_UNSUPPORTED` naming the rule (`core/device/aql.cpp`). On the host backend all memory kinds
are the same memory, so a memset on host memory passes in a no-ROCm build and fails on a card. Use
`RAD_MEM_HOST_PINNED` or `RAD_MEM_HOST_MAPPED`, or memset on the host. `rad_memcpy_async` accepts
pageable memory but bounces it through pinned memory and waits, so a pageable copy on the step path
is a host stall.

**Kernel plugins launch with `hipLaunchKernel` and the engine dispatches them.** On a card every
stream is an HSA queue the engine owns and writes AQL packets into (`core/device/aql.cpp`). The
executable defines `hipLaunchKernel` and HIP's kernel registration hooks, so a plugin built by
hipcc needs nothing special. A plugin must not call any other HIP stream API on an engine stream:
`hipEventRecord` and `hipStreamWaitEvent` are refused by name, and anything else would hand HIP a
stream it does not own. Use `rad_event_*` and `rad_memcpy_async`.

**Comments explain the decision, not the syntax.** Say why this and not the obvious alternative,
and name the cost when there is one. `libr4d/r4d_rows.cpp` is the model.

**Naming.** `rad_` prefix on everything with external linkage. Files are named for what they
provide. `snake_case` for functions and variables, `PascalCase` for types.

## The activation arena's loan, and what idle pays

The arena is sized at declare for the largest step the plan allows. The rows a step does not need
are lent to the expert slab (`Mover::kLendArena`) and every lent slot is filled as it is lent, so
the loan's size is what a step's own H2D pays for. `Engine::arena_step` sets the loan from the
step's rows; the floor (`arena_floor_`) is the largest step lately seen and only falls after two
seconds with no step that large, because a prefill is chunks with decode steps between and lending
after every chunk would refill and recall the slab each time.

The floor used to be lowered only inside a step, so a request that finished within the two-second
hold (a large prefill with few decode steps, or with none at all, as `max_tokens: 1` does) left the
arena unlent with its fill still owed, and the next small request paid the whole burst on its first
step, in its TTFT. `arena_tick(now, /*idle=*/true)` runs in the idle step loop: once the hold has
expired it drops the floor to 0 and drives each rank's `Mover::idle_tick` (when the loan grew, and
at a 100 ms cadence when KV lending is off), so the bytes cross the link while nothing waits. F11,
Qwen4-35B-A3B IQ4R-V4 at 16 GB: the short request after a three-second idle goes from 779 to 71 MiB
of H2D and 128.6 to 114.8 ms of TTFT; after a `max_tokens: 1` prefill, 759 to 36 MiB and 118.9 to
92.0 ms. The work moves, it is not removed: over a whole run the total H2D stays in the same band
(41.7-45.6 GiB base, 42.7-46.8 GiB with the change). The control cell is where the change should do
nothing, and it does nothing: 94.6 to 100.2 and 99.7 to 114.0 ms, inside the 77.7 to 123.6 ms
spread that cell shows between runs on this rig, with the same per-request H2D in both arms
(858-882 MiB on the first request after the warmups, 44-64 on the second).

**What the guard is for.** What idle pays in addition is filling without evidence. The heat engine
ranks experts from the routing of steps that have run, and before the first step it has none, so a
fill in that window promotes unranked experts; those promotions take slab slots the prefill stager
wants, and the stager counts them (`starved of a slab slot`, `radiance:...starved_slab`). Hence
`if (idle && arena_floor_ns_ == 0) return;`. `arena_step` stamps `arena_floor_ns_` on the first
step (any step's rows are at least the initial floor of 0) and `arena_tick` restamps it when it
lowers the floor, so the guard returns only while no step has run at all: the window between
`start()` and the first token of the first request. It is a proxy for "no routing evidence yet",
not a proof of it, and it says nothing about a short step that follows a long one, which is what
the two-second hold is for.

## The boot fill: a seeded ranking, and what it is worth

A run that was given `--expert-profile` does have routing evidence before its first step, and it is
cross-boot evidence from disk rather than a guess: the same `radiance-expert-stats/1` file the
planner already warm-starts from. `HeatEngine::init` now seeds every expert's heat from its share
when `HeatParams::seed_profile` is set -- one capped dispatch's credit per share
(`share * credit_cap`), so the seed sits on `observe()`'s own scale. Decay at the shipped 0.985 has
a half-life of 46 dispatches, so the profile's vote is spent over tens of dispatches, not the first
few: it is a warm start, not a prior, and a seeded expert that is then routed consistently is
outweighed within a few dozen dispatches. A share above 1.0 is refused rather than seeded (a share
is a fraction of its layer's selections; the loader divides counts into shares without checking
their sum, and a wrapped sum would put one expert above every unit in the model). `Engine::
heat_seeded_` records that every rank that can move a unit was seeded, and only then does
`arena_tick`'s guard become `if (idle && arena_floor_ns_ == 0 && !heat_seeded_) return;`. Without
the flag nothing is seeded, `heat_seeded_` stays false and the guard is byte for byte F11's; a
container's own prefill-heavy profile is never enough to seed. Seeded heat is read wherever a heat
is read -- the fill's order, the hot cache's admission bar, the swap guards, demotion victims and
pool donors -- because it is the same ranking the engine would have reached from routing, earlier.

**F15 measured it** (`bench/f15-boot-fill/`), three images interleaved in blocks of
`base seed guard guard seed base`, four boots an arm, Qwen4-35B-A3B IQ4R-V4 at 16 GB. `base` is
F11's image, `seed` is the change, and `guard` is a third image built for the phase only: the guard
dropped and the ranking left cold, i.e. F11's unguarded build without its other differences. The
fill lands between `start()` and `/health`, so it is already paid at the first `/stats`: 652-677 MiB
and 431-447 promotions with `dispatches` still 0 in every seed and guard boot, 0 and 0 in every
base boot. The first request of the process (56-token prompt, `max_tokens: 64`) then reads:

| arm | boot fill MiB | its H2D MiB | its streamed MiB | its routed experts resident | `starved_slab` |
|---|---|---|---|---|---|
| base  | 0           | 862-940 | 1906-2340 | 94.9-95.9% | 0        |
| seed  | 652-677     | 375-447 | 1572-1939 | 95.8-96.6% | 64       |
| guard | 651-666     | 576-680 | 2036-2390 | 94.8-95.5% | 95-97    |

H2D, promotions and starvation separate the three arms with no overlap; streamed MiB and hit rate
overlap at the boundary (seed's worst boot against base's best), so they say "no worse than base,
never as bad as a cold fill". The ranking is what pays: `guard` spends the same fill bytes on the
same number of promotions and comes out *below* base's hit rate, while `seed` spends them on the
experts the request routes to -- which is why its own H2D is 490 MiB smaller and it promotes 245-294
units instead of 568-619. The cold fill pays again in churn: 778-879 swaps proposed over a boot
against the seed's 591-728 and base's 530-636, and 2068 promotions against 1716 and 1767.

**It is not a large whole-process saving, and the record should not call it one.** Cumulative H2D
at exit is 11844 MiB median for base, 11552 for seed (-2.5%) and 12661 for a cold fill (+6.9%): 650
of the seed's 11552 MiB cross before the first request instead of inside it, which is the point, and
the request's own 490 MiB is where the saving is. A first-request TTFT claim is not available: the
base image's own median reads 226 ms in the pre-review suite and 438 ms in the final one, and
stalls above 600 ms appear in all three arms and in every image (the largest is base's 7913 ms),
which is F11's unexplained flat-trace stall again.

**The cost is the one the guard was protecting against, reduced but not removed.** The fill still
takes slots the prefill stager wants: `starved_slab` on the first request is 64 in every seed boot
and 95-97 in guard against base's 0, and 91.5 against 17 over a whole run. The seed does not change
*how much* the fill starves the stager, only *which* experts the starving slots hold.

## The boot fill's floor: what the first request's swaps need

F16 (`bench/f16-stager-floor/`) closes that cost, and the mechanism is the one the numbers above
already pointed at. `Mover::balance` fills every free slot past the working reserve and the
turnover slots, and under `MoverConfig::turnover_adaptive` the turnover is only as large as the
swaps lately asked for: before the first dispatch it has been asked for nothing, so it sits at
`turnover_floor`, one step's move budget. What that means is 64 free slots -- 32 shadow + 32
turnover -- and the archived files say the same from the outside: every seed boot's
`stats_at_ready` has 32 slots of its lent range free, the boot log's "up to 160 more kept free out
of a loan" starts at 32, and the move budget is "64 moves a step". A traced boot of F15's tree (its
code plus trace lines; that trace is not archived) showed the rest: the prefill proposes no swap,
the first decode step promotes 64 units and spends all 64 slots, and the second decode step
proposes 64 more, none of which finds a slot -- exactly the 64 `starved_slab` F15 measured. A
promotion's slot comes back only when the slot the same swap demoted finishes its quarantine, two
to three dispatches later, so the reserve has to cover the burst, not the steady state.

`MoverConfig::fill_floor` is that reserve: the fill stops where `max(n_work + turn_now, fill_floor)`
free slots are (per class, and bounded by half the slots the fill can take -- `SlotPool::covered()`
less the staging ring LayerStager owns and never frees, `Mover::fillable_slots`; a staging slot
sits inside the class's target and is never in its free list, so counting the ring would bound the
floor by room no fill can have -- so a class smaller than the floor still fills). It is a floor on
the fill's room only -- the drain's target is still the working plus turnover reserve, so no
resident is dropped to rebuild it -- and it is not added to the reserve once the demand raises that
above it, which is why the mid-run idle fills are unchanged. `Engine::load_weights` sets it to
`2 * RAD_PLACE_MOVES_PER_STEP`: two dispatches at the full move budget, which is what a request's
first steps propose before the quarantine clears.

**F16 measured it** (`bench/f16-stager-floor/`), three images in blocks of
`base seed floor floor seed base`, four boots an arm, the same model and config as F15. On the
first request of the process: `starved_slab` 0 in all four floor boots against 64 [64-64] in every
seed boot and 0 in base, `h2d_mib` 411 [409-442] against seed's 383 [369-399] and base's 863
[835-884], 269 promotions against 251 and 568.5, and 96.5% of its routed experts resident against
96.5% and 95.8%. The boot fill reads 559 MiB [555-563] at `/stats` instead of 656 [649-661]: 97 MiB
of it is now the room the burst lands in, and the request buys those experts back on its own
routing, which is why its hit rate is F15's within the band.

**None of the sampled settings got both, and the phase says which target it kept.** The fill and
the reserve are the same slots, and every free slot the fill leaves is one promotion of the burst,
so the two are the same currency: the sweep in that directory (one image,
`RADIANCE_F16_FLOOR` from the environment, five boots) reads fill 611.33 MiB with 32 starvations at
a floor of 96 slots, 0 starvations at 128 (564.42 MiB), and F15's 650.67 MiB with 64 at a floor that
does not bite. 600 MiB of fill lies between the first two,
in a gap the five boots do not sample: a straight line across it puts 600 MiB at about 24
starvations, which is interpolation on two points, and the sweep's own loan moved 700.22-710.83 MiB
besides. The phase ships zero starvation at 559 MiB.

**What that costs is in the same directory, and the record has to carry it.** A mid-run 1320-token
prefill starves 56 [55-62] here, against F15's 24 [19-39] and base's 0: 32 more on the median, and
this change is the only difference between the arms. `arena_step` recalls the arena's loan for a
step that size (the flex cap drops to 15.16 MiB in every arm), so a promotion has nowhere to land.
Over the whole process that is still a reduction -- 56 [55-62] starved against F15's 88 [83-103]
and base's 12.5 [12-31], which is F15's 64 in the first request less the 32 added here -- and the
starvation has moved out of the first token's path into a step that stages 4471 MiB [4402-4556] of
its own experts, 4.37 GiB behind the link. Whether the extra starvations are the first request's
units coming back is not measured: the counters do not follow a unit across requests, and the one
difference recorded at that instant points the other way -- `flex_mib` counts bytes held, so the
floor arm's lent range is fuller, 521.38 [515.31-528.95] against 477.43 [445.59-483.48] MiB used,
which leaves 181.88 against 230.38 MiB of the class's capacity free (medians per boot) -- consistent
with the recall costing more when there is more lent, and not proof of which units pay.

**F17 tried the other way of giving that back and it is closed** (`bench/f17-floor-yields/`). The
room left at the boot is in the same loan the arena takes back, so the phase built the obvious
lever: `MoverConfig::fill_floor_yields` drops the floor the moment the activation arena recalls its
loan, on the argument that the boot's burst has been spent by then and the room cannot be held in a
loan that no longer covers it. Four images in blocks of `base seed floor yield yield floor seed
base`, four boots an arm: the first request keeps its 0, the fill stays at 558.4 MiB
[555.3-559.9] inside F16's band, and the prefill *does not move* -- 60 [55-60] starved against
F16's 56 [54-57] and F15's 28 [20-33], with the whole process at 60 [55-60] against 56 [54-57]. The
change is on branch `f17-lever` and is not delivered.

**The floor's room lives in the loan, and the arena takes the loan back at that very step.** A
step is entitled to the arena above its own level's end plus a 1 MiB guard
(`engine_bringup.cpp:3818`), and a 1320-token step needs nearly the whole arena, so `arena_step`
recalls almost the whole loan before that step's swaps are proposed (`engine.cpp:3550`): the flex
reads 707.8 MiB before the prefill and 15.16 after it, and the lever's own line records the
689.61-691.13 MiB it gave back. The fill takes the loan's shallow end (the lowest free slot above
the class's fixed ones, `SlotPool::take_at_least`), so what the floor leaves free is the loan's deep
end, and a shrink cuts exactly that (`set_loan` keeps the prefix and lets the rest go as it is
released). The floor was asked to hand room back at the one instant its room had already been
taken, which is why the four boots read 55-60 and not the 24 the phase was aiming at.

**And what starves there is a demand, not a room.** `fill` is the only path the floor bounds
(`balance` fills `min(n_free - n_work - turn_now, n_free - floor)`); a promotion the step's own
demand asks for is placed by `slot.take()` and consults neither the floor nor the turnover reserve.
`take()` returning -1 *is* the starve path, so every starved promotion found no free slot, and the
traced pair -- two boots of F16's tree with the floor read from the environment, its additive
variant, not this phase's image -- prints `free=0` on all of them: 17 starvations at a floor of 0
against 39 at 128. A step proposes at most `RAD_PLACE_MOVES_PER_STEP` = 64 promotions a class but
only as many as its routing asks for, so the 17 and the 39 are demands, and the floor moves that
number through the resident set the boot left rather than through room it holds. F15's boot shows
the same where the budget is spent: its fill leaves 64 free slots, the first decode step promotes 64
and spends them, the second proposes 64 that all starve, and that is F15's 64.

**The floor's window ends when the turnover reserve outgrows it**, and the reserve's mean is not
quick enough to be the reason: `turn_now` is `max(turnover_floor 32, round(3 * demand_mean))` up
to `n_turn` 160, or 160 while a starved promotion is recent, and `demand_mean` is an EWMA with a
64-step time constant, so one request's 40 steps at the full move budget only take it to ~30
(`turn_now` ~90, the floor still binding by six slots). What ends the window is the 512-step boost a
starvation sets, and that is why the fill after the prefill is the same in the three arms (497.8 MiB
of H2D in F15's arm, 497.1 in F16's, 500.9 with the floor spent): `n_work + turn_now` is then 192
slots, above the 128 the floor asks for, and the floor is not added to the reserve. At the prefill's
own step the traced floor arm reads `turn=32`, still binding, and starves 39 all the same -- the
recall, not the floor's arithmetic, is what emptied the class.

It is also not purely local, which the measurement did not exercise: `fill_room_bytes` (the room
the fill would still take, floor included) is what `engine.cpp:808` reads to decide whether the
fleet may grow, so a floor that yields invites the fleet into VRAM the boot window was holding. No
boot here lent on that path (`kLendFleet` never triggers the yield, which is the arena's alone), so
it is a caveat on the lever, not a measured cost.

**The lever that is left is the prefill's own swap budget**, since the proposal count is what the
counter measures: bound a step's proposals by the slab's free slots, or drain before proposing, so a
step that recalls proposes nothing it cannot place. Both change the prefill's swap policy, which F17
was told not to touch; the phase stops here and the decision is open.

### What `main` carries, and what it does not

F18 put the two measured phases on `main` and left the rest on their branches, so that a reader of
this document can tell which of the verdicts above is a shipped behaviour.

**Delivered, fast-forward, no history rewritten** (`main` `8bc963de` -> `4f209780`, the code tip,
which is the stack's `080b3094` plus the review's four commits; the commits that carry this paragraph
ride on top): F15's engine --
the ranking seeded from `--expert-profile` (`HeatParams::seed_profile`, `HeatEngine::seeded()`) and
the idle fill unlocked before the first step when every dynamic rank that can move a unit is seeded
(`Engine::heat_seeded_`, read by `arena_tick`) -- and F16's floor (`MoverConfig::fill_floor` set to
two dispatches at the full move budget, its half bound over `Mover::fillable_slots`, and
`Mover::fill_room_bytes` in the fleet's growth gate), with their tests. `bench/f17-floor-yields/`
lands too, as the record of a negative: it carries no engine change and does not deliver the lever.
The figures are the ones the phases' own `SUMMARY.txt` files carry, quoted and not recomputed here;
whole-process starvations 92 [84-97] -> 56 [54-57], the first request's 64 -> 0 in four of four
boots, the fill 656 -> 559 MiB [555-563], and the mid-run 1320-token prefill's 56 [55-62] as the
cost the phase accepted.

**Not delivered, and still reachable on its branch:** `f17-lever` (`2bdd4f04`), the measured
negative -- `MoverConfig::fill_floor_yields` drops the floor when the arena recalls its loan, and
the prefill reads 60 [55-60] against F16's 56 [54-57] -- and `f16-floor-sweep` (`0cab3ea1`), the
image that reads the floor from `RADIANCE_F16_FLOOR` and on which the floor was chosen. Neither is
merged, neither is deleted: reviving the lever does not mean re-deriving it.

**What F18's review changed, and why the measurement still stands.** Two things. First,
`HeatEngine::seeded()` held to every share written, and it is what unlocks the boot fill
(`Engine::heat_seeded_`). `--expert-pin-top` marks the profile's own hottest experts `movable =
false` (`planner.cpp`), and an expert resident from the start is no promotion candidate either, so a
profile that named only those unlocked the boot fill with every candidate `Mover::fill` sorts still
at zero -- exactly the blind fill the guard before the first step exists to stop. `seeded()` now
holds to the seeds that are movable and in the pinned pool (`seeded_fillable_units()`), while every
share is still written into the ranking, so the fill's order, the other readers of a heat and every
figure above stand: the measured boots seeded 9114 experts into a plan whose fill promotes out of
the lent slab (`seed-b1a-server.log.gz`'s warm-start line), which leaves the fillable count non-zero
in every boot of the two archives, and the guard's answer unchanged. What that certificate does
*not* claim is written down at `seeded()`: it ranks the fill's head, not every candidate, and says
nothing about a class the profile never names -- a sparse profile leaves its own tail on ties, and
the bound on what that costs is `MoverConfig::fill_floor`, which leaves a request's first burst its
slots whatever the ranking says. The strict version -- a share for every class the fill can reach --
is left open on purpose: no profile is known to satisfy it, and turning the boot fill off for the
ones that do not would be a change the phase is not allowed to measure.

Second, `fill_room_bytes` -- what `Engine::xflex_tick` gates a growth of the loan on -- was an
estimate with two holes. It subtracted the *adaptive* turnover (`turn_now`) where the accounting
before the floor subtracted the *configured* one (`n_turn`), so it could sit above the older figure;
and it counted free slots regardless of whether anything was left to put in them, so a pool smaller
than the slab left it positive for the life of the run and the loan would never grow again -- a
stall, not a fill. It now takes three bounds: the free slots past the working reserve and the
turnover slots, the free slots past the class's floor, and the units the class has left to promote
(`Mover::promotable_slots`: pooled, movable, not in flight). The gate takes the smaller of that and
the pre-floor figure, restored as `configured_turnover_bytes()`, so it blocks only where the code
before the floor also blocked, and a class with nothing to promote reads as no room. `xflex_cap_` is
0 in this configuration, so no measured boot ran the path in either direction.

**What the next phase inherits as an open decision.** The only lever the measurements left is the
prefill's own swap policy -- bound a step's proposals by the slab's free slots, or drain before
proposing -- and F17 recorded the two things that would have to come first: the arena's recall runs
before that step's swaps are proposed (`arena_step`, `engine.cpp:3550`), so a drain-before-proposing
has to sit on the recall's side of the step; and a floor that yields invites the fleet, through
`fill_room_bytes` in `Engine::xflex_tick`, into VRAM the boot window was holding -- a path no boot
of either phase lent on. Neither is a defect to fix on the way to something else; both are choices
for whoever takes the prefill.


## The pinned host pool, RLIMIT_MEMLOCK, and the one stall nobody measured

Every run in `bench/` logs one warning, identical in both arms of every image (50 of the 51 server
logs there; the one without is a 90-byte verify stub):
`the pinned range 0x... (21.78 GiB) could not be locked against swap (mlock2: Cannot allocate
memory), RLIMIT_MEMLOCK is 8.00 MiB`. The range is 21.78 GiB where the host pool is 20480 MiB plus
the 1.78 GiB non-routed placement, and 10.95 GiB where it was 10240 MiB plus the 970 MiB token
embedding; the rest of the line never changes. What it is about, and what it does and does not
explain.

**The range.** `pin_pieces` (`core/device/aql.cpp`) maps private anonymous memory, advises huge
pages, sets `MADV_DONTFORK`, calls `mlock2(MLOCK_ONFAULT)`, prefaults it from four threads, and then
locks it to the host pool in 1 GiB pieces with `hsa_amd_memory_lock_to_pool`, each mapped on the
cards at its host address. On Qwen4-35B-A3B IQ4R-V4 at `tp 1` the host pool is 20480 MiB and the
range the warning names is 21.78 GiB, the pool plus the non-routed placement.

**Two protections, and the tree states both.** The `mlock` is one; the driver's userptr mapping is
the other, and the file says of the HMM path this host takes (no run logs `offers no SVM API`, so
`svm_in_place()` is true) that it "mirrors them through HMM without pinning, and a reclaimed page
makes the driver evict and restore every queue of the process". That is why the `mlock` was added
at all (`a8c8066d`). `docs/DOCKER.md` says something narrower of the limit: a card-read copy is
pinned memory the cards read, which `RLIMIT_MEMLOCK` does not count. Both are in the tree; only a
run with the limit raised tells which one holds.

**What is held where.** There are two `mlock2` call sites in the tree: `lock_against_swap` in
`core/device/aql.cpp`, which `pin_pieces` and `pin_pieces_file` both call, and the n-gram table's
locked copy in `core/format/table_copy.cpp`. No `mlockall` anywhere. For the host pool, that one
call is the only thing protecting the range from reclaim.

**The 8 MiB does bite, and it bites at the call.** `do_mlock` charges the whole requested length
against `RLIMIT_MEMLOCK` before it applies `MLOCK_ONFAULT`, so the limit is a budget for the range
and not for the pages faulted in. `bench/mlock2-probe.c` shows it for fresh mappings up to 256 MiB
(no card): 8 MiB passes with `VmLck: 8192 kB`, 9 MiB and 64 MiB return `ENOMEM` with `VmLck: 0 kB`.
The 21.78 GiB request is that accounting over a larger range, not a measured case of it; what the
engine logged for the real call is `mlock2: Cannot allocate memory`, `RLIMIT_MEMLOCK is 8.00 MiB`,
and nothing locked. On this host the soft and hard limits are both 8 MiB (`LimitMEMLOCK=8388608` on
`user@1000.service`; the warning itself reports only the soft one), so a container asking for
`-1:-1` gets what it inherits: every run passed the flag and the container still reported
`memlock 8.00 MiB`. To lock the range the limit has to be raised above the container --
`LimitMEMLOCK=infinity` in a `user@.service` drop-in, a rootful runtime, or the same key on a
systemd unit -- or the process handed `CAP_IPC_LOCK`, which `do_mlock` checks, `lockable_room`
already treats as a bypass, and rootless podman does not grant.

**F11's outlier: `short_a.B` of `f11p2-v2-r2` rep 0, 383.94 ms client TTFT (server `ttft_ms`
383.62).** Against 106.5 ms for the same cell in the other rep and 111.3-122.2 ms in the other main
runs. The `/stats` trace, sampled every ~26 ms, is still flat at its 266.9 ms sample and first moves
at 293.4 ms (`dispatches` 720 -> 760), where every other `short_a.B` records a dispatch at
27.8-29.6 ms: some 260 ms in which nothing the counters see happened after admission. That does not
prove the card was idle, only that the engine counted nothing on it. The arena fill was already
paid in the idle cell before it, and this request's own counters are indistinguishable from its
neighbours'.

**The hypothesis was possible, and it was possible to look.** The range is not locked, no
`mlockall` backs it, and the mirror does not pin, so by code the pool could have moved to swap.
By code it was never established either: nothing in the record showed the pool moving, the warning
is in all nine runs and all 112 arms with 108 of them never stalling, three of the four stalls of
this class are in the *base* image that does not carry `b8904ea4`, and the swap figures those logs
carry are boot-time `/proc/meminfo` snapshots (1.22 GiB at 00:39, 1.41 GiB at 01:11, 01:12, 01:14
and 01:15), the same level either side of the stall's run. A reclaim needs pressure, and a round
trip out to swap and back leaves that level where it was.

**Verdict: no pool swap under boot B, and the outlier is still unexplained. F11 is not reopened,
no rooted boot is owed.** `bench/f14-memlock/` watched the range itself -- the one the engine's own
warning names, `the pinned range 0x... (21.78 GiB)`, resolved to the VMA at that address -- in four
boots with `RLIMIT_MEMLOCK` left at 8 MiB and no root anywhere in the phase, 1178 samples at 250 ms
over 11 `short_a.B` cells. `Swap:` on that range is 0.00 MiB in every sample and `Rss` is 22303.0
MiB against a `Size` of 22303.0 MiB, first sample to last; the host wrote **no page at all** to swap
while the boots ran (`/proc/vmstat` `pswpout` +0 in all four). Within those boots a swap-in of this
range was therefore impossible and not merely unsampled: nothing left RAM for it to come back from.
`pswpin` did move -- +1614, +215, +2, +9 -- while `pswpout` stayed at +0 and `SwapFree` rose or held,
so those pages came from swap written before the boot and belonged to other mappings; that is the
`pswpin` caveat demonstrated rather than argued, the counter moving and naming no mapping. The
engine's major-fault count, process-wide and therefore only a bound, is +1 in the whole phase (b1's
warmup). Boot B is what the log says it is: `memlock 8.00 MiB`, the same refusal, `VmLck` 5.566 MiB
at the start of every boot and 5.574 at the end, none of it this range.

The decisive half of the test was flat `Swap:` *while the stall happens*. The stall did not recur:
11 cells at 100.6-141.2 ms, no 260 ms of nothing. F14 therefore establishes nothing about the
outlier itself -- that arm was never sampled and cannot be reconstructed, and in principle a page of
the range could have left RAM hours before it ran -- so the pool is left **unsupported, not
excluded**, and nothing above turns into a cause. F11 stays closed on its mechanism, counted bytes
and the idle window, and no number in it moves. The root boot the earlier note wanted (limit raised,
`VmLck` near 21.78 GiB, no refusal in the log) was gated on `Swap:` growing first; it did not grow,
so root was not asked for and the host was not touched. If the outlier recurs, the same three
witnesses on the same range -- `Swap:`, `Rss` against `Size`, and `majflt` -- settle it in one run
without a second phase.

One caveat for whoever repeats this: podman reads `--ulimit memlock=8:8` as **8 bytes** -- that boot
logs a 4 KiB range and `memlock 8 B`, and its files are kept in the phase directory as
`b1-ulimit-bytes-*` -- so the limit has to be given in bytes (`8388608:8388608`) to reproduce the
inherited 8 MiB. The phase's SUMMARY lists the sampler's own limits for reuse.

