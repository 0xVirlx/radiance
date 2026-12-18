# Benchmarks: the `bench/` directory

Every phase that measured something on a card keeps its directory here: the script that made the
numbers, the YAML the container read, the server and bench logs, the JSON the script wrote, and a
`SUMMARY.txt` with the verdict. A result is only checkable against the code and configuration that
produced it, so both live beside it in the repository rather than in `/tmp`, a worktree or a
terminal scrollback.

This is the record, not the method: for timing deltas and the rig's noise floor see
[`ABBA.md`](ABBA.md); for the mechanism a phase established and the verdicts that must not be
reopened see [`IMPLEMENTATION.md`](IMPLEMENTATION.md).

## The case that wrote this rule

F11 (`bench/f11-arena-idle/`) made nine runs. The first, `base-gate` at 00:39, was to be the gate
for the whole phase. `bench-f11.py` was then rewritten in place at 00:56, and the earlier revision
was gone: it had never left `/tmp`, and `/tmp` held no copy. The run can still be read on its own
terms (same results schema, same four scenarios by two reps, same cadence), but it cannot be
*diffed*, so it is excluded from every statistic in that phase's SUMMARY and kept only as a
qualitative check -- and its own numbers on the cell it quotes sit above, not inside, the later
base runs' band (149.8 and 156.1 ms against 117.5-140.2). One copy of a 20 KB script, taken in the
same minute as the run, would have cost nothing.

The rule that follows: **copy the script and the config into the phase directory before the run,
and edit the copy, never the file that has already produced a result.** A run whose script cannot
be shown is not a run that can be defended, whatever its numbers say.

## Layout

```
bench/
  qwen4-df2.eprof            the expert profile every phase used, byte for byte
  seccomp-radiance.json      the container seccomp profile every phase used, byte for byte
  <phase>/
    bench-*.py, run-*.sh     the script(s) that made the numbers, as they were when they ran
    *.yaml                   the config(s) the container was given, one per arm if they differ
    SUMMARY.txt              what changed, what was measured, the verdict, the exclusions
    <run>-server.log.gz      the container's own log per run
    <run>-bench.log.gz       the client's per-request trace
    <run>-results.json.gz    the client's JSON, the numbers in the SUMMARY
    loadavg.txt, *-peak-temp.txt, *-sysinfo.txt, *-dmesg-tail.log.gz, smoke.json.gz, *.raw
```

- **Plain**: scripts, YAML, `SUMMARY.txt`, and the small host evidence (load average, peak junction
  temperature, sysinfo, dmesg tails, a smoke response). They are read, diffed and quoted, and they
  are small.
- **Gzipped**: `*.log`, `*-results.json`, and the other JSON a run wrote -- `smoke.json`,
  `response.json` included. They are the bulk and they are text: `zcat`, `zgrep` and `zless` read
  them directly. The SUMMARYs written before this migration name those files as they were in
  `/tmp`, without the `.gz`.
- **Shared, at the root**: `qwen4-df2.eprof` and `seccomp-radiance.json`. Nine phases copied that
  `.eprof` and eleven copied that profile byte for byte; the copies were dropped and one of each is
  kept. A phase that used a *different* profile of either kind keeps its own copy in its directory
  (`bench/f3-p2/*.eprof`, `bench/f3-p3/*.eprof`). Nothing else is shared: configs, scripts and
  SUMMARYs are the phase's own.

The phase configs name the shared files by their in-container path (`/bench/qwen4-df2.eprof`,
`/bench/seccomp-radiance.json`), so a replay mounts the whole tree and points the server at the
phase's config:

```sh
podman run -d --name radiance-f11 ... \
  --security-opt seccomp="$PWD/bench/seccomp-radiance.json" \
  -v "$PWD/bench":/bench:ro -v /srv/models:/models:ro \
  localhost/radiance:gfx1030 --config /bench/f11-arena-idle/config.yaml
```

That works where every file a config names is at the root of the tree -- F11, the F4/F8 phases, and
the F3 arms that used only the shared profile. A phase whose config names a profile from its own
directory replays with the phase directory mounted instead, the two shared files copied or
bind-mounted into it -- which is what those phases' own `run-*.sh` did.
`bench/f3-p3/config-iq3r.yaml` is the example: it wants `/bench/qwen4.eprof` and
`/bench/qwen4-iq3r-stats-<run>.eprof`, and both live in `bench/f3-p3/`.

The archive is complete for what each phase wrote, not uniform: `bench/f3-p1` kept neither its
script nor a YAML, and the two smoke phases kept no YAML. Those three can be read, not replayed --
which is why the rule below comes first.

Thirteen phases came here from `/tmp/radiance-bench`: 11 MB by `du` at the time, 2.9 MB of file
content in git after gzipping (233 `.gz` files) and dropping the nine duplicate `.eprof` and eleven
duplicate seccomp copies, all counted during the migration. One file here is not a phase:
`mlock2-probe.c`, the no-card program that backs the `RLIMIT_MEMLOCK` claim in
[`IMPLEMENTATION.md`](IMPLEMENTATION.md).

The `run-*.sh` scripts are kept as they ran, so they still name `/tmp/radiance-bench/...` paths and
copy the profile and `.eprof` next to themselves; the snippet above is how a replay works now.

## The phases

Times are the host's local clock (CET), as the mtimes of the files each phase wrote record them.

| Phase | When | Question it answered | Where the verdict is |
|---|---|---|---|
| `f3-p1` | 12-16 09:34 | Podman seccomp: does the radiance profile keep `io_uring`? | `SUMMARY.txt` (written from the logs at migration), `seccomp-v2-verify.log.gz` |
| `f3-p2` | 12-16 09:42 | Expert pinning: `expert-pin-top` 0.25/0.35/0.40 against a control, pin 0.35 measured three times | `SUMMARY.txt` table, per-run JSON |
| `f3-p3` | 12-16 10:01 | IQ3R-v4 + MTP u2 vs IQ4R-v4 + DFlash2 u3, head to head, interleaved | `SUMMARY.txt`; IQ4R-v4 adopted as the daily config |
| `f4-main-smoke` | 12-16 12:55 | Does main serve after the F4 integration? | `smoke.json.gz`, `SUMMARY.txt` (migration note) |
| `f4-p1` | 12-16 12:59 | Copyless residents on/off, three interleaved pairs | `SUMMARY.txt` |
| `f4-p2` | 12-16 13:07 | Adaptive DFlash2 (`u3`/`u7`) vs fixed `u3` | `SUMMARY.txt` |
| `f4-p2b` | 12-16 13:16 | The same A/B again as three interleaved pairs, start order alternated | `SUMMARY.txt` |
| `f4-p3` | 12-16 13:56 | VRAM queue accounting A/B; one page fault and one GPU hang kept as evidence | `SUMMARY.txt`, `base-r1-crash-*`, `base-r2-hang-*` |
| `f5-main-smoke` | 12-16 18:21 | tok/s smoke on the rebuilt main, against the F4 baseline | `SUMMARY.txt` |
| `f7-xp-validate` | 12-16 23:22 | Do the F6 xprefetch counters move for one request? | `server.log.gz` line quoted in `SUMMARY.txt` (migration note) |
| `f7-pair2` | 12-17 23:30 | main vs `base-r1`, one sequential AB | `SUMMARY.txt` (confounded by 5.2 GiB of desktop VRAM) |
| `f8-pair2` | 12-17 23:41 | main vs `base-r1`, six balanced AB/BA pairs, watchdog on | `SUMMARY.txt` |
| `f11-arena-idle` | 12-18 00:39 | The activation arena's loan and idle fill, nine runs over two builds and a base image | `SUMMARY.txt`; `base-gate` excluded, see above |
| `f14-memlock` | 12-18 02:09 | Does the 21.78 GiB host pool the engine could not `mlock2` move to swap across F11's idle cell? Boot B only, no root | `SUMMARY.txt`; verdict in `IMPLEMENTATION.md` |
| `f15-boot-fill` | 12-18 03:29 | Is the window between `start()` and the first token worth filling with a ranking seeded from `--expert-profile`? Three images (base, seed, and the guard dropped with a cold ranking), 12 boots in blocks of `base seed guard guard seed base` | `SUMMARY.txt`, `analyze-f15.py`; verdict in `IMPLEMENTATION.md`; `pre-review/` is the same suite on the pre-review builds, excluded |
| `f16-stager-floor` | 12-18 04:35 | Can the boot fill keep its value without the first request's 64 starved promotions? Three images (F11's base, F15, and F15 whose fill stops at a free-slot floor), 12 boots in blocks of `base seed floor floor seed base`, plus a five-boot sweep of the floor's value on a fourth image | `SUMMARY.txt`, `analyze-f16.py`, `sweep-floor.sh`; verdict in `IMPLEMENTATION.md`; in this loan the fill and the burst's room are the same slots, and no sampled setting got both (the sweep's nearest: 611 MiB with 32 starved, 564 MiB with 0) |
| `f17-floor-yields` | 12-18 06:32 | Does the boot fill's floor give the mid-run 1320-token prefill back its 32 starvations if it yields when the activation arena recalls its loan? Four images (F11's base, F15, F16, and F16 with the floor spent on the recall), 16 boots in blocks of `base seed floor yield yield floor seed base` | `SUMMARY.txt`, `analyze-f17.py`; verdict in `IMPLEMENTATION.md`; the lever moves nothing -- the prefill reads 60 [55-60] against F16's 56 [54-57] -- and is not delivered: the arena takes the loan (and the floor's room, which lives in it) back at the very step that starves, and what starves there is the step's demand, not a room |

**What of the above is on `main`.** F18 merged the `f15-boot-fill` and `f16-stager-floor` engines
with those two phases' records, and `f17-floor-yields`' record without its lever: `main`
`8bc963de` -> `4f209780` for the engine (the stack's `080b3094` plus four review commits; the
commits that write this down ride on top), fast-forward, no history rewritten. `f16-floor-sweep` (`0cab3ea1`, the
`RADIANCE_F16_FLOOR` image the floor was chosen on) and `f17-lever` (`2bdd4f04`, the measured
negative) are not merged and stay on their branches. F18 ran no boots, so the table gains no row;
what it changed in the engine is the review's seeding criterion, written up in `IMPLEMENTATION.md`
with the reason the archived figures still stand.

The suite on that tip reads 234 of 237: `tokenizer_perf_test` passes alone and only misses its CPU
budget under a parallel build on this host (the exclusion F15 and F16 already carry), and the two
`kbench_model_qwen3.8-next-flash-iqr-v4` replays fail the same `avx_hc_read` case with the same
numbers at `8bc963de` -- measured there in a separate build -- so they are not this stack's.

## Writing a new phase

1. `mkdir bench/<phase>` **before** the first run, and put the script and the config there. Edit the
   copy, not the file that already produced a result.
2. One container at a time, and record the image IDs in the SUMMARY: a tag can be rebuilt under a
   run (F11's first build was overwritten by the second and its source is not recoverable).
3. When the phase closes, gzip the logs and JSON, leave `SUMMARY.txt` plain, and put the verdict in
   it: what changed, what was measured, how the arms were interleaved, the health lines (errors,
   faults, resets, peak temperature), and every exclusion with its reason.
4. Quote in the SUMMARY only numbers a file in the directory backs, and name the file. A number
   nobody can recompute from the JSON is not evidence.
5. Do not add a second copy of `qwen4-df2.eprof` or `seccomp-radiance.json` unless the phase used a
   changed one; then it belongs in the phase directory under its own name.
6. A mechanism claim (what the engine now does and why) belongs in
   [`IMPLEMENTATION.md`](IMPLEMENTATION.md), with a pointer back to the phase. A timing claim that
   has to survive noise belongs to [`ABBA.md`](ABBA.md).
