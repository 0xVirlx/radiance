<!-- Please keep all section headings intact. PR Policy validates the target branch (gfx1030), `<area>: <summary>` title, and required sections. -->

## Summary

<!-- Describe what this PR changes and why. Link any related issues or upstream commits. -->

## Scope

<!-- Check all that apply. -->
- - [ ] `libgfx1030` (RDNA2 / `gfx1030` kernels)
- - [ ] `core/` or `abi/`
- - [ ] `arch/` plugin(s)
- - [ ] `docker/` or CI workflows
- - [ ] `upstream` sync (`StillDeadcode/radiance`)
- - [ ] Documentation

## Upstream / Fork Diff Impact

<!-- `opengfx1030/radiance` is an RDNA2 (`gfx1030`) fork; general changes outside `libgfx1030/` should be submitted upstream by the contributor at https://codeberg.org/StillDeadcode/radiance (not upstreamed by `opengfx1030`). -->
- - [ ] Changes are confined to `libgfx1030/` (or docs/CI).
- - [ ] Changes touch files outside `libgfx1030/` — I understand general changes should be opened by me as an upstream PR at `StillDeadcode/radiance` (not by `opengfx1030`), and I linked the upstream PR or explained why this is needed in the fork below:

## Local & CI Verification

- - [ ] `ctest --preset fast` passes (`RAD_TEST_CPU_BUDGET_SCALE=5` if running in a VM/container)
- - [ ] `ctest --preset host` passes (required for `core/`, `abi/`, or `arch/` changes)
- - [ ] Static audits pass (`tests/gpu_kernel_audit.py`, `plugin_symbols`, `kernel_schema_sync`, `kernel_table_selftest`)
- - [ ] If AI-assisted, all changes and reported verification results were human-reviewed and verified

## GPU Hardware Verification

<!-- Required for `libgfx1030/` or `.hip` PRs (`Hardware & Topology` and `r2d_selftest` must be concrete, not blank or N/A). Mark N/A for host-only, docs, or CI changes. -->
- **Hardware & Topology:** <!-- e.g., 4x AMD Radeon PRO V620 (gfx1030), ROCm 10.2.0 -->
- **`r2d_selftest`:** <!-- targeted `--case` and full/regression status -->
- **`rad-kbench` / `--autodiagnose`:** <!-- fixture/model pass counts -->
- **Quality & Performance Delta:** <!-- KLD vs `bf16`/reference and tok/s impact if touching math, quantization, or attention kernels -->
