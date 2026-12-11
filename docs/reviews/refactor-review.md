# Refactor round review (fable, 2026-12-09, 4ad731b..762a8a2)

> **Status (2026-12-11):** 5 of 5 findings fixed (beb57dc, 3d04b5f, b824bbb, b76d3b2, d563493). The duplicated miss tail in the GPU MoE body it mentions is still open (tech-debt-assessment-3.md, E14).

Verdict: no unintended behaviour regressions; keep. Verified: Release build 0 warnings, tests 208/7 skipped + 45; `dllm plan` diffed old vs new CLI over 10 option sets on 0.6B/8B/30B (only `--gpu-layers 0` differs, intended); `serve` uses the GPU by default and the CPU with `--gpu-layers 0` / `--backend cpu`.

Findings:
1. (medium) CPU-only plan/load uses uncalibrated SSD/CPU costs: `ModelBuilder.PlanCpu` probes with no device, the calibration key "no-gpu" is never written by `dllm calibrate` on a GPU machine. 30B `--gpu-layers 0 --ram-budget 4G` plan: SSD 1500 MB/s default (3.4 tok/s est.) instead of the calibrated 562 MB/s (1.6 tok/s). Pre-existing on the load path (auto prefetch never on for `--backend cpu`); `plan` now shows it.
2. (low) No test ties `Engine.Plan` to what `Engine.Load` uses.
3. (low) `new EngineOptions { GpuLayers = 0, Placement = p }` silently drops GpuLayers (initializer order); no call site does this; `with` is fine.
4. (low) `plan` doesn't declare `--backend`; undeclared options read as default(T), correct only by enum order; `Backend=Gpu` without an adapter throws from GpuDevice.
5. (docs) design.md says only Cpu <-> Storage remains; Gpu <-> Storage remains too (ExpertStore uses ExpertUploader.AsyncSlots).

Confirmed fine: MoE readback extraction (copy/submit/fence order, profiler regions, offsets equal to the old formulas); DML isolation (no DML objects when disabled); EnvKnobs defaults and parsing identical; option forwarding for run/chat/parity; test regroup (203 methods and 47 InlineData identical, skip conditions equivalent; ServerFixture now honours DLLM_NO_GPU).

Remaining large files: StorageTests.cs 1096, ExpertStore.cs 839, Calibration.cs 662, GpuMoeBlock.cs 658 (the "CPU computes misses into Extra" tail is still duplicated between RunReadBack and RunDecodeMapped); GpuModel.cs is 57 lines of checks.

Follow-up: findings 1-5 fixed in a follow-up branch.
