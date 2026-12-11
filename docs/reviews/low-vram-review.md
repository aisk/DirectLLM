# Low-VRAM perf review (fable, 2026-12-09, 9dd5648: prefill streaming + prefill-only expert slots)

> **Status (2026-12-11):** findings 1-4 addressed in f81f9f2 (streaming decided per batch from calibrated costs, its host memory and reservation planned, prefill slots for `--experts cpu`, PrefillStreamTests); 5 is a note with nothing to fix.

Verdict: keep; no blocking correctness bug. Verified: host KV is the single source of truth (`_kvLoaded` reset by AbortForward/OnWorkDiscarded); readback waits on the fence before host KV writes and before kv.Advance; staging ring and weight buffer reuse are fenced/ordered; device loss rebuilds everything; reservation matches allocation (55 MiB @4K, 167 MiB @32K for 8B); Cpu-mode decode never reads slots. 8B --hog 12 greedy outputs identical across -b 32/48/100/256 and stream auto/off, two-turn chat, 2022-token DML prompt near capacity; 30B 205 slots / --expert-slots 16 identical to --prefill-miss cpu; StreamedLayersMatchGpuBlocks rel err 0.

Findings
1. (medium) The auto heuristic is a constant (DefaultMinTokens=32), not derived from the calibrated upload/CPU rates; the reservation always costs a GPU layer (8B decode 10.2 -> 9.7). Break-even here ~16 tokens (2x margin); slow PCIe (<=3-4 GB/s) or faster CPUs could make 32-64-token chat turns slower. LoadKv copies the whole prefix [0,pos0) per layer per batch (~123 MB/layer at 32K) - not in the heuristic. No UMA/iGPU special case.
2. (medium-low) Test gaps: no engine-level test of streamed batches after CPU decode, truncate, abort/OnWorkDiscarded, device loss with stream, DML on stream KV, capacity fallback; parity tests only cover pos0=0 single batch; no runtime test of prefill-only slots; GpuBlockTests.cs:125 uses < 1e-6 while claiming bitwise equality.
3. (low) Host memory not planned: staging ring 4-16 x 16 MiB, _kvOut = CPU layers x 2 x MaxBatch x row bytes (8B -b 2048 ~160 MiB, could exceed 4 GiB single buffer at extreme batches). Stream construction failure isn't caught (Auto falls back to whole-CPU, --backend gpu errors) instead of dropping only the stream.
4. (low) `--experts cpu` gets no prefill slots (PlacementSolver requires ExpertMode null); docs should say so or make it consistent.
5. (note) 30B plan flips near a tie (-b 40 or --prefill-miss cpu -> cached 217/230 slots); prefill behaviour now differs more between the sides.
