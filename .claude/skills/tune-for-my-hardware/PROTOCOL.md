# The rig: how a number is measured

Every number in a PR comes from `scripts/bench.ps1`. It fixes the workload, the order of runs and the statistics, so that two people with the same hardware get the same table. `Get-Help scripts/bench.ps1 -Full` lists its parameters.

## What one invocation does

- An **arm** is a `dllm.exe`, a set of debug keys and extra arguments. Arm A is the baseline, arm B the candidate.
- Each arm runs once **warm** (discarded: it pays for the cold page cache and the first-use shader compiles; the first prefill of a MoE model after boot measured 39 tok/s against 288 warm), then `-Runs` measured runs (default 5) **alternating** A B A B, so drift from heat, background work and memory hits both arms alike.
- Each metric is reported as **median ± spread**, the spread being half the min-max range of the measured runs.
- **Speculation is off** in every arm (`--speculative off`) unless the arm's own arguments set it (`-AArgs`, `-BArgs`) or `-Speculative` changes the default. Qwen4, and Qwen3.5 GGUFs that keep their MTP layer, speculate by default (`auto`; Qwen3.5 only on the GPU), and their decode rate then also depends on how many drafts the text lets the model accept and on when the speculation controller switches between speculative and plain steps. The hardware keys act on the trunk, so the rig measures the trunk. Greedy output is the same with and without speculation.
- **Verdict.** `faster`: B's slowest run beats A's fastest run, and B's median is at least 3% above A's. `slower`: the mirror image. Everything else is `noise`. Only arms inside one invocation are compared.

## The two workloads

| Mode | Command it runs | Metrics | Use |
|---|---|---|---|
| `chat` | `dllm run` with the script's fixed prompt (about 480 tokens), 128 greedy tokens, thinking off | prefill tok/s, decode tok/s | every comparison |
| `ctx` | `dllm dev ctxbench --text docs/design.md --points 1K,4K,8K --decode 32` | prefill tok/s per segment and decode tok/s at each fill point | baseline, final confirmation, and any key that acts on long prompts |

The script reads every number from dllm's JSON (`run --json`, `dev ctxbench --json`), never from the text lines.

`ctx` reads `docs/design.md` of the checkout, so the commit in the environment table pins the text. Raise `-Points` to `1K,4K,8K,16K,32K` only when the change targets long context and the model's plan keeps its layers at that context.

## The sequence per model

1. **Null run**: `bench.ps1 -Model <m> -NullRun -Name null-<m>`. A against itself. All verdicts must be `noise` and the medians within 2%. This is the noise floor of the machine today; it goes in the hardware file.
2. **Chat baseline**: `bench.ps1 -Model <m> -Name base-chat-<m>`.
3. **Ctx baseline**: `bench.ps1 -Model <m> -Mode ctx -Name base-ctx-<m>`.
4. **Speculation baseline**, only for a model whose `dllm plan` prints an `MTP draft head` line: `bench.ps1 -Model <m> -BArgs "--speculative auto" -BLabel "speculative auto" -Name base-spec-<m>`. It gives the decode speed a user gets by default and what speculation adds on this hardware; the note under the table has the acceptance.
5. **Search** (TUNING-SPACE.md): `bench.ps1 -Model <m> -BDebug key=value -Runs 3 -Name <key>-<value>-<m>` to screen; a `faster` screen is repeated at the default 5 runs before it is believed.
6. **Final confirmation** of a tuning PR: `bench.ps1 -Model <m> -A <baseline exe> -B <candidate exe>` in both modes, no debug keys on either arm; for a model with an MTP layer also once in chat mode with `-Speculative auto`, the default users get.

Results land in `.claude/tune/results/<Name>.json` (every run) and `<Name>.md` (the table and the command lines, ready to paste).

## Conditions

The script checks the first two and records the third; the rest are yours to establish before the null run.

- **No other `dllm`** is running (the script refuses to start).
- **VRAM held by other processes** is small and steady. The script warns above 2 GiB or 15% of the card and records the value before every run. A browser and the desktop compositor holding a few GiB took a 30B model from 75 to 14 tok/s on the development machine: Windows moves buffers to system memory instead of failing. Ask the contributor to close browsers, games, launchers and video calls; what cannot be closed is stated in the report's conditions.
- **Memory pressure.** Free RAM should exceed the model's file size plus 4 GiB, so the warm run really warms the page cache. When it does not, the model reads the disk every run: say so in the report (`disk-bound`), since the numbers then measure the SSD.
- **Power.** Laptops on AC, not on a power-saver plan (`collect-env.ps1` reports both).
- **One model at a time.** Finish all runs of a model before loading another: the first run after another model is cold again, which the warm run absorbs only at the start of an invocation.
- **Hands off.** No other benchmark, build, test run, download or game while the rig runs. Run the rig in the foreground and wait for it.

## Builds

Binaries differ in speed for reasons that have nothing to do with the change, so both arms of a two-binary comparison are built the same way:

- `dotnet build -c Release` at the root of each tree, nothing added: no `dotnet run`, no `publish`, no extra `-p:` property, no Debug.
- The baseline is upstream `master` at the commit the branch started from, built in `.claude/worktrees/tune-baseline` in the same session, with the same SDK and the same `..\Vortice.Windows` checkout.
- During the search there is one binary and the arms differ by debug keys only, which removes the question.

## When a result does not count

- The null run was not clean, or was not taken in this session.
- A run failed or timed out (the script exits 1 and marks the JSON incomplete).
- VRAM held by others moved by more than 0.5 GiB between runs (the note under the table shows the range): repeat.
- A chat run ended before 128 tokens (the note says so): the decode rate then covers fewer tokens; repeat, and report it if it persists.
- The arms were built by different commands, or the comparison spans two invocations.

## Reading a table

- A `faster` on decode and `noise` on prefill is a decode win: report both rows.
- A `faster` on one model and `slower` on another is not a default; it goes in the report as a finding.
- "Greedy outputs identical: NO" in a chat comparison means the arms computed different logits somewhere. Between two debug-key arms that is expected for keys that reorder arithmetic (GEMM tiles, batch size, DirectML attention); it decides which correctness checks step 7 of SKILL.md needs.
