---
name: tune-for-my-hardware
description: Benchmark DirectLLM on this PC, search its config-level tuning space for this hardware, and open a pull request with the result (a per-hardware default, or a hardware report when nothing beats noise). Use only when the contributor asks to tune or benchmark DirectLLM on their own PC.
disable-model-invocation: true
---

# Tune DirectLLM for this hardware

The contributor runs this on their own Windows PC. The outcome is one pull request to `aisk/DirectLLM` from their fork, in one of two shapes:

- **Tuning PR**: a config-level default that applies to their **hardware class** only, with before/after numbers anyone with that hardware can reproduce.
- **Report-only PR**: the same measurements with no code change. It is the right outcome whenever nothing beats **noise**, and it is the most wanted outcome on GPUs with a matrix unit (RTX, Arc, RX 7000/9000) and on integrated or Qualcomm GPUs: the project has none of them.

Both add a file under `docs/hardware/` (the first report creates the folder). A report is a PR, not an issue, so that the numbers are versioned next to the code they describe and the next contributor's agent reads them in step 4.

Three files hold the rules; read each when its step says so:

- [PROTOCOL.md](PROTOCOL.md): the **rig**. How a number is measured and when a difference counts.
- [TUNING-SPACE.md](TUNING-SPACE.md): what may be searched and changed, what may not, and how a change is scoped to a hardware class.
- [PR-TEMPLATE.md](PR-TEMPLATE.md): the hardware file and the PR body.

Working files go under `.tune/` (git-ignored). Keep a running `.tune/log.md`: every command that produced a number in the PR, in order.

## Rules for the whole run

- **The contributor's machine comes first.** Before each download and each step that takes over ten minutes, say what it costs (GB, minutes) and wait for a yes. Start only `dllm`, `dotnet`, `git` and `gh` processes. Close what you started; ask the contributor to close their own applications.
- **Upstream is read-only.** Push only to the contributor's fork. Leave `git config`, credentials, `HF_TOKEN` and every file outside this repository and the model folder as they are.
- **Privacy.** The PR carries hardware and software versions only: no user name, host name, serial number or absolute path. The scripts already print none.
- **A number counts only if the rig produced it** in this session. README figures, earlier sessions and other machines are context, never a baseline.

## Steps

### 1. Agree on the budget

Tell the contributor what the run involves: a Release build, a model download if they have none (2-20 GB), one to three hours during which the GPU should be left alone, and a fork plus a PR under their GitHub account. Ask for the disk budget for models and where models already are.

Done when the contributor has agreed and named a disk budget and a model folder.

### 2. Set up, build and describe the machine

1. Check the tools: `gh auth status` succeeds, `dotnet --version` is 10.x (README, Quick start). Report a missing one and stop.
2. Work from current upstream. `<up>` below is the remote whose URL is `aisk/DirectLLM` (`origin` in a direct clone; add it as `upstream` in a clone of a fork). `git fetch <up>`, then `git switch -c tune/wip <up>/master` (step 8 renames the branch). The working tree must be clean first; uncommitted work of the contributor is theirs to stash.
3. `dotnet build -c Release` at the repository root. This exact command is the only build command of the run (PROTOCOL.md, Builds).
4. `pwsh .agents/skills/tune-for-my-hardware/scripts/collect-env.ps1 -ModelDir <model folder> -Model <any model file>` calibrates and describes the machine. It runs `dllm calibrate --full --json` (the planner's cost model, the SSD that holds the model, and every kernel-path selector checked and timed without the per-load budget) into `.tune/calibrate.json` and `dllm dev kernels` (every candidate's known-answer check: pass, FAIL or gated) into `.tune/kernels.txt`, then `dllm dev env --json` into `.tune/env.json` (device capabilities, and per selector the choice a load now takes and its source) and the table `env.md`, and prints the **slug** that names the hardware file and the branch. Without a model yet, run it without `-Model` now and again with it after step 3.
5. Read the kernel-path choices: `GpuCaps.KernelPaths.Choices` in `env.json` (PROTOCOL.md, "Kernel paths"). Each `Source` should start with `measured` or `only candidate`. `prior` or `adapter row` followed by `not measured yet` or `checked, not timed yet` means the calibration did not finish that selector: run step 4 again before any number is taken, or a load during the rig would go on calibrating it and change the arms' kernels between runs. `default` or `safe fallback` means candidates were rejected or blacklisted on this driver: `calibrate.json` says which and why, and it goes in the report's Notes.

Done when the build reports 0 warnings and 0 errors, `env.md` has a GPU row (or states there is none), a calibration row with measured rates and no empty field, and no selector in `env.json` is left `not measured yet` or `checked, not timed yet`.

### 3. Pick the models

Use at most two, chosen from what the contributor has or from `dllm recommend` within the disk budget (`dllm pull <id>` downloads; it resumes after Ctrl+C):

- the **Best experience** pick, or the largest dense model that fits in VRAM: it shows kernel and submission tuning;
- when RAM and the budget allow, one MoE model larger than the VRAM: it shows the expert cache, miss policy and upload path.

Save `dllm plan -m <model>` for each to `.tune/plan-<model>.txt`; the plan's estimated speed goes in the report next to the measured one.

Done when each chosen model has a saved plan, and loading it leaves the machine out of memory pressure (PROTOCOL.md, Conditions).

### 4. Read what is known about this hardware

Read `docs/hardware/`, if it exists yet, for files of the same vendor and generation, and the "Hardware" table of `docs/decisions.md`. Note which keys were already tried on this class and with what verdict, so the search spends its runs on what is unknown.

Done when `log.md` lists the prior reports found (or "none") and what they settle.

### 5. Baseline

Read PROTOCOL.md now. Per model, run the null run, then the chat baseline, then the ctx baseline, then the speculation baseline when the model has an MTP layer. Speculation is off in all of them but the last (PROTOCOL.md, What one invocation does).

Done when the null run's verdicts are all `noise` with medians within 2%, and the baselines are complete. A null run that fails this means the machine is not quiet: fix the conditions and repeat; a number taken on a noisy machine is not a baseline.

### 6. Search

Read TUNING-SPACE.md now. Search with one binary and debug keys, each candidate as arm B against the default as arm A. Record every comparison in `.tune/search.md`: key, value, model, mode, change, verdict.

Done when every row of the search table that applies to this hardware has a verdict, or the comparison budget is spent. Then choose the outcome:

- at least one `faster` verdict that survives its confirmation run, and an allowed way to make it a default → **tuning PR**, steps 7 to 9;
- otherwise → **report-only PR**, step 8 onward. The search table is the report's main content.

### 7. Make it a default, and verify

1. Encode the winner as a row of the one defaults table, `AdapterDefaults.Rows` in `src/DirectLLM/Gpu/AdapterDefaults.cs`, plus its test line (TUNING-SPACE.md, "From a winning key to a default"). The diff stays inside the allowlist: those two files and the hardware file.
2. Build the baseline the same way in a worktree: `git worktree add .tune/baseline <up>/master`, then `dotnet build -c Release` there and in the main tree.
3. Final confirmation with two binaries and no debug keys: `bench.ps1 -A <baseline dllm.exe> -B <candidate dllm.exe>`, chat and ctx, on every chosen model.
4. Correctness, with `DLLM_MODELS_DIR` set to the model folder:
   - `dotnet test -c Release --filter "Category!=Slow"`: every fast test, the GPU kernel, DirectML attention, planner and adapter-table tests included (`KernelGpuTests`, `Qwen35KernelGpuTests`, `Qwen4KernelGpuTests`, `DmlAttentionTests`, `PlannerTests`, `AdapterDefaultsTests`), and the model tests for the test models in `DLLM_MODELS_DIR`;
   - the slow tests of the touched area, for the models this machine holds in memory: `$env:DLLM_SLOW_TESTS=1; dotnet test -c Release --filter "Category=Slow&FullyQualifiedName~<class>"`, the class picked by what the change reaches: `GpuParityTests` and `GpuMoeParityTests` (8B and 30B against llama.cpp), `Qwen4GpuTests`, `Qwen35BigGpuSessionTests` and `Qwen4BigGpuSessionTests` (the 35B models on the GPU, speculation included), `MtpLayerTests`, `LongContextTests` (16K and 32K, DirectML attention), `PrefillExpertSlotTests` (30B prefill with the experts on the CPU);
   - numerics: the final chat comparison must report greedy outputs identical. When they differ, the change alters arithmetic order: it then needs a passing llama.cpp parity test for that model family (`DLLM_LLAMA_BIN`, docs/reference.md, Tests), or it becomes a report.
5. Other configurations this machine can measure: a second adapter (`-CommonArgs "--device gpu:N"`) and CPU only (`--device cpu`) must come out `noise` or `faster`.

Done when the final confirmation says `faster` on the metric the change targets and nothing says `slower`, the test runs have 0 failures (record passed and skipped counts), and step 5's extra configurations are measured or absent. Anything short of this turns the PR into a report that names the key that won in the search.

### 8. Write the hardware file and open the PR

Read PR-TEMPLATE.md now.

1. Write or extend `docs/hardware/<slug>.md` from the template.
2. Rename the branch: `tune/<slug>` for a tuning PR, `hardware/<slug>` for a report.
3. Commit with a title only, starting with a gitmoji as the project's history does, no body and no trailer: `⚡ <what> on <hardware>` for a tuning PR, `📈 Add the hardware report of <adapter>` for a report. One commit.
4. Push to the contributor's fork: the remote pointing at `<login>/DirectLLM`, created when missing with `gh repo fork aisk/DirectLLM --remote --remote-name fork`. `git push -u <fork remote> HEAD`.
5. Write the body to `.tune/pr.md`, show it to the contributor, and after their yes: `gh pr create --repo aisk/DirectLLM --head <login>:<branch> --title "<commit title>" --body-file .tune/pr.md`.

Done when the PR URL is printed and `git diff <up>/master --stat` shows only allowlisted files.

### 9. Clean up

Remove the baseline worktree (`git worktree remove .tune/baseline`), confirm no `dllm` or `testhost` process of this run is left, unset `DLLM_DEBUG`, `DLLM_SLOW_TESTS` and `DLLM_MODELS_DIR` if this run set them, and tell the contributor the PR URL, which models were downloaded and where, and how much disk they take.

Done when all four are reported.
