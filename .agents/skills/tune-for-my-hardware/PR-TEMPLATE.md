# The hardware file and the PR body

Two documents, one source: the tables are pasted from `.tune/env.md` and `.tune/results/*.md`, never retyped. The PR body is the short version a reviewer reads in a minute; the hardware file keeps everything.

## `docs/hardware/<slug>.md`

`<slug>` is the one `collect-env.ps1` printed (`amd-radeon-rx-7900-xt`). When the file exists (someone else has this adapter), add a new dated section under the title and leave the earlier ones.

````markdown
# <adapter name as Windows reports it>

## <YYYY-MM-DD>, DirectLLM `<commit>`, driver <version>

<the table from env.md>

Conditions: <what was open, VRAM held by other processes, laptop on AC, disk-bound or not; "idle desktop" when nothing>.

### Baseline

<per model: the plan's one-line summary and estimated decode tok/s, then the base-chat and base-ctx tables (speculation off) and, for a model with an MTP layer, the base-spec table, with their command lines>

Noise floor (null run): <largest median difference, e.g. "decode 0.6%, prefill 1.4%">.

### Kernel paths

<the "Kernel paths" block of one saved plan (.tune/plan-<model>.txt), verbatim: a line per selector with its choice and source; then one line per candidate that was rejected, gated or blacklisted, with the reason from calibrate.json; "dllm dev kernels: all pass" or its FAIL lines>

<details><summary>dllm calibrate --full --json</summary>

```json
<calibrate.json, verbatim>
```

</details>

### Search

| Key | Value | Model | Metric | Change | Verdict |
|---|---|---|---|---|---|
<one row per comparison of search.md, noise and slower included>

### Change

<tuning PR: one line naming the default and its class, then the final-confirmation tables. Report: "None.">

### GPU microbenchmarks

<details><summary>GpuBench output</summary>

```
<gpubench.txt, verbatim>
```

</details>

### Notes

<findings that are not a default: planner estimate against measurement, a key that wins on one model only, failures, driver oddities. "None." when empty>
````

## PR title

The commit title, which is the whole commit message:

- tuning: `⚡ <what> on <hardware>`, for example `⚡ Submit 8 decode layers at a time on Arc B580`;
- report: `📈 Add the hardware report of <adapter>`.

## PR body

Fill every section; write "None." in an empty one. Target: under 60 lines. Detail beyond that lives in the hardware file, which the body links.

````markdown
## Environment

<the table from env.md>

## Change

<tuning: one sentence saying which default changes for which hardware class, and one saying why this hardware differs.
report: "Report only: no default changes." and one sentence on what the search covered.>

## Results

<tuning: the final-confirmation tables, chat and ctx, per model, each with the note line and the command block bench.ps1 wrote.
report: the baseline tables, and the search rows whose verdict is not noise.>

Noise floor: <null run>. Conditions: <as in the hardware file>. Full data: `docs/hardware/<slug>.md`.

## Correctness

- Build: `dotnet build -c Release`, 0 warnings.
- `dotnet test -c Release --filter "Category!=Slow"`: <passed> passed, <skipped> skipped, 0 failed.
- Slow tests: <filter and counts, or "none: <reason, e.g. report only / not enough RAM for the 30B tests>">.
- Greedy output against the baseline: <identical | differs, covered by <parity test>>.
- Other configurations: <second adapter, CPU only: verdicts, or "none on this machine">.

## Notes

<findings for the maintainers, or "None.">
````

The command block under each table is the reproduction recipe: a reviewer checks out the commit of the environment table, builds with the same command and passes the block's model, keys and executables to `bench.ps1`.
