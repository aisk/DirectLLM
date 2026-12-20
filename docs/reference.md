# DirectLLM reference

How to build, test and use DirectLLM: the CLI and its options, environment variables, the HTTP server and the library API. For what DirectLLM is and how it works, see the [README](../README.md) and [`design.md`](design.md).

## Build
Requirements:
- .NET 10 SDK.
- An x64 CPU with AVX2/FMA.
- For the GPU path, a D3D12 GPU.

```
dotnet build -c Release
dotnet test -c Release
```
The CLI ends up at `src\DirectLLM.Cli\bin\Release\net10.0\dllm.exe`.

**dotnet tool.** The CLI packs as the .NET tool `dllm` (`PackAsTool` in `src/DirectLLM.Cli/DirectLLM.Cli.csproj`), a RID-specific tool for `win-x64` only, since the engine's `DirectML.dll` is x64:
```
dotnet pack src\DirectLLM.Cli -c Release -o artifacts                        # 0.1.0-dev
dotnet pack src\DirectLLM.Cli -c Release -o artifacts -p:VersionSuffix=      # 0.1.0
dotnet tool install -g dllm --add-source artifacts --prerelease               # try it before pushing
```
That gives two packages, both to push: `dllm.<version>.nupkg` (about 40 KB, names the runtime packages) and `dllm.win-x64.<version>.nupkg` (about 20 MB: the framework-dependent build with `DirectML.dll`, `dxcompiler.dll`, `dxil.dll`, `LICENSE`, `THIRD-PARTY-NOTICES.md` and `licenses\`). It needs the .NET 10 runtime and installs as a `dllm.cmd` shim. The package's readme is `src/DirectLLM.Cli/README.md`, its icon the app's 256 px logo. The notice files are `Pack="false"` (`Directory.Build.targets`), so they ship in the tool folder only, not as content files.

Warnings fail the build (`TreatWarningsAsErrors` in `Directory.Build.props`, for this repository's projects only; NuGet audit advisories stay warnings). `.editorconfig` holds the formatting conventions.

**Version.** `Directory.Build.props` holds the one version: `VersionPrefix` (`0.1.0`) and `VersionSuffix` (`dev`; a release build passes `-p:VersionSuffix=`), so every assembly is `0.1.0-dev`. `DirectLLM.BuildInfo.Version` reads it (without the `+commit` build metadata the SDK appends); `dllm --version` prints it with the commit, the server's `/health` has it as `version`, the app shows it at the bottom of Settings, the Hugging Face requests send it as `User-Agent: DirectLLM/<version>`, the catalog hides entries whose `minAppVersion` is newer than its numeric part, and `tools\pack-msix.ps1` writes `<VersionPrefix>.0` into the MSIX manifest.

### Vortice
The D3D12, DXGI, DirectML and DXC bindings are [Vortice.Windows](https://github.com/amerkoleci/Vortice.Windows) packages from nuget.org at `VorticeVersion` (`Directory.Build.props`), 3.9.0: the first release with the DirectML operators the engine uses (`Dequantize`, `ActivationSwish`, `MeanVarianceNormalization2`, `MultiheadAttention1`) and the `BindingDescription` fix that lets an optional DML input stay unbound (upstream PRs #534-#539). `dllm dev env` reports the version.

`DirectML.dll` comes from Microsoft's `Microsoft.AI.DirectML` package (`DirectMLVersion`, 1.15.2: the same file Vortice bundles), copied from its `bin\x64-win` to the output root. `Vortice.DirectML` bundles its own `DirectML.dll` and `DirectML.Debug.dll`, which its build props copy to the output; the engine references it with `ExcludeAssets="build;buildMultiTargeting"`, so no other copy lands in an output.

- **Another Vortice version.** Set `VorticeVersion`, then build and check the DML paths (`DmlAttentionTests`, the Qwen3-0.6B DML tests, `GpuBench dmlinfo`, logits on the small models), and that the outputs still hold one `DirectML.dll` and no `DirectML.Debug.dll`.

## Tests
Some tests need more than the build. Those skip, with a reason, when the machine lacks what they need. They carry a `Category` trait so `--filter` can select them:

| Category | Needs |
|---|---|
| `Gpu` | a hardware D3D12 adapter, and `DLLM_NO_GPU` not set to 1 |
| `Model` | GGUF test models in `DLLM_MODELS_DIR` (default `d:\downloads`): the files listed in `tests/DirectLLM.Tests/TestSupport/TestModels.cs` (Qwen3 0.6B/8B/30B-A3B, Qwen3.5 0.8B/9B/35B-A3B, Qwen4-35B-A3B, Qwen2.5-0.5B-Instruct, Llama-3.2-1B-Instruct, granite-4.2-3b, the generated tiny Qwen4 models) |
| `Slow` | `DLLM_SLOW_TESTS=1` (8B/9B parity, the 8K-context prefill and 32K needle, the 3072-token tiny Qwen4 parity, and every `Huge` test; about 20 minutes in all) |
| `Huge` | also `Slow`: loads a 30B/35B model (parity, sessions, expert cache, device loss, vision on Qwen4-35B). Without it, `Slow` fits in 16 GB of RAM |
| `Network` | `DLLM_NETWORK_TESTS=1` and the Hugging Face Hub (or `HF_ENDPOINT`): the catalog's files, sizes and SHA-256 against the API, and a 4-byte range read; no model is downloaded |

Tests that need a model of some shape, but not trained weights, use synthetic models that the tests write themselves (`tests/DirectLLM.Tests/TestSupport/SyntheticModels.cs`), so they run on a fresh clone and in CI without a `Model` trait. No download, script or Python: the first test that asks for one writes it from C# with fixed seeds (well under a second, 1-63 MB each) into a folder of the test process under `%TEMP%\dllm-synthetic` (`DLLM_SYNTHETIC_DIR` overrides it), deleted when the process exits. Each has n_embd 256 and 64-wide heads (`Qwen3Grouped`: 128), random valid blocks from `QuantRandom.Weights`, and a vocabulary of the 256 byte tokens plus the chat templates' special tokens, so its text means nothing:

| Model | Shape | Used by |
|---|---|---|
| `Qwen3`, `Qwen2`, `Llama`, `Granite` | 2 dense layers of each family (QK norm, q/k/v biases, `rope_freqs`, `attention.scale`) | `SyntheticModelTests`: each loads, decodes on the CPU and matches the CPU on the GPU |
| `Qwen3Grouped` | Qwen3 dense with 8 heads over 2 KV heads of 128, the shape of the GPU's grouped attention kernel | `GroupedAttentionTests`: past 256 keys, grouped against per-head attention and the CPU |
| `Qwen3QuantMix` | Qwen3 dense with one matrix of every type `Dequant` supports | `QuantConsistencyTests`: CPU dot and GPU matvec/GEMM of each type against its dequantization |
| `Qwen3Moe` | 8 layers of 64 experts, top-8; Q4_K gate/up, Q6_K/Q4_K down | `ExpertStoreTests`, `GpuMoeTests`, `GpuMoeRobustnessTests`, `StorageGpuTests` |
| `Qwen35Moe` | 3 Gated DeltaNet and 1 full-attention layer, 32 experts with Q5_K down and a shared expert | `GpuMoeTests` (the qwen35moe block and expert warmer) |

`QuantConsistencyTests` also checks that the quant-type lists agree: `Dequant.IsSupported`, `VecDot.HasDirect`, `ActivationQuant.VecDotType`, `GpuKernels.SupportsMatMul`/`SupportsExperts`, `GpuWeight.StoredType`, and the `WTYPE` guards of `gemm.hlsl`, `gemm_expert.hlsl` and `mv_wtype.hlsl`. A new quant type that misses one of them fails there, and lands in the quant mix by itself.

The tiny Qwen4 models (random weights; 31 MB for the CPU ones, 185-476 MB for the GPU-sized ones, so they are not in the repository) are built by a script; without them every Qwen4 model test skips with a reason that names it:
```
pwsh tools\gen-test-models.ps1                  # into $env:DLLM_MODELS_DIR (default d:\downloads)\tiny-qwen4-moe
pwsh tools\gen-test-models.ps1 -LlamaCpp e:\src\llama.cpp -Force
```
It downloads `tiny-random/qwen4-moe` (pinned revision), converts it with llama.cpp's `convert_hf_to_gguf.py` (a llama.cpp checkout with `qwen4exp`, found next to the repository like the binaries below), then runs `tests/DirectLLM.Tests/Data/gen_qwen4_tiny.py` and `gen_qwen4_wide.py`. With `uv` on the PATH it brings its own Python packages (torch, numpy, transformers 5); otherwise pass `-Python` with them installed. The outputs are deterministic.

A test whose model is missing skips, so a fresh clone passes with a third of the suite skipped. `TestModelsTests.TestModelsArePresent` lists every missing model and tool in its skip reason. On a machine that must run them, set `DLLM_REQUIRE` to a tier and a missing file of that tier fails instead:

| `DLLM_REQUIRE` | Required |
|---|---|
| `generated` | the generated tiny Qwen4 models (`DLLM_REQUIRE_TEST_MODELS=1` is the same) |
| `small` | also Qwen3-0.6B and its quant mixes (`qwen3-0.6b-quants`), Qwen3.5-0.8B with its two mmproj files, the MXFP4 tiny Qwen4, Qwen2.5-0.5B-Instruct Q8_0 (Qwen/Qwen2.5-0.5B-Instruct-GGUF), Llama-3.2-1B-Instruct Q8_0 (bartowski) and granite-4.2-3b Q4_K_M (ibm-granite): about 8 GB |
| `all` | every model in `TestModels.cs` (8B to 35B, Qwen4's mmproj) and the llama.cpp tools |

The llama.cpp parity tests also use `llama-perplexity.exe`, which is found in this order:
1. `DLLM_LLAMA_BIN`;
2. a `llama.cpp\build\bin` next to the repository, or next to one of its parent folders.

```
dotnet test -c Release --filter "Category!=Gpu&Category!=Model&Category!=Network"   # pure unit tests: no GPU, no models, offline
dotnet test -c Release --filter "Category!=Slow"                  # everything but the slow tests
dotnet test -c Release --filter "Category=Gpu"                    # only the GPU tests
pwsh tools\run-slow-tests.ps1                                     # everything, slow tests included
```

Run the slow tests with `tools\run-slow-tests.ps1` rather than one `dotnet test`. It builds Release, sets `DLLM_SLOW_TESTS=1`, and runs one `dotnet test` per chunk, so each chunk's test host exits and gives back its models before the next starts:

| Chunk | Filter | Takes | Peak working set, time (RX 6800, 32 GB) |
|---|---|---|---|
| `fast` | `Category!=Slow`, whole solution | the usual suite | 8 GB, 3.5 min |
| `slow` | `Category=Slow&Category!=Huge` | 8B/9B, long context | 8 GB, 7 min |
| `huge-qwen3` | `Huge`, Qwen3-30B-A3B | 9 loads of their own | 11 GB, 1.5 min |
| `huge-qwen35` | `Huge`, Qwen3.5-35B-A3B | 2 shared engines, 1 load of its own | 13 GB, 3.6 min |
| `huge-qwen4` | `Huge`, Qwen4-35B-A3B | 2 shared engines | 12 GB, 7.5 min |

Every chunk stays under 16 GB of working set, so the suite runs next to a desktop on a 32 GB machine. The commit is higher than the working set in the `huge` chunks (up to 27 GB): the GPU driver charges commit for the video memory a load allocates, and the arena is committed whole.

It stops at the first failed chunk (`-Continue` runs the rest), and prints one line per chunk (passed, failed, skipped, minutes, the test host's peak working set and commit) and the names of the failed tests; each chunk's full output is in `%TEMP%\dllm-slow-tests\<chunk>.log`. Every process of a chunk runs in a job object that is killed when the chunk ends, on a failure or on Ctrl+C, so no test host is left holding a model. It warns about orphaned test hosts from earlier runs but leaves them alone. `-Chunk huge-qwen4,huge-qwen35` runs some chunks, `-NoBuild` skips the build, `-List` prints the chunks.

The `Huge` tests are in the `gpu` collection (the CPU ones too), which runs one class at a time, and load their 30B/35B models through `TestSupport/BigEngines.cs`, which keeps at most one big engine alive in the test process. `BigEngines.Shared(model, device)` returns one engine per model and device for every test that can share it: the session tests, the parity tests at the default placement (`ParityTests.RunShared`) and Qwen4's vision chat. Its options suit them all: 4096 tokens on the GPU and 1024 on the CPU, prefill batches of 64, the MTP draft head, GPU expert misses uploaded in decode, Qwen4's mmproj on the GPU, and the host experts in a 10 GB arena (through the mmap a 35B model's experts stay in the test host's working set until it holds the whole file, and an automatic arena is sized from the RAM free when the chunk starts). After every big load `BigEngines` trims the test host's working set: the file pages the load read to upload weights are not read again. Those tests sit in one class per model and device (`BigModelTests.cs`), so each chunk loads each shared engine once whatever order the collection runs its classes in. A test that needs other options gets an engine of its own from `BigEngines.Load`, which disposes the shared one first. The gpu collection's fixture releases the shared engine when the collection ends. A new test that loads a big model belongs in the gpu collection, with the `Slow` and `Huge` traits, and loads through `BigEngines` (in its engine's class when the shared options suit it).

Every test process plans against an empty calibration folder: `TestSupport/IsolatedCalibration.cs`, linked into each test project, points `HardwareCalibration.Directory` at a new folder under `%TEMP%` before any test runs, so no plan reads the machine's real calibration. A test that asserts layer counts or where layers went loads through `FixedVram` (or `FixedVram.Load`), which pins the VRAM the planner sees, so the counts do not follow what other processes hold. Tests that flip process-wide state (`HardwareCalibration.Directory`, `DLLM_DEBUG`) are in the `process statics` collection, which runs alone after the parallel ones.

`LogitsParity.Compare` evaluates a chunk in pieces of whole prefill batches and reads the reference one position at a time, so it holds at most 512 MB of logits however long the chunk (a whole 3072-token chunk at a 248K vocabulary was 3 GB, plus 760 MB of reference). Tests that compare long prompts do the same with `PairedEval`, or with whole batches per call.

Tests with a time limit run their own threads at the CPU workers' priority and wait with kernel waits (`TestSupport/WorkerThreads.cs`): the engine's workers run above normal priority and spin, so during a parallel test run (or next to another process's model) a normal-priority thread-pool task or `Task.Delay` continuation can wait seconds for a core. A limit then guards against a hang, not against a loaded machine. Work whose every step needs many threads scheduled (`OversubscribedPoolMakesProgress`: 2000 Runs of a pool with three workers per core) is bounded by its progress instead (`WorkerThreads.RunWhileProgressing`): next to busy threads of the workers' priority on every core each step waits about a quantum, and 2000 steps took three minutes where they take 0.4 s on an idle machine, so the test fails only when the count stops moving. A wait for a state change (a server's `/health`, a queue slot) has a guard of 60 s or more, and a check that something happens at once asserts the state right after the call (a cancelled queued job is cancelled inside `Cancel`) instead of timing it. Such tests should pass with `DOTNET_PROCESSOR_COUNT=1` and the process pinned to one core, with busy loops at above-normal priority on the other cores.

## Commands
```
dllm run       -m model.gguf [--system S] [--reasoning-effort off]   # interactive chat (/help lists its commands)
dllm run       -m model.gguf -p "prompt" [-n 256] [--raw] [--json-schema s.json] [--json]  # one reply, then exit
dllm run       -m Qwen3.5-0.8B-Q8_0.gguf --image photo.png -p "What is in the picture?"   # image input (Qwen3.5, Qwen4)
dllm serve     -m model.gguf [--host 127.0.0.1] [--port 3556] [--api-key KEY] [--load-on-demand]   # --context defaults to auto:64K
dllm plan      -m model.gguf [--vram-limit 6G] [--ram-limit 16G]     # placement and estimated speed, without loading weights
dllm inspect   -m model.gguf [--all]
dllm calibrate [-m model.gguf] [--device gpu:N]                    # measure the cost model again; with -m also the SSD holding the model
dllm recommend [--all]                                             # the catalog's models for this PC: three picks, estimated speed and fit
dllm pull      <id|owner/repo[:QUANT]|URL> [--quant Q] [--no-mmproj]   # download a model (resumable, SHA-256 checked)
dllm list                                                          # the model folders and every model in them
dllm folders   [add D | remove D | download D|default]             # show or edit the model folders (shared with the app)
dllm cache stat  [--prefix-cache-dir D]                            # the disk prefix cache: folder, drive, budget, per model its files and prefixes
dllm cache clear [--prefix-cache-dir D] [-m model.gguf]            # delete it (with -m only that model's files)
dllm cache bench [--prefix-cache-dir D] [-m model.gguf] [--prefill-rate 1000]  # measure the folder's read speed and what a 20K-token restore costs there
```
Every command takes `--models-dir D`, the download folder (see [Where models live](#where-models-live)).

An expected failure (a missing or unreadable file, a model the engine cannot run or that does not fit, a full context, a failed download) prints one `error: ...` line, with the flag to change where one helps (`--mmproj`, `--device cpu`, `--context`, `--vram-limit`, `--ram-limit`), and exits with 1; Ctrl+C exits with 130. Only a bug prints a stack trace (`Unhandled exception: ...`, exit 1). Sizes print in binary units (GiB, MiB).

`-m` takes a GGUF path (any shard of a split model: `-00001-of-00003.gguf` and its siblings load as one model), a file name or model name found in the model folders (`Qwen3-0.6B-Q8_0.gguf`, `Qwen3-0.6B-Q8_0`), a catalog id (`qwen3-8b-q4_k_m`) or a pulled repository (`Qwen/Qwen3-8B-GGUF`, `Qwen/Qwen3-8B-GGUF:Q8_0`); a known model that is not on this PC is an error that names the `dllm pull` to run.

### Where models live
One idea of the model folders (`ModelLocations` in `DirectLLM.Models`) serves `dllm` (`-m`, `pull`, `list`, `recommend`, `serve`, `dev env`) and the app (downloads, the library on the landing screen):

- **The download folder** gets every download, laid out as `<folder>\<owner>\<repo>\<file>` so that two repositories' files of one name do not collide and a repository name finds its files. It is `--models-dir` (the app's `--models-dir` for tests), else `downloadFolder` of the shared file, else `%USERPROFILE%\DirectLLM\models`.
- **The other folders** hold models the user already has, in any layout, searched three levels deep: `folders` of the shared file, then `DLLM_MODEL_PATH` (`;`-separated). A folder that was the download folder before still finds its repositories by name.
- **The shared file** is `%USERPROFILE%\DirectLLM\models.json`: `{ "downloadFolder": null, "folders": ["D:\\downloads"] }`. The app's Settings (download folder, model folders, the landing screen's "Add a folder") and `dllm folders add|remove|download` edit it; both read it at start. It is under `%USERPROFILE%`, not `%LOCALAPPDATA%`, because a packaged app's new files under AppData go to its package storage, where `dllm` would not see them and an uninstall deletes them.
- **Names** resolve in this order (`ModelResolver`): an existing file or a path with a folder, as given; a file name, the first file of that name in the folders (download folder first); a catalog id, its download in the download folder, else a file with the entry's names and sizes (every shard) in any folder; a repository (`owner/repo[:QUANT]` or its URL), its download in the download folder, else in another folder with the same layout; any other word, the GGUF of that model name (the file name without `.gguf` or the shard suffix). Text that names nothing is passed on as a path, and the load reports the missing file.

`dllm list` prints the folders and every model in them with the catalog entry it is (or its architecture); `dllm recommend` and the landing screen count a catalog model found in any folder as installed. The app kept its folders in `settings.json` before; its first save moves them to the shared file.

**Models.** The catalog (`src/DirectLLM.Models/catalog.json`, embedded; `%LOCALAPPDATA%\DirectLLM\catalog.json` overrides it when valid) lists GGUFs the engine supports, each pinned to a commit with its files' sizes and SHA-256, and a reduced copy of each file's GGUF header (string arrays such as the vocabulary emptied, about 10-30 KB compressed) so the planner can plan a model that is not on disk.
- `dllm recommend` plans every catalog model on this PC (dedicated VRAM, RAM minus max(4 GiB, a quarter), the calibrated cost model, the folder's free space and SSD/HDD) and prints the picks: **Most capable**, the highest-ranked model whose estimate times 0.8 is at least 5 tok/s, and **Best experience**, the highest-ranked whose estimate times 0.8 is at least 25 tok/s and that reads no disk per token (one line when both are the same model), and **Best for agents**, the highest-ranked whose `--context auto:64K` plan has the agent fit `Ok` (else `Slow`), with its context and full-context decode estimate (`for agents 128K, est. 48 tok/s full`). A model that speculates by default here shows its estimate with speculation in parentheses (`est. 42 tok/s (44 with speculation)`, `42 (44)` in the table), with a note that the gain depends on the text; the thresholds count the plain estimate. Models that do not fit the disk (size + 2 GiB), and plans that read the disk per token on an HDD, are left out; when nothing reaches 5 tok/s the smallest model is shown with its estimate. Without a calibration the estimates are marked rough. The table lists the models at 5 tok/s and above (`--all`: all of them).
  - **Installed models.** It looks for the catalog's models already on this PC in the [model folders](#where-models-live), three levels deep. A GGUF is a catalog entry when its file names and sizes are the entry's (every shard), when it has the size of a one-file entry and its SHA-256 (files up to 2 GiB are hashed), or when it is one file with a split entry's model name and exactly its tensors (merged shards). An installed entry skips the disk-space check, shows as `installed` with its path, and wins a tie: a pick goes to an installed quantization of the same model when that one qualifies too. Other GGUFs of a supported architecture are listed below the table with their own plan's estimate and never picked; one named like a catalog file but with other bytes says so.
  ```
  This PC: AMD Radeon RX 6800, 16.0 GiB VRAM | 31.9 GiB RAM | C:\Users\me\DirectLLM\models: 26.6 GiB free
  Recommended:     Qwen3.5-35B-A3B Q4_K_M  (qwen3.5-35b-a3b-q4_k_m)  installed
                   20.5 GiB on disk, est. 63 tok/s; GPU, experts partly in RAM; no disk reads while writing
                   D:\models\Qwen3.5-35B-A3B-Q4_K_M.gguf
  ...
  Other models on this PC (not in the catalog; never recommended):
  Model                                             Size Est. tok/s  Fit               Path
  Qwen4-35B-A3B-Q4_K_M                          34.7 GiB         46  GPU + RAM         D:\models\Qwen4-35B-A3B-Q4_K_M.gguf (not the catalog's qwen4-35b-a3b-q4_k_m: other bytes under its name)
  ```
- `dllm pull` takes a catalog id, a repository (`owner/repo`, `owner/repo:QUANT`, or `--quant`; without a quant the repository's only GGUF or its `Q4_K_M`) or a `huggingface.co`/`hf.co` URL (`/tree/REV`, `/blob/REV/FILE`, `/resolve/REV/FILE`). A repository that matches a catalog entry gets the entry's pinned commit; any other is resolved to its current commit, its architecture checked from its header (a few MiB read), and noted as not from the catalog. Shards (`-0000N-of-0000M`) download as one model; projector (`mmproj`) and draft-head (`mtp-`) files are left out, except that a catalog model that takes images (Qwen3.5, Qwen4) comes with its vision encoder: the catalog pins one mmproj per entry (size and SHA-256 like the model's files), downloaded into the model's folder where `--mmproj` finds it. `--no-mmproj` leaves it out.
  - Files go to the download folder (`--models-dir`, see [Where models live](#where-models-live)) under `owner\repo\`, first as `FILE.part` with a `FILE.part.json` naming the repository, commit, size and hash. Ctrl+C pauses: the next `dllm pull` resumes with an HTTP range (a part of another commit starts over). Dropped connections, expired links and 429/5xx are retried with backoff (8 attempts). The free space (size + 1 GiB) is checked first; the SHA-256 is checked against the Hub's LFS hash before the file gets its name. A status line shows the bytes, speed and time left; the model's path goes to stdout.
  - `HF_ENDPOINT` (or `--endpoint`) selects a mirror; `HF_TOKEN` (or `--token`) is sent to the endpoint only, never to the CDN it redirects to, for gated repositories. Requests carry only `User-Agent: DirectLLM/<version>`.

Developer tools, hidden from `dllm --help` (`dllm dev` lists them):
```
dllm dev keys     [--markdown]                                     # the debug keys of --debug key=value and DLLM_DEBUG
dllm dev tokenize -m model.gguf -p "text" [--ids] [--no-parse-special]
dllm dev parity   -m model.gguf --kl-base file [--chunks N]          # logits vs llama.cpp (llama-perplexity --kl-divergence-base file)
dllm dev memory   [--probe-gib N] [--elastic K] [--watch S] [--device gpu:N]   # the memory signals (DXGI, PDH, D3DKMT, RAM); with --probe-gib, N 1 GiB buffers and their read bandwidth, the last K at the expert cache's residency priority
dllm dev hog      [--gib G] [--ram-gib R] [--seconds S] [--device gpu:N]     # hold G GiB of VRAM (read every 0.5 s so Windows keeps it resident, as a running game would) and/or R GiB of RAM (capped to leave 4 GiB available) in a second process until Enter, killed or S seconds (pressure tests)
dllm dev catalog  src/DirectLLM.Models/catalog-sources.json --out src/DirectLLM.Models/catalog.json   # build the catalog from the Hub API
dllm dev catalog  --verify src/DirectLLM.Models/catalog.json       # check every entry's files (and mmproj), sizes and SHA-256 against the Hub
dllm dev ctxbench -m model.gguf --text docs [--points 1K,4K,8K,16K,32K] [--decode 64] [--json]   # prefill and decode tok/s as the context fills
dllm dev env      [--json] [--models-dir D]                        # this PC's hardware and software, for a hardware report
dllm dev prefix-swap -m model.gguf [--tokens 17K,64K] [--repeat 3] # park a session in RAM and restore it, against the prefill it replaces
dllm dev kvq      -m model.gguf [--at 4K,16K,32K] [--positions 256] [--variants kv-rot,kv] [--needle] # a simulated int8 KV cache against fp16
```
`env` prints the table of a hardware report (`.agents/skills/tune-for-my-hardware`): each GPU (name, vendor:device id, driver version and date, VRAM, from the display class registry keys), the CPU (name, sockets, cores, threads, AVX/AVX2/AVX-512F/FMA as .NET sees them), RAM (total, free, modules and their lowest configured speed from SMBIOS), the disk holding the download folder (drive letter, model, bus, SSD or HDD, size, free), Windows edition, version and build, battery and power plan, the .NET runtime and SDK, DirectML, the DirectLLM commit the binary was built from (and whether the tree was dirty) and the Vortice package version, and the cached calibration of the adapter the engine opens with the folder's SSD rates; then the hardware file's slug. `--json` prints every value. It reads no user name, host name or serial number and prints no path. `scripts/collect-env.ps1` of the skill writes both outputs to `env.json` and `env.md`.
`prefix-swap` prefills each length of random text tokens, parks the session (the prefix cache's copy to RAM), clears it and restores it, best of `--repeat`, then times the prefill of the same prompt from an empty cache and compares the prompt's last logits after the restore with the prefill's. It prints a Markdown row per length: the state's MiB, park and restore seconds and GB/s, the prefill's seconds and tok/s, the ratio (park + restore) / prefill, and `bit-exact` or the largest logit difference (KV-only models re-evaluate the last token alone, so theirs differ at rounding level). It takes the load options.
`ctxbench` fills one session with real text (`--text`: files, or directories whose `*.md` and `*.txt` files are read in path order) up to each fill point, then decodes `--decode` tokens greedily there and continues from the session's tokens. It prints a Markdown row per point: the segment prefilled, its prefill tok/s and the average from 0, the plan's prefill estimates of both, the decode tok/s and the decode expert hit rate; `--json` prints the points as one JSON document instead (`point`, `context`, `segmentTokens`, `prefillSeconds`, `prefillTokensPerSecond`, `prefillAllTokensPerSecond`, `estimatedPrefillTokensPerSecond`, `estimatedPrefillAllTokensPerSecond`, `decodeTokens`, `decodeSeconds`, `decodeTokensPerSecond`, `expertHitRate`). The context defaults to the last point plus room for the decoded tokens; it takes the load options (`--debug dml-attention=auto` to compare DirectML attention, `--debug profile=all` for a section profile of each point's prefill and decode).
`kvq` measures a simulated int8 KV cache (debug key `kv-sim`) against fp16: it loads the model once per variant, fp16 first, reads the repository's docs teacher-forced and scores the `--positions` tokens before each `--at` key count, printing a Markdown row per variant and key count with the top-1 agreement with fp16 and the KL divergence from it (mean, median, max). `--needle` adds the long-context needle test (a fact at 10%, 50% and 90% of a prompt of the largest key count). The prefix cache is off in these loads. It takes the load options.

The chat (`dllm run` without `-p`):
```
Qwen3 0.6B Instruct (qwen3) · ctx 32768 · loaded in 1.3s
gpu: 28/28 layers on AMD Radeon RX 6800 + output head · VRAM 0.7 GiB, RAM 0.8 GiB
Type a message, or /help for commands. """ starts a multi-line block; Ctrl+C stops a reply.

> What is 2+3? Answer briefly.
Thinking…
Okay, the user is asking what 2 plus 3 is. ... 2 plus 3 equals 5.

2 + 3 = 5
18 prompt tokens · 97 generated · 255.1 tok/s
```
- Loading shows one `Loading <file>…` status line on a terminal, then a two-line summary: the model and context, where it runs and the memory it takes. `-v`/`--verbose` prints the placement, upload and memory details instead (as `serve` does). Warnings and memory-governor actions are always printed.
- The reasoning streams grey under `Thinking…`, the answer in the normal colour; `--show-thinking summary` replaces the reasoning with `thought for N tokens / Xs`, `none` leaves it out. Tool calls the model writes show as `tool call: name {arguments}` lines. Think and tool call tags never show (the reasoning comes from the session's token pieces, the calls from the server's tool call parser).
- Input: `> ` prompts a message. A line ending in `\` continues on the next; a line starting with `"""` opens a block (for pasting) that the next `"""` closes. A message that starts with `//` is sent with one leading `/`.
- Commands: `/help`, `/image [PATH]` (attach an image to the next message; no path lists the pending images, needs an mmproj), `/clear` (forget the conversation, keep the system prompt), `/system [TEXT]` (set the system prompt; no text clears it), `/think [on|off]` (no argument: toggle), `/reasoning [off|low|high|xhigh|default]` (no argument: show), `/show-thinking [full|summary|none]`, `/stats` (the last reply's full statistics, KV cache, expert cache and memory), `/quit`.
- Ctrl+C stops a reply and keeps what it wrote (a reply stopped before any answer is dropped with its message). At the prompt, Ctrl+C asks for a second one; the second, `/quit` or the end of the input exits.
- After each reply a grey line gives the prompt tokens (and how many came from the cache), the generated tokens and the decode speed, with `stopped: the context is full` when the conversation filled the context; a red line then says `The reply stopped: the context is full (N tokens). /clear starts a new conversation.` A message whose prompt leaves less than the output floor (1024 tokens, or `--max-tokens` when smaller) is refused with the counts and not added to the conversation; a reply whose KV cache cannot grow (no video memory left) ends with the error after what it wrote.
- Colours use ANSI escapes (virtual terminal processing on Windows); they are off when the output is redirected or `NO_COLOR` is set. Input and output are UTF-8.

With `-p` the reply goes to stdout the same way, and the full statistics line to stderr (with `--verbose` also the expert-cache total and the memory lines); `--json` replaces the statistics lines with one JSON object on one line (`promptTokens`, `reusedTokens`, `prefillSeconds`, `prefillTokensPerSecond`, `generatedTokens`, `decodeTokens`, `decodeSeconds`, `decodeTokensPerSecond`, `finish`, and `speculative`, `prefillExperts`, `decodeExperts` when they apply). Statistics lines are printed in the invariant culture (`1234.5 tok/s` whatever the Windows locale). When stdout is redirected, only the answer is written there unless `--show-thinking` says otherwise, so `dllm run -m m.gguf -p "..." > answer.txt` gets just the answer. A reply that filled the context adds `The reply stopped: the context is full (N tokens). A larger --context gives the reply more room.` to stderr (also with `--raw`); a prompt that leaves less than the output floor ends the command with an `error:` line.

Calibration: the planner's cost model (GPU, CPU, PCIe and SSD rates, sync costs) is measured once per adapter, driver, CPU and thread count and cached under `%LOCALAPPDATA%\DirectLLM\calibration`. `run`, `serve` and `plan` measure it on first use (a few seconds, printed as `Calibrating ...`); `dllm calibrate` measures again.

Memory reporting:
- `dllm plan` prints the VRAM budget, the physically free VRAM (the card minus what all processes use), the usable VRAM and the bound that set it: `bound by the DXGI budget`, `bound by physically free - 816 MiB margin` (another program holds memory) or `--vram-limit`, and the free RAM with `--ram-limit` when one is set. The plan's `GPU:` line repeats the bound; the `Context:` line gives the context and why (auto with its decode estimates, max, or a count clamped to the model) and the KV in VRAM when a session starts (4096 tokens) and with the context full; when the expert cache holds the KV's VRAM until the context fills, the line under it gives the cache's slots at the start and with the context full. The `Prefill batch:` line gives the batch the plan chose. `Estimated decode:` is plain decoding with the context half full; where the model speculates by default (or with `--speculative on`), a `With speculative decoding` line follows with the estimate at 65% draft acceptance and at 50% and 90%, since the acceptance depends on the text: `42.7 tok/s at 65% draft acceptance (40.3-49.2 at 50%-90%; draft 1.4 ms, auto: plain steps where drafts lose)` for Qwen4-35B-A3B on a 16 GB card. `--context auto` and the recommendation's picks use the plain estimate. After the context lines, `dllm plan` prints what agents get: for an `auto:N` plan `For agents: window 38400, output 8192; decode 76 tok/s empty, 36 full; prefill est. 370 tok/s: a 20K first request about 53 s, a turn (2K in, 400 out) about 18 s`, with `Gave up:` (what stage B paid from the first token and the short-chat speed it costs) and `Slow for agents:` lines when they apply, or `For agents: short.` with the agents whose own first request fits the window; with plain `auto` under 32768 one line names what `--context auto:64K` would give (`For agents: --context auto:64K would give 40960 tokens (est. 48.6 tok/s half full)`). The prefill estimate counts each layer's matrix weights at the calibrated GEMM rate (or the CPU rate, or the prefill stream's cost for streamed layers), attention over the cached keys at 0.35 of the GEMM rate (fitted to Qwen3-8B's ctxbench), and for MoE layers the experts a batch touches that the cache does not hold, uploaded at the measured rate.
- `dllm run --verbose` prints three `memory:` lines after loading and after a `-p` reply (`serve` after loading), and `/stats` in the chat prints them with the KV and expert-cache totals:
  ```
  memory: DXGI 12.9/14.9 GiB budget, non-local 0.1 GiB; adapter 13.4/16.0 GiB used by all processes (2.5 GiB physically free); ours 12.9 GiB dedicated + 0.1 GiB shared; demoted 0.0 GiB; RAM 23.2/31.9 GiB free, commit headroom 14.6 GiB, working set 1.0 GiB
  memory: expert cache 12/12 pages (12119/12119 MiB), last probe 459 456 469 490 496 496 503 468 497 496 496 493 GB/s
  memory: governor on (RAM, DXGI, PDH, D3DKMT, budget events), 1 checks, 0 units released (0 MiB), 0 grown (0 MiB)
  ```
  `ours ... shared` and `demoted` rise when Windows moves our buffers to system memory; the probe line gives each expert-cache page's read bandwidth (`-` = dropped). Each governor action is logged as it happens: `memory: dropped expert cache pages 2,3 (2.0 GiB in system memory; D3DKMT reports 2.0 GiB demoted to system memory (+1.2 GiB); 3.5 GiB of VRAM held by other processes); 9/12 pages left`, `memory: grew expert cache by page 2 (1.0 GiB; 7.9 GiB free); 10/12 pages`, `memory: released 3.8 GiB of expert arena (RAM 4.2 GiB available, commit headroom 8.7 GiB, reserve 6.0 GiB); 1489/2807 slots`. With the RAM arena a fourth line gives its live slots. `/stats` adds the governor's last five actions (`memory: earlier: ...`).
- The prefix cache logs each action as `prefix-cache:` lines (in `serve`'s log and `run --verbose`): `prefix-cache: parked 17183 tokens (795 MiB, 0.17 s); 1 entry, 0.8 of 6.8 GiB`, `prefix-cache: restored 17180 of 17185 tokens from RAM (795 MiB, 0.18 s)`, `prefix-cache: evicted 1 entry (16950 tokens, 780 MiB): superseded` (or `over budget`, `RAM pressure`), `prefix-cache: not parked (1.9 GiB is over the 1.0 GiB budget)` (or the RAM and commit headroom that was missing), and `prefix-cache: lost 16950 tokens: this prompt continues a conversation that was parked and evicted`. The disk tier adds `prefix-cache: disk cache in D:\cache (5.9 GiB for every model, read 0.6 GB/s)` at load, `prefix-cache: wrote 18176 tokens to disk (819 MiB in 10 files, 2.80 s): stable head` (or `seen twice`, `returned to`, `evicted from RAM`, `unload`), `prefix-cache: restored 18176 of 18176 tokens from disk (618 MiB, 1.35 s read at 0.5 GB/s, 0.14 s upload)`, `prefix-cache: not restored from disk (estimated 19.6 s against a 23.0 s prefill)`, `prefix-cache: disk read stopped at its deadline after 4096 of 20480 tokens`, `prefix-cache: evicted 3 files from disk (12288 tokens, 432 MiB): over budget` (or `unused for 30 days`, `low disk space`, `invalid (...)`), and `prefix-cache: the disk cache is off: ...` with the reason. Anchors log `prefix-cache: anchored 20446 tokens at 4096, 8192, 12288, 16384, 18176 (5 anchors, 251 MiB)`. The memory governor logs `memory: released 1.6 GiB of parked conversations (prefix cache; RAM pressure)`.

## Options

The options say what to run and within what limits; `LoadSettings` (`DirectLLM.Hosting`) maps them to `EngineOptions`, the sampling overrides and the reasoning effort, for the CLI and the app's Settings alike, and checks them with the same parsers; the planner and the calibration choose how (layers, expert placement, batch, DirectML attention, the prefill stream). The mechanisms can still be forced with [debug keys](#debug-keys).

**Load.** `run`, `serve`, `plan` and `dev parity` take all of these.

| Option | Meaning |
|---|---|
| `-m`, `--model MODEL` | The GGUF model: a file (any shard of a split model), a file or model name in the model folders, a catalog id or a pulled repository (see [Where models live](#where-models-live)). |
| `-c`, `--context auto\|auto:N\|max\|N` | Context per session, in tokens (`8192`, `32K`). Default `auto`: the largest context from 4096 up to the model's trained length, at most 131072, whose plan keeps the GPU layers, the output head, the expert mode and DirectML attention of the plan at 4096 and whose estimated decode speed with the context full keeps 75% of the estimate at 4096 (on the CPU also: whose KV cache fits in a quarter of the free RAM). The estimate counts what attention reads per cached key and the expert-cache slots the KV cache takes, so dense models stop early (Qwen3-8B 8K, Qwen3-30B-A3B 16K on a 16 GB card) and models with little KV per token grow toward their trained length (Qwen3.5-35B-A3B 64K, Qwen4-35B-A3B 128K). The KV cache grows as the conversation fills it, and on MoE models the expert cache holds its VRAM until then and gives it back a page at a time, so a short chat decodes as fast as with a 4096 context and a long one slows down as the estimates say; if no VRAM is left for it to grow, the reply fails with an error (the server's 503 `kv_cache_exhausted`; the CLI and the app show the message after the partial reply). `dllm plan` prints the choice with the decode estimates at 4096 and with the chosen context empty and full, and the next size it rejected and why. `auto:N` (`auto:64K`, `auto:65536`; N at least 4096), the goal for code agents and `dllm serve`'s default (`auto:64K`): whatever the KV costs only as the context fills (attention reading more keys, the expert cache giving pages back) is taken up to N, as long as a short chat keeps 95% of the 4096 plan's speed and the full-context decode estimate times 0.8 stays at 10 tok/s or more; costs paid from the first token (a GPU layer, the output head, the expert mode, DirectML attention, the MTP head) are taken only to reach min(N, 32768), choosing among the variants the one with the shortest agent turn (2,000 prompt tokens and 400 generated with the context half full), and never where the full-context decode estimate times 0.8 is under 5 tok/s or the prefill of a cold 20,000-token request times 0.8 is under 50 tok/s. Where 32768 is out of reach the plan keeps the largest context that is (never less than `auto` gives) and says agents are short. It never gives less than `auto`. The plan's agent fit: `Ok`, `Slow` (warned: full decode under 10 or cold prefill under 200 tok/s, counted at 0.8, or costs paid up front), `Short` (under 32768) or `Unfit` (under 16384). `max`: the model's trained length. `N`: a requirement; above the trained length it is clamped, with a warning. The context is fixed when the model loads; a device rebuild keeps it. |
| `--device auto\|cpu\|gpu\|gpu:N` | Where to run. `auto` picks the GPU when there is one, and for MoE models only when the plan says it is faster; `gpu:N` is DXGI adapter N (high-performance order), `gpu` the first hardware adapter. With `cpu`, `plan` prints the CPU-only plan. |
| `--vram-limit SIZE` | VRAM to use at most (`6G`, `512M`). The plan takes the smaller of this and what is free; the memory governor only shrinks below the plan, so the limit holds while running. Unlike `--debug hog-vram`, it occupies nothing. |
| `--ram-limit SIZE` | RAM to count on for weights read on the host. When the MoE experts the host reads do not fit under it, they go through a RAM arena sized from what the limit leaves (unbuffered SSD reads); the dense weights of CPU layers stay in the OS page cache, so for them the limit is a planning input and a warning in the plan, not an enforced cap. |
| `--prefix-cache auto\|off\|SIZE` | RAM for conversations a request replaces in the KV cache ([design-prefix-cache.md](design-prefix-cache.md)). The engine keeps one conversation in VRAM; when a request with another prompt would overwrite one of 512 tokens or more (Crush's title request, a chat turn beside an agent, a second agent), that conversation is copied to RAM first (its KV cache, the recurrent state at its restore points and the MTP draft head's KV), and a later request that continues it copies it back instead of reading its prompt again. Up to 16 conversations, least recently used out first; one that a longer one continues is dropped. `auto` (the default): a quarter of the RAM the plan leaves free (after the host's weights, the RAM expert arena, the experts' page cache and 4 GiB), at most 8G, off when that is under 512 MiB; where an MoE's experts read through the mmap take the RAM (Qwen4-35B-A3B on 32 GB), two conversations of 17K tokens (1.5 GiB), since a parked conversation saves more than the page cache it displaces costs; `dllm plan` prints it (`Prefix cache: 6.8 GiB of RAM (8 conversations of 17K tokens at 0.8 GiB)`). A size sets it; `off` (or `--debug prefix-cache=off`) parks nothing, so another prompt costs the replaced conversation's prefill as before. Parking keeps 4 GiB of RAM and commit headroom free (the model file's mapped pages count as free RAM, since Windows takes them back first): it drops older entries first and parks nothing that would not fit; the memory governor releases entries (all but the newest first) before the RAM expert arena when RAM runs low. The output is the same as without it: a restored conversation resumes bit for bit. |
| `--prefix-cache-disk auto\|off\|SIZE` | Disk for long prompt prefixes, kept across restarts ([design-prefix-cache-tiers.md](design-prefix-cache-tiers.md)): an agent's system prompt and tools (the prompt up to its first end of turn, written after the request that read it), the prefix where two conversations met, a conversation restored from RAM (10 s later), one the RAM budget evicted, and the conversations at a graceful unload (at most 5 s). Only prefixes of 2048 tokens or more whose restore saves 2 s or more are written, from a background thread with unbuffered writes. A request restores from disk when that saves at least 1 s and costs at most half the prefill it replaces at the folder's measured read rate; the read stops at that deadline, so a slow disk costs at most half a prefill once. On a hybrid model the restore points are the anchors (end of the system block, every 4096 tokens, a divergence, a conversation's end). `auto` (the default): min(16G, 10% of the volume's free space), off below 2G, and off when the default folder is on a hard disk; the budget is for every model together, evicted by one score of uses (7-day half-life), size and the prefill saved; files unused for 30 days go, and the volume keeps max(8G, 5%) free. Needs `--prefix-cache` on. `off` (or `--debug prefix-disk=off`) reads and writes nothing |
| `--prefix-cache-dir PATH` | The disk cache's folder (default: `DIRECTLLM_PREFIX_CACHE_DIR`, else `%LOCALAPPDATA%\DirectLLM\prefix-cache`). A folder set here or by the variable is used on any drive, a hard disk included (the per-request cost model guards it). The folder holds `cache.json` (format and salt), one folder per model identity (the model's header and sampled content, vision encoder, adapters, layout, numerics and KV format: another model or quantization never reads another's files) with checksummed extents of KV rows and anchors, an index and one journal per process; several processes may share it. Not encrypted: the files can be turned back into the prompts by someone with the model; `cache_prompt: false` requests are never written. `dllm cache stat\|clear\|bench` inspect, clear and measure it |
| `--hot-experts on\|off` | The hot-expert preload, on by default for `run` and `serve` and off for the measurement commands (`dev ctxbench`, `dev parity`, `dev kvq`, `dev prefix-swap`), whose numbers must not depend on an earlier run. On a MoE model whose decode caches experts in VRAM, the experts the cache holds are written most recently used first at unload and every 5 minutes of use, to `%LOCALAPPDATA%\DirectLLM\hot-experts\<model identity>.bin` (the identity hashes the model's header, so another file or quantization never reads another's list). After the next load they are uploaded from the mapped file while the engine is idle: before the first request, and between requests after 0.5 s without a forward pass. They go into free slots behind everything a request used, and a forward pass never waits for them. Without it the first reply decodes at about half the warm speed (Qwen3-30B-A3B 34 against 73 tok/s, Qwen4 15 against 36) while CPU misses fill the cache. The log says `experts: preloaded N hot experts (X MiB) in S s`. A list that does not match (another model, a truncated or damaged file) is ignored with a warning. |
| `-t`, `--threads N` | CPU threads (default: physical cores). |
| `--speculative auto\|on\|off` | Speculative decoding with the model's multi-token-prediction (MTP) layer: each decode step drafts tokens with it and verifies them in one pass. The output is the same as without it (greedy: token for token). `auto` loads the draft head for Qwen4, and for Qwen3.5 on the GPU (on the GPU when the plan has room, `dllm plan` prints its VRAM) and chooses per step: it measures the tok/s of speculative and of plain steps in the session and keeps the faster, probing the other now and then, so it speculates on code and chat and stops where drafts are mostly rejected. `on` speculates on every step. Models without an MTP layer ignore it. |
| `--speculative-depth N` | Drafts per step, 1 to 3 (0: the model's default, 1). |
| `--debug key=value` | Force a mechanism the planner or the calibration chooses (repeatable; see [Debug keys](#debug-keys)). |
| `--mmproj FILE\|none` | The vision projector (an mmproj GGUF of the model, e.g. `mmproj-Qwen3.5-0.8B-Q8_0.gguf`) for image input. Default: the one `mmproj*.gguf` beside the model whose projection fits it; `none` loads none. Qwen3.5 and Qwen4 only. The encoder runs on the GPU when the model's first layer does and its weights and the activations of the largest image fit in VRAM, else on the CPU (host memory); the plan's `vision encoder:` line says which and why. |
| `--image-min-tokens N`, `--image-max-tokens N` | Tokens per image (default 256 and 2116): an image is resized, keeping its aspect, to a multiple of 32 pixels whose 32 x 32 tiles number between the two. More tokens read small text better and cost prefill time. |
| `--lora FILE` | A LoRA adapter in llama.cpp's GGUF format, applied at run time at scale 1 (as llama.cpp's `--lora`). Repeatable, or comma-separated; several adapters add up. Each targeted matrix adds scale · alpha / rank · B (A x), with `adapter.lora.alpha` from the file (without one: the scale as it is). An adapter made for another architecture or base model (a tensor the model lacks, other shapes) fails the load with an `error:` line naming the file and tensor. The plan counts its pairs (`LoRA N MiB` with the VRAM). |
| `--lora-scaled FILE:SCALE` | The same with a scale, e.g. `adapter.gguf:0.5` or `D:\models\adapter.gguf:1.8` (the scale follows the last colon). Scale 0 checks the adapter and leaves it out. |

**Run and serve.**

| Option | Meaning |
|---|---|
| `--temperature`, `--top-k`, `--top-p`, `--presence-penalty`, `--seed` | Sampling. Each flag left out keeps the model card's value for thinking on or off: Qwen3 temperature 0.6 / top-p 0.95 / top-k 20 thinking, 0.7 / 0.8 / 20 not; Qwen3.5 1.0 / 0.95 / 20 thinking and 0.7 / 0.8 / 20 not, both with presence penalty 1.5; Qwen4 1.0 / 0.95 / 20 thinking, 0.7 / 0.8 / 20 with presence penalty 1.5 not thinking. The seed is random by default. Min-p, repeat and frequency penalties are server request fields only. |
| `--reasoning-effort off\|low\|high\|xhigh` | Thinking. `off` disables it (an empty think block); the default is the model's (thinking on; Qwen4: high). Qwen4 takes the level (the template's "Reasoning effort is set to ..." line); Qwen3 and Qwen3.5 only think or not, so `low`, `high` and `xhigh` mean thinking on. |

**Run only.**

| Option | Meaning |
|---|---|
| `-p`, `--prompt TEXT` | Answer this prompt and exit. Without it, `run` is an interactive chat (see [Commands](#commands); `/help` lists its commands, Ctrl+C stops a reply). |
| `--system TEXT` | System prompt. |
| `--image FILE` | Attach an image (PNG, JPEG, BMP, GIF, TIFF, WebP) to the prompt, or to the first message of the chat (repeatable; not with `--raw`). Needs an mmproj (`--mmproj`). |
| `--show-thinking full\|summary\|none` | How the reasoning shows: streamed grey (`full`), one `thought for N tokens / Xs` line (`summary`) or not at all. Default: `full`, except `none` when `-p`'s stdout is redirected. `/show-thinking` changes it in the chat. |
| `-v`, `--verbose` | Print the placement, upload and memory details while loading (instead of the two-line summary), and after a `-p` reply. |
| `-n`, `--max-tokens N` | Most tokens per reply. Default: no limit; a reply ends at the end of the turn or when the context is full (which `run` says). A limit beyond the room the prompt leaves is cut to it. |
| `--raw` | Complete the prompt as plain text, without the chat template, with the model's non-thinking sampling (needs `-p`). |
| `--json-schema FILE` | Constrain the answer to JSON that follows the schema in FILE (needs `-p`; the schema subset is under HTTP server, structured output). The reasoning stays free; the grammar starts after `</think>`. |

**Serve only.**

| Option | Meaning |
|---|---|
| `--host ADDR`, `--port N` | Bind address (default 127.0.0.1: this PC only; `::` or `[::]`: every interface, IPv4 and IPv6 through one dual-mode socket; or one address) and port (default 3556, "DLLM" on a phone keypad, outside Windows' dynamic and Hyper-V excluded ranges; 0 binds any free port and prints the one bound). A non-loopback bind without an API key prints a warning; the Host-header check applies only to loopback binds (or to `--allowed-host`), so LAN clients are not refused. |
| `--api-key KEY` | Require this bearer token on every endpoint except `/health` (or set `DLLM_API_KEY`). |
| `--allowed-host H` | Also accept this Host header (repeatable; `*` disables the check). |
| `--max-queue N` | Requests that may wait before a 503 (default 16). |
| `--cors` | Allow cross-origin requests from any origin. |
| `--image-files true\|false` | Let image parts name files on the server's machine (absolute paths, `file://` URLs). Default: on for a loopback bind, off otherwise. `data:` URLs always work. |
| `--image-urls` | Fetch http(s) image URLs of image parts (off by default). |
| `--load-on-demand` | `serve`: listen at once and load the model on the first request that needs it (`/health` and `/v1/models` never load it). |
| `--alias NAME` | Model id reported by the API (default: the file name). |
| `--dump-requests DIR` | Debugging: write each request body to DIR as a numbered JSON file (`{"method", "path", "headers", "body"}`, without the `Authorization`, `x-api-key` and `Cookie` headers) and one line per request (time, number, status, method, path, user agent, error message) to `DIR\requests.log`. `tools/agent-probe.ps1` uses it to record what code agents send. |

The sampling and `--reasoning-effort` flags given to `serve` are defaults, field by field. Each request starts from the model's preset for its own thinking mode (text completions: not thinking), the flags replace the fields they set, and the request's own fields replace both. `--reasoning-effort` applies to requests that set neither `reasoning_effort` nor `enable_thinking`.

### Debug keys
`--debug key=value` (repeatable, or comma-separated: `--debug experts=cpu,expert-slots=64`) forces a mechanism the planner, the calibration or a fixed default would choose; for experiments, benchmarks and bug reports, not for normal use. `DLLM_DEBUG=key=value,...` sets the same keys for every command; a `--debug` flag wins over it. An on/off key given without a value means on (`--debug trace`). Sizes need a unit (`12G`, `512M`). An unknown key or a bad value is a parse error. `dllm dev keys` prints this table from the code (`DebugKeys.All`, `src/DirectLLM/Runtime/DebugKeys.cs`):

| Key | Values | Default | Effect |
|---|---|---|---|
| `gpu-layers` | auto / N | auto | layers on the GPU, from the first (0: CPU only); auto = as many as fit |
| `hog-vram` | size | 0 | occupy this much VRAM before planning and loading, to simulate a smaller card (it really holds the memory, so Windows demotes as on that card; --vram-limit only plans) |
| `experts` | auto / resident / cache / cpu | auto | where the MoE experts of GPU layers live |
| `expert-slots` | N | 0 | cap on VRAM expert cache slots (0 = as many as fit) |
| `decode-miss` | cpu / upload | cpu | expert cache misses in decode: compute on the CPU or upload |
| `prefill-miss` | cpu / upload | upload | expert cache misses in prefill |
| `mtp-device` | auto / cpu | auto | the MTP draft head: on the GPU when the plan has room next to a trunk all on the GPU (auto), or on the CPU |
| `spec-probe` | N | 8 | --speculative auto: plain decode steps between two speculative probes while plain decoding measures faster (while speculation does, a plain probe every 8 times as many steps); 0 = speculate on every step |
| `expert-source` | auto / mmap / arena | auto | host copy of the experts: the mmap (page cache) or a RAM arena over unbuffered SSD reads; auto uses the arena when the experts do not fit comfortably in free RAM |
| `expert-arena` | size | auto | size of the RAM expert arena (selects the arena; simulates a machine with less RAM) |
| `expert-lru` | auto / layer / global | auto | per-layer or global LRU partitions of the VRAM expert cache |
| `ssd-prefetch` | auto / on / off | auto | read the next layer's predicted experts from the SSD into the arena ahead of decode; auto: on SSDs calibrated at 2 GB/s or more |
| `cpu-warm` | on / off | on | CPU decode: idle threads warm the CPU caches with the next step's weights and predicted experts |
| `dml-attention` | auto / on / off | auto | prefill attention over long contexts through DirectML; auto only for attention shapes the own grouped kernel does not cover (GQA groups other than 4 or 8, e.g. Qwen3-0.6B; elsewhere the own kernel is as fast) and only when the plan has VRAM to spare, on for every shape even at the cost of GPU layers |
| `dml-attention-min-keys` | auto / N | auto | smallest key count (pos0 + n) of a prefill batch that uses DirectML attention; auto: the adapter's row in AdapterDefaults (src/DirectLLM/Gpu/AdapterDefaults.cs), else 1536 |
| `prefill-stream` | auto / on / off | auto | prefill of a partial offload's CPU layers on the GPU, streaming their weights; auto when the cost model says it pays |
| `prefill-stream-min-tokens` | N | 0 | stream exactly the prefill batches of at least N tokens instead of the cost decision (0 = the cost decision) |
| `prefill-batch` | auto / N | auto | tokens per prefill step; auto: the GPU plan picks the largest of 512, 256 and 128 that costs no GPU layer and at most 2% of the decode estimate (with experts uploaded per batch: of 128 to 4096, the one with the shortest estimated 20K-token turn that costs at most 3%), the CPU uses 256 |
| `gpu-frames` | auto / N | auto | GPU command allocators in flight (at least 2); auto: the adapter's row in AdapterDefaults (src/DirectLLM/Gpu/AdapterDefaults.cs), else 8 |
| `gpu-frame-spin-us` | auto / N | auto | microseconds to spin on a frame fence before blocking; auto: the adapter's row in AdapterDefaults (src/DirectLLM/Gpu/AdapterDefaults.cs), else 500 |
| `gpu-layers-per-submit` | auto / N | auto | layers recorded per GPU submission for batches under 16 tokens; auto: the adapter's row in AdapterDefaults (src/DirectLLM/Gpu/AdapterDefaults.cs), else 4 |
| `gpu-compute-units` | auto / N | auto | compute units (AMD CUs, NVIDIA SMs, Intel Xe cores) the GEMM tile choice assumes; auto: the adapter's row in AdapterDefaults (src/DirectLLM/Gpu/AdapterDefaults.cs), else 60 |
| `gemm-int8` | on / off | on | prefill GEMMs of Q4_0, Q8_0, Q4_K, Q5_K, Q6_K and IQ4_NL weights over activations quantized to int8 as llama.cpp's CPU path does (Q8_0, Q8_K for the K-quants), with packed int8 dot products (where the GPU runs shader model 6.4); off: the fp32 dequant GEMMs |
| `profile` | off / cpu / all | off | dllm run and dev ctxbench: section timing after the reply (ctxbench: per fill point); all adds per-kernel GPU regions (their barriers serialize the GPU) |
| `trace` | on / off | off | dllm run: print the hidden-state checksums of every block |
| `kv-sim` | off / k / v / kv / k-rot / v-rot / kv-rot | off | simulate an int8 KV cache on the GPU: the K and/or V rows a step writes are replaced by what int8 with one fp16 scale per row and KV head gives back, -rot after a Walsh-Hadamard rotation (K over the head, V over blocks of 64); to measure its quality against fp16 (dllm dev kvq) |
| `show-top` | N | 0 | dllm run -p: print the top N candidates after the prompt |
| `memory-governor` | on / off | on | the memory governor's actions at step boundaries (drops expert-cache pages found in system memory and grows them back once VRAM is free; shrinks and grows the RAM expert arena with free RAM); reporting stays on |
| `memory-rebuild` | on / off | off | when the expert cache cannot absorb VRAM pressure (dense weights or KV in system memory for 3 samples), rebuild the model with fewer GPU layers at the next turn, moving every session's KV and recurrent state; rebuild with more once VRAM has been free for 5 minutes (2 GiB dead band) |
| `prefix-cache` | on / off | on | the prefix cache: a conversation a request would replace in the KV cache is parked in RAM and restored when a request continues it (its budget: --prefix-cache); off turns it off whatever the budget |
| `prefix-anchors` | on / off | on | the prefix cache's anchors: copies of a hybrid model's recurrent states at the end of the system block, every 4096 tokens and where a divergence was seen, so another conversation on the same prefix resumes there instead of at 0 |
| `prefix-disk` | on / off | on | the prefix cache's disk tier: long prefixes kept on disk across restarts (its budget: --prefix-cache-disk, its folder: --prefix-cache-dir); off reads and writes nothing whatever the budget |
| `prefix-disk-write` | T1+T2+T3+T4+T5 | all | the disk tier's write triggers, joined by +: T1 a system prompt, T2 a prefix seen twice, T3 a parked conversation that was restored, T4 one evicted from RAM, T5 the conversations at unload |
| `ram-reserve` | size | 2G | RAM the memory governor leaves to other programs: the RAM expert arena gives slots back while less is available (for two samples, or that little commit headroom) and grows again with 4 GiB more free |
| `kmt` | on / off | on | read D3DKMTQueryStatistics (undocumented; used only after its layout check passes) |

## Environment variables

| Variable | Effect |
|---|---|
| `DLLM_API_KEY` | `dllm serve`: bearer token when `--api-key` is not given. |
| `DLLM_MODEL_PATH` | More folders that hold GGUF models, separated by `;`, after the shared file's (see [Where models live](#where-models-live)); `dllm` and the app read it. |
| `DLLM_DEBUG` | Debug keys for every command, `key=value,...` (see [Debug keys](#debug-keys)). |
| `DIRECTLLM_PREFIX_CACHE_DIR` | The disk prefix cache's folder when `--prefix-cache-dir` is not given (the tests point it at a temporary folder per process). |
| `HF_ENDPOINT` | `dllm pull`: the Hugging Face endpoint (a mirror) when `--endpoint` is not given; default `https://huggingface.co`. |
| `HF_TOKEN` | `dllm pull`: access token for gated repositories when `--token` is not given. |

Tests only (`tests/DirectLLM.Tests/TestSupport/TestEnvironment.cs`):

| Variable | Default | Effect |
|---|---|---|
| `DLLM_SLOW_TESTS` | off | `1`: run the slow model parity tests |
| `DLLM_NETWORK_TESTS` | off | `1`: run the tests against the real Hugging Face Hub |
| `DLLM_NO_GPU` | off | `1`: skip the GPU tests |
| `DLLM_MODELS_DIR` | `d:\downloads` | directory of the GGUF test models |
| `DLLM_MMPROJ_DIR` | `DLLM_MODELS_DIR\mmproj` | directory of the vision encoders (mmproj GGUFs) of the vision tests |
| `DLLM_LLAMA_BIN` | (dev machine) | llama.cpp binaries for reference logits (else `llama.cpp\build\bin` next to the repository or a parent folder) |
| `DLLM_REQUIRE` | none | `generated`, `small` or `all`: fail instead of skip when a test model of that tier is missing (see [Tests](#tests)) |
| `DLLM_REQUIRE_TEST_MODELS` | off | `1`: the same as `DLLM_REQUIRE=generated` |

## HTTP server
Endpoints:
- `GET /health`: `status` (`ok`, `recovering` after device loss; with `--load-on-demand` also `unloaded`, `loading`, `failed` with an `error`, or `no_model`), `model`, `device`, `busy`, `queued`, `memory`, `prefix_cache` (`entries`, `bytes`, `budget`: the parked conversations; `disk`: `path`, `files`, `bytes`, `budget`, `read_bytes_per_second`, `hits`, `misses`, `written_today`, `ready`, or null when the disk tier is off; null when the prefix cache is off), `context` (below), `version` (the build's, e.g. `0.1.0-dev`). Never loads the model.
  - `context`: `size` (the context in tokens), what agents are told of it (`advertised`, the window: the context less `headroom`, a sixteenth of it between 1024 and 4096; `output`, the reply limit agents ask for; `input`, the window less the output), `output_floor` (the least output a prompt must leave room for when it sets no smaller limit), `kv` (`f16`), `goal` (`auto`, `max` or the token count the load asked for; null when not known) and `planned` (`true` while the model is not loaded: the size is the last plan's or load's for the model in use and that goal). Null when the model is not loaded and no plan or earlier load says.
- `GET /v1/models`: the model in use (its details in `meta` once loaded), then an entry `directllm`, the name agent configurations use (any model name is served by the model in use; the list is for agents that check theirs against it). Never loads the model.
- `POST /v1/chat/completions`: SSE streaming, `reasoning_content` for thinking, `usage`, `stop`, `reasoning_effort` (`off`, `low`, `high`, `xhigh`; every model, levels as for `--reasoning-effort`) and its older switch `enable_thinking` (`false` with an effort other than `off` is a 400), `preserve_thinking` (Qwen4), all three at the top level or in `chat_template_kwargs`, and tool calling (below).
- `POST /v1/completions`
- `POST /v1/responses` (OpenAI Responses API, below); `GET` and `DELETE /v1/responses/{id}` for stored responses.
- `POST /v1/messages` (Anthropic Messages API, below) and `POST /v1/messages/count_tokens`.
- `POST /v1/tokenize`
- `POST /v1/detokenize`

Defaults and behaviour:
- **Sampling and length.** Request fields `temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty`, `frequency_penalty`, `repeat_penalty`, `repeat_last_n` (-1 = whole context), `seed` (negative = random) and `cache_prompt` (default true; false reads the whole prompt again, reusing nothing of the KV cache or the prefix cache, though the conversation it replaces is still parked; its state is never written to the disk cache) apply over the `serve` defaults and the model's preset. `max_tokens` / `max_completion_tokens` default to the rest of the context.
- **Context limits: an error, never a cut.** A prompt must leave room for an output floor: 1024 tokens, or the request's own token limit when smaller (and at most a quarter of the context, which binds only below 4096). A prompt that leaves less is refused before anything runs, on every API:
  | API | Prompt + floor over the context | Token limit beyond the room left (the floor fits) | A reply that fills the context |
  |---|---|---|---|
  | `/v1/chat/completions`, `/v1/completions` | 400 `context_length_exceeded`, `This model's maximum context length is C tokens. However, the prompt has N tokens and at least F must be left for the reply, so the prompt may have at most M tokens. ...` | 400 `context_length_exceeded`, in OpenAI's words: `... However, you requested T tokens (N in the messages, K in the completion). ...` | `finish_reason` `length` |
  | `/v1/responses` | 400 `context_length_exceeded` (`param` `input`); in a stream that started before the request could be read (a lazy load), an `error` event and `response.failed` | accepted: the reply may use the room there is (`max_output_tokens` bounds it; `truncation` is never applied, the response says `disabled`) | `status` `incomplete`, `incomplete_details.reason` `max_output_tokens` |
  | `/v1/messages` | 400 `invalid_request_error`, `prompt is too long: N tokens > M maximum` (M = context - floor; Claude Code compacts on exactly this text) | accepted, as Anthropic does for Claude 4.5 and later | `stop_reason` `model_context_window_exceeded` (a smaller `max_tokens` reached stays `max_tokens`) |

  The server log's line for a reply that filled the context says `finish length (the context is full: C tokens)`, and the app's request log marks it. The planned context is the server's promise: if the KV cache cannot grow to hold the conversation before the context's end (no video memory left, even after the expert cache gave its pages back), the request fails with 503 `kv_cache_exhausted` and the engine's account (`The reply stopped after K tokens, with the conversation at L of C tokens: The KV cache cannot grow past ...`), logged as an error; once a stream has started, the partial output is followed by the API's error event (a chat chunk with `error`, Anthropic's `event: error`, Responses' `error` and `response.failed`) and no normal finish. Device loss (503 `device_lost`) and other failures (500) end a stream the same way.
- **Request size.** Bodies up to 32 MiB (`DirectLlmServerOptions.MaxRequestBodyBytes`; an agent's long session with images in its tool results grows past a few MiB); larger ones get 413.
- **Binding and auth.** The server binds to 127.0.0.1 unless `--host` says otherwise. When a key is set, every endpoint except `/health` requires it as a bearer token (`Authorization: Bearer KEY`) or an `x-api-key: KEY` header (Anthropic clients).
- **Queueing.** Requests run one at a time from a bounded queue (503 when it is full), and the KV prefix is reused across turns.
- **Loading on demand** (`--load-on-demand`; in the library an `EngineHost` passed to `DirectLlmServer` with its queue). The server listens before the model is loaded; the first request that needs it (a generation, `/v1/tokenize`, `/v1/detokenize`, `count_tokens`) loads it, and requests behind it wait for the same load. A streaming request gets its headers and keep-alives while it waits; a cancelled request does not cancel the load. A failed load is a 503 `model_load_failed` with the reason (an SSE error event once the stream started), and the next request tries again. Without a model in use (an `EngineHost` before `UseAsync`, the GUI before a model is chosen) requests get 503 `no_model`.
- **Device loss.** If the GPU device is lost, that request gets a 503 `device_lost` and the engine recovers before the next request.
- **Start line.** `dllm serve` prints the context and what agents are told once the model is loaded: `Context 40960 (auto); agents: window 38400, output 8192`; with `--load-on-demand` it plans the model in the background and prints `Context 40960 (planned, auto); ...`.
- **Memory.** `/health` has a `memory` object (null without a model governor), read without waiting for a running request. Bytes; `null` marks a signal this machine does not provide:
  - `vram_budget`, `vram_usage`, `non_local_usage`: DXGI, this process (accounting: demoted buffers stay in `vram_usage`).
  - `adapter_dedicated_total`, `adapter_dedicated_used`, `physical_free`: the card, all processes (PDH).
  - `process_dedicated`, `process_shared`: this process (PDH; demoted buffers count as shared).
  - `demoted`: bytes Windows demoted to system memory (D3DKMT); `demoted_critical`: the part in the high priority classes (dense weights, KV; the expert-cache pages sit below normal priority); `demotion_detected`: `demoted`, or a probed page below the system-memory bandwidth.
  - `ram_available`, `ram_total`, `commit_available`, `working_set`.
  - `sources` (the signals in use), `governor` (`on`/`off`), `checks` (read probes run), `pages_released` (units: pages or arena slots), `bytes_released`, `units_grown`, `bytes_grown`, `failed_grows`, `last_action`, `last_action_time`.
  - `elastic`: per elastic item (the expert cache, the RAM expert arena) `name`, `tier` (`vram`/`ram`), `bytes`, `max_bytes`, `pages`, `live_pages` (units: pages or slots), `last_probe_gb_per_s` (per page; null = dropped or not probed).
  - `events`: the governor's last 32 actions, oldest first: `seq` (from 1 per model; a poller keeps the last it saw), `time`, `kind` (`shrink`, `grow`, `grow_failed`, `warning`, `rebuild`), `item` (null for a warning or a rebuild), `bytes` (a rebuild: the session state it moved), `live_units`, `units` (a rebuild: GPU layers after it and the model's layers; the sequence continues across a rebuild), `message` (the log line).

Images (Qwen3.5 and Qwen4 with an mmproj loaded; a model without one answers 400):
- **Chat completions:** content parts `{"type": "image_url", "image_url": {"url": ...}}` (or `"image_url": "..."`) between `text` parts of user messages (not system messages).
- **Responses:** `{"type": "input_image", "image_url": ...}` parts in message content.
- **Messages:** `{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": ...}}` or `{"type": "url", "url": ...}` blocks in user turns.
- **Sources.** `data:image/...;base64,` URLs always; an absolute file path or `file://` URL when the server allows files (`--image-files`, by default on a loopback bind); an http(s) URL only with `--image-urls`. PNG, JPEG, BMP, GIF, TIFF and WebP; each image costs 256-2116 prompt tokens (`--image-min-tokens`, `--image-max-tokens`) and is encoded (on the GPU next to a GPU model) when the prompt is prefilled. The KV prefix cache keys on the image, so resending the same image in a follow-up costs nothing.

Structured output (chat and text completions):
- **Request.** `response_format`: `{"type": "text"}` (default), `{"type": "json_object"}` (any JSON object), `{"type": "json_schema", "json_schema": {"name", "schema", "strict"}}`; llama.cpp's top-level `json_schema` also works. It cannot be combined with `tools` (unless `tool_choice` is `"none"`). An invalid or unsupported schema is a 400 with code `unsupported_schema`.
- **Constrained decoding.** The answer is generated under a grammar compiled from the schema (`Grammar.FromJsonSchema`), streamed or not; with thinking on, the reasoning is free and the grammar starts after `</think>`. The reply can only end where the JSON is complete, so `finish_reason` `stop` means valid JSON; `length` means the token limit cut it.
- **Schema subset.** Supported: `type` (object, array, string, number, integer, boolean, null, or a list of them), `properties` with `required` (keys come in the declared order; optional ones may be left out), `additionalProperties` (absent or false: no other keys once `properties` are declared; true or a schema: more keys after the declared ones; an object without `properties` takes any keys), `items`, `minItems` / `maxItems` (counted up to 64), `enum`, `const`, `anyOf` / `oneOf` (any branch matches), `allOf` with one schema, `nullable`, local `$ref` (`#`, `#/$defs/...`, `#/definitions/...`, recursion allowed), and `true` / `{}` (any value).
- **Accepted but not enforced:** `format`, `pattern`, `minLength` / `maxLength`, `minimum` / `maximum` and the exclusive bounds, `multipleOf`, `uniqueItems`, `minProperties` / `maxProperties`, and annotations (`title`, `description`, `default`, `examples`). **Rejected (400):** `allOf` with several schemas, `not`, `if` / `then` / `else`, `prefixItems`, `patternProperties`, `dependentSchemas`, remote `$ref`s and the `false` schema.
- **Bounds.** Whitespace between tokens is at most 32 characters, integers at most 16 digits, fractions 16 digits and exponents 3, so a model cannot pad forever. Strings must be valid JSON strings (escapes checked, raw control characters refused); enum and const values match their compact JSON spelling.

Responses API (`/v1/responses`):
- **Request.** `input` (a string, or items: `message` with `role` user/assistant/system/developer and text content or `input_text`/`output_text` parts; `function_call` with `call_id`, `name`, `arguments`; `custom_tool_call` with `call_id`, `name`, `input`; `local_shell_call` with `call_id`, `action` (a call of a `local_shell` function whose arguments are the action); `function_call_output`, `custom_tool_call_output` and `local_shell_call_output` with `call_id`, `output` (a string, or `input_text` parts and `input_image` parts: with an mmproj the images follow the outputs in a user message, else each is an `[image: ...]` placeholder; `input_file` parts are a placeholder); `reasoning` with `content`/`summary` text, given to the next assistant turn; the calls of built-in tools the server never offers (`web_search_call`, `file_search_call`, `image_generation_call`, `code_interpreter_call`, `computer_call` and its output, `tool_search_call` / `_output`, `mcp_*`) are skipped), `instructions` (a system message, not carried to follow-ups), `tools` (function tools `{"type": "function", "name", "description", "parameters"}`; custom tools `{"type": "custom", "name", "description", "format"}`, shown to the model as a function of one string `input`, a grammar format quoted in its description; the functions of a `namespace` tool under their own names; built-in tools (`web_search`, `file_search`, `local_shell`, `image_generation`, `mcp`, ...) are left out and the request is answered with the rest), `tool_choice` (`auto`, `none`, `required`, `{"type": "function", "name"}`), `parallel_tool_calls`, `reasoning.effort` (`none` = off, `minimal`/`low` = low, `medium`/`high` = high, `xhigh`) and `reasoning.summary`, `text.format` (`text`, `json_object`, `json_schema` with `schema`: structured output as above), `max_output_tokens`, `temperature`, `top_p` (also `top_k`, `min_p`, `seed`), `stream`, `store` (default true), `previous_response_id`, `metadata` (echoed).
- **Conversation.** One system message, first, as the templates take it: `instructions` and the leading system and developer messages are joined; a later one is user text, appended to the user message before it.
- **Response.** `{"id": "resp_...", "object": "response", "status", "output", "usage", ...}` with output items `reasoning` (`rs_`; the reasoning as `content` `reasoning_text`, and as `summary` `summary_text` when a summary was asked for: the summary is the whole reasoning, not a condensed one), `message` (`msg_`, one `output_text` part), `function_call` (`fc_`, `call_id`, `name`, `arguments`, and `namespace` for a function of a namespace tool) and `custom_tool_call` (`ctc_`, `call_id`, `name`, `input`: the call's `input` argument). `status` is `incomplete` with `incomplete_details.reason` `max_output_tokens` when the limit, or the end of the context, cut the reply. `usage` has `input_tokens` (with `input_tokens_details.cached_tokens`), `output_tokens` (with `output_tokens_details.reasoning_tokens`) and `total_tokens`.
- **Streaming.** Typed SSE events (`event:` line and a `type` field, `sequence_number` from 0): `response.created`, `response.in_progress`; per item `response.output_item.added`, its deltas (`response.reasoning_text.delta` or, with a summary, `response.reasoning_summary_part.added` / `response.reasoning_summary_text.delta`; `response.content_part.added` / `response.output_text.delta`; `response.function_call_arguments.delta`; a custom tool call has no deltas, only `response.custom_tool_call_input.done`), their `.done` events and `response.output_item.done`; then `response.completed` (or `response.incomplete`) with the whole response. An error after the start is an `error` event followed by `response.failed` (the response with `status` `failed` and `error.code`, e.g. `context_length_exceeded`). There is no `[DONE]`.
- **`previous_response_id`.** The server keeps the last 100 responses in memory (`DirectLlmServerOptions.StoredResponses`; a restart forgets them). A follow-up renders the stored conversation (without its instructions) plus the new input, and the session's KV prefix cache reuses what is still cached. An unknown id is a 400 `previous_response_not_found`. `store: false` keeps nothing.
- **Not supported (400):** `file_id` images in messages, `item_reference` items, `background`, `conversation`, `prompt`.

Anthropic Messages API (`/v1/messages`, for tools that speak it):
- **Request.** `max_tokens` (required), `system` (a string or text blocks), `messages` (`user` / `assistant`, and `system`, which the API does not define but Claude Code sends: the leading ones join `system`, a later one is appended to the user message before it; content a string or blocks: `text`; in user turns `document` (a text source or `content` source is its text; a PDF or other source is a placeholder naming it) and `tool_result` with `tool_use_id`, `content` and `is_error`, each becoming a tool message, its content a string or blocks: `text`, `image` (with an mmproj the image follows the tool results in a user message, else an `[image: ...]` placeholder), `document` as above, `tool_reference` and `search_result` as text, others a placeholder; in assistant turns `thinking` (the turn's reasoning), `redacted_thinking` (dropped), `tool_use` with `id`, `name`, `input`, and the server-tool blocks `server_tool_use` and `*_tool_result` (skipped)), `tools` (client tools `{"name", "description", "input_schema"}`; server tools and Anthropic-defined tools with a versioned `type` such as `web_search_20250305` or `text_editor_20250728` are left out and the request is answered with the rest), `tool_choice` (`auto`, `any`, `tool` with `name`, `none`; `disable_parallel_tool_use`), `thinking` (`{"type": "enabled", "budget_tokens"}` thinks: for Qwen4 a budget under 4096 is effort low, under 16384 high, else xhigh; `disabled` or absent is off, as on Anthropic's API (Claude Code sends no `thinking` on its session-title and auto-mode classifier requests); `adaptive` is the server's default), `stop_sequences`, `temperature`, `top_p`, `top_k`, `stream`, `output_format` (`{"type": "json_schema", "schema"}`: structured output as above). `anthropic-version` and `metadata` are ignored.
- **Response.** `{"id": "msg_...", "type": "message", "role": "assistant", "content", "stop_reason", "stop_sequence", "usage"}` with blocks `thinking` (`signature` empty: a local model cannot sign), `text` and `tool_use` (`id` `toolu_...`, `input` an object). `stop_reason`: `end_turn`, `max_tokens`, `model_context_window_exceeded` (the reply filled the context before its `max_tokens`), `stop_sequence` (with the sequence) or `tool_use`. `usage`: `input_tokens` (the part not read from the KV cache), `cache_read_input_tokens`, `cache_creation_input_tokens` (0), `output_tokens`.
- **Streaming.** `message_start`, `ping`, then per block `content_block_start`, `content_block_delta` (`thinking_delta`, `text_delta` or `input_json_delta`; a thinking block ends with an empty `signature_delta`), `content_block_stop`; then `message_delta` (`stop_reason`, `usage`) and `message_stop`. An error after the start is an `error` event.
- **`/v1/messages/count_tokens`** takes the same body (no `max_tokens` needed) and returns `{"input_tokens": n}`, the rendered prompt's length.
- **Errors** on `/v1/messages` use Anthropic's shape, `{"type": "error", "error": {"type", "message"}}` (`invalid_request_error`, `authentication_error`, `not_found_error`, `overloaded_error`, ...). A prompt too long for the context is worded as Anthropic words it, `prompt is too long: N tokens > M maximum`, M the context less the output floor (N estimated from the size when the prompt is refused before tokenizing; `count_tokens` returns the same N for the same body): Claude Code matches that text and compacts the conversation by itself. A KV cache that cannot grow is a 503 `overloaded_error` with the engine's message.

Tool calling (chat, OpenAI format; Qwen3 and Qwen2.5 write JSON calls, Qwen3.5, Qwen4 and Granite 4.2 Qwen3-Coder XML calls, Llama 3 a bare `{"name": ..., "parameters": ...}` reply, rendered and parsed as their GGUF templates define them):
- **Request.** `tools` (`[{"type": "function", "function": {"name", "description", "parameters"}}]`), `tool_choice` (`"auto"` default, `"none"`, `"required"`, `{"type": "function", "function": {"name": "f"}}`) and `parallel_tool_calls` (default true; false ends the reply after the first call). History: assistant messages with `tool_calls` (`id`, `function.name`, `function.arguments` as a JSON string) and `tool` messages with `tool_call_id` (`ipython`, Llama 3's name for them, is read as `tool`). Llama 3 takes one call per assistant message (its template raises otherwise: 400). `reasoning_content` (or `reasoning`) on assistant messages is passed to the template.
- **Response.** `message.tool_calls` (`id` `call_...`, `type` `function`, `function.arguments` a JSON object as a string), `content` null when there is no text, `finish_reason` `"tool_calls"`. Streaming sends `delta.tool_calls` chunks: the first of a call has `index`, `id`, `type` and `function.name` with empty arguments, later ones `index` and `function.arguments` fragments (Qwen3.5/Qwen4/Granite: one parameter at a time; Qwen3, Qwen2.5 and Llama 3: the whole call at its end). Reasoning still streams as `reasoning_content`; stop strings apply only to the answer text.
- **tool_choice.** `none` leaves the tools out of the prompt. `required` and a named function make the answer start with a call (after the think block when thinking); there is no grammar, so the arguments are the model's own and are not validated against the schema. Output that only looks like a call (its start does not parse) is returned as content.

It works with the official OpenAI clients:
```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:3556/v1", api_key="none")
print(client.chat.completions.create(model="x", messages=[{"role": "user", "content": "hi"}]).choices[0].message.content)

tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {
    "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
r = client.chat.completions.create(model="x", tools=tools, messages=[{"role": "user", "content": "Weather in Paris?"}])
print(r.choices[0].finish_reason, r.choices[0].message.tool_calls)
```

## Desktop app
`DirectLLM.App` is the WinUI 3 app (design: [`design-app.md`](design-app.md)). It builds with the solution, from the dotnet CLI alone: no Visual Studio, no workload, no `-p:Platform`. The project fixes `x64` and `win-x64` itself, so `dotnet build -c Release` at the root builds it, XAML compiler included.

```
dotnet build -c Release
dotnet run --project src/DirectLLM.App -c Release
src\DirectLLM.App\bin\Release\net10.0-windows10.0.19041.0\win-x64\DirectLLM.App.exe
```
Start the exe itself or use `dotnet run`, never `dotnet exec`: WinUI finds its resources next to the process.

The window has five pages: Server (the default), Agents, Chat, Models and Settings ([`app.md`](app.md)). Arguments for tests and screenshots: `--data-dir DIR` (a separate data folder), `--models-dir DIR`, `--use FILE` (the model in use), `--load`, `--page server|agents|chat|models|settings`, `--size WxH`, `--lang en|zh-Hans|zh-Hant|ja` (the UI language instead of the settings' or the Windows display language), `--demo-requests` (a scripted request log on the Server page), `--demo-agents` (a fixed detection result on the Agents page: nothing on the PC is probed or run; with either demo flag the server starts and the model in use loads, with a 64K context unless the settings name one), `--send TEXT` (a chat turn), `--catalog`, `--add-model REPO`, `--settings`, `--about`, `--tray` and `--smoke SECONDS`.

The development build is unpackaged (`WindowsPackageType=None`) and carries the Windows App SDK next to the exe (`WindowsAppSDKSelfContained`), so nothing has to be installed or registered. It references the SDK's component packages (`Microsoft.WindowsAppSDK.WinUI`, `.Foundation`, `.Runtime`, `.DWrite`) instead of the `Microsoft.WindowsAppSDK` metapackage: the metapackage brings `Microsoft.WindowsAppSDK.ML`, whose own `DirectML.dll` would land where the engine's goes. With the components, the output's `DirectML.dll` is the engine's (`Microsoft.AI.DirectML`, see [Vortice](#vortice)), the one it is tested with. A running app that has loaded a model on the GPU has `DirectML.dll` from its own folder among its modules (`(Get-Process DirectLLM.App).Modules`).

The app keeps its data in `%LOCALAPPDATA%\DirectLLM` (`settings.json`, `conversations\<id>.json`, `logs\app.log` with the load lines and errors, capped at 2 MiB with the previous file kept as `app.1.log`, and `logs\crash-*.log`, one per crash, the last five kept; Settings, Open logs folder; nothing is sent anywhere) and downloads models to the download folder `dllm pull` uses; the download folder and the model folders are in `%USERPROFILE%\DirectLLM\models.json`, which `dllm` reads too (see [Where models live](#where-models-live)). Nothing loads at start: the model in use loads on the first message or on Load now. The landing screen surveys the PC, measures it first when it is not calibrated (a few seconds; until then the speeds are "rough est."), plans the catalog on it (`dllm recommend`'s picks), lists the models in the download folder and the model folders (on the first run it offers to add a folder with models you already have; a recommended model found there shows Use instead of Download), and downloads with pause, resume and cancel (cancel deletes the `.part` file). Answers are shown as Markdown (Markdig, rendered by the app: code blocks with Copy, tables, lists, quotes, inline code; raw HTML stays text, links open after a confirmation); a streaming answer rebuilds only its last block.

Two more ways to a model sit under the cards. **Browse all models** lists every catalog entry planned on this PC: the estimated speed (with the speed with speculation in parentheses where the model speculates by default, as on the cards and in the plan dialog: "est. 42 tok/s (44 with speculation)"), the fit (VRAM, GPU + RAM, GPU + RAM + disk, RAM + disk or CPU; the tooltip has the plan's line and says the speed is for a short context), the size, and Use (installed), Download, the download's progress or Resume; it filters by family and by size, and entries below 5 tok/s or without the disk space show only with "Everything" ticked, greyed with the reason. **Add from Hugging Face…** takes what `dllm pull` takes (`owner/repo`, `owner/repo:QUANT`, a `huggingface.co` or `hf.co` link), lists the repository's GGUF models at its current commit (shards grouped; mmproj and draft files left out) with their sizes, and for the chosen one reads its header (a few MiB, as `dllm pull` does): the architecture is checked against this build, unsupported files are refused with the reason before anything large is downloaded, and the plan's estimate and fit are shown. A repository file the catalog lists downloads as the catalog entry (pinned commit, with its mmproj); any other is verified against the Hub's hash and marked "not from the DirectLLM catalog". A file already in the download folder offers Use instead.

Notifications (Windows App SDK `AppNotificationManager` toasts) say when a download finished, a model loaded (or failed to), and the server started; none while the window is in the foreground, and the same kind at most once every 10 s. Clicking one opens the window. The unpackaged build needs no package identity for them: it registers the exe for the current user at start (`AppNotificationManager.Register()`: an AppUserModelID and a COM activator under HKCU, named after the exe's path; it stays, so a notification clicked after quitting starts the app). Where that is not possible (an elevated process, a Windows without the support, a failed registration, or a toast Windows did not show) the same texts go to the tray icon's balloon instead. `logs\app.log` has a `notification:` line for each.

Images: the paperclip button next to the input box, or paste an image (or image files) into it; Qwen3.5 and Qwen4 models see them with their mmproj GGUF. The app finds an `mmproj*.gguf` next to the model; when there is none, the answer offers to download the one the catalog pins for that model (into the model's folder) or "Choose the mmproj file…", and the choice is kept for that model. Downloads from the landing screen fetch a catalog model's mmproj with it. Images are stored with the conversations (`conversations\images\`).

The status bar shows the state of the model in use (a progress bar while it loads, from `EngineOptions.LoadProgress`), where it runs, VRAM used of the DXGI budget (click it for the memory governor's report), free RAM and the decode speed; a memory-governor action shows above it for 15 s. Settings:

| Group | Settings |
|---|---|
| Model | context: **Automatic** (the default, stored as no value: `auto:64K` when the model loads while the server is on, else `auto`), **For code agents** (`auto:64K`), **For chat** (`auto`; a stored `auto` from before shows as this), **Maximum** (`max`) or **Custom** (any `--context` value), VRAM limit and RAM limit (`8G`; empty for none), conversation cache (`auto`, `off` or a size; `--prefix-cache`), device (`auto`, `cpu`, `gpu`, `gpu:N`), CPU threads (empty for the physical cores), speculative decoding (`auto`, `on`, `off`) and debug keys (`key=value, ...`): the same as `--context`, `--vram-limit`, `--ram-limit`, `--device`, `--threads`, `--speculative` and `--debug`, through the same `LoadSettings` (stored as `load` in `settings.json`), applied at the next load ("Reload the model now" when one is loaded). Sampling and thinking are set per conversation, not here. |
| Models | the download folder; model folders, more folders scanned for GGUF files (catalog models found there count as installed); both shared with `dllm` (`models.json`); the Hugging Face endpoint (a mirror) and access token; Calibrate this PC |
| Chat | the app chat's built-in tools (Allow tools, Web fetch) |
| Startup | start at sign-in (the installed app only), keep running in the tray when the window closes, load the model when the server starts, unload the model after N idle minutes (off by default) |
| Agents | remove all agent configurations (before uninstalling) |

The server (start/stop, the port, default 3556, the API key, Network access) is on the Server page, with its request log (the last 200 requests, in memory; the server reports each one to the app through `DirectLlmServerOptions.Observer`, an `IRequestObserver`). Network access binds `::` (every interface, IPv4 and IPv6) and requires the key; otherwise the server listens on 127.0.0.1 only. The Agents page detects code agents (the PATH, known install folders, VS Code extensions; `--version` with a 5 s timeout), launches them in a new `cmd.exe /k` terminal with the endpoint in that process's environment, and applies or reverts DirectLLM's entry in their configuration files (a preview with a diff, text-preserving edits, a backup, a record in `agents\applied.json` under the data folder).

`settings.json` keeps the API key and the token encrypted for the current user (DPAPI).

Tray: the app has a notification-area icon (the bottle glyph, black on a light taskbar and white on a dark one: solid while the server listens with a model, an empty outline when the server is off or there is no model, a small star inside while loading or generating, an exclamation mark after an error) whose menu shows the model and server state and has Open DirectLLM (also a double-click; the Server page), Start or Stop server, Load now or Unload, Copy endpoint URL, Copy API key, Launch for up to 3 agents launched from the window, up to 5 models to switch to (no plan dialog; nothing loads until the next use), More models…, Start at sign-in and Quit. Closing the window hides it to the tray while the server listens or a download runs (with "keep running in the tray" on; a notification says so the first time); otherwise it quits. `DirectLLM.App.exe --tray` starts without the window: the server listens if it was on, and the first request loads the model. One process runs per data folder: a second launch shows the running instance's window and exits. Chat and the HTTP server share one engine and one queue, in arrival order.

### MSIX package

`tools\pack-msix.ps1` builds the package from the dotnet CLI (`dotnet publish` with `-p:WindowsPackageType=MSIX -p:GenerateAppxPackageOnBuild=true`; no Visual Studio). The package is `artifacts\msix\DirectLLM.App_<version>_x64_Test\DirectLLM.App_<version>_x64.msix`, about 105 MB: self-contained .NET including ASP.NET Core (the server), the Windows App SDK app-local, and the engine's `DirectML.dll`. `src/DirectLLM.App/Package.appxmanifest` declares a full-trust desktop app (`runFullTrust`) and a `windows.startupTask` (`DirectLLMStartup`, `Enabled="false"`): Start at sign-in enables it when the user asks, and a startup activation starts the app in the tray. The logos in `src/DirectLLM.App/Assets` are rendered from `assets/app-icon` (its `render.ps1`; the files are committed), and the identity is the one Partner Center assigned (Store ID `9NBG99WDNF59`: name `63575stdlib.DirectLLM`, publisher `CN=818DF042-6AA0-4023-9048-18A87D80B6D3`, display name `stdlib`); the Store signs the uploaded package. The package version is `VersionPrefix` of `Directory.Build.props` with a fourth part 0 (the Store requires it): the script writes it into the manifest for the build and restores the file afterwards, so the manifest's own `Version` is not the source.

- Unsigned by default. `-CertificateThumbprint T` signs with a certificate from the current user's store.
- `-TestSign` signs with a self-signed test certificate whose subject is the manifest's publisher. The first run creates it (code signing, 2 years) and keeps it in `artifacts\msix\DirectLLM-TestSign.pfx` (password `-CertificatePassword`, default `DirectLLM-test`) with the public part in `DirectLLM-TestSign.cer`; it is removed from the certificate store again, so nothing on the machine trusts it. Later runs reuse the `.pfx`. To install the signed package, an administrator trusts the certificate once, then the user installs:
  ```
  Import-Certificate -FilePath artifacts\msix\DirectLLM-TestSign.cer -CertStoreLocation Cert:\LocalMachine\TrustedPeople   # elevated PowerShell
  Add-AppxPackage artifacts\msix\DirectLLM.App_<version>_x64_Test\DirectLLM.App_<version>_x64.msix
  ```
  `Get-ChildItem Cert:\LocalMachine\TrustedPeople | Where-Object Subject -eq 'CN=818DF042-6AA0-4023-9048-18A87D80B6D3' | Remove-Item` (elevated) withdraws the trust.
- With developer mode on, `-Register` registers the package layout instead, without a signature: `explorer shell:AppsFolder\63575stdlib.DirectLLM_sfz65q3aexrya!App` starts it, and `Get-AppxPackage 63575stdlib.DirectLLM | Remove-AppxPackage` removes it (with its data).
- Packaged, the app's `%LOCALAPPDATA%\DirectLLM` writes go to `%LOCALAPPDATA%\Packages\63575stdlib.DirectLLM_sfz65q3aexrya\LocalCache\Local\DirectLLM` and are removed with the package; models stay in the download folder.
- Loopback: checked 2026-12-11 with the registered package: an unpackaged `curl http://127.0.0.1:18432/health` and `/v1/models` reached the packaged app's server (a full-trust app runs outside an AppContainer, so no loopback exemption is needed).
- The MSIX build writes into the development build's `bin` folder: run `dotnet build -c Release` afterwards for the unpackaged build.

Arguments for tests and screenshots (none is for users):

| Argument | Effect |
|---|---|
| `--smoke [seconds]` | show the window, run a layout pass, exit 0 after 2 s (non-zero on an unhandled exception or a binding failure) |
| `--data-dir D` | app data (settings, conversations, the catalog override `catalog.json`) in `D` instead of `%LOCALAPPDATA%\DirectLLM`, and the model folders in `D\models.json` instead of the shared file |
| `--models-dir D` | the download folder instead of the shared file's |
| `--load` | load the model in use at start (Load now) |
| `--plan FILE` | open the plan dialog for `FILE` at start, as Open a GGUF does |
| `--use FILE` | make `FILE` the model in use at start (nothing is loaded) |
| `--send TEXT` | send `TEXT` in a new conversation once the window shows |
| `--attach IMAGE` | attach `IMAGE` to `--send`'s message |
| `--settings` | open the settings page once the window shows |
| `--catalog` | open Browse all models once the landing screen has planned the catalog |
| `--add-model TEXT` | open Add from Hugging Face with `TEXT` and list its files |
| `--tray` | start in the tray without the window (for users too: the startup task passes it) |
| `--size WxH` | window size in device-independent pixels; the window is never smaller than 800x560 |

`tests/DirectLLM.App.Tests` runs `--smoke` against the built exe (skipped when it is not built). A smoke run that ended in a stowed exception (0xC000027B, about one run in 130) did not come back in 500 launches; for the next one `logs\app.log` records the quit's steps (`quit: started`, `quit: services stopped; closing the window`), first-chance exceptions while quitting (type, HRESULT, stack, at most 20), unhandled exceptions on any thread and unobserved task exceptions. The window's activation and visibility handlers do nothing once it is closed, since hiding it for Quit queues both and they may be dispatched after Close. `tools\app-screenshot.ps1 -Out file.png [-AppArgs ...] [-Wait s]` starts the app with a throwaway data folder (so a demo shows the default port 3556; the script stops when that port is in use), captures the window with the Windows Graphics Capture API (`tools/AppShot`) and closes it. AppShot turns the display on first: with the display off, the compositor does not compose WinUI content and every window captures as an empty white rectangle, while `PrintWindow` and screen copies show the same blank.

## Library
The engine is the NuGet package `DirectLLM` (Windows x64, .NET 10):
```csharp
using var engine = Engine.Load(@"d:\downloads\Qwen3-8B-Q4_K_M.gguf", new EngineOptions { Context = 8192, VramLimit = 6L << 30 });
using var session = engine.CreateSession();
await foreach (var piece in session.GenerateAsync(session.BuildChatPrompt(messages, ReasoningEffort.Off), engine.DefaultSampling(thinking: false),
                   new GenerationOptions { RenderSpecial = false }))
    Console.Write(piece.Text);
```
**Public API.** `src/DirectLLM/PublicAPI.Shipped.txt` lists it (`PublicAPI.Unshipped.txt` holds what is new since the last release); `Microsoft.CodeAnalysis.PublicApiAnalyzers` fails the build when a public member is added or removed without the list (RS0016, RS0017). It is the load, the session and generation, and their options, statistics and exceptions: `Engine`, `EngineOptions`, `Session`, `SamplingOptions`, `GenerationOptions`, `GenerationStats`, `TokenPiece`, `ContextSize`, `ChatMessage`, `ChatPart`, `ToolCall`, `Prompt`, `ImageData`, `ImageTokenLimits`, `LoraSpec`, `Grammar` and the enums and exceptions they use. Everything else (the planner, the backends, the KV and prefix caches, the memory governor, the tokenizer and templates, the mechanism overrides `TuningOptions` and `DebugKeys`) is internal; the repository's own projects (the CLI, server, hosting, app, tests and tools) see it through `InternalsVisibleTo`, and so do `DirectLLM.Models` and `DirectLLM.Hosting` for theirs. Those projects ship inside the app and `dllm`, not as packages, so a type of theirs that exposes an engine internal keeps the member internal instead.

Images: with an mmproj (`EngineOptions.Mmproj`, or found beside the model; `engine.MmprojPath` is null without one), a message takes image parts: `ChatMessage.User(ImageData.Load("photo.png"), "What is in it?")` or `ChatMessage.FromParts(role, parts)` with `ChatPart.FromText` / `ChatPart.FromImage` (namespace `DirectLLM.Vision` for `ImageData`: `Load`, `Decode(bytes)`, `FromRgb`). `Session.BuildChatPrompt` handles them. `EngineOptions.ImageTokens` (`ImageTokenLimits`) sets the tokens per image.

Structured output: `new GenerationOptions { Grammar = Grammar.FromJsonSchema(schemaJson) }` (or `Grammar.JsonObject`) constrains the answer of `Session.Generate` (namespace `DirectLLM.Runtime.Constraints`).

Raw prompts: `engine.Tokenize(text, parseSpecial, addBos)` gives the ids `Session.Generate` takes (the BOS leads when the model expects one), `engine.Detokenize(ids)` the text. `engine.DefaultSampling(thinking)` is the model's recommended sampling; `SamplingOptions.Greedy` and the per-family presets are static.

`EngineOptions` holds the goals and limits, as the CLI options: `Context` (`ContextSize.Auto` by default, `ContextSize.Max`, or a count; an `int` converts), `Device` and `AdapterIndex`, `VramLimit`, `RamLimit`, `Threads`, `Sessions` (KV reserved for that many sessions), `Speculative`, `Adapters`, the prefix cache (`PrefixCacheBytes`, `PrefixCacheDiskBytes`, `PrefixCacheDirectory`, `PrefixCacheDiskScope`), `Logger`, `CacheDirectory`, `PreloadHotExperts` and `LoadProgress`. Everything the engine reads or writes outside the model is set here, at load; it reads no environment variable:
- **`Logger`** (`Microsoft.Extensions.Logging.ILogger`): the plan and load as information, warnings, memory and vision entries; the event id's name is the part of the engine that wrote the entry (`engine`, `memory`, `prefix-cache`, `vision`, ...). Null logs nothing.
- **`PrefixCacheDirectory`**: the prefix cache's disk tier is off without it. `dllm`, the server and the app pass `--prefix-cache-dir` / the setting, else `DIRECTLLM_PREFIX_CACHE_DIR`, else `%LOCALAPPDATA%\DirectLLM\prefix-cache`, the last marked as their default so the engine leaves it off on a hard disk or a removable or network volume (`PrefixDiskCache.Choose`).
- **`CacheDirectory`**: the compiled shaders (`shaders`), the hardware calibration the planner reads (`calibration`) and the hot-expert lists (`hot-experts`); null is `%LOCALAPPDATA%\DirectLLM` for the shaders and the calibration, where `dllm calibrate` and the app's calibration write, and no hot-expert lists. `dllm`, the server and the app pass `%LOCALAPPDATA%\DirectLLM`.
- **`PreloadHotExperts`** (default true): keep the VRAM expert cache's experts in `CacheDirectory` and upload them after the next load while the engine is idle (`--hot-experts`). Off without `CacheDirectory`. `engine.ContextSize` is the context the load resolved, `engine.Backend` and `engine.DeviceSummary` where it runs.

**Packing.** `dotnet pack src\DirectLLM -c Release -o artifacts -p:VersionSuffix=` gives `DirectLLM.<version>.nupkg`: `lib/net10.0` with the XML docs, `DirectML.dll` as a `win-x64` native asset (a consumer's deps.json resolves it from `runtimes\win-x64\native`, before the older one in System32), the readme `src/DirectLLM/README.md`, `THIRD-PARTY-NOTICES.md` and DirectML's license. The Vortice packages are dependencies; `Vortice.DirectML`'s build files are excluded, so its own `DirectML.dll` does not reach a consumer, and `dxcompiler.dll` comes from `Vortice.Dxc.Native`. Every other project is `IsPackable=false` (`Directory.Build.props`). After a release, move the lines of `PublicAPI.Unshipped.txt` to `PublicAPI.Shipped.txt`.

## Layout
[`design.md`](design.md#module-map) has the module map with the main types of each folder.
- `src/DirectLLM`: the engine.
  - `Gguf`: the GGUF reader.
  - `Quant`: dequantization and activation quantization.
  - `Cpu`: AVX2 kernels and CPU blocks.
  - `Gpu`: the D3D12 device, HLSL shaders (`Gpu/Shaders`), GPU blocks and the MoE expert cache (`Gpu/Dml`: DirectML prefill attention).
  - `Model`: config, the block seam, KV cache, MoE routing and the forward pass.
  - `Storage`: the host expert arena and unbuffered SSD reads.
  - `Tokenizer`: BPE, the pre-tokenizers and the chat templates (`Tokenizer/ChatTemplates`).
  - `Vision`: image decoding, preprocessing, the mmproj model and the CPU and GPU vision encoders.
  - `Runtime`: engine, session, speculation, sampler, model builder and calibration.
    - `Runtime/Architectures`: one `IModelArchitecture` per model family.
    - `Runtime/Planning`: the placement planner and the cost model.
    - `Runtime/Memory`: the memory governor.
    - `Runtime/Constraints`: grammars and the constrained sampling of structured output.
- `src/DirectLLM.Models`: the Hugging Face client, downloader, catalog (`catalog.json`, built from `catalog-sources.json` by `dllm dev catalog`), recommender and the model folders.
- `src/DirectLLM.Hosting`: what the app, the CLI and the server share: the chat pipeline (`Chat/`: `ChatTurnBuilder`, `ChatRunner`), `EngineHost` (the model in use, loading on demand, the job queue that chat turns and the server share), `LoadSettings` (options to `EngineOptions`), `PlanSummary` (the facts `dllm plan` prints), `LoadSummary` (the "loaded" lines) and calibration on first use.
- `src/DirectLLM.Server`: the HTTP server (OpenAI chat and text completions, Responses, Anthropic Messages).
- `src/DirectLLM.Cli`: `dllm`.
- `src/DirectLLM.App`: the WinUI 3 app; `src/DirectLLM.App.Core`: its view models and stores (plain `net10.0`).
- `tools/AppShot`: captures a window with Windows Graphics Capture (`tools/app-screenshot.ps1`).
- `tools/agent-probe.ps1`: runs one code agent (`claude`, `codex`, `opencode`, `crush`) non-interactively against `dllm serve --dump-requests` in a scratch folder with an isolated configuration (variables, CLI flags and app-owned files only; the user's agent configuration is not written), and records its requests (docs/design-app.md, phase 0). `tests/DirectLLM.Server.Tests/Fixtures/Agents` holds sanitized recordings, replayed by `AgentCompatTests`.
- `tools/GpuSpike`: the phase 0 GPU measurements.
- `tools/GpuBench`: the kernel benchmark.
- `tools/CpuBench`: the CPU decode benchmark (DRAM bandwidth, a one-token MoE layer, dense layer matvecs).
- `tests/DirectLLM.Tests`: engine tests (`TestSupport`: shared helpers); `tests/DirectLLM.Server.Tests`: the server; `tests/DirectLLM.Cli.Tests`: `dllm`'s parsing and commands; `tests/DirectLLM.App.Tests`: the app's view models and stores.
- `docs/`: user guides, design, contributor guides, decisions, roadmap and history (index in [`README.md`](README.md)).
