# DirectLLM GUI design

Written 2026-12-10 against master `83e6e51`, revised the same day after the user's answers (see [Decisions](#decisions-2026-12-10)). The build status of each phase is in [Phase status](#phase-status).

The product is one Windows app, `DirectLLM.App`, with two faces: a chat window, which opens on a landing screen that recommends and downloads a model, and a tray icon that keeps the OpenAI-compatible server listening. The release target is the Microsoft Store (MSIX). Development stays on the dotnet CLI with an unpackaged build.

Provenance tags:

- **[doc]** stated by Microsoft documentation (links in [Sources](#sources)).
- **[spike]** built and run on the dev machine while writing this: a blank WinUI 3 app in the scratchpad, .NET SDK 10.0.404, Windows App SDK 2.7.2, no Visual Studio installed; and two requests to the Hugging Face API. No model was loaded.
- **[code]** read from this repository.
- **[inferred]** my reading; not confirmed by a document or an experiment. Each one is repeated under [Open questions and risks](#open-questions-and-risks).

## 1. Summary

| Decision | Choice | Main reason |
|---|---|---|
| Product shape | One exe, one process, at most one loaded model. The window and the tray icon are two views of it | "One engine" needs no IPC and no second copy of the weights |
| Getting a model | A landing screen that surveys the PC, recommends two models from a shipped catalog with estimated speeds, and downloads from Hugging Face | A new user has no GGUF; neither has a Store reviewer |
| Loading | Nothing loads at startup. The first chat message or HTTP request loads the model; "Load now" does it explicitly | Starting at sign-in must not occupy VRAM |
| Engine hosting | In-process | Single-project MSIX packs one executable **[doc]**; no HTTP hop for the chat; device loss is already recovered in-process **[code]** |
| Packaging | One project, two modes: unpackaged for `dotnet run`, MSIX for release | Store needs MSIX; the dev loop needs no package registration. Both verified from the dotnet CLI **[spike]** |
| Runtime deployment | Windows App SDK self-contained, .NET self-contained in the package | No runtime to install on the dev machine or the user's |
| Chat and server concurrency | One session, one FIFO queue shared by the chat window and HTTP requests | No second KV cache; the queue already exists (`InferenceQueue`) |
| Tray icon | H.NotifyIcon.WinUI, native popup menu | Less code than Win32 interop; works packaged and unpackaged |
| MVVM | CommunityToolkit.Mvvm, view models in a plain `net10.0` library | Unit tests without a UI thread |
| Markdown | Markdig plus a small block renderer of our own | Streaming needs per-block updates; the Labs control is prerelease-only; WebView2 costs a browser process |
| Persistence | JSON files under `%LOCALAPPDATA%\DirectLLM` | Small data, no native dependency, removed with the package on uninstall |
| Model files | Outside the package: downloaded to `%USERPROFILE%\DirectLLM\models`, or opened from anywhere with the file picker | A full-trust app reads and writes wherever the user can; models survive an uninstall |
| Model code | `DirectLLM.Models`, a library the CLI uses too: `dllm pull`, `dllm recommend` | One downloader and one recommender |

Not in v1: idle unload, a remote catalog refresh, multiple loaded models, tools/MCP execution, attachments, sampling controls, LAN serving. The full list is in [section 9](#9-what-not-to-build-in-v1).

## Decisions (2026-12-10)

The user's answers to the first draft's questions, and the refinement that followed. They are folded into the sections named.

| # | Decision | Where |
|---|---|---|
| 1 | **Landing screen with a built-in downloader.** It is the first thing shown on launch and whenever no model is chosen. It detects the hardware and recommends models from a curated catalog, ranked with the planner's estimates. The user can browse the catalog or paste any Hugging Face repository or URL | 4.1 to 4.5 |
| 1a | **Two recommendations, not one:** "Most capable" (the best model above a floor of about 5 tok/s) and "Best experience" (the best model at a comfortable 25 tok/s or more), each shown with its estimated decode speed and fit, marked as estimates. One card when they coincide. Every catalog row shows estimate and fit | 4.1, 4.3 |
| 1b | **Honest estimates:** calibrate before recommending; a safety factor on the thresholds; "rough estimate" and an offer to calibrate when calibration has not run; measured speed replaces the estimate once known | 4.2, 4.3 |
| 2 | **Nothing loads at startup**, in the window or the tray. The model loads on first use (first chat message or first HTTP request), with an explicit "Load now" | 4.6, 6.2, 6.4 |
| 3 | **Certification:** the downloader gives reviewers a small starter model (Qwen3-0.6B) in one click | 4.1, 8.7 |
| 4 | **Tool-call card:** build a simple one | 3.3 |
| 5 | **Markdown:** Markdig with our own renderer | 7.5 |
| 6 | **Publisher identity, privacy page, content-report address:** deferred until release; placeholders here | 8.1, 8.7 |
| 7 | **The downloader and recommender are a library**, `DirectLLM.Models`, with `dllm pull` and `dllm recommend` | 4.5, 7.7 |

## 2. Users and use cases

**The chatting user** wants to talk to a local model and may not have one yet.

1. Starts the app, sees what this PC can run, downloads the recommended model (or opens a GGUF file they already have).
2. Types, reads a streamed answer, stops or regenerates it.
3. Comes back tomorrow and finds yesterday's conversations in the list.
4. Never sees a flag. Sees one line when memory pressure made the model slower.

**The developer** wants `http://127.0.0.1:8080/v1` for an editor plugin, an agent or a script.

1. Turns on "Start at sign-in" once. After that the icon is in the tray and the endpoint is listening; the model loads when the first request arrives.
2. Copies the endpoint URL (and the API key, if set) from the tray menu.
3. Switches the model from the tray menu without opening a window.
4. Opens the chat window occasionally to check that the model answers.

Both users are the same person on some days, so the chat window and the server must share the loaded model.

## 3. Main window

### 3.1 Wireframe

```
+--------------------------------------------------------------------------------------------+
| DirectLLM                                                                      _   []   X  |
+----------------------+---------------------------------------------------------------------+
| [+ New chat]         |  Qwen3-8B-Q4_K_M  v        Thinking: [On v]            [Server: on] |
|                      +---------------------------------------------------------------------+
| Today                |                                                                     |
| > Sort a list in C#  |                                   +-------------------------------+ |
|   Weather tool test  |                                   | How do I sort a list in C#?   | |
| Yesterday            |                                   +-------------------------------+ |
|   Haiku about VRAM   |                                                                     |
|   Explain MoE        |  v Thought for 4 s                                                  |
|                      |  | The user wants List<T>.Sort or LINQ OrderBy. Mention both...     |
|                      |                                                                     |
|                      |  Use `List<T>.Sort()` to sort in place:                             |
|                      |  +-- csharp ------------------------------------------- [Copy] --+  |
|                      |  | var xs = new List<int> { 3, 1, 2 };                           |  |
|                      |  | xs.Sort();                                                    |  |
|                      |  +---------------------------------------------------------------+  |
|                      |  [Copy] [Regenerate] [...]            412 tokens, 61.3 tok/s        |
|                      |                                                                     |
| (right-click:        +---------------------------------------------------------------------+
|  Rename, Delete)     | +---------------------------------------------------------+ [Send] |
|                      | | Message                                                 |        |
| -------------------- | +---------------------------------------------------------+        |
| [Settings]           |  Enter sends, Shift+Enter adds a line                               |
+----------------------+---------------------------------------------------------------------+
| GPU 36/36 layers | VRAM 12.9/14.9 GiB | RAM 23.2 GiB free | 61.3 tok/s | Ready             |
+--------------------------------------------------------------------------------------------+
```

Layout: a `Grid` with a fixed-width left column (collapsible below 700 px window width), a header row, the transcript, the input row and a status bar. No `NavigationView`; settings is a second page in the same window, reached from the button under the list.

### 3.2 Session list

- Conversations, newest first, grouped by Today / Yesterday / Earlier.
- **New**: the button, or Ctrl+N. A new conversation is not written to disk until its first message.
- **Rename**: context menu or F2; edits the title in place.
- **Delete**: context menu or Del, with a confirmation flyout. No undo in v1.
- **Switch**: click. Allowed while another conversation is generating; the generating one keeps a spinner in the list and continues.
- Title: the first 40 characters of the first user message. No model-written titles: that would take a turn on the one engine.

Switching conversations costs a re-prefill of the new conversation's prompt on the next turn, because there is one session and its KV cache holds the last prompt (`Session.Sync` reuses the common prefix **[code]**). That is accepted.

### 3.3 Transcript

One item per message, in an `ItemsRepeater` inside a `ScrollViewer` that follows the bottom while streaming unless the user has scrolled up.

- **User messages**: plain text in a right-aligned bubble. Not parsed as markdown.
- **Assistant messages**: markdown (section 7.5). During streaming only the last block is re-rendered.
- **Code blocks**: monospace, a header with the language name and a Copy button, horizontal scrolling, no wrapping. No syntax highlighting in v1.
- **Reasoning**: an `Expander` above the answer. Open while the model thinks, with the text streaming in; it collapses when the answer starts and its header becomes "Thought for N s". Plain text, not markdown. The pieces arrive already separated: `TokenPiece.IsReasoning` **[code]**.
- **Tool calls**: a simple card with the function name and the arguments as formatted JSON, and the tool result under it when the conversation has one. It is display only: collapsed to one line ("Called get_weather") and expandable.
- **Message actions**, under the last assistant message: Copy, Regenerate, and a "..." menu with **Report content** (section 8.7). Older messages show Copy on hover.
- **Per-message stats**: generated tokens and decode tok/s from `GenerationStats`, right-aligned and dim.
- **Errors** (context overflow, device lost, load failure) appear as an `InfoBar` in the transcript at the point where they happened, with one action: "Retry", or "Open settings" for a context overflow. No automatic truncation of long conversations in v1; `ContextOverflowException` is shown as it is.

Tool calls in v1: the chat window sends no tool definitions, so the model does not produce calls there. The card is built anyway (decision 4), kept simple, so that the stored conversation format matches OpenAI messages and a later tools feature needs no migration. Until then it is exercised by tests and by conversation files that contain tool calls.

### 3.4 Input box

- A multi-line `TextBox` that grows to 8 lines. Enter sends, Shift+Enter adds a line.
- **Send** becomes **Stop** while this conversation generates. Stop cancels the turn's `CancellationToken`; the partial answer is kept and marked "stopped".
- **Regenerate** drops the last assistant message and runs the turn again. The prompt is unchanged, so the KV prefix is reused and only the answer is recomputed.
- While HTTP requests are ahead in the queue, Send is still enabled; the new message shows "Waiting for 2 requests" until its turn comes.
- Sending the first message loads the model in use if it is not loaded (section 4.6); the message waits for the load like any queued turn.
- Disabled, with a reason in the placeholder, only when no model is in use ("Choose a model to start"); the landing screen is where one is chosen.

### 3.5 Model picker

The model name in the header opens a flyout:

```
+----------------------------------------------+
| On this PC                                   |
|  * Qwen3-8B-Q4_K_M.gguf          4.7 GiB     |
|    Qwen3-30B-A3B-Q4_K_M.gguf    17.3 GiB     |
|    Qwen4-35B-A3B-Q4_K_M.gguf    19.9 GiB     |
| -------------------------------------------- |
|  Load now            (or: Unload model)      |
|  More models...      (the landing screen)    |
|  Open a GGUF file...                         |
+----------------------------------------------+
```

Choosing a model that is not the one in use opens the plan dialog. It runs `Engine.Plan`, which reads the GGUF header and probes the hardware without loading weights **[code]**. "Use" makes it the model in use and loads nothing; "Load now" also loads it:

```
+------------------------------------------------------------------+
| Use Qwen3-30B-A3B-Q4_K_M?                                        |
|                                                                  |
| Model     qwen3moe, 48 layers, 128 experts top-8, 17.3 GiB       |
| Device    AMD Radeon RX 6800                                     |
| Placement 48/48 layers on the GPU, experts cached (12 pages)     |
| VRAM      12.1 of 12.9 GiB usable (bound by the DXGI budget)     |
| RAM       6.2 GiB; 23.2 GiB free                                 |
| Context   4096 tokens                                            |
| Speed     est. 66 tok/s (CPU only: est. 11)                      |
|                                                                  |
| ! The file is larger than free RAM: cold parts are read from     |
|   the SSD on demand.                                             |
|                                                                  |
| [ ] Don't show this for models I have used before                |
|                          [Cancel]  [Use]  [Load now]             |
+------------------------------------------------------------------+
```

The rows are the facts `dllm plan` prints: the model line, the hardware line with `DescribeVram()`, `PlacementPlan` (GPU layers, expert mode and slots, weight, KV and RAM bytes, the two speed estimates) and its `Notes` **[code]**. They come from one `PlanSummary` record built in the shared hosting layer, which `dllm plan` should print from as well, so the two cannot drift.

A model that cannot be loaded (unsupported architecture, unreadable file) shows the error in the same dialog with only Cancel. Missing files are shown dimmed with "file not found" and can be removed from the list. The same dialog is "Show plan" on the landing screen.

### 3.6 Reasoning effort

A `ComboBox` in the header, stored per conversation.

| Model | Choices | Maps to `ReasoningEffort` |
|---|---|---|
| Qwen4 | Default, Off, Low, High, XHigh | the same names |
| Qwen3, Qwen3.5 | On, Off | `Default`, `Off` (these templates only think or not **[code]**) |

Sampling follows the model card's preset for the chosen thinking mode. There are no sampling controls in v1.

### 3.7 Settings page

One page, five groups. Changes to the first group take effect at the next load; if the model is loaded, the page shows "Apply and reload model".

```
Model
  Context size        [ Auto v ]   Auto, Max, or a number of tokens
  VRAM limit          [ None  v ]  None, or a size (e.g. 8 GiB)
  RAM limit           [ None  v ]  None, or a size

Models
  Download folder      [ C:\Users\me\DirectLLM\models ]  [Change...] [Open]
  Hugging Face endpoint [ https://huggingface.co ]       (a mirror URL, if you need one)
  Access token         [ none ]  [Set...] [Clear]        (only for gated repositories)
  [Calibrate this PC]  [Delete downloaded models...]

Server
  Port                [ 8080 ]
  API key             [ ********** ] [Generate] [Copy] [Clear]
  Endpoint            http://127.0.0.1:8080/v1          [Copy]

Startup
  [ ] Start DirectLLM when I sign in (tray only, server on)
  [x] Keep running in the tray when the window is closed

About
  Version, licenses, privacy statement (placeholder URL), "Report a problem" (placeholder address)
```

The three model options are the ones `docs/reviews/options-review.md` section 5.1 keeps for users, with its 2026-12-10 decisions: context `auto|max|N`, `--vram-limit` and `--ram-limit`. In today's code `EngineOptions` has only `ContextSize` as an integer and no limits (`HardwareInfo.VramLimit` exists for the planner) **[code]**. Until options-review items 5 and 6 land, the page shows Context as a number (default 4096) and hides the two limits. Device choice, threads and every mechanism flag stay out of the GUI.

The server always binds to 127.0.0.1 in v1; there is no host field.

## 4. Landing screen, models and loading

### 4.1 Landing screen

The landing screen is the right-hand pane whenever no conversation is open. That is the case on every launch, so it is the first thing the user sees, and it is the only thing available while no model is chosen. The session list stays on the left. It is the app's model home: what this PC can run, what is downloaded, what is downloading, and which model is in use.

First start, nothing downloaded:

```
+----------------------+---------------------------------------------------------------------+
| [+ New chat]         |  DirectLLM                                                          |
|                      |  Runs language models on this PC. Everything stays on this computer.|
| (no conversations)   |                                                                     |
|                      |  This PC   Radeon RX 6800, 16 GB VRAM  |  32 GB RAM                 |
|                      |            D:\ NVMe, 412 GB free       |  Calibrated just now       |
|                      |                                                                     |
|                      |  Recommended for this PC                                            |
|                      |  +-------------------------------+ +-------------------------------+|
|                      |  | MOST CAPABLE                  | | BEST EXPERIENCE               ||
|                      |  | Qwen4-35B-A3B   Q4_K_M        | | Qwen3.5-9B   Q4_K_M           ||
|                      |  | 19.9 GB download              | | 5.6 GB download               ||
|                      |  | est. 41 tok/s                 | | est. 70 tok/s                 ||
|                      |  | GPU, experts partly in RAM;   | | Fits entirely in VRAM         ||
|                      |  | no disk reads while writing   | |                               ||
|                      |  | [ Download ]                  | | [ Download ]                  ||
|                      |  +-------------------------------+ +-------------------------------+|
|                      |  Speeds are estimates for this PC, not measurements.                |
|                      |                                                                     |
|                      |  [Browse all models]  [Add from Hugging Face...]  [Open a GGUF...]  |
|                      |                                                                     |
| -------------------- |  Small and quick to try: Qwen3-0.6B (0.6 GB)        [ Download ]    |
| [Settings]           |  Answers are written by an AI model and can be wrong.               |
+----------------------+---------------------------------------------------------------------+
```

Later, with models on disk and a download running:

```
|  In use     Qwen3.5-9B Q4_K_M    not loaded       [Load now]  [New chat]                   |
|             GPU 32/32 layers, 6.9 GiB VRAM, est. 70 tok/s (measured 74)                    |
|                                                                                            |
|  Recommended for this PC                                                                   |
|   MOST CAPABLE   Qwen4-35B-A3B Q4_K_M   19.9 GB   est. 41 tok/s          [ Download ]      |
|   (Best experience: Qwen3.5-9B, in use)                                                    |
|                                                                                            |
|  On this PC                                                                                |
|   * Qwen3.5-9B Q4_K_M       5.6 GB   measured 74 tok/s                    [...]            |
|     Qwen3-0.6B Q8_0         0.6 GB   measured 210 tok/s           [Use]   [...]            |
|                                                                                            |
|  Downloads                                                                                 |
|     Qwen4-35B-A3B Q4_K_M   [=========>              ]  7.1 / 19.9 GB                       |
|                            82 MB/s, about 3 min left            [Pause]  [Cancel]          |
|                                                                                            |
|  [Browse all models]  [Add from Hugging Face...]  [Open a GGUF...]                         |
```

Rules:

- **Two recommendations** (section 4.3), each with its estimated decode speed and its fit in one line. When both are the same model, one card is shown, titled "Recommended". A recommendation that is already downloaded shows Use instead of Download.
- **Download** asks for one confirmation that states the size, the target folder and the free space left afterwards, then starts. When the download finishes and no model is in use, the new model becomes the one in use.
- **Use** makes a model the one in use. It does not load it (section 4.6). **Load now** loads it.
- **"..."** on a downloaded model: Show plan, Open folder, Delete file.
- **Open a GGUF** adds a file from anywhere on disk without copying it.
- **Starter model.** Qwen3-0.6B is always offered on its own line while it is not downloaded. It is the one-click path for a Store reviewer and for anyone who wants to see the app work before a 20 GB download.
- If the CPU lacks AVX2/FMA, the pane shows only a message naming the requirement (Store policy 10.4.1 **[doc]**).

The catalog browser (Browse all models) is a dialog with one row per catalog entry:

```
+--------------------------------------------------------------------------------------------+
| All models                                           Show: [x] Runs here  [ ] Everything   |
| Model            Quant     Size      Est. speed     Fit                                    |
| Qwen4-35B-A3B    Q4_K_M    19.9 GB   41 tok/s       GPU + RAM                [Download]    |
| Qwen4-35B-A3B    Q6_K      28.4 GB   9 tok/s        GPU + RAM + disk         [Download]    |
| Qwen3.5-35B-A3B  Q4_K_M    20.3 GB   38 tok/s       GPU + RAM                [Download]    |
| Qwen3-30B-A3B    Q4_K_M    17.3 GB   55 tok/s       GPU + RAM                [Download]    |
| Qwen3.5-9B       Q4_K_M     5.6 GB   70 tok/s       VRAM                     Downloaded    |
| Qwen3-8B         Q4_K_M     4.7 GB   78 tok/s       VRAM                     [Download]    |
| Qwen3-0.6B       Q8_0       0.6 GB   200+ tok/s     VRAM                     Downloaded    |
| Speeds are estimates for this PC.                                             [Close]      |
+--------------------------------------------------------------------------------------------+
```

Fit is one of four kinds, from the plan: **VRAM** (every layer and expert on the GPU), **GPU + RAM** (some layers or experts read from RAM), **GPU + RAM + disk** or **RAM + disk** (disk streaming: the plan reads the SSD per token, `SsdReadPerToken > 0`), and **CPU** (no usable GPU). Entries below the floor of 4.3 are hidden unless "Everything" is ticked, and are then shown greyed with "too slow here". The models, sizes and speeds in these wireframes are illustrations, not measurements or catalog contents.

### 4.2 Hardware survey and calibration

On first start, and again when the adapter, driver or download folder changes, the app surveys the machine. It uses what the planner uses, plus two facts the planner does not need:

| Fact | Source |
|---|---|
| Adapters with dedicated VRAM | `GpuDevice.EnumerateAdapters()` **[code]**; the planner's adapter is the first hardware one |
| VRAM budget and physically free VRAM, RAM total and available | `HardwareInfo.Probe` **[code]** |
| Cost model (GPU and CPU bandwidths) | `HardwareCalibration.TryLoad`, else `Measure` **[code]** |
| Free space on the download volume | `DriveInfo` |
| Disk class of the download volume: NVMe, SATA SSD or HDD | `IOCTL_STORAGE_QUERY_PROPERTY` (bus type and seek penalty); new code in `DirectLLM.Models`. That it needs no elevation is **[inferred]** |
| SSD read rates | `HardwareCalibration.TryLoadSsd(volume)`; measured only once a model file exists on that volume, because the measurement reads a real file **[code]** |

**Calibration comes before the recommendation.** If no calibration matches this machine, the landing screen runs the quick one first and shows "Measuring this PC..." in place of the cards. The cost-model measurement takes a few seconds (`docs/history.md` reports about 2 s). It needs the GPU to itself, so it goes through the same queue as generation.

**When calibration has not run** (the GPU is busy, the user cancelled, it failed, or `dllm recommend` is used on a fresh machine), the recommendation still appears, computed from the fitted default cost model. Every speed is then labelled "rough estimate", the survey line reads "Not calibrated", and a button offers "Calibrate this PC (about 30 s)". The recommendation is recomputed when it finishes.

The SSD rates are unknown until the first model is on the download volume. Until then, plans that read the disk per token use a default rate for the disk class and are always labelled rough. After the first download, the SSD is measured with that file and disk-streaming estimates are recomputed.

### 4.3 Recommendation

Every catalog entry gets a plan from the real solver, with no file and no network: the catalog stores each entry's reduced GGUF headers (section 4.4), and `Engine.Plan(file, hardware, options)` builds the inventory from them and runs `PlacementSolver.Solve` on the given hardware **[code]**. The plan gives the estimated decode speed (`EstimatedTokensPerSecond`), the fit, and VRAM and RAM use.

The hardware figures used for a recommendation are steadier than the ones used at load time. A recommendation should not change because a browser happens to be open, so it plans against the adapter's dedicated VRAM minus the planner's margin, and total RAM minus a reserve (the larger of 4 GiB and a quarter of RAM). The plan shown before loading uses the live figures as today.

Two picks:

| Pick | Rule | Meaning |
|---|---|---|
| **Most capable** | The highest-ranked entry whose counted speed is at least **5 tok/s** | The best model this machine can actually run. Below the floor nothing counts as runnable |
| **Best experience** | The highest-ranked entry whose counted speed is at least **25 tok/s** and whose plan reads no disk per token | The best model that answers at a comfortable speed |

- **Rank** is a `rank` number on each catalog entry, set by hand: larger and newer models first, and within a model the default quant (Q4_K_M) before larger quants. It encodes quality; the solver supplies speed.
- **Counted speed** is the estimate times a safety factor of 0.8. See "Keeping the estimate honest" below.
- An entry must also fit the disk: file size plus 2 GiB free on the download volume. A plan that reads the disk per token is never recommended on an HDD.
- If the two picks are the same entry, one card is shown.
- If nothing reaches 25 tok/s, only "Most capable" is shown, with the line "No model reaches a comfortable speed on this PC."
- If nothing reaches 5 tok/s, the starter model is the recommendation, with its estimate shown as it is.
- The two thresholds are constants in `Recommender`. They are starting points, not measured preferences.

The reason line on a card is built from the plan: the estimate, then the fit in words: "Fits entirely in VRAM", "GPU, experts partly in RAM; no disk reads while writing", "Larger than RAM: reads the SSD while writing", "Runs on the CPU".

Prefill speed is not shown in v1: `PlacementPlan` carries decode estimates only **[code]**. When the planner gains a prompt-speed estimate, the cards add "prompt N tok/s" under the decode figure.

**Keeping the estimate honest.** The planner's decode estimate has no attention term and differs from measured speed; for Qwen4-35B-A3B on the dev machine it says 40.9 tok/s where about 50 is measured. Five rules follow from that:

1. Thresholds apply to the estimate times 0.8, so a model is not called comfortable on the strength of an optimistic estimate.
2. The number shown is the plain estimate, always with "est.", rounded to two significant digits, and the screen says once that speeds are estimates.
3. Calibration runs before the first recommendation (section 4.2); uncalibrated numbers are labelled "rough estimate".
4. Once a model has run on this machine, its row shows the measured decode speed of its last turn beside the estimate ("measured 74 tok/s"), stored per model file in the settings.
5. The estimate is for a short context. The catalog browser says so in a tooltip; long conversations are slower.

When measurements for several models exist, the ratio of measured to estimated speed on this machine could correct the remaining estimates. That is not in v1; it needs evidence that the ratio carries over between models.

### 4.4 Catalog

A JSON file shipped with the app, `catalog.json`, lists the models the app offers. One entry per model and quant:

```json
{
  "schema": 1,
  "updated": "2026-12-10",
  "entries": [
    {
      "id": "qwen3-0.6b-q8_0",
      "name": "Qwen3-0.6B",
      "arch": "qwen3",
      "quant": "Q8_0",
      "rank": 10,
      "starter": true,
      "license": "Apache-2.0",
      "repo": "Qwen/Qwen3-0.6B-GGUF",
      "revision": "23749fefcc72300e3a2ad315e1317431b06b590a",
      "files": [
        { "path": "Qwen3-0.6B-Q8_0.gguf", "size": 639446688,
          "sha256": "9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031" }
      ],
      "minAppVersion": "1.0.0",
      "header": "H4sIAAAAAAAC..."
    }
  ]
}
```

- The repository, commit, size and hash of the example entry were read from the Hugging Face API while writing this; its licence field is to be confirmed from the model card. The other entries (the Qwen3, Qwen3.5 and Qwen4 files the tests use) are filled in by the catalog tool from the repositories those files came from.
- **`revision`** pins a commit, and **`sha256`** is the file's LFS object id at that commit. A catalog download is therefore verified against a hash that shipped with the app, whichever endpoint or mirror served the bytes.
- **`header`** (one per file, in `files`) is the file's GGUF header, reduced and gzipped, base64: the metadata with string arrays (the vocabulary, merges) emptied and long strings (the chat template) cut, and the tensor table with the original offsets, 10-30 KB per file. It is what lets the solver plan a model that is not on disk: `GgufFile.FromHeaders` opens the headers as a header-only model and `ModelInventory.FromGguf` runs on it as on a file **[code]**. This settles open question 7 the other way round: the catalog does not serialize `ModelInventory` (its manifest holds per-layer kernel and arena records that would freeze the planner's logic of the build that wrote the catalog); it stores the input, and each build derives the inventory with its own code. A test checks that the inventory and plans from the stored headers equal those from the files. `dllm dev catalog <sources.json>` resolves each source's commit, sizes and hashes with the Hub API and fetches the headers with range requests (a few MiB each); `--verify` checks a catalog against the Hub.
- **`files`** is a list so that a multi-shard model is one entry (section 4.5).
- Entries whose `arch` this build does not know, or whose `minAppVersion` is newer than the app, are ignored. That makes the file safe to update ahead of the app.

**Freshness.** Three sources, the first valid one wins:

1. An override file in the data folder, `%LOCALAPPDATA%\DirectLLM\catalog.json`. In v1 this is for manual updates and testing.
2. Later, not in v1: a remote refresh. The app fetches a catalog from a fixed project URL (placeholder: `https://<project-site>/catalog.json`) at most once a day when the landing screen opens, with an ETag, and saves it as the override. A catalog is data, not code; an error in it can only make a download fail verification or a plan be wrong. The refresh needs a hosting decision and a line in the privacy statement, so it waits.
3. The catalog in the package. A new model normally arrives with an app update through the Store.

Only listed files are offered. Anything else goes through "Add from Hugging Face".

**Add from Hugging Face.** A dialog with one text box that accepts `owner/repo`, `owner/repo:Q4_K_M`, and `huggingface.co` or `hf.co` URLs of a repository or of a file (`/blob/` or `/resolve/`). Then:

1. The repository's file list is fetched and its `.gguf` files are shown with sizes; shards are grouped. The user picks one.
2. The download starts with the header only. The first megabytes of the file are fetched and parsed with the engine's GGUF reader; the range grows until the metadata and tensor table are complete. These bytes are the start of the download, not a separate request thrown away.
3. The architecture (`general.architecture`) and the tensor types are checked against what this build supports. An unsupported file is refused here, with the reason, before the large download.
4. The inventory is built from the header, the plan is shown with its estimate and fit, and the user confirms.

A pasted repository has no pinned hash from us. Its files are verified against the hash the endpoint reports, which catches corruption but not a dishonest mirror. The dialog says "Not from the DirectLLM catalog".

### 4.5 Downloader

The downloader is library code in `DirectLLM.Models`, used by the app and by `dllm pull`.

**Protocol** (both requests were tried against `Qwen/Qwen3-0.6B-GGUF` while writing this):

| Step | Request | What comes back |
|---|---|---|
| List files | `GET {endpoint}/api/models/{repo}/tree/{revision}?recursive=1` | JSON entries with `path`, `size` and, for LFS files, `lfs.oid`: the SHA-256 of the content |
| Download | `GET {endpoint}/{repo}/resolve/{revision}/{path}` with `Range: bytes=N-` | A 302 to a CDN URL; the first response carries `X-Repo-Commit`, `X-Linked-Size`, `X-Linked-ETag` (the same SHA-256) and `Accept-Ranges: bytes` |

- **Endpoint.** `https://huggingface.co` by default. A setting, "Hugging Face endpoint", replaces it for users who need a mirror, for example in China. The `HF_ENDPOINT` environment variable supplies the default when it is set, as it does for Hugging Face's own tools. The app names no particular mirror.
- **Token.** None is needed for public repositories. An optional token for gated repositories is stored with DPAPI and sent as a bearer header to the endpoint host only: redirects are followed by our own code so that the header never reaches the CDN host. `dllm pull` reads `--token` or `HF_TOKEN`.
- **Revision.** For a catalog entry, the pinned commit. For a pasted repository, `main` is resolved once to the commit in `X-Repo-Commit`, and that commit is used for every later request of the same download, so a push to the repository in the middle of a download cannot mix two versions.

**Files on disk.** A download writes `<name>.gguf.part` next to its final name, with a sidecar `<name>.gguf.part.json` holding the endpoint, repository, commit, path, expected size and SHA-256. The length of the `.part` file is the resume position.

- **Resume**: `Range: bytes=<length>-`. A `206` continues. A `200` (the server ignored the range) or a size different from the sidecar restarts the file. A `403` or `404` from the CDN means the signed URL expired; the resolve URL is requested again. Network errors retry with backoff (1 s to 60 s) and then leave the download paused with the reason.
- **Verification**: when the last byte is written, the whole file is hashed with SHA-256 and compared with the expected value, shown as "Verifying". The hash is computed over the finished file, not incrementally, because a resumed download has no hash state for the bytes written in an earlier run. A mismatch deletes the file and offers Retry. Only a verified file is renamed to `.gguf` and added to the library.
- **Multi-shard GGUFs** (`name-00001-of-00003.gguf`): the shards are one download item with one progress bar; they download in order into the same folder and each is verified against its own hash. The engine does not load split GGUFs today: nothing in `src/DirectLLM/Gguf` handles them **[code]**. So the catalog lists no sharded entries, and "Add from Hugging Face" refuses a sharded file with "split GGUF files are not supported yet". The downloader's item model has the file list from the start, so it does not change when the engine gains split loading.
- **Disk space**: before starting and before each shard, the free space on the target volume must exceed the remaining bytes plus 1 GiB. A disk that fills during the download pauses it with that reason.
- **Progress**: bytes done and total, a speed averaged over 5 s, and the time left, reported at most four times a second.
- **Pause** stops the transfer and keeps the `.part` file. **Cancel** asks once and deletes it. Paused downloads are listed again after a restart, from the sidecars found in the folder.
- **One transfer at a time**, on one connection. Further downloads wait in a list. Parallel ranges are not in v1.
- **Lifetime**: downloads continue while the window is hidden in the tray, and the tray tooltip shows the percentage. Quitting pauses them. They do not continue on their own at the next start: the landing screen shows them paused with Resume.

**Download folder.** Default `%USERPROFILE%\DirectLLM\models`, changeable in settings with a folder picker.

- Not under `AppData`: in the packaged app, new files there are redirected to package-private storage and deleted on uninstall **[doc]**. A 20 GB model should survive a reinstall and be visible to `dllm` and other tools.
- Not under Documents: that folder is often synchronised to OneDrive.
- The profile folder is outside the package, and a full-trust app may write wherever the user can **[doc]**.
- Changing the folder does not move existing files; models in the old folder stay listed as long as their files exist.
- Models are not removed when the app is uninstalled. The settings page has "Delete downloaded models", and the Store description says where they are (section 8.8).

**The library** ("On this PC") is the set of `.gguf` files in the download folder plus the files added with "Open a GGUF", remembered in `settings.json`. Missing files are shown dimmed and can be removed from the list.

**CLI.** The same code serves two commands:

```
dllm pull <catalog-id | owner/repo[:QUANT] | URL> [--quant Q4_K_M] [--dir PATH] [--endpoint URL] [--token T]
dllm recommend [--dir PATH] [--json]
```

`pull` prints one progress line, resumes a `.part` file it finds, and prints the final path. `recommend` prints the survey, the two picks, and the full table with estimate and fit; `--json` gives the same as data. With no calibration it says so, labels the numbers rough and names `dllm calibrate`.

### 4.6 Loading on first use

Nothing is loaded when the app starts, in the window or in the tray. The model in use is loaded by the first thing that needs it:

- the first chat message sent,
- the first HTTP request that needs the model (section 6.4),
- or the explicit **Load now** on the landing screen, in the header's model flyout and in the tray menu.

**Unload** is the opposite action, in the same three places. Unloading after an idle period is not in v1; with loading on demand in place it is a timer and a setting, and it is the first follow-up.

A chat message that triggers the load shows the load in the transcript where the answer will appear ("Loading Qwen3.5-9B...", then the stream). No plan dialog gets in the way: the plan was visible on the landing screen and when the model was chosen.

`Engine.Load` is synchronous and reports only log lines through `EngineOptions.Log` **[code]**. v1 runs it on a background thread and shows an indeterminate progress bar in the status bar with the last log line ("GPU: uploaded 4712 MiB of weights"). A real percentage needs a small engine addition, `IProgress<LoadProgress>` with bytes placed and total bytes; it is a separate phase, and the bar becomes determinate when it exists.

Host states, one enum: `NoModel`, `Unloaded` (a model is in use but not in memory), `Calibrating`, `Loading`, `Ready`, `Generating`, `Recovering` (device lost), `Failed`. The status bar, the input box, the tray icon and its tooltip all bind to it.

## 5. Status

The status bar shows, left to right:

| Item | Source | Update |
|---|---|---|
| Placement: "GPU 36/36 layers" or "CPU, 8 threads" | `Engine.Placement`, `Engine.DeviceSummary` | on load and after device recovery |
| VRAM: "12.9/14.9 GiB" | `MemoryStatus.Snapshot` (DXGI usage and budget) | every second while the window is visible |
| RAM free | `MemoryStatus.Snapshot` | same |
| Speed: live tok/s while generating, the last turn's otherwise | counted by the view model; `GenerationStats` at the end | every 250 ms while generating |
| State text: Not loaded, Loading, Ready, "Waiting for 2 requests", "Serving a request", "Downloading 36%" | host state, `InferenceQueue.Waiting` and `Busy` | on change |

`Engine.MemoryStatus` is the call `/health` uses, read without waiting for a running request **[code]**. The timer stops when the window is hidden, so the tray-only mode does no polling.

Clicking the VRAM item opens a flyout with the full report: the three `memory:` lines of `MemoryStatus.Describe()` reformatted as a table (budget, physically free, ours dedicated and shared, demoted bytes, expert cache pages live/total, governor checks and pages released, last action and its time).

**Memory governor events.** When `MemoryStatus.LastActionTime` changes, the window shows an `InfoBar` above the status bar for 15 s:

```
(!) Another program took video memory. DirectLLM released 2 cache pages (2.0 GiB)
    and is running slower: 9 of 12 pages left.                          [Details]
```

The VRAM item turns amber while `MemoryStatus.Demoted` is true. In tray mode the same event is a notification, at most one per 10 minutes. The text comes from the governor's own `LastAction` string, reworded by a small formatter that is unit-tested.

**Device loss.** The engine recovers by itself (`AutoRecoverDevice`); the turn that hit it fails. The transcript shows "The GPU was reset. Retry?" and the state reads Recovering until `Engine.IsDeviceLost` clears.

## 6. Tray mode

### 6.1 Menu

```
+--------------------------------------+
|  DirectLLM - Qwen3.5-9B (not loaded) |   (disabled header: model and state, or "No model")
|  Listening on 127.0.0.1:8080         |   (disabled status line)
| ------------------------------------ |
|  Open DirectLLM                      |   (also: double-click the icon)
|  Load now                            |   (or "Unload" when loaded)
|  Stop server                         |   (or "Start server")
|  Copy endpoint URL                   |
|  Copy API key                        |   (only when a key is set)
| ------------------------------------ |
|  * Qwen3.5-9B Q4_K_M                 |   (models on this PC, up to 5; * = in use)
|    Qwen3-0.6B Q8_0                   |
|    More models...                    |   (opens the landing screen)
| ------------------------------------ |
|  v Start at sign-in                  |
|  Quit DirectLLM                      |
+--------------------------------------+
```

The menu is flat on purpose: the models are top-level items, not a submenu, because H.NotifyIcon's native popup mode does not clearly support submenus (its README marks them with an undefined symbol).

The icon has five states: no model, idle (listening, loaded or not), working (loading or serving a request), downloading, and error. The tooltip is the two header lines plus the last decode speed or the download percentage.

### 6.2 Lifecycle

| Event | Result |
|---|---|
| Normal launch | The window opens on the landing screen. The tray icon appears. Nothing is loaded. The server starts listening if it was on last time |
| Launch at sign-in (startup task), or `--tray` | No window. The server listens. Nothing is loaded |
| First HTTP request that needs the model | The model loads, then the request runs (section 6.4) |
| Second launch while running | The running instance shows its window (single instance through `AppInstance.FindOrRegisterForKey` and `RedirectActivationToAsync` **[doc]**) |
| Window closed while the server is on or a download is running, "keep running" on | The window hides. First time: a notification "DirectLLM is still running in the tray" |
| Window closed, server off, no download | The app exits |
| Quit from the tray | Pauses downloads, stops the server, waits up to 5 s for the running request, disposes the engine, exits |

Choosing another model in the tray menu changes the model in use and unloads the current one. It shows no plan dialog (there is no window) and loads nothing until the next use or "Load now". A load started from the tray reports its result as a notification.

Because sign-in loads nothing, starting at sign-in costs the process's own memory and no VRAM until something calls the endpoint.

### 6.3 Notifications

Windows app notifications through `AppNotificationManager` (Windows App SDK). They work packaged and unpackaged, and not in elevated processes **[doc]**. Each kind is rate-limited and none is sent while the window is in the foreground.

| When | Text |
|---|---|
| Window hidden to tray | "DirectLLM is still running in the tray" (first time only) |
| Model loaded for a request, or by "Load now" from the tray | "Qwen3.5-9B loaded: GPU 32/32 layers" |
| Load failed | "Could not load X: reason", with an "Open DirectLLM" button |
| Download finished or stopped | "Qwen4-35B-A3B is ready" / "Download paused: disk full" |
| Governor released memory | as in section 5 (at most one per 10 min) |
| GPU device lost and recovered | "The GPU was reset; the model was reloaded" |
| Port in use | "Port 8080 is in use. Change it in Settings.", with an "Open settings" button |

### 6.4 One process, one engine, loaded on demand

```
                    +----------------------- DirectLLM.App.exe ------------------------+
                    |                                                                  |
   MainWindow ----> | ChatViewModel --+                                                |
                    |                 |      EngineHost                                |
   Tray icon -----> | TrayViewModel --+--->   state machine (NoModel, Unloaded, ...)   |
                    |                 |       model in use (a path)                    |
   127.0.0.1:8080 ->| DirectLlmServer-+       Engine  (none or one)                    |
   (other apps)     |  (Kestrel)              Session (one, one KV cache)              |
                    |                         job queue (FIFO, bounded)                |
                    +------------------------------------------------------------------+
```

`EngineHost` owns the model choice, the engine, the session and the queue. The chat view model and the HTTP server are two clients of the same queue; neither owns the model.

The server must listen before any engine exists, and today `DirectLlmServer` is bound to one engine at construction (model id, prompt size limit, session, queue) **[code]**. The change:

- `DirectLlmServer` takes an `IEngineSource` instead of an `Engine`. The source gives the model id and state without loading, and `ValueTask<LoadedModel> GetAsync(CancellationToken)` loads if needed. `LoadedModel` carries what the constructor computes today (engine, session, prompt size limit). `dllm serve` passes a source that is already loaded, so its behaviour does not change.
- The queue belongs to the host and outlives engines. Loading is a job in it, so a load, a calibration and a generation never overlap.

What each endpoint does while the model is not loaded:

| Endpoint | Not loaded |
|---|---|
| `GET /health` | Answers at once: `"status": "unloaded"` (or `"loading"`), `memory: null`. Never triggers a load |
| `GET /v1/models` | Answers at once with the id of the model in use (its file name). Never triggers a load: clients poll this endpoint, and a poll must not fill the VRAM |
| `POST /v1/chat/completions`, `/v1/completions`, `/v1/tokenize`, `/v1/detokenize` | Trigger the load, wait for it in the queue, then run |
| Any of the above, no model in use | `503` with code `no_model` and a message to choose one in DirectLLM |

The first request waits for the whole load: seconds for a small model, possibly a minute for a 20 GB one from a cold disk. A streaming request gets its response headers at once and the server's keep-alive comments (every 10 s **[code]**) while it waits, so SSE clients do not time out. A non-streaming request simply takes longer; a client with a short timeout fails its first call and succeeds on the retry, because the load continues. A load failure answers `503` with code `model_load_failed` and the reason.

- **Changing the model in use**: the host waits for or cancels the running job, disposes the session and the engine, and records the new path. The server keeps listening throughout; requests that arrive meanwhile queue behind the change and then load the new model.
- **Server start/stop** does not touch the engine.
- **No model in use**: the server can listen and answers `no_model`.

### 6.5 Concurrency

The server already runs requests one at a time from a bounded FIFO queue, `InferenceQueue<Session>`, and returns 503 with `Retry-After` when more than `MaxQueue` (16) are waiting **[code]**. The chat window enqueues its turns in the same queue. With loading on demand the queue's state is no longer one fixed session, so its jobs run over the host and each job asks the host for the loaded model first.

- Order is arrival order. A chat turn behind three HTTP requests waits for them; the UI says so.
- Whichever client arrives first while the model is unloaded triggers the load; everything behind it waits for the same load.
- A chat turn never gets a 503: the GUI enqueues through a path that ignores the capacity limit (one extra waiter at most, because the input box allows one pending turn per conversation and the UI blocks a second).
- Stop cancels only the chat's own job. Cancelling the job that triggered a load does not cancel the load.
- KV reuse: one session means the chat and an HTTP client that alternate will each re-prefill their prompt after the other. With one user that is rare and cheap for short prompts. The alternative, two sessions (`PlacementOptions.Sessions = 2`) serialized by `Engine.Gate`, keeps both prefixes but costs a second KV cache in VRAM for every user, including those who never use the server. v1 takes one session.

### 6.6 Binding and the API key

- The server binds to `127.0.0.1` only, with the server's default Host-header check (localhost, 127.0.0.1, ::1) and CORS off **[code]**. A browser page on another origin cannot read responses, and a DNS-rebinding page fails the Host check.
- **API key**: optional, off by default. When set, every endpoint except `/health` requires it as a bearer token (the server's existing behaviour). "Generate" makes 32 random bytes as base64url. The key is stored encrypted with DPAPI (`ProtectedData`, current user) in the settings file.
- Without a key, any process of any user on the machine can use the endpoint. The settings page says so next to the key field. That is the same exposure as `dllm serve` today.
- Binding to the LAN is not offered. It would need a firewall rule, a mandatory key and a different threat model.

## 7. Architecture and technology

### 7.1 Packaging: one project, unpackaged for development, MSIX for release

WinUI 3 on the Windows App SDK, current stable 2.7.2 (2.0 is the supported line until 2027-04-29 **[doc]**).

| | Development | Release |
|---|---|---|
| Command | `dotnet run --project src/DirectLLM.App` | `dotnet build src/DirectLLM.App -c Release -p:WindowsPackageType=MSIX -p:GenerateAppxPackageOnBuild=true -p:AppxPackageSigningEnabled=false -p:AppxBundle=Never -p:UapAppxPackageBuildMode=SideloadOnly` |
| `WindowsPackageType` | `None` (the project default) | `MSIX` |
| Identity | none | package identity from `Package.appxmanifest` |
| Output | a folder with `DirectLLM.App.exe` | one unsigned `.msix` for Partner Center |

Why not unpackaged only: the Store's MSIX path gives free signing, hosting and updates, and an unpackaged app "is not eligible as an MSIX submission" **[doc]**. The Store also accepts an EXE/MSI installer, but then we host, sign (a paid certificate) and update it ourselves **[doc]**.

Why not packaged only: a packaged debug run registers a package on every launch and needs Developer Mode, and the engine tests and `dllm` are unpackaged anyway. `WindowsPackageType=None` builds and starts from the command line with no package registration **[doc]** **[spike]**.

What the spike verified on this machine, with no Visual Studio:

- `dotnet build -c Release` of an unpackaged WinUI 3 project succeeds (XAML compiler included) in 24 s, and the exe starts and exits cleanly both directly and through `dotnet run --no-build`.
- No `-p:Platform=x64` is needed when the project sets `<RuntimeIdentifier>win-x64</RuntimeIdentifier>` and `<Platforms>x64</Platforms>`. Microsoft's examples pass `-p:Platform=x64` on the command line **[doc]**; fixing it in the project keeps `dotnet build` at the solution root working.
- The same project with a `Package.appxmanifest` (including `runFullTrust` and a `uap5:StartupTask`) and the release command above produces `DirectLLM.App_x.y.z.0_x64.msix` (60 MB for a blank app). Only `mspdbcmf.exe` was missing, so no symbol package.
- `UapAppxPackageBuildMode=StoreUpload` fails under the dotnet CLI: the `WinAppSdkCreateAppStoreContainer` task cannot load `System.Security.Permissions`. The `.msix` itself is built before that task. Partner Center accepts a plain `.msix` **[doc]**, so the release path uploads that; the cost is no symbols for Store crash analytics.

Project settings (the dev defaults; the release command overrides the package type):

```xml
<PropertyGroup>
  <OutputType>WinExe</OutputType>
  <TargetFramework>net10.0-windows10.0.19041.0</TargetFramework>
  <TargetPlatformMinVersion>10.0.19041.0</TargetPlatformMinVersion>
  <Platforms>x64</Platforms>
  <RuntimeIdentifier>win-x64</RuntimeIdentifier>
  <UseWinUI>true</UseWinUI>
  <EnableMsixTooling>true</EnableMsixTooling>
  <WindowsPackageType Condition="'$(WindowsPackageType)' == ''">None</WindowsPackageType>
  <WindowsAppSDKSelfContained>true</WindowsAppSDKSelfContained>
  <SelfContained Condition="'$(WindowsPackageType)' == 'MSIX'">true</SelfContained>
</PropertyGroup>
```

What each one is for:

- **`WindowsPackageType=None`** makes the app unpackaged. For a framework-dependent app it also turns on the bootstrapper auto-initializer, which finds an installed Windows App SDK runtime at startup **[doc]**.
- **`WindowsAppSDKSelfContained=true`** copies the Windows App SDK binaries next to the exe, so no runtime installer and no bootstrapper are needed: "the Framework binaries are app-local and don't need Bootstrapper initialization" **[doc]**. Without it, every dev machine and every user needs the Windows App SDK runtime installed. The cost is size: 157 MB on disk for the blank app, 60 MB as MSIX **[spike]**.
- **`SelfContained=true`** (.NET) in the package, because a Store user has no .NET 10 runtime and ".NET apps need to be published as self-contained as well to be fully self-contained" **[doc]**. The server's `Microsoft.AspNetCore.App` framework reference is then carried in the package too. This combination was not in the spike **[inferred]**; phase 0 checks it.
- **`EnableMsixTooling=true`** enables single-project MSIX: no separate packaging project **[doc]**.
- `dotnet exec` must not be used to start the app: WinUI resolves its resources relative to the process path **[doc]**.

One conflict to solve in phase 0: the `Microsoft.WindowsAppSDK` 2.x metapackage pulls `Microsoft.WindowsAppSDK.ML` and `.AI`, which put their own `DirectML.dll` (18.7 MB) and ONNX Runtime in the output **[spike]**. DirectLLM copies Vortice's `DirectML.dll` to the same place (`src/DirectLLM/DirectLLM.csproj`). Two files, one name. The fix to try is referencing only the component packages the app uses (`Microsoft.WindowsAppSDK.WinUI`, `.Foundation`, `.Runtime` and their dependencies) instead of the metapackage; that should also shrink the package **[inferred]**. Whichever `DirectML.dll` ends up in the output, the DML attention tests must pass against it.

### 7.2 Hosting: in-process

| | In-process (recommended) | Server as a child process, GUI over HTTP |
|---|---|---|
| Crash isolation | An engine crash (a driver access violation, an OOM) takes the window with it | The window survives and can restart the child |
| GPU device loss | Handled today: the engine rebuilds the device, the server returns 503 for that request **[code]**; the GUI shows "Retry" | Same recovery in the child; the GUI sees the 503 |
| Memory | One process; the window adds WinUI's footprint to it | Two processes; the weights are still loaded once, plus a second .NET runtime |
| Status and events | Direct: `MemoryStatus`, queue length, load log, plan | Needs new HTTP endpoints for the plan, load progress, calibration and governor events |
| Model switch | A method call | Kill and restart the child, or add a load endpoint |
| Packaging | One exe | Two exes; single-project MSIX "supports only a single executable in the generated MSIX package" **[doc]**, so it would need a Windows Application Packaging Project |
| Tests | View models against a fake host | The same, plus process supervision to test |

In-process wins on everything but crash isolation, and the crash case is softened by two rules: conversations are saved after every completed message (section 7.6), and after an unclean exit during a load, the next first use does not load that model silently: the landing screen shows "DirectLLM closed unexpectedly while loading X" with Load now and Choose another, and HTTP requests get `model_load_failed` until the user chooses. If field data later shows frequent hard crashes, the host interface (section 7.7) is the seam where an out-of-process host can be substituted without touching the view models.

Threading: all engine calls run off the UI thread. Generation runs on the queue's worker; pieces are batched and posted to the `DispatcherQueue` at most every 30 ms, so a 100 tok/s model does not flood the UI thread.

### 7.3 Tray icon

| | H.NotifyIcon.WinUI | Win32 interop |
|---|---|---|
| What | `TaskbarIcon` XAML element over `Shell_NotifyIcon`, MIT, stable 2.4.1 | `Shell_NotifyIconW`, a hidden message window, `TrackPopupMenu` through P/Invoke |
| Code we write | A XAML element and commands | About 250 lines of interop, plus DPI, theme and Explorer-restart (`TaskbarCreated`) handling |
| Menu | `ContextMenuMode="PopupMenu"`: a native Win32 menu built from a `MenuFlyout`; a XAML second-window mode is marked preview | Native menu, full control |
| Window-less start | Has a "Windowless" sample; `ForceCreate` creates the icon without a visual tree | Natural |
| Risk | A third-party dependency with one maintainer; submenu support unclear | Ours to maintain |

Recommendation: H.NotifyIcon with the native popup menu. The menu in section 6.1 is flat, so it needs nothing beyond items, separators, checks and disabled items. The tray code sits behind `ITrayIcon` in the app project, so a Win32 implementation can replace it if the library becomes a problem. The icon's identity in Windows' tray settings is tied to the exe path, which changes with each MSIX version; the README says so and it only affects whether the user's "always show" choice survives updates.

### 7.4 MVVM

CommunityToolkit.Mvvm (`ObservableObject`, `[ObservableProperty]`, `[RelayCommand]`, source-generated). No DI container: `App` constructs the host, the stores and the view models by hand; there are about eight objects.

View models live in `DirectLLM.App.Core`, a `net10.0` library with no WinUI reference. They take an `IUiDispatcher` (one method, `Post(Action)`) instead of `DispatcherQueue`, an `IClock`, and interfaces for the file picker, the clipboard and notifications. That is what makes them testable from the existing xunit setup.

### 7.5 Markdown rendering

| | Labs `MarkdownTextBlock` | WebView2 | Markdig + our block renderer |
|---|---|---|---|
| What | CommunityToolkit Labs control, Markdig-based, native text | A browser control showing HTML from a bundled JS renderer | Markdig parses; we map blocks to `RichTextBlock`s and a code-block control |
| Maturity | Prerelease only (0.1.251217, 2025-12; none since), marked experimental, built against Windows App SDK 1.6 | Stable | Markdig is stable; the renderer is ours |
| Streaming | Setting `Text` re-parses and rebuilds the whole message per update; needs throttling | Good with incremental DOM updates | Only the last block is rebuilt; earlier blocks are frozen |
| Code blocks, copy button | Styling yes; a copy button means templating its internals | Easy | Ours: a small control |
| Cost | A prerelease dependency on a 2.x SDK it was not built for | A browser process tree (100+ MB), the WebView2 runtime, HTML sanitizing of model output, focus and theme bridging | 400 to 600 lines and their tests |
| Selection across blocks | Within the control | Whole page | Within a block |

Decided (decision 5): Markdig with our own renderer, limited to what chat answers use: paragraphs, headings, emphasis, inline code, fenced code, lists, block quotes, links (opened in the browser after a confirmation of the URL), thematic breaks and pipe tables. Raw HTML is shown as text. No images, no math and no syntax highlighting in v1.

The split that keeps it testable: `MarkdownBlocks.Parse(text)` in `App.Core` returns a list of plain block records (kind, inlines, language, text) and is unit-tested, including the streaming case (an unclosed code fence is one open code block). The WinUI side only turns records into controls. The Labs control is MIT and built on the same parser, so it serves as a reference when a construct is awkward.

WebView2 is rejected for v1: it adds a second process tree to an app whose point is to leave memory for the model.

### 7.6 Persistence

App data is under `%LOCALAPPDATA%\DirectLLM\`; models are in the download folder (section 4.5), `%USERPROFILE%\DirectLLM\models` by default:

```
%LOCALAPPDATA%\DirectLLM\
  settings.json            port, API key (DPAPI), context, limits, startup choices,
                           download folder, endpoint, HF token (DPAPI), model in use,
                           opened model files, measured speed per model, window placement
  catalog.json             optional override of the packaged catalog (section 4.4)
  conversations\
    2026-12-10T09-14-03Z-7f3a.json     one file per conversation
  calibration\             written by the engine today
  state.json               "clean exit" marker and what was loading

%USERPROFILE%\DirectLLM\models\
  Qwen3-0.6B-Q8_0.gguf
  Qwen4-35B-A3B-Q4_K_M.gguf.part         a download in progress
  Qwen4-35B-A3B-Q4_K_M.gguf.part.json    its sidecar: endpoint, repo, commit, size, sha256
```

- **Format**: JSON, one file per conversation: `{ id, title, created, updated, model, reasoningEffort, messages: [{ role, content, reasoning_content?, tool_calls?, tool_call_id?, stats?, stopped? }] }`. The message fields are the OpenAI chat message fields the server already parses, so a conversation can be replayed against the endpoint.
- **Why not SQLite**: a few hundred small documents need no queries; JSON adds no native library to the package and a user can read or back up the files. The list is built by reading headers at startup; an index file is added only if that is measurably slow.
- **Writes**: after each completed or stopped assistant message, to a temporary file and then `File.Move(overwrite: true)`. Streaming text is not written token by token.
- **Models**: the library is the download folder's `.gguf` files plus the opened files listed in `settings.json`. Download state lives in the sidecars next to the `.part` files, so it survives without a database and `dllm pull` can resume what the app started.
- **In the package**: a packaged desktop app's new files under `AppData\Local` are redirected to a private per-package location and are removed on uninstall **[doc]**. The same code path therefore works in both modes, and uninstalling removes conversations and settings, which is what Store policy 10.2.7 (clean uninstall) expects. Consequences: the packaged app and the unpackaged `dllm` do not share calibration files or settings. They do share the models folder, which is outside `AppData` for that reason, and model files are not deleted on uninstall.
- The package folder is read-only **[doc]**. The engine's shader cache already tolerates an unwritable location **[code]**; phase 0 checks that nothing else writes next to the exe.

### 7.7 Project layout

```
src/
  DirectLLM/              engine (unchanged)
  DirectLLM.Server/       OpenAI server (change below)
  DirectLLM.Models/       NEW  net10.0; references DirectLLM; no UI, no ASP.NET
    Catalog.cs              catalog.json schema, loader, override, validation
    HardwareSurvey.cs       adapters, RAM, disk class and free space, calibration state
    Recommender.cs          plans every entry, the two picks, fit kinds, labels
    HuggingFaceClient.cs    file list, resolve, redirects, endpoint, token
    Downloader.cs           .part files, resume, SHA-256, shards, disk space, pause/cancel
    ModelReference.cs       parses catalog ids, owner/repo[:QUANT] and URLs
    ModelLibrary.cs         the models on this PC
    catalog.json            embedded resource
  DirectLLM.Hosting/      NEW  net10.0; references DirectLLM, DirectLLM.Server and DirectLLM.Models
    EngineHost.cs           state machine: calibrate, plan, load on demand, unload, recover; owns
                            the model choice, Engine, Session, the job queue and the server's lifetime
    IEngineHost.cs          what the view models see (and what tests fake)
    PlanSummary.cs          the facts of `dllm plan` as a record
    LoadSummary.cs          the "Loaded ..." line as a record
    ChatTurn.cs             one chat turn through the queue: IAsyncEnumerable of pieces, stats
  DirectLLM.Cli/          uses PlanSummary and LoadSummary for its printing; new commands
                          `pull`, `recommend` and `dev catalog` over DirectLLM.Models
  DirectLLM.App.Core/     NEW  net10.0; references Hosting, CommunityToolkit.Mvvm, Markdig
    ViewModels/             Shell, Landing, Downloads, CatalogBrowser, ConversationList, Chat, Message,
                            ModelPicker, Plan, Settings, Tray, Status
    Storage/                ConversationStore, SettingsStore (JSON)
    Markdown/               MarkdownBlocks
    Services/               interfaces: IUiDispatcher, IFilePicker, IClipboard, INotifier, IStartupRegistration
  DirectLLM.App/          NEW  net10.0-windows10.0.19041.0; WinUI 3; references App.Core
    App.xaml, MainWindow.xaml, Views/, Controls/ (MessageView, CodeBlock, MarkdownView)
    Platform/               implementations of the service interfaces, TrayIcon, single instance
    Package.appxmanifest, Assets/
tests/
  DirectLLM.App.Tests/    NEW  xunit, net10.0; references App.Core and Hosting
```

What moves:

| From | To | Why |
|---|---|---|
| `DirectLLM.Cli/Commands/PlanCommand.cs`: the lines that turn a `PlanReport` into model, hardware, calibration-note and plan text | `Hosting/PlanSummary` (data) plus a text formatter the CLI keeps | The plan dialog and `dllm plan` show the same facts |
| `DirectLLM.Cli/Commands/CommandSupport.LoadEngine`: timing and the "Loaded ..." summary | `Hosting/LoadSummary` | Same line in the CLI, the status bar and the tray notification |
| `DirectLLM.Server/DirectLlmServer`: the engine, session, queue, model id and prompt limit fixed in the constructor | Taken from an `IEngineSource` per request; the queue comes from the host | The server listens before a model is loaded, and the chat window shares its queue (6.4). `dllm serve` passes an already-loaded source |
| `DirectLLM.Server/InferenceQueue.cs` | Stays; its jobs run over the host instead of one fixed session, and it gains an enqueue that ignores the capacity (for the GUI's own turn) | Section 6.5 |

`ThinkParser`, `ToolCallParser`, `OutputFilter` and `GenerationRunner` stay in the server: the chat window uses `Session.ChatAsync`, whose pieces already carry `IsReasoning`. They move to Hosting only when the chat window gets tools.

`DirectLLM.Models` sits below Hosting and beside the server so that `dllm pull` and `dllm recommend` need neither ASP.NET nor a UI. It uses the engine for three things only: the GGUF reader, `ModelInventory` and the solver.

`DirectLLM.App` joins `DirectLLM.slnx`, so `dotnet build -c Release` at the root builds it (verified to work without a platform argument **[spike]**). `Directory.Build.props` sets `net10.0` for everything; the app project overrides the target framework.

## 8. Microsoft Store

### 8.1 Package and manifest

A full-trust (medium integrity) packaged desktop app; WinUI 3 apps packaged as MSIX "typically run at medium integrity level (full trust) ... not in an AppContainer" **[doc]**.

```xml
<Identity Name="..." Publisher="CN=..." Version="1.0.0.0" />      <!-- from Partner Center -->
<Dependencies>
  <TargetDeviceFamily Name="Windows.Desktop" MinVersion="10.0.19041.0" MaxVersionTested="10.0.26100.0" />
</Dependencies>
<Applications>
  <Application Id="App" Executable="$targetnametoken$.exe" EntryPoint="$targetentrypoint$">
    <uap:VisualElements ... />
    <Extensions>
      <uap5:Extension Category="windows.startupTask" Executable="DirectLLM.App.exe"
                      EntryPoint="Windows.FullTrustApplication">
        <uap5:StartupTask TaskId="DirectLLMStartup" Enabled="false" DisplayName="DirectLLM" />
      </uap5:Extension>
      <!-- app notification activation: desktop:ToastNotificationActivation + com:ComServer -->
    </Extensions>
  </Application>
</Applications>
<Capabilities>
  <rescap:Capability Name="runFullTrust" />
</Capabilities>
```

- **Identity** (`Name`, `Publisher`, `PublisherDisplayName`) must match the values Partner Center assigns to the reserved app name, exactly **[doc]**.
- **Version**: the fourth part stays 0; the Store reserves it **[doc]**. The app version maps to `a.b.c.0`.
- **Signing**: not needed. "The Microsoft Store will automatically re-sign your MSIX/AppX packages" **[doc]**.
- **Architecture**: x64 only (the engine needs AVX2). No bundle; single-project MSIX does not produce bundles **[doc]** and one architecture does not need one.
- **Size**: far below the 25 GB limit **[doc]**; models are not in the package.

### 8.2 Capabilities

| Capability | Declared | Why |
|---|---|---|
| `runFullTrust` (restricted) | Yes | Required for a medium-IL app: "a Medium IL app *needs* to declare the runFullTrust restricted capability" **[doc]**. The tray icon, Kestrel, D3D12 and file access need nothing more |
| `internetClient`, `internetClientServer` | No | They "apply only to AppContainer apps"; a medium-IL app "is already running as the user" **[doc]** |
| `privateNetworkClientServer` | No (see 8.4) | The server binds to loopback only |
| `broadFileSystemAccess` (restricted) | No | See 8.5 |

`runFullTrust` needs approval at submission: restricted capabilities "require approval for Microsoft Store submission", requested by explaining the use on the Submission options page in Partner Center; it "may add some additional time" and is generally not repeated for updates **[doc]**. The justification is one sentence: a WinUI 3 desktop app that uses Direct3D 12 and hosts a loopback HTTP server.

### 8.3 GPU and D3D12

The packaged process is an ordinary medium-integrity Win32 process, so D3D12, DXGI, DirectML, DXC shader compilation, PDH counters, memory-mapped files and unbuffered file reads work as in `dllm.exe` **[inferred]** from the full-trust model **[doc]**. Points to check in the packaged smoke test:

- `DirectML.dll`, `dxcompiler.dll` and `dxil.dll` load from the package folder (they are next to the exe, as today).
- The shader cache and calibration files land in the redirected `AppData` location.
- `D3DKMTQueryStatistics`, which the memory probe uses for demoted bytes, is an undocumented API guarded by a layout check and the `DLLM_KMT` switch **[code]**. Store policy speaks about unsupported APIs only for changing Windows settings (10.2.8) **[doc]**, so this should pass, but if certification objects, the Store build turns it off and loses that one signal (PDH still shows demotion a second later) **[inferred]**.
- Shaders are compiled at run time from sources embedded in the app. That is not "dynamic inclusion of code" that changes the described functionality (policy 10.2.2) **[inferred]**.

### 8.4 Tray, server and loopback

- The tray icon is plain `Shell_NotifyIcon` and needs only full trust.
- Kestrel listening on 127.0.0.1 opens no firewall prompt and needs no capability for a full-trust process **[inferred]**. Network isolation and the loopback block are AppContainer mechanisms, and Microsoft's capability reference says medium-IL apps do not run in an AppContainer **[doc]**. Microsoft's IPC page words its loopback rule for "packaged applications" in general (blocked by default; `privateNetworkClientServer`; `CheckNetIsolation` for unpackaged peers) while also stating that Windows App SDK desktop apps "run as full-trust Win32 processes" with "direct access to all OS-level IPC mechanisms" **[doc]**. The two readings are settled by a test, not by argument: phase 10 installs the MSIX and calls `/health` with `curl` from an unpackaged terminal. If it fails, declare `privateNetworkClientServer` and retest; if that still fails, the tray-server feature cannot ship in the Store package and the user must decide (EXE/MSI submission is the fallback).
- A client that is itself an AppContainer app (a UWP app, a sandboxed browser extension host) cannot reach any loopback server without its own exemption **[doc]**. That is the client's limit and goes in the documentation.

### 8.5 Model files

- Models stay outside the package. Packages are read-only after install, and a 20 GB model does not belong in one. Downloads go to the folder of section 4.5.
- The user picks a file with the Windows App SDK file picker (`Microsoft.Windows.Storage.Pickers.FileOpenPicker`, which returns a path and needs no window-handle interop **[inferred]**; the WinRT picker with `InitializeWithWindow` is the fallback).
- The app then opens the path with ordinary .NET file APIs. A full-trust packaged app may read and write outside the package wherever "the user has permissions" **[doc]**. Reopening a recent model next week needs no stored permission token.
- `broadFileSystemAccess` is not declared: it grants `Windows.Storage` APIs wide access, is restricted, is off by default for users, and "is not required to access files that the user has already chosen using the FilePicker" **[doc]**. We do not use `Windows.Storage` for model I/O.
- The download folder is the only folder scanned. Other models are the files the user opened.

### 8.6 Run at sign-in and updates

**Startup.** `IStartupRegistration` has two implementations.

- Packaged: the `windows.startupTask` extension in the manifest with `Enabled="false"`, and `StartupTask.GetAsync("DirectLLMStartup")` behind the tray and settings toggles. For a packaged desktop app `RequestEnableAsync` shows no consent dialog; the user stays in control through Settings > Apps > Startup and Task Manager, and a task the user disabled there cannot be re-enabled by the app (`DisabledByUser`), so the toggle then shows where to turn it back on **[doc]**. Starting disabled and enabling only on the user's click satisfies policy 10.2.8 (consent before changing the user's Windows experience) **[doc]**.
- The app learns it was started at sign-in from `AppInstance.GetCurrent().GetActivatedEventArgs().Kind == ExtendedActivationKind.StartupTask` **[inferred]** and then opens no window.
- Unpackaged (development): the toggle is disabled with "available in the installed app". `--tray` simulates the startup launch.

**Updates.** The Store delivers them; the app has no updater, and must not have one. Each submission needs a higher `a.b.c` and passes certification again. Open point: Windows normally updates a packaged app when it is not running, and a tray app that starts at sign-in is almost always running **[inferred]**. v1 accepts late updates. If that proves to be a problem, the fix is small and Store-native: check with `StoreContext` on start and offer "Restart to update" in the tray.

### 8.7 Certification and policy notes (Store Policies 7.20)

| Policy | What it asks **[doc]** | What we do |
|---|---|---|
| 10.1.1 | Metadata describes features and "any important limitations"; the value must be clear in the first run | The description's first lines say: runs language models on this PC, downloads them from Hugging Face (several GB) or opens your own GGUF files, needs an x64 CPU with AVX2, a D3D12 GPU recommended. The landing screen says the same |
| 10.1.2 | "Fully functional" | The landing screen offers the starter model (Qwen3-0.6B, 0.6 GB) in one click; the certification notes say: start, click Download on the starter line, type a message. It runs on the CPU, so a reviewer's machine needs no GPU |
| 10.2.2 | No dynamic code that changes the described functionality | No plugins, no downloaded scripts. A GGUF is data |
| 10.2.4 | A dependency on non-integrated software, modules or services is disclosed at the beginning of the description | The model download and its source are in the first sentences |
| 10.2.7 | Clean uninstall | All app data is in the package's redirected storage |
| 10.2.8 | Consent before changing Windows settings | Start at sign-in is off until the user turns it on |
| 10.4.1 | Detect an incompatible device at launch and say what is required | AVX2/FMA check before anything else |
| 10.4.2 | Start promptly, stay responsive, shut down gracefully, handle exceptions | No engine call on the UI thread; load, plan and calibration are cancellable; global exception handler shows an error and keeps the window |
| 10.5.1 | A privacy policy, always, for "Desktop Bridge and Win32 products" | A hosted page (URL: placeholder until release): no account, no telemetry; conversations stay in local files; the only outbound requests are model downloads from Hugging Face or the endpoint the user sets, which see the IP address and the files requested. The URL goes in Partner Center and the About section |
| 11.11 | An IARC age rating from the questionnaire, kept accurate | Answered for an app whose content is produced by a user-supplied model. The outcome is not predictable from the documentation; see open questions |
| 11.16 | Apps with "dynamic content created by generative AI models in response to user inputs" must disclose it in the metadata, note it in Partner Center, keep the content within Store policies, and "provide a means for users to report inappropriate content to the developer" | The description and the first-run panel state that answers are AI-generated. Each assistant message has **Report content**, which opens a prefilled report (model file name, app version; the user decides whether to paste the text) to a reporting address (placeholder until release). The address must exist and be watched before submission |

Before each submission: run the Windows App Certification Kit on the package **[doc]**, and the packaged smoke test of phase 10.

The app filters no output, so "ensure that dynamic content ... complies with all applicable Store Policies" (11.16) rests on what the catalog offers: general-purpose assistant models from their original publisher, with their licences shown. The position for the certification notes is: the app is a runtime; its catalog lists only such models; any other model is one the user chose to add; and there is a report mechanism. Whether reviewers accept that is not something the documentation settles **[inferred]**.

Publisher identity, the privacy page and the report address are placeholders in this document (decision 6): `Identity` in 8.1, the two URLs above, and the About section.

### 8.8 Downloading models

The policy text has no rule about model downloads as such. These are the rules that touch it, with my reading:

| Policy **[doc]** | Reading **[inferred]** |
|---|---|
| 10.2.2: no "dynamic inclusion of code" that changes the described functionality | A GGUF is weights and metadata, parsed by our reader. Nothing in it is executed. The chat template is read from the file but rendered by our own template code, not by a script engine |
| 10.2.3: must not "offer to install secondary software that is not developed by you" | A model is content for the app, not software installed on the system. It is one file in a folder the user can see |
| 10.1.5: after the initial download, the product may with user consent acquire "add-ons or extensions ... that enhance the functionality of the product" | The closest fit. Every download starts from an explicit click with the size shown. Nothing is downloaded in the background or at first start |
| 10.2.4: disclose dependencies at the beginning of the description | "Models are downloaded from Hugging Face" is in the first lines |
| 10.2.7: clean uninstall | App data goes with the package. Models stay, by design; the description and the settings page say where they are and how to delete them. If a reviewer reads this as unclean, the fallback is a default folder inside the package's storage, at the cost of losing models on reinstall |
| 10.5.1: privacy | The downloads are the app's only outbound traffic and are named in the privacy statement |
| 11.11.3: content above the app's rating needs an opt-in | The catalog holds general-purpose models. "Add from Hugging Face" reaches arbitrary models, so it sits behind its own dialog with a one-time notice that DirectLLM has not reviewed the model. The IARC questionnaire is answered with that feature in mind |
| 11.16: generative AI content | As in 8.7 |

Other points:

- **Licences.** Each catalog entry carries the model's licence, shown in the browser and the download confirmation with a link to the model card. The catalog lists only models whose licence allows redistribution by their publisher's own repository; we link, we do not rehost.
- **Hugging Face terms.** The app uses the public API anonymously with a plain `DirectLLM/<version>` user agent and one connection. Whether the Hub's terms ask anything more of a client application should be read before release.
- **Mirrors.** The endpoint setting lets a user point the app at another host. Catalog downloads stay verified by the shipped hash.

## 9. What NOT to build in v1

- **Unloading when idle.** Loading on demand is in v1; the idle timer is the first follow-up.
- **A remote catalog refresh.** v1 reads the packaged catalog and a manual override file.
- **Model search or browsing on Hugging Face**, model cards, ratings. The catalog and a pasted repository are the two ways in.
- **Parallel download connections, bandwidth limits, scheduled downloads, moving the model folder's contents.**
- **Split-GGUF loading** in the engine (the downloader is ready for it).
- **More than one loaded model**, or per-conversation models. A conversation remembers which model wrote it; it does not reload it.
- **Tools**: no tool definitions, no execution, no MCP. v1 only displays tool calls that a stored conversation contains.
- **Attachments, images, documents, RAG, web search.**
- **Sampling controls, a system prompt editor, prompt templates, personas.**
- **Editing an earlier message, branching, conversation search, export/import, folders or tags.**
- **Automatic context management** (summarising or dropping old turns).
- **Syntax highlighting, math, images and raw HTML** in markdown.
- **LAN serving, TLS, multiple API keys, per-client limits, CORS switches.**
- **A request log or dashboard** for the server. The tray tooltip and `/health` are enough.
- **Localisation.** English strings in a resource file so it can come later; the Store listing can still be localised.
- **Themes and layout options** beyond following the system light/dark setting.
- **An in-app updater for the app itself, telemetry, crash upload.**
- **ARM64 and x86 packages.**
- **Every mechanism option** of the engine (`--debug` keys, expert modes, GPU layers, threads, device choice).

## 10. Phased plan

Each phase is one agent on one branch, leaves master building and passing tests, and ends with something a person can see. Phases 1 and 2 are CLI-only and useful on their own. Phases 0 to 8 give a usable chat app with downloads; 9 and 10 add the tray and the package.

| # | Branch | Scope | Visible result | Tests |
|---|---|---|---|---|
| 0 | `gui-skeleton` | `DirectLLM.App` (empty window with the app title), `DirectLLM.App.Core`, `DirectLLM.App.Tests`, added to the solution. Project settings of 7.1. Resolve the `DirectML.dll` conflict (component packages). `--smoke` flag: start, show the window, exit 0 after 2 s. Check `SelfContained` with the ASP.NET framework reference | `dotnet run --project src/DirectLLM.App` opens a window | Smoke launch in the test project; root `dotnet build` and `dotnet test` unchanged in result |
| 1 | `models-pull` | `DirectLLM.Models`: Hugging Face client (file list, resolve, redirects, endpoint, token), downloader (`.part` and sidecar, range resume, SHA-256, disk-space check, pause and cancel, shard grouping), reference parsing (`owner/repo`, `:QUANT`, URLs), header-first validation of architecture and tensor types. `dllm pull` | `dllm pull Qwen/Qwen3-0.6B-GGUF:Q8_0` downloads, resumes after Ctrl+C, and verifies | Downloader against a local test HTTP server: resume, ignored range, expired redirect, wrong hash, wrong size, disk full, shards, token not sent to the redirect host. Reference parsing. Header validation with the tiny test GGUFs |
| 2 | `models-recommend` | Catalog schema and loader, `dllm dev catalog` (inventory from a GGUF header), the first `catalog.json`, hardware survey (adapters, disk class, free space), `Recommender` (two picks, floor and comfort thresholds, safety factor, fit kinds), `dllm recommend`, `dllm pull <catalog-id>` | `dllm recommend` prints the survey, the two picks and the table for this PC | Recommender with synthetic hardware (16 GB + 32 GB, 8 GB + 16 GB, no GPU, HDD, nothing above the floor, both picks equal) and uncalibrated labelling; catalog validation; inventory round trip equals `ModelInventory.FromGguf` |
| 3 | `gui-hosting` | `DirectLLM.Hosting`: `IEngineHost`, `EngineHost` with loading on demand, the job queue over the host, `PlanSummary`, `LoadSummary` (the CLI prints from them); `DirectLlmServer` on `IEngineSource`; `/health` and `/v1/models` without a loaded model | `dllm plan`, `dllm run` and `dllm serve` behave as before | Host state machine with a fake engine factory; server tests for unloaded, loading, `no_model` and load failure; existing CLI and server tests |
| 4 | `gui-landing` | Landing screen: survey line, calibration before recommending, the two cards, starter line, catalog browser, "Add from Hugging Face", "Open a GGUF", downloads list with progress, pause, cancel, the library, Use and Load now, plan dialog; settings for folder, endpoint and token | Start the app, download the starter model in one click, load it | `LandingViewModel`, `DownloadsViewModel`, `CatalogBrowserViewModel` with a fake downloader and recommender; `SettingsStore` |
| 5 | `gui-chat` | Input box, plain-text transcript, streaming through the queue, load on the first message, Stop, reasoning expander, per-message stats, measured speed recorded per model, error bars | A streamed conversation with one model | `ChatViewModel` with a fake host: send, load-then-stream, stop, error, reasoning split, UI batching |
| 6 | `gui-conversations` | `ConversationStore`, the list (new, rename, delete, switch), titles, save after each message, Regenerate, reasoning-effort control, unclean-exit marker | Conversations survive a restart | Store round trip, atomic write, corrupt file skipped; list view model; regenerate |
| 7 | `gui-markdown` | `MarkdownBlocks` in Core, `MarkdownView` and `CodeBlock` controls, copy buttons, link confirmation, the tool-call card | Formatted answers with code blocks | Block parser, including partial input while streaming; tool-call message mapping |
| 8 | `gui-status-settings` | Memory items and flyout, governor `InfoBar`, device-loss handling, the rest of the settings page (context, port, key with DPAPI; limits when the engine has them) | VRAM/RAM figures update; settings apply | Status and settings view models; governor event formatter; key round trip |
| 9 | `gui-tray` | H.NotifyIcon, the menu, hide-to-tray rules, single instance, `--tray`, server start/stop, Load now and Unload, model choice from the tray, notifications | The icon serves `curl http://127.0.0.1:8080/v1/models` with no window and nothing loaded; the first chat request loads the model | `TrayViewModel`; host test: chat turn and HTTP request interleave in FIFO order, and the first of them triggers one load (TestServer, tiny model) |
| 10 | `gui-msix` | `Package.appxmanifest`, assets, startup task behind `IStartupRegistration`, notification activation entries, the release command as a script (`tools/pack-msix.ps1`), packaged smoke test: register the package layout, start it, call `/health` from outside, download the starter model, check file locations; WACK run; Store listing text with placeholders for publisher, privacy page and report address | An installable `.msix`; "Start at sign-in" works | The packaged smoke script (manual or a `Slow`-style gated test); manifest lint |
| 12 | `gui-catalog` (rest of 4, 9 and 10) | Done (2026-12-11). **Browse all models** (`CatalogBrowserViewModel`): every catalog entry planned on this PC with its estimate, fit (tooltip: the plan's line and the short-context caveat), size and state (Use, Download, the download's progress, Resume, Retry); family and size filters; entries below the floor or without the disk space only with "Everything", greyed with the reason; Use closes the dialog before the plan dialog opens (WinUI shows one `ContentDialog` at a time). **Add from Hugging Face** (`AddModelViewModel` over `IModelService.ListRepositoryAsync` and `CheckAsync`): the references of `dllm pull`, the repository's GGUF models at its current commit (shards grouped, now that the engine loads split files), the chosen file's header read (`RemoteModel.FromChoiceAsync`, the few MiB `dllm pull` reads, not the start of the download as 4.4 planned), the architecture checked and an unsupported file refused before the download, the plan's estimate and fit; a catalog file downloads as its entry (pinned commit, mmproj), any other with "not from the DirectLLM catalog" (the one-time notice of 8.8, that DirectLLM has not reviewed such a model, is not done). **Notifications** (`NotificationsViewModel`, `Platform.Notifier`): `AppNotificationManager` toasts for a finished download, a loaded or failed model and the server started, none while the window is in front, each at most once per 10 s; unpackaged, `Register()` gives the exe an AppUserModelID under HKCU, so no package identity is needed; the tray balloon stays as the fallback (elevated, unsupported, registration failed, toast not shown). Not done from 6.3: the governor, device-loss and port-in-use notifications, and buttons in them. **MSIX**: `tools/pack-msix.ps1 -TestSign` signs with a self-signed certificate it creates once (kept as a `.pfx` and `.cer` in `artifacts\msix`, not left in any store); trusting the `.cer` in `LocalMachine\TrustedPeople` is the one administrator step (docs/reference.md). The catalog gained `qwen4-35b-a3b-q4_k_m-bartowski`, the dev machine's own Qwen4 file, identified by its SHA-256 |
| 11 | `load-progress` | Engine: `IProgress<LoadProgress>` in the model builder; determinate progress bar | A percentage while loading | Engine unit test for monotonic progress |
| later | `catalog-refresh`, `idle-unload` | The remote catalog refresh; unloading after an idle period | | |

Order notes:

- 0, 1 and 3 are independent and can run in parallel. 2 needs 1. 4 needs 0, 2 and 3.
- 7 is independent of 6 and 8. 11 is independent of everything after 3.
- 8's limits depend on options-review item 5.
- 10 carries the riskiest checks (loopback from a packaged app, the packaged file locations, writing to the profile folder from the package). Pulling a throwaway version of its smoke test forward, right after phase 0, costs an hour and removes the risk early.
- The recommender's thresholds and safety factor should be checked once against measured speeds of the seven test models on the dev machine. That needs the GPU to itself and belongs at the end of phase 2.

### Phase status

| # | Phase | Status |
|---|---|---|
| 0 | `gui-skeleton` | Done (2026-12-11). Component packages instead of the metapackage: the output's `DirectML.dll` is Vortice's. `--smoke` and the smoke test; screenshots through `tools/AppShot` (Windows Graphics Capture). The `SelfContained` + ASP.NET check moves to phase 10, where the package is built |
| 1 | `models-pull` | Done (`DirectLLM.Models`, `dllm pull`) |
| 2 | `models-recommend` | Done (`dllm recommend`, the catalog) |
| 3 | `gui-hosting` | Done (2026-12-11). `DirectLLM.Hosting`: `EngineHost` is the server's `IEngineSource` and owns the queue (`DirectLlmServer(source, queue, options)`; `InferenceQueue.Enqueue` ignores the capacity for the app's turns); a model change retires the old model and a job of its own disposes it after the running job. `PlanSummary` and `LoadSummary`; `dllm plan` and the load lines print from them. `AutoCalibration` moved from the CLI. `dllm serve` keeps its own sources |
| 4a | `gui-load-plan` (first part of 4) | Done (2026-12-11). The header's model menu (the model in use, opened files, the library, Open a GGUF, Load now, Unload), the plan dialog (`PlanViewModel` over `EngineHost.PlanAsync`: Use, Load now, Cancel; a file that cannot be planned shows why), the status bar (state, load line, placement and memory), the model in use kept in `settings.json`. `--use`, `--load` and `--plan` for screenshots |
| 4b | `gui-landing` (rest of 4) | Done (2026-12-11). `LandingViewModel` over `IModelService` (`ModelService`: `MachineSurvey`, `Recommender`, `LocalModels`, `Downloader`): the survey line, one or two recommendation cards (Download, or Use when on this PC), the starter line, the downloads list (progress, pause, resume, cancel deletes the `.part`, Use when done), the library of the models folder. Left for later: calibration before recommending (the first load calibrates; the screen says the speeds are rough until then), the catalog browser, "Add from Hugging Face", and the folder, endpoint and token settings (the endpoint is read from `settings.json`) |
| 4c | (review fixes) | Done (2026-12-11). Model folders: the landing screen offers "Add a folder with models you already have" on the first run, says which folders it lists, and scans them with the download folder (`LocalModels.Scan`), so a catalog model found there is installed (Use, and preferred by the recommender over a download). Calibration before recommending: an uncalibrated PC is measured through the host's queue (`IEngineHost.CalibrateAsync`, the host's state is Calibrating and the status line shows the measurement's lines) before the cards show; if it fails, the cards say "rough est." with "Calibrate this PC" |
| 5b | (review fixes) | Done (2026-12-11). Images in chat: an attach button and paste (a bitmap, or copied image files) put thumbnails above the input box (removable; at most 8, checked to decode); a message can be images alone; the store keeps them once each in `conversations\images\` (named by hash, pruned when a conversation is deleted) and every turn sends them again as `ChatMessage.User(image…, text)`. When the model can see images but has no mmproj next to it, `EngineHost` throws `ImageInputException` and the failed answer offers "Choose the mmproj file…": the file is checked (a `clip` GGUF projecting to the model's width), kept per model in the settings, the model unloaded and the answer retried. When the model is a catalog file (same name and size) whose entry pins an mmproj, the answer also offers "Download it (111 MiB)": the mmproj is fetched into the model's folder and used. Catalog downloads from the landing screen fetch the mmproj with the model. A text-only model says it cannot see images |
| 5 | `gui-chat` | Done (2026-12-11). `ChatViewModel`: Send (Enter; Shift+Enter is a new line), the first message loads the model in use (the answer shows "Loading …", then "Reading the prompt…"), streaming in 30 ms batches, the thinking part in a collapsed expander ("Thought for N s"), Stop keeps what was written, Regenerate, per-answer stats, the measured speed kept per model, errors in an `InfoBar` under the answer, the reasoning effort (Think, Don't think, Think hard). Checked with Qwen3-0.6B on the GPU: the process loads `DirectML.dll` from the app folder (Vortice's), not a Windows App SDK copy. Plain text only (Markdown is phase 7) |
| 6 | `gui-conversations` | Done (2026-12-11). `ConversationStore` (one JSON file per conversation in `conversations\`, atomic writes, a file that does not parse is skipped and kept), `SessionsViewModel`: the list newest first under Today, Yesterday and Earlier, New chat (saved with its first message), switch (a conversation keeps streaming while another is shown), rename and delete from the context menu, titles from the first message, the reasoning effort kept per conversation. Not done: the unclean-exit marker |
| 7 | `gui-markdown` | Done (2026-12-11). `MarkdownBlocks` in Core (Markdig with pipe tables, strikethrough and autolinks, HTML off so raw HTML stays text) gives plain block records; `MarkdownView` turns them into a RichTextBlock per paragraph and heading, `CodeBlockView` (language, Copy, horizontal scrolling), lists, quotes, rules and tables. On every update it keeps the controls of the leading blocks whose source is unchanged, so a streaming answer rebuilds only its last block. Links open after a confirmation; a Copy button under each answer. Not done: the tool-call card (the chat sends no tools yet) |
| 8 | `gui-status-settings` | Done (2026-12-11). Status bar: VRAM used/budget (a button with the governor's full report; a warning sign while something is demoted), RAM free, the decode speed (live while streaming, then the answer's), all read once a second off the UI thread while the window is visible; the governor's events (`Engine.MemoryEvent` through `IEngineHost.MemoryEvent`) as an `InfoBar` for 15 s, worded by `MemoryEventText`. Settings page: context, VRAM and RAM limits (applied at the next load through `IEngineHost.OptionsFor`, with "Reload the model now"), download folder, model folders, Hugging Face endpoint and token (DPAPI), Calibrate this PC, server start/stop, port, endpoint, API key (Generate, Copy, Clear; DPAPI), and the startup options. `HostedServer` runs the server over the host (127.0.0.1 only); the server's model id now follows the model in use. Not done: device-loss text in the transcript |
| 9 | `gui-tray` | Done (2026-12-11). `TrayViewModel` (Core) builds the menu of 6.1 from the shell and the server and runs its items; `Platform.TrayIcon` shows it with H.NotifyIcon's core package (a native popup menu; H.NotifyIcon.WinUI depends on the Windows App SDK 1.6 metapackage, which conflicts with the component packages and brings back the ML package's `DirectML.dll`), with a drawn "D" icon coloured by state. Hide-to-tray on close while the server listens or a download runs, else quit; a first-time balloon. `--tray` starts without the window; single instance per data folder (`AppInstance.FindOrRegisterForKey` and `RedirectActivationToAsync`). Checked by hand: `--tray` with the server on answered `curl /health` ("unloaded") and `/v1/models` with no window, a chat completion loaded the model, a second launch exited and the first showed its window, closing it hid it. The FIFO chat-and-HTTP host test is `EngineHostTests.ChatTurnAndHttpRequestShareOneLoad` (Phase 3). Not done: the tray menu could not be captured (the native popup does not open from a background process without the foreground), app notifications through `AppNotificationManager` (balloons instead), the download percentage in the tooltip |
| 10 | `gui-msix` | Partly done (2026-12-11). `Package.appxmanifest` (runFullTrust, a disabled `windows.startupTask`; startup activation starts in the tray), generated logos, `tools/pack-msix.ps1` (unsigned or signed with a given certificate; `-Register` for a developer-mode layout registration). Checked: the CLI builds a 105 MB unsigned `.msix` with self-contained .NET, ASP.NET Core and Vortice's `DirectML.dll`; the registered layout starts, its server answers an unpackaged `curl` on 127.0.0.1 (no loopback exemption needed for full trust), app data is redirected into the package's LocalCache; the package was removed afterwards. Not done: installing the `.msix` itself (needs a test certificate trusted by an administrator), turning Start at sign-in on in the packaged app (left off: nothing registered at sign-in on this machine), WACK, notification activation entries, the Store listing text |
| 11 | `load-progress` | Done (2026-12-11). `EngineOptions.LoadProgress` (`IProgress<LoadProgress>`: stage, fraction, text) reports planning (2%), each layer built (5% to 90%), the GPU upload wait, the vision encoder and done; `LoadReporter` keeps the fraction monotonic across a GPU retry or a CPU fallback. `IEngineHost.LoadFraction` carries it to the status bar, a determinate bar while loading (the spinner only before the first report and while calibrating). Tests: `LoadProgressTests` (the clamp; Qwen3-0.6B on the CPU reports every layer in order, monotonic, ending at 1) and `LoadPercentTests` |

Spike finding of phase 0: with the display off (power saving), the compositor does not compose a WinUI window's content, so the window captures as an empty white area with `PrintWindow`, a screen copy and Windows Graphics Capture alike. `AppShot` turns the display on before capturing.

![Phase 0](gui-screens/skeleton.png)

![Phase 4a: the plan dialog](gui-screens/plan.png)

![Phase 4a: Qwen3-0.6B loaded](gui-screens/loaded.png)

![Phase 4b: the landing screen](gui-screens/landing.png)

![Phase 4b: a paused download of the starter model](gui-screens/download-paused.png)

![The landing screen with D:\downloads as a model folder: the recommended model is already there (Use)](gui-screens/landing-folders.png)

![Phase 5: a chat with Qwen3-0.6B, thinking collapsed](gui-screens/chat.png)

![Phase 6: three conversations kept across restarts](gui-screens/conversations.png)

![Phase 7: a Markdown answer from Qwen3-0.6B with a code block, a table and a list](gui-screens/markdown.png)

![Phase 8: the settings page](gui-screens/settings.png)

![An image question to Qwen3.5-0.8B with its mmproj](gui-screens/image-chat.png)

![The same question without the mmproj: the answer offers the catalog download or a file](gui-screens/image-no-mmproj.png)

![Browse all models on the dev machine (D:\downloads as a model folder)](gui-screens/catalog.png)

![Add from Hugging Face: bartowski's Qwen4 repository, the Q4_K_M file checked and planned](gui-screens/add-model.png)

Still to do, in the order of the phases above: Markdown answers (7), the status bar's memory figures and the settings page (8; the models folder, the Hugging Face endpoint and token, context, port), the tray and server mode (9), MSIX packaging with the `SelfContained` + ASP.NET check (10), and load progress (11). Left from 4 to 6: the unclean-exit marker.

### Test strategy

**Library tests for `DirectLLM.Models`** (in `tests/DirectLLM.Tests` or a project of their own, no GPU, no model, no internet): the downloader runs against an in-process HTTP server that can ignore ranges, expire redirects, cut connections and serve wrong bytes. The recommender runs on synthetic `HardwareInfo` and a small test catalog. One test per catalog release checks every entry's schema; a manual, gated test checks that every entry's repository, commit, size and hash still match the live API.

**View-model unit tests** (`tests/DirectLLM.App.Tests`, xunit, `net10.0`, no WinUI):

- A `FakeEngineHost` implements `IEngineHost`: scripted states, scripted pieces with delays, scripted failures (context overflow, device lost, cancelled, load failed).
- A fake downloader and recommender drive the landing view models: progress, pause, failure, both picks equal, uncalibrated.
- An immediate `IUiDispatcher` and a manual `IClock` make streaming, batching, the "Thought for N s" header, download speed and notification rate limits deterministic.
- Stores are tested against a temporary directory.
- These tests need no GPU and no model, so they run in the `Category!=Gpu&Category!=Model` set.

**Host tests** (same project, `Category=Model`): `EngineHost` with the generated tiny models on the CPU: load on demand, unload, change of model, one chat turn, one HTTP request through `TestServer`, FIFO order of the two, one load for both.

**Smoke launch**: the test project starts the built `DirectLLM.App.exe --smoke` and expects exit code 0 within 30 s. With `--smoke` the app creates the main window, the landing screen, the view models and the tray icon, runs one layout pass, makes no network request, writes nothing outside a temporary data folder (`--data-dir`), and exits. It skips, with a reason, in a non-interactive session. The spike ran exactly this shape **[spike]**.

**Not automated in v1**: UI automation of the window, and visual checks. The risk that view-model tests miss, XAML binding errors, is covered by treating binding failures as fatal in `--smoke` (`DebugSettings.BindingFailed` and `UnhandledException` set a non-zero exit code).

**Manual checklist per release**: the packaged smoke test, start at sign-in, a starter-model download through a mirror endpoint, a paused download resumed after a restart, a model change during an HTTP request, and a governor event forced with `dllm dev hog`.

## Open questions and risks

The first round of questions is answered; see [Decisions](#decisions-2026-12-10). Still open for the user:

1. **Publisher identity, privacy page and content-report address.** Deferred until release by decision 6. The document uses placeholders; the Store submission cannot be made without them.
2. **Where the catalog will be hosted** for the later remote refresh.
3. **The thresholds**: 5 tok/s as the floor, 25 tok/s as comfortable, 0.8 as the safety factor. They are proposals.

Unverified, with the phase that settles each:

4. **Loopback from the packaged app** (8.4). Documentation supports it for full-trust apps but one Microsoft page is worded broadly. Phase 10, or the early throwaway test.
5. **`SelfContained` .NET with the ASP.NET Core framework reference inside the MSIX**, and the package size with the engine and Vortice. Phase 0.
6. **Component packages instead of the Windows App SDK metapackage**, to remove the second `DirectML.dll`. Phase 0.
7. ~~**`ModelInventory` in the catalog**~~ Settled in phase 2: the catalog stores reduced GGUF headers instead, and the inventory and plan from them equal those from the file (section 4.4).
8. **Estimate quality.** The planner has no attention term and is known to be off (40.9 estimated against about 50 measured for Qwen4). The safety factor, the labels and the measured figures of 4.3 contain the damage; they do not fix the estimate. A recommendation can still be wrong on hardware unlike the dev machine.
9. **Disk class without elevation**, and what it reports for RAID, Storage Spaces, USB and network drives. Phase 2; unknown classes are treated as "SSD, rough".
10. **Hugging Face behaviour**: rate limits for anonymous downloads, the response headers on mirrors, and gated-repository errors. Phase 1 codes against what was observed on one public repository.
11. **Store review of a model downloader** (8.8): no policy forbids it as far as the policy text goes, but the reading is mine.
12. **H.NotifyIcon 2.4.1 on Windows App SDK 2.7**, window-less start, and the native menu's checks and disabled items. Phase 9; the Win32 fallback is section 7.3.
13. **The Windows App SDK file and folder picker API** and the startup-task activation kind as named in 8.5 and 8.6. Phases 4 and 10.
14. **Store update of an always-running tray app** (8.6).
15. **The IARC rating** the app receives, and whether reviewers accept the 11.16 position in 8.7.
16. **`D3DKMTQueryStatistics` in a Store app** (8.3).
17. **`.msixupload` from the dotnet CLI** fails today; uploading the `.msix` loses Store crash symbolication. Acceptable for v1.
18. **First-request latency** for HTTP clients with short timeouts when the model loads on demand (6.4). If it hurts in practice, an option "load the model when the server starts" is a one-line setting.

## Sources

Microsoft documentation:

- [Distribute an unpackaged WinUI 3 app](https://learn.microsoft.com/en-us/windows/apps/package-and-deploy/unpackage-winui-app): `WindowsPackageType=None`, the bootstrapper, runtime installer or self-contained, limits of unpackaged apps.
- [Project properties and auto-initializers](https://learn.microsoft.com/en-us/windows/apps/package-and-deploy/project-properties): `WindowsPackageType`, `WindowsAppSDKSelfContained`, `WindowsAppSdkBootstrapInitialize`, `EnableMsixTooling`.
- [Windows App SDK deployment guide for self-contained apps](https://learn.microsoft.com/en-us/windows/apps/package-and-deploy/self-contained-deploy/deploy-self-contained-apps): what self-contained copies; .NET must be self-contained as well; app notifications work self-contained.
- [Test UWP and WinUI 3 apps with MSTest and Microsoft.Testing.Platform](https://learn.microsoft.com/en-us/dotnet/core/testing/unit-testing-mstest-winui): `dotnet build -p:Platform=x64`, `dotnet run --no-build`, no `dotnet exec`, bootstrap initializer conditions.
- [Windows App SDK release channels](https://learn.microsoft.com/en-us/windows/apps/windows-app-sdk/release-channels): 2.7.2 stable, servicing dates.
- [Package your app using single-project MSIX](https://learn.microsoft.com/en-us/windows/apps/windows-app-sdk/single-project-msix): `EnableMsixTooling`, `GenerateAppxPackageOnBuild`, one executable, no bundles.
- [App capability declarations](https://learn.microsoft.com/en-us/windows/apps/package-and-deploy/app-capability-declarations): medium-IL apps and `runFullTrust`, which capabilities apply only to AppContainer apps, the restricted-capability approval process, `broadFileSystemAccess`.
- [Understanding how packaged desktop apps run on Windows](https://learn.microsoft.com/en-us/windows/msix/desktop/desktop-to-uwp-behind-the-scenes): read-only package, `AppData` redirection, writes outside the package, uninstall.
- [Interprocess communication (IPC)](https://learn.microsoft.com/en-us/windows/apps/develop/communication/interprocess-communication): full-trust processes, the loopback section.
- [StartupTask class](https://learn.microsoft.com/en-us/uwp/api/windows.applicationmodel.startuptask): the manifest extension for packaged desktop apps, no consent dialog, user control.
- [App instancing with the app lifecycle API](https://learn.microsoft.com/en-us/windows/apps/windows-app-sdk/applifecycle/applifecycle-instancing): single instance and activation redirection.
- [Quickstart: Send and handle app notifications](https://learn.microsoft.com/en-us/windows/apps/develop/notifications/app-notifications/app-notifications-quickstart): `AppNotificationManager`, manifest entries, not for elevated apps.
- [Microsoft Store Policies 7.20](https://learn.microsoft.com/en-us/windows/apps/publish/store-policies): 10.1.1, 10.1.2, 10.2.2, 10.2.4, 10.2.7, 10.2.8, 10.4.1, 10.4.2, 10.5.1, 11.11, 11.16.
- [App package requirements for MSIX apps](https://learn.microsoft.com/en-us/windows/apps/publish/publish-your-app/msix/app-package-requirements): Store re-signing, accepted package types, version numbering, size limit, WACK.
- [Age ratings for MSIX apps](https://learn.microsoft.com/en-us/windows/apps/publish/publish-your-app/msix/age-ratings): the IARC questionnaire.

Hugging Face (requests made while writing this, against `Qwen/Qwen3-0.6B-GGUF`):

- `GET https://huggingface.co/api/models/<repo>/tree/main`: entries with `path`, `size` and `lfs.oid` (SHA-256).
- `HEAD https://huggingface.co/<repo>/resolve/main/<file>`: a 302 with `X-Repo-Commit`, `X-Linked-Size`, `X-Linked-ETag` and `Accept-Ranges: bytes`.

Libraries:

- [H.NotifyIcon](https://github.com/HavenDV/H.NotifyIcon) and [H.NotifyIcon.WinUI on NuGet](https://www.nuget.org/packages/H.NotifyIcon.WinUI) (2.4.1 stable, MIT).
- [CommunityToolkit.Labs.WinUI.Controls.MarkdownTextBlock on NuGet](https://www.nuget.org/packages/CommunityToolkit.Labs.WinUI.Controls.MarkdownTextBlock) (prerelease 0.1.251217; Markdig 0.38, Windows App SDK 1.6) and its [Labs component](https://github.com/CommunityToolkit/Labs-Windows/tree/main/components/MarkdownTextBlock).

Repository:

- `docs/reference.md` (CLI, server, library), `docs/reviews/options-review.md` sections 5 to 7 (user options and decisions), `docs/research/adaptive-memory.md` (governor and telemetry).
- `src/DirectLLM/Runtime/Engine.cs`, `Session.cs`, `Calibration.cs`, `Memory/MemoryGovernor.cs`, `Planning/PlacementPlan.cs`; `src/DirectLLM.Server/DirectLlmServer.cs`, `InferenceQueue.cs`; `src/DirectLLM.Cli/Commands/PlanCommand.cs`, `CommandSupport.cs`.
