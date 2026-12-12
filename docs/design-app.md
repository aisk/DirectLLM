# DirectLLM app design

The desktop app, `DirectLLM.App`, is one Windows process with two faces: a chat window that opens on a **Models** screen (the landing screen), which recommends and downloads a model, and a tray icon that keeps the local server (OpenAI chat and completions, OpenAI Responses, Anthropic Messages) listening. The release target is the Microsoft Store (MSIX); development uses the dotnet CLI and an unpackaged build.

This document records the design as built, the decisions and their reasons. Using the app: [`app.md`](app.md). Its arguments, files and packaging commands: [`reference.md`](reference.md#desktop-app) and [`reference.md`](reference.md#msix-package). The engine, the chat pipeline and the module map: [`design.md`](design.md). Work not done yet: [`roadmap.md`](roadmap.md).

## 1. Summary

| Decision | Choice | Main reason |
|---|---|---|
| Product shape | One exe, one process, at most one loaded model. The window and the tray icon are two views of it | One engine needs no IPC and no second copy of the weights |
| Getting a model | A landing screen that surveys the PC, recommends up to two models from a shipped catalog with estimated speeds, and downloads from Hugging Face | A new user has no GGUF; neither has a Store reviewer |
| Loading | Nothing loads at startup. The first chat message or HTTP request loads the model; Load now does it explicitly | Starting at sign-in must not occupy VRAM |
| Engine hosting | In-process | Single-project MSIX packs one executable; no HTTP hop for the chat; the engine recovers device loss in-process |
| Packaging | One project, two modes: unpackaged for `dotnet run`, MSIX for release | The Store needs MSIX; the dev loop needs no package registration |
| Runtime deployment | Windows App SDK self-contained; .NET self-contained in the package | No runtime to install on the dev machine or the user's |
| Chat and server concurrency | One session, one FIFO queue shared by the chat window and HTTP requests | No second KV cache |
| Chat pipeline | Every chat turn (server, CLI, app) goes through Hosting's `ChatTurnBuilder` and `ChatRunner` | One implementation of prompt, reasoning, tool calls and stop strings |
| Tray icon | H.NotifyIcon (core package), native popup menu | Less code than Win32 interop; works packaged and unpackaged |
| MVVM | CommunityToolkit.Mvvm, view models in a plain `net10.0` library | Unit tests without a UI thread |
| Markdown | Markdig plus a block renderer of our own | Streaming needs per-block updates; the Labs control is prerelease-only; WebView2 costs a browser process |
| Load options | The CLI's `LoadSettings`, exposed whole in Settings | One mapping for `dllm` and the app; the defaults are the CLI's |
| Persistence | JSON files under `%LOCALAPPDATA%\DirectLLM` | Small data, no native dependency, removed with the package on uninstall |
| Model files | Outside the package: the download folder (`%USERPROFILE%\DirectLLM\models` by default) and model folders, listed in `%USERPROFILE%\DirectLLM\models.json`, shared with `dllm` | A full-trust app reads and writes wherever the user can; models survive an uninstall; the packaged app's AppData is invisible to `dllm` |
| Model code | `DirectLLM.Models`, a library the CLI uses too (`dllm pull`, `dllm recommend`) | One downloader and one recommender |

## 2. Users and use cases

**The chatting user** wants to talk to a local model and may not have one yet: starts the app, sees what this PC can run, downloads the recommended model (or opens a GGUF they have), types, reads a streamed answer, stops or regenerates it, and finds yesterday's conversations in the list the next day. They never see a flag, and see one line when memory pressure made the model slower.

**The developer** wants `http://127.0.0.1:8080/v1` for an editor plugin, an agent or a script: turns on Start at sign-in once, after which the icon is in the tray and the endpoint listens; the model loads when the first request arrives. They copy the endpoint URL and API key from the tray menu, switch the model there, and open the window occasionally.

Both are the same person on some days, so the chat window and the server share the loaded model.

## 3. Main window

### 3.1 Layout

A side pane on the left: **New chat**, **Models** (the landing screen), the conversations, and **Settings** at the bottom. The right pane is the landing screen, a conversation or the settings page. Above a conversation, a small header holds the model menu (3.5) and the state text. A status bar runs along the bottom (section 5). The server's state is in Settings and the tray, not in the window header.

The Models button exists because the landing screen needs a way back once a conversation is open.

### 3.2 Session list

- Conversations, newest first, grouped under Today, Yesterday and Earlier.
- **New chat** opens an empty conversation; it is written to disk with its first message.
- **Rename** and **Delete** from the context menu; Delete asks first and has no undo.
- **Switch** by clicking, also while another conversation generates: that one keeps going.
- Title: the first line of the first user message, at most 48 characters ("Image" for an image-only message). No model-written titles: that would take a turn on the one engine.

Switching conversations costs a re-prefill on the next turn, because one session holds one KV cache (`Session.Sync` reuses the common prefix). That is accepted.

### 3.3 Transcript

One item per message; the view follows the bottom while streaming unless the user scrolled up. Pieces from the queue's worker are batched and posted to the UI thread about every 30 ms, so a fast model does not flood it.

- **User messages**: plain text (not markdown) in a right-aligned bubble, with their images.
- **Assistant messages**: markdown (7.5). While streaming, only the last block is rebuilt.
- **Code blocks**: monospace, a header with the language and a Copy button, horizontal scrolling, no syntax highlighting.
- **Reasoning**: an expander above the answer, open with the text streaming in while the model thinks; it collapses when the answer starts and reads "Thought for N s". Plain text.
- **Tool calls**: each call is one collapsed line ("Used calculate: 123456 * 789") above the answer text; expanding it shows the arguments and the result. The app offers three built-in tools (`get_current_time`, `calculate`, `fetch_url`), switchable in Settings; the tool loop is in the chat pipeline ([`design.md`](design.md)), the user-facing rules in [`app.md`](app.md#tools).
- **Copy** under each answer; **Regenerate** is in the input row (3.4).
- **Stats**: generated tokens and decode speed, dim, under the answer.
- **Errors** (context overflow, a failed load, a device loss the engine could not recover from) appear as an `InfoBar` "The answer failed" under the answer. An image question to a model without its mmproj gets "Choose the mmproj file…" or, for a catalog model, a download of the mmproj the catalog pins. A long conversation is not truncated: `ContextOverflowException` is shown as it is.

### 3.4 Input box

- A multi-line box that grows to about 200 px. Enter sends, Shift+Enter adds a line.
- **Send** becomes **Stop** while this conversation generates. Stop cancels the turn; the partial answer is kept.
- **Regenerate** drops the last answer and runs the turn again. The prompt is unchanged, so the KV prefix is reused.
- The reasoning-effort box (3.6) sits in the input row.
- Images: the paperclip button, or paste images or image files; up to 8 per message.
- Behind HTTP requests in the queue, the answer shows "Waiting for N requests"; a turn that loads the model shows "Loading …", then "Reading the prompt…".
- Sending the first message loads the model in use if needed (4.6). With no model in use the box is disabled and the landing screen is where one is chosen.

### 3.5 Model menu and plan dialog

The model name in the header opens a menu: the model in use, the opened files and the library, then **Open a GGUF…**, **Load now** and **Unload**.

Choosing a model that is not the one in use opens the plan dialog. It runs `Engine.Plan`, which reads the GGUF header and probes the hardware without loading weights, and shows the facts `dllm plan` prints: the model line, the device and VRAM budget, the placement (GPU layers, expert mode, weight, KV and RAM bytes), the context, the estimated speed (with the speculation figure in parentheses where the model drafts by default) and the plan's notes. Both come from one `PlanSummary` record in Hosting, so the dialog and `dllm plan` cannot drift. Buttons: **Cancel**, **Use** (makes it the model in use, loads nothing) and **Load now**. A model that cannot be planned (unsupported architecture, unreadable file) shows the error with only Cancel.

There is no "don't show this again": choosing a model is rare enough.

### 3.6 Reasoning effort

A box in the input row, kept per conversation, with the same three choices for every model:

| Choice | `ReasoningEffort` | Effect |
|---|---|---|
| Think | `Default` | The model's default (thinking on) |
| Don't think | `Off` | Answers directly |
| Think hard | `High` | Qwen4 thinks longer; Qwen3 and Qwen3.5 treat it as Think |

Qwen2.5 and Llama 3 do not think whatever the choice. One control that behaves the same for every family beats per-family lists; the server and the CLI keep the full set of levels. Sampling follows the model's preset for the thinking mode; the app has no sampling controls.

### 3.7 Settings page

Five groups, then About. Edits apply on **Save** (Cancel reverts); folder changes apply at once.

| Group | Settings |
|---|---|
| Model | Context (`auto`, `max`, N; default auto), VRAM and RAM limits, device, CPU threads, speculative decoding, LoRA adapter and scale, debug keys |
| Models | Download folder, model folders, Hugging Face endpoint (a mirror), access token, Calibrate this PC |
| Server | Start/stop, port, endpoint (Copy), API key (Generate, Copy, Clear) |
| Tools | Allow tools, web fetch |
| Startup | Start at sign-in (installed app only), keep running in the tray when the window is closed |
| About | Version, license (BSD-3-Clause), third-party notices, Open logs folder, one privacy sentence: no telemetry; model downloads are the only outbound requests |

The Model group is the CLI's `LoadSettings` (stored as `load` in `settings.json`): the same strings map to `EngineOptions` for `dllm` and the app, so exposing every CLI load option cost nothing and helps bug reports, and a user who never opens Settings gets the CLI's defaults. The values apply at the next load; with a model loaded, Save offers **Reload the model now**.

The server binds to 127.0.0.1 only; there is no host field (6.6).

## 4. Landing screen, models and loading

### 4.1 Landing screen

The landing screen is the right pane on every launch and whenever no conversation is open; the Models button returns to it. It shows:

- **This PC** in one line: adapter and VRAM, RAM, the download volume and its free space, and "calibrated" or "not calibrated".
- **The recommendation** (4.3): up to two cards, Most capable and Best experience, or one card titled "Recommended" when they are the same model. Each card has the download size, the estimated decode speed and the fit in words. A model already on this PC shows **Use** instead of **Download**.
- **New here?**: the starter model (Qwen3-0.6B Q8_0, about 0.6 GB) while it is not on this PC and not one of the cards. It is the one-click path for a Store reviewer and for anyone who wants to see the app work before a 20 GB download, and it runs on the CPU.
- **Already have models?**: on the first run, an offer to add a folder of GGUF files as a model folder.
- **Browse all models**, **Add from Hugging Face…** (4.4) and **Open a GGUF…** (a file anywhere, not copied).
- **Downloads**: progress, speed and time left, with Pause, Resume and Cancel. A finished download offers Use.
- **On this PC**: the library (4.5), each row with Use.
- **Refresh**.

Download starts on the click, with no confirmation. Use goes through the plan dialog (3.5).

**Browse all models** is a dialog with one row per catalog entry: name, quant, size, estimate, fit and Use, Download, the download's progress or Resume. It filters by family and download size; entries below the floor of 4.3, or without the disk space, appear only with "Everything (also models too slow here)" ticked, greyed with the reason. The fit's tooltip has the plan's line and says the speed is for a short context.

The fit is one of five kinds (`FitKind`), from the plan: **VRAM** (every layer and expert on the GPU), **GPU + RAM** (some layers or experts read from RAM), **GPU + RAM + disk** and **RAM + disk** (the plan reads the SSD per token), and **CPU** (no GPU layers, everything from RAM).

A CPU without AVX2 and FMA is not detected at start: the load fails with an `UnsupportedModelException` naming the CPU requirement (`CpuCapabilities`).

### 4.2 Hardware survey and calibration

The survey (`MachineSurvey.Probe`) uses what the planner uses: the first hardware adapter (opened briefly, nothing allocated), `HardwareInfo.Probe` for VRAM and RAM, the cached calibration (`HardwareCalibration.TryLoad`), the SSD rates of the download volume where measured, and the volume's free space (`DriveInfo`).

**Calibration comes before the recommendation.** When no calibration matches this machine, the landing screen measures it first ("Measuring this PC before recommending a model (a few seconds)…") through the host's queue, because it needs the GPU to itself, then recommends again. When calibration has not run or failed, the recommendation still appears from the fitted default cost model, every speed is labelled "rough est.", and **Calibrate this PC** is offered on the landing screen and in Settings.

The disk class of the download volume is not detected: it counts as an SSD (`DiskKind.Unknown`), and the HDD rule of 4.3 applies only when a caller sets the class.

### 4.3 Recommendation

Every catalog entry gets a plan from the real solver with no file and no network: the catalog stores each file's reduced GGUF header (4.4), and `Engine.Plan` builds the inventory from it and runs the solver on this machine (on the CPU when a MoE model is estimated faster there). The plan gives the decode estimate, the fit, and VRAM and RAM use.

The recommendation plans against steadier figures than a load does, so it does not change because a browser is open (`Recommender.Steady`): the adapter's dedicated VRAM as the budget, nothing in use (the planner's margin still applies), and total RAM minus a reserve of the larger of 4 GiB and a quarter of RAM. The plan dialog uses the live figures.

| Pick | Rule |
|---|---|
| **Most capable** | The highest-ranked entry whose counted speed is at least **5 tok/s** (`FloorTokensPerSecond`) |
| **Best experience** | The highest-ranked entry whose counted speed is at least **25 tok/s** (`ComfortTokensPerSecond`) and whose plan reads no disk per token |

- **Rank** is set by hand in the catalog: larger and newer models first, and within a model the default quant before larger ones. Rank encodes quality; the solver supplies speed.
- **Counted speed** is the estimate times 0.8 (`SafetyFactor`).
- An entry must fit the disk: its size plus 2 GiB (`DiskHeadroom`) free on the download volume, unless it is on this PC already. A plan that reads the disk per token is never picked on an HDD.
- Nothing at 25 tok/s: only Most capable, with "No model reaches a comfortable speed on this PC". Nothing at 5 tok/s: the starter model, with its estimate as it is.
- The thresholds are starting points, not measured preferences.

The reason line on a card is the fit in words: "Fits entirely in VRAM", "GPU, experts partly in RAM; no disk reads while writing", "Larger than RAM: reads the SSD while writing", "Runs on the CPU". Prefill speed is not shown: `PlacementPlan` carries decode estimates only.

**Keeping the estimate honest.** When the landing screen was designed, the planner's decode estimate had no attention term and read 40.9 tok/s for Qwen4-35B-A3B Q4_K_M where about 50 was measured (dev machine: RX 6800 16 GB, Ryzen 7 5700X, 32 GB RAM, 2026-12-10). The planner estimates with the context half full and lands within 5% for that model on the dev machine (2026-12-11), but a recommendation can still be wrong on hardware unlike it. So: the thresholds apply to the discounted estimate; the number shown is the plain estimate, always marked "est."; uncalibrated numbers are "rough est."; and the speed is for a short context, which the browser's tooltip says. The app stores the measured decode speed of the last turn per model file (`measuredSpeed` in `settings.json`), not yet shown beside the estimate.

### 4.4 Catalog

`catalog.json`, embedded in `DirectLLM.Models`, lists the models the app offers, one entry per model and quant: id, name, architecture, quant, rank, starter flag, licence, repository, pinned `revision` (a commit), `files` (path, size, SHA-256, reduced header), the mmproj a vision model needs, and `minAppVersion`.

- **`revision` and `sha256`.** A catalog download is verified against a hash that shipped with the app, whichever endpoint or mirror served the bytes.
- **`header`** is the file's GGUF header reduced (string arrays such as the vocabulary emptied, long strings such as the chat template cut, the tensor table with its original offsets kept), gzipped and base64: 10-30 KB per file. `GgufFile.FromHeaders` opens it as a header-only model and `ModelInventory.FromGguf` runs on it as on a file. The catalog does not store a serialized `ModelInventory`: its manifest holds per-layer kernel and arena records that would freeze the planner logic of the build that wrote the catalog. It stores the input, and each build derives the inventory with its own code; a test checks that the inventory and plans from the stored headers equal those from the files.
- **`files`** is a list, so a split GGUF is one entry.
- Entries whose architecture this build does not know, or whose `minAppVersion` is newer than the app, are ignored, so the file is safe to update ahead of the app.
- `dllm dev catalog <sources.json>` writes it: it resolves each source's commit, sizes and hashes with the Hub API and fetches the headers with range requests; `--verify` checks a catalog against the Hub.

**Freshness.** An override file, `%LOCALAPPDATA%\DirectLLM\catalog.json`, wins when it exists and parses (for manual updates and tests); otherwise the embedded catalog is used. A model normally arrives with an app update. A remote refresh from a project URL would need a hosting decision and a line in the privacy statement, so it is not built.

**Add from Hugging Face.** A dialog with one text box that takes what `dllm pull` takes: `owner/repo`, `owner/repo:QUANT`, or a `huggingface.co` or `hf.co` link to a repository or a file. **List files** resolves the revision to a commit and lists the repository's GGUF models with their sizes (split files grouped as one model, because the engine loads them; mmproj and draft files left out). For the chosen one it reads the header separately (a few MiB, as `dllm pull` does, through `RemoteModel.FromChoiceAsync`), checks the architecture and tensor types against this build, refuses an unsupported file with the reason before anything large is downloaded, and shows the plan's estimate and fit. A file the catalog lists downloads as the catalog entry (pinned commit, with its mmproj). Any other is verified against the hash the endpoint reports, which catches corruption but not a dishonest mirror, and is marked "Not from the DirectLLM catalog".

### 4.5 Downloader and model folders

The downloader is library code in `DirectLLM.Models`, used by the app and by `dllm pull`.

| Step | Request | What comes back |
|---|---|---|
| List files | `GET {endpoint}/api/models/{repo}/tree/{revision}?recursive=1` | Entries with `path`, `size` and, for LFS files, `lfs.oid` (the SHA-256) |
| Download | `GET {endpoint}/{repo}/resolve/{revision}/{path}` with `Range: bytes=N-` | A 302 to a CDN URL; the first response carries `X-Repo-Commit`, `X-Linked-Size`, `X-Linked-ETag` and `Accept-Ranges: bytes` |

- **Endpoint**: `https://huggingface.co`, or `HF_ENDPOINT` when set, or the Settings value (a mirror). The app names no particular mirror.
- **Token**: none for public repositories. A token for gated repositories is stored with DPAPI and sent as a bearer header to the endpoint host only: redirects are followed by our code, so the header never reaches the CDN. Requests carry the user agent `DirectLLM/<version>` and nothing else about the user.
- **Revision**: the pinned commit for a catalog entry; for a pasted repository, `main` resolved once to a commit, used for every request of that download, so a push mid-download cannot mix two versions.

**Files on disk.** Downloads land in `<download folder>\<owner>\<repo>\`. Each file is written to `<name>.part` with a sidecar `<name>.part.json` naming the endpoint, repository, commit, path, size and SHA-256; the `.part` length is the resume position, so `dllm pull` can resume what the app started and the reverse.

- **Resume**: `Range: bytes=<length>-`. A `206` that matches the range continues; a `200` (range ignored) or a sidecar that names another file restarts it; a `416` at the end is complete. A `403` or `404` after a redirect is an expired signed URL, and the resolve URL is requested again. Network and server errors retry with backoff (1 s doubling to 60 s, 8 attempts without progress); a transfer silent for 60 s is dropped and retried.
- **Verification**: after the last byte, the whole file is hashed (a resumed download has no hash state for earlier runs). A mismatch deletes the file; only a verified file is renamed and joins the library.
- **Split GGUFs**: one download item with one progress bar; the shards download in order, each verified against its own hash.
- **Disk space**: before the download and before each file, free space must exceed the remaining bytes plus 1 GiB.
- **Progress**: bytes done and total, a speed over 5 s, time left; at most four reports a second.
- **Pause** keeps the `.part` file; **Cancel** deletes it. Paused downloads are not listed after a restart; downloading the same model again resumes its `.part`. Quitting stops downloads; nothing resumes on its own.

**The download folder** defaults to `%USERPROFILE%\DirectLLM\models`:

- Not under `AppData`: in the packaged app, files there are redirected to package-private storage and deleted on uninstall. A 20 GB model should survive a reinstall and be visible to `dllm`.
- Not under Documents: that folder is often synchronised to OneDrive.
- The profile folder is outside the package, and a full-trust app may write wherever the user can.
- Changing the folder does not move files.

**The library** ("On this PC") is the GGUF files in the download folder and the **model folders** (folders of models the user already has, any layout, searched three levels deep; catalog models found there count as installed), plus the files opened with Open a GGUF (`openedModels` in `settings.json`). The download folder and the model folders live in `%USERPROFILE%\DirectLLM\models.json` (`ModelLocations`), plus `DLLM_MODEL_PATH`, so the app and `dllm` see the same models.

### 4.6 Loading on first use

Nothing loads when the app starts, with or without the window. The model in use loads on the first thing that needs it: the first chat message, the first HTTP request that needs a model (6.4), or **Load now** (model menu, plan dialog, tray). **Unload** is in the model menu and the tray. A message that triggers the load shows "Loading …" where the answer will appear; no plan dialog gets in the way, because the plan was shown when the model was chosen.

The load runs on the host's queue. A determinate bar in the status bar follows `EngineOptions.LoadProgress`.

Host states (`HostState`): `NoModel`, `Unloaded` (a model is in use but not in memory), `Calibrating`, `Loading`, `Ready`, `Generating`, `Failed`. The status bar, the input box, the landing screen and the tray bind to it. There is no recovering state: device recovery happens inside the engine, which raises `EngineFaultedException` only when nothing builds.

## 5. Status

The status bar shows, left to right:

| Item | Source | Update |
|---|---|---|
| State and load bar | host state, `InferenceQueue` waiting and busy | on change |
| Placement ("GPU 36/36 layers", "CPU, 8 threads") | the engine's placement and device summary | on load |
| VRAM used of the DXGI budget (a button) | `MemoryStatus.Snapshot` | every second while the window is visible |
| RAM free | `MemoryStatus.Snapshot` | same |
| Speed: live while generating, the last turn's otherwise | the view model; `GenerationStats` at the end | while generating |

`Engine.MemoryStatus` is the call `/health` uses, read without waiting for a running request. The timer stops while the window is hidden, so the tray-only mode does no polling.

The VRAM button opens the memory governor's full report: budget, physically free, our dedicated and shared bytes, demoted bytes, expert-cache pages live and total, the governor's checks and releases, its last action and when. The VRAM item turns amber while something of ours is demoted to system memory.

**Governor events.** When the governor acts, an `InfoBar` above the status bar shows its action in words for 15 s, for example "Another program took video memory. DirectLLM released 2 cache pages (2.0 GiB) and is running slower". The wording comes from the governor's `LastAction` through a small unit-tested formatter.

**Device loss.** The engine recovers by itself; the turn that hit it fails, and its error shows in the transcript (3.3).

## 6. Tray mode and server

### 6.1 Tray icon and menu

The icon is a drawn "D" in four colours: grey (no model), blue (idle), green (loading or generating), red (error). The tooltip has the model and its state, the server status and the last decode speed.

The menu, built by `TrayViewModel`:

```
DirectLLM - Qwen3.5-9B (not loaded)    disabled: model and state, or "No model"
Listening on 127.0.0.1:8080            disabled status line
-----------------------------------
Open DirectLLM                         also a double-click on the icon
Load now                               or Unload
Stop server                            or Start server
Copy endpoint URL
Copy API key                           only when a key is set
-----------------------------------
* Qwen3.5-9B Q4_K_M                    models on this PC, up to 5; * = in use
  Qwen3-0.6B Q8_0
  More models...                       opens the landing screen
-----------------------------------
v Start at sign-in
Quit DirectLLM
```

The menu is flat on purpose: the models are top-level items, because H.NotifyIcon's native popup mode does not clearly support submenus.

### 6.2 Lifecycle

| Event | Result |
|---|---|
| Normal launch | The window opens on the landing screen; the tray icon appears; nothing is loaded; the server listens if it was on last time |
| Launch at sign-in (startup task) or `--tray` | No window. The server listens if it was on. Nothing is loaded |
| First HTTP request that needs the model | The model loads, then the request runs (6.4) |
| Second launch | One process per data folder (`AppInstance.FindOrRegisterForKey`): the second launch hands its activation to the running one, which shows its window, and exits |
| Window closed with the server on or a download running, "keep running in the tray" on | The window hides; the first time, a notification says DirectLLM is still running in the tray |
| Window closed otherwise | The app quits |
| Quit DirectLLM | Removes the tray icon, stops the server, disposes the engine and the services, exits |

Choosing another model in the tray menu makes it the model in use with no plan dialog (there is no window) and loads nothing until the next use or Load now.

### 6.3 Notifications

Windows app notifications through `AppNotificationManager`, which works packaged and unpackaged (not elevated). The app sends four kinds: a download finished, a model loaded, a load failed, the server started; plus the one-time "still running in the tray". None is sent while the window is in the foreground (the window shows the same thing), and the same kind at most once every 10 s. Where toasts are not available (an elevated process, a failed registration, a toast Windows did not show) the tray balloon carries the same text. These cover what happens while the window is hidden; governor, device-loss and port-in-use toasts and toast buttons are not built.

### 6.4 One process, one engine, loaded on demand

```
                 +---------------------- DirectLLM.App.exe ----------------------+
 MainWindow ---> | ChatViewModel --+                                             |
 Tray icon ----> | TrayViewModel --+--> EngineHost                               |
 127.0.0.1:8080->| HostedServer ---+      state (NoModel, Unloaded, ...)         |
 (other apps)    |  (Kestrel)             model in use (a path)                  |
                 |                        Engine (none or one), Session (one)    |
                 |                        job queue (FIFO, bounded)              |
                 +---------------------------------------------------------------+
```

`EngineHost` (Hosting) owns the model choice, the engine, the session and the queue. The chat view model and the HTTP server are two clients of the queue; neither owns the model.

The server listens before any engine exists: `DirectLlmServer` takes an engine source instead of an engine. The source reports the model id and state without loading and returns a `LoadedModel` (engine, session, prompt size limit), loading it if needed. `dllm serve` passes a source that is already loaded. The queue belongs to the host and outlives engines; loading is a job in it, so a load, a calibration and a generation never overlap.

| Endpoint | Model not loaded |
|---|---|
| `GET /health` | Answers at once with `"status": "unloaded"` (or `"loading"`, `"failed"`, `"no_model"`) and null device and memory. Never loads |
| `GET /v1/models` | Answers at once with the id of the model in use. Never loads: clients poll it, and a poll must not fill the VRAM |
| Generation and tokenizer endpoints | Load the model, waiting in the queue, then run |
| Any of the above, no model in use | `503`, code `no_model`, "choose one in DirectLLM" |

The first request waits for the whole load: seconds for a small model, possibly a minute for a 20 GB one from a cold disk. A streaming request gets its response headers at once and the server's keep-alive comments every 10 s while it waits, so SSE clients do not time out. A non-streaming client with a short timeout fails its first call and succeeds on the retry, because the load continues. A failed load answers `503` with code `model_load_failed` and the reason.

Changing the model in use takes effect for the next job; the old model is released by a job of its own, and the server keeps listening throughout. Starting and stopping the server does not touch the engine.

### 6.5 Concurrency

The server runs requests one at a time from a bounded FIFO queue (`InferenceQueue`) and returns 503 with `Retry-After` when more than 16 are waiting. The chat window enqueues its turns in the same queue.

- Order is arrival order. A chat turn behind three HTTP requests waits for them, and says so.
- Whichever client comes first while the model is unloaded triggers the load; everything behind it waits for the same load.
- A chat turn never gets a 503: the app enqueues through a path that ignores the capacity (one extra waiter at most, because the input box allows one pending turn per conversation).
- Stop cancels only the chat's own job. Cancelling the job that triggered a load does not cancel the load.
- KV reuse: with one session, the chat and an HTTP client that alternate each re-prefill after the other. With one user that is rare and cheap for short prompts. Two sessions would keep both prefixes but cost a second KV cache in VRAM for every user, including those who never use the server.

### 6.6 Binding and the API key

- The server binds to `127.0.0.1` only, with the server's Host-header check (localhost, 127.0.0.1, ::1) and CORS off. A page on another origin cannot read responses, and a DNS-rebinding page fails the Host check.
- **API key**: optional, off by default. When set, every endpoint except `/health` requires it as a bearer token. Generate makes 32 random bytes as base64url. It is stored encrypted with DPAPI (current user) in `settings.json`, as is the Hugging Face token.
- Without a key, any process of any user on the machine can use the endpoint, as with `dllm serve`.
- LAN binding is not offered: it would need a firewall rule, a mandatory key and a different threat model.

## 7. Architecture and technology

### 7.1 Packaging: one project, unpackaged for development, MSIX for release

WinUI 3 on the Windows App SDK 2.7.2 (the 2.x line is supported until 2027-04-29). The commands are in [`reference.md`](reference.md#desktop-app) and [`reference.md`](reference.md#msix-package).

| | Development | Release |
|---|---|---|
| Build | `dotnet build` / `dotnet run --project src/DirectLLM.App` | `tools\pack-msix.ps1` (`WindowsPackageType=MSIX`, `GenerateAppxPackageOnBuild=true`) |
| `WindowsPackageType` | `None` (the project default) | `MSIX` |
| Identity | none | from `Package.appxmanifest` |
| Output | a folder with `DirectLLM.App.exe` | one `.msix`, about 105 MB |

- **Why not unpackaged only**: the Store's MSIX path gives free signing, hosting and updates; an unpackaged app is not eligible as an MSIX submission, and an EXE/MSI submission means hosting, signing (a paid certificate) and updating it ourselves.
- **Why not packaged only**: a packaged debug run registers a package on every launch and needs Developer Mode, while the engine tests and `dllm` are unpackaged anyway.

Project settings that matter:

- `<RuntimeIdentifier>win-x64</RuntimeIdentifier>` and `<Platforms>x64</Platforms>` in the project, so no `-p:Platform=x64` is needed and `dotnet build` at the solution root builds the app, XAML compiler included, with no Visual Studio.
- `WindowsAppSDKSelfContained=true` copies the Windows App SDK next to the exe: no runtime installer and no bootstrapper on any machine.
- `SelfContained=true` (.NET) in the package, because a Store user has no .NET 10 runtime; the server's ASP.NET Core framework is carried too.
- `EnableMsixTooling=true`: single-project MSIX, no packaging project.
- The app references the SDK's component packages (`Microsoft.WindowsAppSDK.WinUI`, `.Foundation`, `.Runtime`, `.DWrite`), not the `Microsoft.WindowsAppSDK` metapackage. The metapackage pulls `Microsoft.WindowsAppSDK.ML` and `.AI`, whose own `DirectML.dll` (18.7 MB) would land where the engine's goes; with the components, the output's `DirectML.dll` is the one the engine is tested with.
- `UapAppxPackageBuildMode=StoreUpload` fails under the dotnet CLI (the `WinAppSdkCreateAppStoreContainer` task cannot load `System.Security.Permissions`). The `.msix` is built before that task, and Partner Center accepts a plain `.msix`; the cost is no symbols for Store crash analytics.
- The app must not be started with `dotnet exec`: WinUI resolves its resources relative to the process path.

With the display off (power saving), the compositor does not compose a WinUI window's content, so `PrintWindow`, a screen copy and Windows Graphics Capture all capture an empty white area. `tools/AppShot` and `tools/app-screenshot.ps1` turn the display on before capturing.

### 7.2 Hosting: in-process

| | In-process (chosen) | Server as a child process, GUI over HTTP |
|---|---|---|
| Crash isolation | An engine crash (a driver access violation, an OOM) takes the window with it | The window survives and can restart the child |
| GPU device loss | The engine rebuilds the device in-process; the failed turn shows its error | Same recovery in the child |
| Memory | One process | A second .NET runtime |
| Status and events | Direct: memory status, queue, load progress, plan | Extra HTTP endpoints for plan, load progress, calibration and governor events |
| Model switch | A method call | Restart the child, or a load endpoint |
| Packaging | One exe | Single-project MSIX packs one executable, so a separate packaging project |

In-process wins on everything but crash isolation. That case is softened by saving conversations after every completed message (7.6) and by the logs: a rolling `logs\app.log` and a `logs\crash-*.log` per crash, written by handlers for unhandled and unobserved exceptions on every thread. If hard crashes prove frequent, the host interface (`IEngineHost`) is the seam where an out-of-process host can replace it without touching the view models.

All engine calls run off the UI thread; generation runs on the queue's worker.

### 7.3 Tray icon

H.NotifyIcon 2.4.1 (the core package, MIT) with the native popup menu, behind `Platform.TrayIcon`; it creates the icon without a window, so a tray-only start works. `H.NotifyIcon.WinUI` is not used: it depends on the Windows App SDK 1.6 metapackage, which brings back the second `DirectML.dll` (7.1). Win32 interop (`Shell_NotifyIconW`, a hidden message window, DPI, theme and Explorer-restart handling) would be about 250 lines of our own; the flat menu of 6.1 needs only items, separators, checks and disabled items, which the library provides, and a Win32 implementation can replace it behind the same class.

Windows ties the icon's "always show" setting to the exe path, which changes with each MSIX version, so that choice may not survive updates.

### 7.4 MVVM

CommunityToolkit.Mvvm (`ObservableObject`, `[ObservableProperty]`, `[RelayCommand]`, source-generated). No DI container: `AppServices` builds the host, the server, the stores, `ModelService` and the view models by hand, once per process; the window and the tray are two views of them.

The view models live in `DirectLLM.App.Core`, a `net10.0` library with no WinUI reference. They take an `IUiDispatcher` (`Post(Action)`) instead of `DispatcherQueue`, an `IClock`, and interfaces for dialogs and file pickers, the clipboard, notifications, secrets and startup registration. That is what makes them testable from xunit.

### 7.5 Markdown rendering

| | Labs `MarkdownTextBlock` | WebView2 | Markdig + our renderer (chosen) |
|---|---|---|---|
| Maturity | Prerelease only (0.1.251217, 2025-12), experimental, built against Windows App SDK 1.6 | Stable | Markdig is stable; the renderer is ours |
| Streaming | Setting `Text` re-parses and rebuilds the whole message | Good with incremental DOM updates | Only the last block is rebuilt |
| Cost | A prerelease dependency on an SDK line it was not built for | A browser process tree (100+ MB), the WebView2 runtime, HTML sanitizing, focus and theme bridging | A few hundred lines and their tests |

WebView2 was rejected because it adds a second process tree to an app whose point is to leave memory for the model.

The renderer covers what chat answers use: paragraphs, headings, emphasis and strikethrough, inline code, fenced code, lists, block quotes, links (opened in the browser after confirming the URL), thematic breaks and pipe tables. Raw HTML is shown as text. No images, math or syntax highlighting.

The split that keeps it testable: `MarkdownBlocks.Parse(text)` in App.Core returns plain block records (`MdBlock`: kind, source, inlines, language, code), unit-tested including the streaming case (an unclosed fence is one open code block). The WinUI side (`MarkdownView`) turns records into controls and keeps the controls of a block whose source did not change. The Labs control is MIT and built on the same parser, so it serves as a reference.

### 7.6 Persistence

App data is under `%LOCALAPPDATA%\DirectLLM\` (`AppPaths`; `--data-dir` moves it); models are in the download folder and the model folders (4.5).

```
%LOCALAPPDATA%\DirectLLM\
  settings.json          model in use, opened files, load options (LoadSettings), port, API key (DPAPI),
                         server on, keep in tray, tools, Hugging Face endpoint and token (DPAPI),
                         mmproj per model, measured speed per model
  catalog.json           optional override of the embedded catalog (4.4)
  conversations\<id>.json   one file per conversation
  conversations\images\  attached images, once each, named by hash, pruned when no conversation uses them
  logs\app.log           rolling, 2 MiB, the previous kept as app.1.log
  logs\crash-*.log       one per crash, the last five kept
  calibration\, shaders\ written by the engine

%USERPROFILE%\DirectLLM\
  models.json            download folder and model folders, shared with dllm
  models\<owner>\<repo>\ downloads, with .part files and their .part.json sidecars
```

- **Conversation format**: `{ schema, id, title, titleSet, created, updated, reasoning, messages: [{ role, content, images?, reasoning, toolTurns?, thoughtSeconds, stats, error, model, time }] }`. The app stores what it shows (thinking time, stats, errors); the chat pipeline builds the prompt from it. `toolTurns` keeps an answer's tool steps (assistant calls and tool results) so a reopened conversation continues with them. `ConversationStore` skips files whose `schema` is newer than the build's.
- **Why not SQLite**: a few hundred small documents need no queries; JSON adds no native library and a user can read or back up the files.
- **Writes**: whole files through a temporary file and a rename (`AtomicFile`), after each completed or stopped answer, not token by token.
- **In the package**: a packaged app's writes under `AppData\Local` are redirected to `%LOCALAPPDATA%\Packages\<package>\LocalCache\Local\DirectLLM` and removed on uninstall, which is what Store policy 10.2.7 (clean uninstall) expects. So the packaged app and an unpackaged `dllm` do not share calibration files or settings; they do share `models.json` and the models, which are outside `AppData` for that reason. The package folder is read-only; the engine's shader cache tolerates an unwritable location.

### 7.7 Project layout

```
src/
  DirectLLM/            engine
  DirectLLM.Models/     net10.0, references DirectLLM; no UI, no ASP.NET
                        Catalog, Recommender (survey, picks, fit), HuggingFaceClient, Downloader,
                        ModelReference, RemoteModel, ModelLibrary, ModelLocations, catalog.json
  DirectLLM.Hosting/    net10.0, references DirectLLM and DirectLLM.Models
                        EngineHost, IEngineHost, engine source, LoadedModel, InferenceQueue,
                        LoadSettings, PlanSummary, LoadSummary, AutoCalibration,
                        Chat/ (ChatTurnBuilder, ChatRunner, ThinkParser, ToolCallParser, filters, Tools/)
  DirectLLM.Server/     references Hosting; DirectLlmServer, HostedServer (the app's server)
  DirectLLM.Cli/        dllm, including pull, recommend and dev catalog over DirectLLM.Models
  DirectLLM.App.Core/   net10.0; references Hosting, CommunityToolkit.Mvvm, Markdig
                        ViewModels/, Storage/ (ConversationStore, SettingsStore, AppPaths),
                        Markdown/ (MarkdownBlocks), Services/ (interfaces, ModelService)
  DirectLLM.App/        net10.0-windows10.0.19041.0, WinUI 3; references App.Core and Server
                        App, MainWindow, AppServices, SingleInstance, Views/, Controls/,
                        Platform/ (tray, notifier, dialogs, clipboard, DPAPI, startup, dispatcher),
                        Package.appxmanifest, Assets/
tests/
  DirectLLM.App.Tests/  view models over a fake host, the stores, the smoke launch
```

`DirectLLM.Models` sits below Hosting so that `dllm pull` and `dllm recommend` need neither ASP.NET nor a UI; it uses the engine only for the GGUF reader, `ModelInventory` and the solver. `PlanSummary` and `LoadSummary` give the plan dialog, the status bar and the CLI the same facts and the same "Loaded …" line. Hosting holds the chat pipeline, so the server, the CLI and the app run every chat turn the same way. `DirectLLM.App` is in `DirectLLM.slnx`.

## 8. Microsoft Store

This section records what the package does and what Store policy (Store Policies 7.20) asks of it. The submission itself is not done; its open items are on the [roadmap](roadmap.md).

### 8.1 Package and manifest

A full-trust (medium integrity) packaged desktop app: WinUI 3 apps packaged as MSIX run at medium integrity, not in an AppContainer. `Package.appxmanifest` declares `runFullTrust`, `TargetDeviceFamily Windows.Desktop` with `MinVersion 10.0.19041.0`, and the `windows.startupTask` extension (8.6). The publisher `CN=DirectLLM Development` is a development identity.

- **Identity** (`Name`, `Publisher`, `PublisherDisplayName`) must match exactly what Partner Center assigns to the reserved app name.
- **Version**: the fourth part stays 0 (the Store reserves it). `tools\pack-msix.ps1` writes `VersionPrefix` from `Directory.Build.props` as `a.b.c.0`.
- **Signing**: not needed for the Store, which re-signs packages. The script can sign with a certificate or a self-signed test certificate for local installs.
- **Architecture**: x64 only (the engine needs AVX2). No bundle: single-project MSIX does not produce bundles and one architecture does not need one.
- **Size**: far below the 25 GB limit; models are not in the package.

### 8.2 Capabilities

| Capability | Declared | Why |
|---|---|---|
| `runFullTrust` (restricted) | Yes | A medium-IL app needs it. The tray icon, Kestrel, D3D12 and file access need nothing more |
| `internetClient`, `internetClientServer` | No | They apply only to AppContainer apps; a medium-IL app runs as the user |
| `privateNetworkClientServer` | No | The server binds to loopback only (8.4) |
| `broadFileSystemAccess` (restricted) | No | See 8.5 |

`runFullTrust` needs approval at submission: explained on the Submission options page in Partner Center, in one sentence (a WinUI 3 desktop app that uses Direct3D 12 and hosts a loopback HTTP server); it may add review time and is generally not repeated for updates.

### 8.3 GPU and D3D12

The packaged process is an ordinary medium-integrity Win32 process, so D3D12, DXGI, DirectML, DXC shader compilation, PDH counters, memory-mapped files and unbuffered reads work as in `dllm.exe`. `DirectML.dll`, `dxcompiler.dll` and `dxil.dll` load from the package folder, next to the exe; the shader cache and calibration files land in the redirected `AppData`.

Two policy points for review: `D3DKMTQueryStatistics`, which the memory probe uses for demoted bytes, is an undocumented API guarded by a layout check and the `DLLM_KMT` switch (policy speaks about unsupported APIs only for changing Windows settings, 10.2.8; if certification objects, the Store build turns it off and PDH still shows demotion a second later). Shaders are compiled at run time from sources embedded in the app, which does not change the described functionality (10.2.2).

### 8.4 Tray, server and loopback

- The tray icon is plain `Shell_NotifyIcon` and needs only full trust.
- Kestrel on 127.0.0.1 needs no capability and no loopback exemption: network isolation is an AppContainer mechanism. Checked on 2026-12-11 on the dev machine: an unpackaged `curl` reached `/health` and `/v1/models` of the registered package's server with nothing declared.
- A client that is itself an AppContainer app (a UWP app, a sandboxed extension host) cannot reach any loopback server without its own exemption. That is the client's limit.

### 8.5 Model files

- Models stay outside the package: packages are read-only after install, and a 20 GB model does not belong in one.
- The user picks files and folders with the WinRT pickers initialised with the window handle (`InitializeWithWindow`); the app then opens the path with ordinary .NET file APIs. A full-trust packaged app may read and write outside the package wherever the user has permissions, so reopening a model next week needs no stored permission token.
- `broadFileSystemAccess` is not declared: it widens `Windows.Storage` APIs, which the app does not use for model I/O, is restricted, and is not needed for files the user chose with a picker.
- The download folder and the model folders are the only folders scanned; other models are the files the user opened.

### 8.6 Run at sign-in and updates

**Startup.** `IStartupRegistration` has two implementations (`StartupRegistration`).

- **Packaged**: the manifest's `windows.startupTask` (`DirectLLMStartup`, `Enabled="false"`), enabled through `StartupTask` when the user ticks the box in Settings or the tray. A packaged desktop app's `RequestEnableAsync` shows no consent dialog; the user stays in control through Settings > Apps > Startup and Task Manager, and a task the user disabled there cannot be re-enabled by the app (`DisabledByUser`), so the setting then says where to turn it back on. Starting disabled and enabling only on the user's click satisfies policy 10.2.8 (consent before changing the user's Windows experience).
- A startup activation (`ExtendedActivationKind.StartupTask`) starts the app in the tray with no window, as `--tray` does; the server listens if it was on, and nothing loads, so starting at sign-in costs the process's own memory and no VRAM until something calls the endpoint.
- **Unpackaged** (development): no startup task; the setting is disabled with a note that it works in the installed app. `--tray` simulates the startup launch.

**Updates.** The Store delivers them; the app has no updater and must not have one. Each submission needs a higher `a.b.c` and passes certification again. Windows normally updates a packaged app when it is not running, and a tray app that starts at sign-in almost always is, so updates may arrive late. If that is a problem, the Store-native fix is a `StoreContext` check at start and "Restart to update" in the tray.

### 8.7 Certification and policy notes

| Policy | What it asks | How the app meets it |
|---|---|---|
| 10.1.1 | Metadata describes features and important limitations; the value is clear on first run | The description's first lines: runs language models on this PC, downloads them from Hugging Face (several GB) or opens your own GGUF files, needs an x64 CPU with AVX2, a D3D12 GPU recommended. The landing screen says the same |
| 10.1.2 | Fully functional | The starter model in one click; the certification notes say: start, Download on the starter line, type a message. It runs on the CPU, so a reviewer needs no GPU |
| 10.2.2 | No dynamic code that changes the described functionality | No plugins, no downloaded scripts; a GGUF is data |
| 10.2.4 | Dependencies on other services disclosed at the beginning of the description | The model download and its source are in the first sentences |
| 10.2.7 | Clean uninstall | App data is in the package's redirected storage |
| 10.2.8 | Consent before changing Windows settings | Start at sign-in is off until the user turns it on |
| 10.4.1 | Detect an incompatible device at launch and say what is required | Needs an AVX2/FMA check at start; today the load fails with the CPU reason (4.1) |
| 10.4.2 | Start promptly, stay responsive, shut down gracefully, handle exceptions | No engine call on the UI thread; load and calibration run on the queue; exception handlers on every thread log and keep the window where they can |
| 10.5.1 | A privacy policy for Win32 products | A hosted page: no account, no telemetry; conversations stay in local files; the only outbound requests are model downloads from Hugging Face or the endpoint the user sets (and, with tools on, the pages `fetch_url` reads) |
| 11.11 | An IARC age rating from the questionnaire | Answered for an app whose content comes from a user-chosen model |
| 11.16 | Generative-AI content: disclose it in the metadata and Partner Center, keep it within policy, and give users a way to report inappropriate content to the developer | The listing and the first-run text state that answers are AI-generated; a report path is required before submission |

The app filters no output, so keeping content within policy (11.16) rests on the catalog: general-purpose assistant models from their original publishers, with their licences. The position for the certification notes: the app is a runtime, its catalog lists only such models, any other model is one the user chose to add, and there is a report mechanism. Whether reviewers accept that is not settled by the documentation.

Before each submission: the Windows App Certification Kit on the package, and the packaged smoke test (test strategy, manual checklist).

### 8.8 Downloading models

No policy rule addresses model downloads as such. The ones that touch it:

| Policy | How it applies |
|---|---|
| 10.2.2: no dynamic inclusion of code | A GGUF is weights and metadata parsed by our reader. Nothing in it is executed; the chat template is rendered by our own template code, not a script engine |
| 10.2.3: no offer to install secondary software | A model is content for the app, one file in a folder the user can see, not software installed on the system |
| 10.1.5: with consent, the product may acquire add-ons that enhance it | The closest fit. Every download starts from an explicit click with the size shown; nothing downloads in the background or at first start |
| 10.2.7: clean uninstall | Models stay by design, outside the package; the description and the user guide say where. If a reviewer reads this as unclean, the fallback is a default folder in the package's storage, at the cost of losing models on reinstall |
| 11.11.3: content above the rating needs an opt-in | The catalog holds general-purpose models; Add from Hugging Face reaches any model and marks it "Not from the DirectLLM catalog" |

- **Licences**: each catalog entry carries the model's licence. The catalog links to the publisher's own repository; DirectLLM does not rehost models.
- **Hugging Face**: the public API, anonymously, with a `DirectLLM/<version>` user agent and one connection per download.
- **Mirrors**: the endpoint setting points the app at another host; catalog downloads stay verified by the shipped hash.

## 9. Out of scope

Deliberately not in the app:

- More than one loaded model, or a model per conversation. A conversation records which model wrote each answer; it does not reload it.
- Model search or browsing on Hugging Face, model cards, ratings. The catalog and a pasted repository are the ways in.
- Parallel download connections, bandwidth limits, scheduled downloads, moving the model folder's contents.
- Tools beyond the three built-in ones: no file access, no code execution, no MCP in the app. Agents that need other tools use the server, which passes tools through.
- Documents, RAG, web search as a feature.
- Sampling controls, a system-prompt editor, prompt templates, personas.
- Editing an earlier message, branching, conversation search, export and import, folders or tags.
- Automatic context management (summarising or dropping old turns).
- Syntax highlighting, math, images and raw HTML in markdown.
- LAN serving, TLS, multiple API keys, per-client limits, CORS switches, a request log or dashboard.
- Localisation (the Store listing can still be localised), themes beyond the system light and dark setting.
- An in-app updater, telemetry, crash upload.
- ARM64 and x86 packages.

## 10. Test strategy

In `tests/DirectLLM.App.Tests` (xunit, `net10.0`, no WinUI) and the Models and Server tests.

- **`DirectLLM.Models`** (no GPU, no model, no internet): the downloader against an in-process HTTP server that can ignore ranges, expire redirects, cut connections and serve wrong bytes; the recommender on synthetic `HardwareInfo` and a small test catalog; the catalog's schema; plans from the stored headers equal plans from the files. A gated `Network` test checks every entry's repository, commit, size and hash against the Hub.
- **View models**: a fake `IEngineHost` with scripted states, pieces with delays and failures (context overflow, device lost, cancelled, load failed); a fake model service for the landing screen (progress, pause, failure, both picks equal, uncalibrated); an immediate `IUiDispatcher` and a manual `IClock`, so streaming, batching, "Thought for N s", download speed and notification rate limits are deterministic. Stores run against a temporary directory. These need no GPU and no model.
- **Host** (`Category=Model`): `EngineHost` with the small test models on the CPU: load on demand, unload, change of model, a chat turn, an HTTP request through `TestServer`, FIFO order of the two, one load for both.
- **Smoke launch**: the test starts the built `DirectLLM.App.exe --smoke` with a temporary `--data-dir` and expects exit code 0: the app builds the window, the landing screen, the view models and the tray icon, runs a layout pass, makes no network request, and exits. Binding failures (`DebugSettings.BindingFailed`) and unhandled exceptions set a non-zero exit code, which covers the XAML binding errors view-model tests miss. It skips, with a reason, in a non-interactive session.
- **Not automated**: UI automation of the window and visual checks. Screenshots for documentation come from `tools/app-screenshot.ps1`.
- **Manual checklist per release**: the packaged smoke test (install, start, `/health` from an unpackaged `curl`), start at sign-in, a starter-model download through a mirror endpoint, a paused download resumed after a restart, a model change during an HTTP request, and a governor event forced with `dllm dev hog`.
