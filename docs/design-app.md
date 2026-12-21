# DirectLLM app design

The desktop app, `DirectLLM.App`, is one Windows process whose main job is to run the local server (OpenAI chat and completions, OpenAI Responses, Anthropic Messages) and to connect code agents to it. Its window opens on the **Server** page: start and stop, the model, the endpoint, live status and a request log. The **Agents** page starts an installed code agent against the server with one click, or writes the agent's configuration, reversibly. **Chat** is a secondary page that talks to the same loaded model; **Models** recommends and downloads models. A tray icon keeps the server listening while the window is closed. The release target is the Microsoft Store (MSIX); development uses the dotnet CLI and an unpackaged build.

**State of this document.** The engine hosting, the server, the tray, the chat, the models screen, persistence and packaging are built and described as built (sections 3.2 to 3.6, 4, 5, 6.3 to 6.6, 7, 8.1 to 8.8). The server-centred window and the agent integration (sections 3.1, 3.7 to 3.9, 6.1, 6.2, 6.7, 6.8, 8.9, 11, 12) are the design to build; the work is cut into tasks in section 13. The section numbers of the built parts did not change, so the code comments that cite them stay valid.

Using the app: [`app.md`](app.md). Its arguments, files and packaging commands: [`reference.md`](reference.md#desktop-app) and [`reference.md`](reference.md#msix-package). The engine, the chat pipeline and the module map: [`design.md`](design.md). Work not done yet: [`roadmap.md`](roadmap.md).

## 1. Summary

| Decision | Choice | Main reason |
|---|---|---|
| Product shape | One exe, one process, at most one loaded model. The window and the tray icon are two views of it | One engine needs no IPC and no second copy of the weights |
| Centre of the app | The local server. The window opens on the Server page; chat is one page among four | The engine's users are mostly agents and editors; a chat window is one more client of the same endpoint |
| Agents | A catalog of known agents in the app: detection, a per-launch start with the endpoint injected into that process only, and an optional persistent configuration with preview, backup and revert | Pointing an agent at a local endpoint takes a different file, variable and URL shape for each agent; that is the part users get wrong |
| Touching other programs' files | Only on an explicit click, after a diff preview, with a backup, as one named entry that Revert removes again. Launch never writes to a file the user owns | The user's agent setup must survive DirectLLM, including its uninstall |
| Getting a model | The Models page surveys the PC, recommends up to two models from a shipped catalog with estimated speeds, and downloads from Hugging Face. With no model, the Server page shows the top recommendation | A new user has no GGUF; neither has a Store reviewer |
| Loading | Nothing loads at startup. The first HTTP request or chat message loads the model; Load now does it explicitly; "Load the model when the server starts" is an option, off by default | Starting at sign-in must not occupy VRAM |
| Engine hosting | In-process, the server included (`HostedServer` over `EngineHost`) | Single-project MSIX packs one executable; no HTTP hop for the chat; the dashboard reads the engine directly |
| Binding | 127.0.0.1 only, API key optional | Safe by default; see 6.6 and decision D3 in section 14 |
| Packaging | One project, two modes: unpackaged for `dotnet run`, MSIX for release | The Store needs MSIX; the dev loop needs no package registration |
| Runtime deployment | Windows App SDK self-contained; .NET self-contained in the package | No runtime to install on the dev machine or the user's |
| Chat and server concurrency | One session, one FIFO queue shared by the chat page and HTTP requests | No second KV cache |
| Chat pipeline | Every chat turn (server, CLI, app) goes through Hosting's `ChatTurnBuilder` and `ChatRunner` | One implementation of prompt, reasoning, tool calls and stop strings |
| Tray icon | H.NotifyIcon (core package), native popup menu | Less code than Win32 interop; works packaged and unpackaged |
| MVVM | CommunityToolkit.Mvvm, view models in a plain `net10.0` library | Unit tests without a UI thread |
| Markdown | Markdig plus a block renderer of our own | Streaming needs per-block updates; the Labs control is prerelease-only; WebView2 costs a browser process |
| Load options | The CLI's `LoadSettings`, exposed whole in Settings | One mapping for `dllm` and the app; the defaults are the CLI's |
| Persistence | JSON files under `%LOCALAPPDATA%\DirectLLM` | Small data, no native dependency, removed with the package on uninstall |
| Model files | Outside the package: the download folder (`%USERPROFILE%\DirectLLM\models` by default) and model folders, listed in `%USERPROFILE%\DirectLLM\models.json`, shared with `dllm` | A full-trust app reads and writes wherever the user can; models survive an uninstall; the packaged app's AppData is invisible to `dllm` |
| Model code | `DirectLLM.Models`, a library the CLI uses too (`dllm pull`, `dllm recommend`) | One downloader and one recommender |

## 2. Users and use cases

**The agent user** (the main case) has a code agent installed (Claude Code, Codex, opencode, ...) and wants it to run on a local model: opens the app, clicks Start, opens Agents, clicks **Launch** on the agent's card and picks a project folder. A terminal opens with the agent talking to the local model; nothing in the agent's own configuration changed. Later they turn on Start at sign-in, and the endpoint is there whenever an agent asks for it. They watch the Server page to see what the agent sends, how fast the model answers and why a request failed.

**The developer** wants `http://127.0.0.1:3556/v1` for an editor plugin or a script: copies the endpoint and the key from the Server page or the tray menu, or copies a ready configuration snippet from the Agents page.

**The chatting user** wants to talk to a local model: downloads the recommended model, opens Chat, types, reads a streamed answer, and finds yesterday's conversations the next day. Chat loses no feature in this design; it loses the first screen.

All three are the same person on some days, so the chat page and the server share the loaded model.

## 3. Main window

### 3.1 Layout and navigation

A side pane on the left with four pages and Settings at the bottom (the Agents and Server entries are new; Chat and Models are the built views); the right pane shows the selected page. A status bar runs along the bottom on every page (section 5).

```
+----------------+--------------------------------------------------+
| Server      *  |                                                  |
| Agents         |   the selected page                              |
| Chat           |                                                  |
| Models         |                                                  |
|----------------|                                                  |
| (Chat only:)   |                                                  |
|  New chat      |                                                  |
|  Today         |                                                  |
|   conversation |                                                  |
|   ...          |                                                  |
|----------------|                                                  |
| Settings       |                                                  |
+----------------+--------------------------------------------------+
| state · placement · VRAM · RAM · speed                            |
+-------------------------------------------------------------------+
```

| Page | Content | View and view model |
|---|---|---|
| **Server** (home) | Start and stop, the model, the endpoint and key, live status, the request log (3.8) | `ServerView`, `ServerDashboardViewModel` over `ServerViewModel` |
| **Agents** | Detected agents with Launch and Apply config, snippets for the rest (3.9, section 11) | `AgentsView`, `AgentsViewModel` |
| **Chat** | The chat as built (3.2 to 3.6). The conversation list and New chat show in the side pane under the page list while Chat is selected | `ChatView`, `ChatViewModel`, `SessionsViewModel` |
| **Models** | The landing screen of earlier builds (4.1): survey, recommendation, downloads, library | `LandingView`, `LandingViewModel` |
| **Settings** | 3.7 | `SettingsView`, `SettingsViewModel` |

- The window opens on **Server** on every launch. `ShellViewModel.Page` (`AppPage`: `Server`, `Agents`, `Chat`, `Models`, `Settings`) holds the selection; `--page NAME` selects one at start (screenshots, tests), and the older `--settings`, `--catalog`, `--add-model`, `--send` keep working by selecting their page.
- A small dot beside **Server** in the pane shows the server state on every page: grey off, blue listening, green serving a request, red failed to start.
- The model menu (3.5) is in the header of the Server page and of the Chat page: one control, one view model.
- First run, no model in use: the Server page puts a **Get a model** card where the model card is: the top recommendation with Download (the same item the Models page shows, from `LandingViewModel`), and **More models** leading to the Models page. The Start button works before a model exists; requests then answer 503 `no_model` (6.4).
- The pane keeps the plain buttons and the `ListView` of the current window instead of a `NavigationView`: the conversation list needs its grouping and context menus, and the pane has five fixed entries.

### 3.2 Session list

- Conversations, newest first, grouped under Today, Yesterday and Earlier.
- **New chat** opens an empty conversation; it is written to disk with its first message.
- **Rename** and **Delete** from the context menu; Delete asks first and has no undo.
- **Switch** by clicking, also while another conversation generates: that one keeps going.
- Title: the first line of the first user message, at most 48 characters ("Image" for an image-only message). No model-written titles: that would take a turn on the one engine.

Switching conversations used to cost a re-prefill on the next turn, because one session holds one KV cache; the prefix cache ([design-prefix-cache.md](design-prefix-cache.md)) parks the conversation a turn replaces in RAM and restores it when the next turn continues it.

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
- Sending the first message loads the model in use if needed (4.6). With no model in use the box is disabled and the Models page is where one is chosen.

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

Six groups, then About. Edits apply on **Save** (Cancel reverts); folder changes apply at once. The server's switch, port and key moved to the Server page (3.8), because they are what that page is for.

| Group | Settings |
|---|---|
| Model | Context (`auto`, `max`, N; default auto), VRAM and RAM limits, device, CPU threads, speculative decoding, LoRA adapter and scale, debug keys |
| Models | Download folder, model folders, Hugging Face endpoint (a mirror), access token, Calibrate this PC |
| Chat | Allow tools, web fetch |
| Startup | Start at sign-in (installed app only), keep running in the tray when the window is closed, load the model when the server starts, unload the model after N idle minutes (off by default) |
| Language | Display language: System default (Windows') or one of the UI languages (7.8); saved at once, applies at the next start |
| Agents | Remove all agent configurations (before uninstalling) |
| About | Version, license (BSD-3-Clause), third-party notices, Open logs folder, one privacy sentence: no telemetry; model downloads are the only outbound requests |

The Model group is the CLI's `LoadSettings` (stored as `load` in `settings.json`): the same strings map to `EngineOptions` for `dllm` and the app, so exposing every CLI load option cost nothing and helps bug reports, and a user who never opens Settings gets the CLI's defaults. The values apply at the next load; with a model loaded, Save offers **Reload the model now**.

### 3.8 Server page

The home page. Four cards, top to bottom; the page scrolls, the request log takes the remaining height.

```
+------------------------------------------------------------------+
| (o) Server is running        [ Stop ]        Qwen4-35B-A3B  v    |
|     http://127.0.0.1:3556/v1  [Copy]                             |
+------------------------------------------------------------------+
| Model   Qwen4-35B-A3B Q4_K_M · Ready · GPU 36/36 layers · ctx 65536
|         [Unload]  [Change...]      tools: yes  images: yes        |
+------------------------------------------------------------------+
| Connect   OpenAI base URL     http://127.0.0.1:3556/v1    [Copy] |
|           Anthropic base URL  http://127.0.0.1:3556       [Copy] |
|           Model id            directllm                   [Copy] |
|           API key             none   [Generate] [Copy] [Clear]   |
|           Port  [3556]        [Open Agents ->]                   |
+------------------------------------------------------------------+
| Now    1 running · 0 waiting · 48.2 tok/s decode · 410 prefill   |
|        VRAM 13.1 / 15.2 GiB · RAM free 9.8 GiB                   |
|        Since start: 212 requests · 1.9 M prompt · 86 K output    |
+------------------------------------------------------------------+
| Requests                                        [Clear] [Copy]   |
| 14:02:11  Claude Code  /v1/messages   200  18.4K (17.9K cached)  |
|           -> 412 tok · 47 tok/s · 9.8 s · tool_use               |
| 14:01:58  Claude Code  /v1/messages   400  context_length_exceeded
| ...                                                              |
+------------------------------------------------------------------+
```

**Server card.** One large switch with the state in words: "Server is off", "Starting…", "Server is running", or the failure ("Port 3556 is in use") with **Change port** beside it. Start and Stop are `ServerViewModel.StartAsync` and `StopAsync` as built; the choice is remembered (`serverOn`), so the server is back after a restart or a sign-in start. Stopping while requests run asks first ("2 requests are running. Stop anyway?"); stopping cancels them (as `HostedServer.StopCoreAsync` does).

**Model card.** The model in use with its state, the placement line and the context from `LoadSummary` once loaded, Load now or Unload, and Change… (the model menu of 3.5, then the plan dialog). Two capability badges, read from the GGUF without loading (`tools`: the chat template takes tool definitions; `images`: an mmproj is known for the model), because agents need the first. While loading, the bar and the load's last line show here as well as in the status bar.

A line under the card appears when the loaded or planned context is below 32,768 tokens: "Code agents need a larger context (32K or more). **Use 64K**" sets `load.context` to `65536` and offers the reload, after showing the plan's new speed estimate (the plan dialog with the changed context). The threshold and the suggestion are constants of `AgentCatalog` (11.1).

**Connect card.** The two base URLs differ on purpose: OpenAI clients want the `/v1` suffix, Anthropic clients (Claude Code) want none; showing both removes the most common mistake. The model id shown is the stable alias `directllm` (11.3) with the real id (`/v1/models`) in its tooltip. The API key row is the built one (Generate, Copy, Clear; DPAPI). The port box applies on Enter by restarting a running server; when persistent agent configurations exist for the old port, the dialog says which and offers to update them (11.5).

**Now card.** Bound to `ServerDashboardViewModel`, refreshed once a second while the page is visible, from the request observer (6.7) and `IEngineHost.ReadMemory()`: running and waiting requests, the decode and prefill speed of the running request (the last one when idle), VRAM and RAM as in the status bar, and totals since the server started. A chat turn counts as a request from "Chat".

**Request log.** The last 200 finished requests and the running ones, newest first, from the observer (6.7): time, client (the agent the `User-Agent` maps to, else the header's first token), endpoint, HTTP status, prompt tokens with the part read from the KV cache, output tokens, decode speed, duration, and the finish reason or the error code. A failed row expands to the error message. The log holds metadata only: no prompt, no answer, no header values. It lives in memory and is gone with the process; `logs\app.log` keeps the one line per request it has today. Copy puts the visible rows on the clipboard as tab-separated text for bug reports.

Error states of the page:

| State | What shows |
|---|---|
| Port in use | The server card turns to the error with the port box and **Try another port** (picks a free one near it) |
| No model in use | The Get a model card (3.1); the server can still run |
| The model file is gone | The model card says "File not found" with Change… |
| Load failed | The model card shows the reason (`LoadError`) and **Try again**; requests keep answering 503 `model_load_failed` and retry the load |
| Device lost | The failed request's row carries `device_lost`; the engine recovers by itself (section 5) |
| Queue full | Rows with 503 and "queue full"; the Now card shows 16 waiting |
| Memory pressure | The governor's `InfoBar` (section 5) appears on this page as on the others |

### 3.9 Agents page

One card per agent of the catalog (section 11), installed ones first. Above the cards, one strip repeats what an agent needs from the server: running or not, the model, its context, and whether the model takes tools; each missing item is a warning with its fix (Start, Use 64K, Change model…).

```
+------------------------------------------------------------------+
| Server running · Qwen4-35B-A3B · ctx 65536 · tools: yes          |
+------------------------------------------------------------------+
| Claude Code            2.1.346 · installed                       |
| Anthropic Messages API                                           |
| [ Launch v ]   [ Apply config... ]   [ Snippet ]                 |
|   Launch in:  C:\src\myproject   (recent folders, Browse...)     |
+------------------------------------------------------------------+
| Codex                  0.174.0 · installed · config applied      |
| OpenAI Responses API                                             |
| [ Launch v ]   [ Revert config ]     [ Snippet ]                 |
+------------------------------------------------------------------+
| Crush                  not installed                             |
| OpenAI Chat Completions API                                      |
| [ Snippet ]   [ How to install ]                                 |
+------------------------------------------------------------------+
```

- **Launch** starts the agent in a new terminal window, in a folder, with the endpoint, the key and the model injected into that process only (11.2). The button's menu lists the last ten folders and **Browse…**; a plain click uses the last folder, and asks the first time. When the server is off, Launch starts it first. Launch changes no file the user owns; what it will run is under the card's **Details** (the command line and the variables, the key masked).
- **Apply config…** writes the agent's persistent configuration so the agent reaches DirectLLM when started from anywhere (11.4). It opens a preview dialog: the file's path, a diff of before and after, where the backup goes, and what Revert will do. **Revert config** removes the entry again. The card says "config applied", or "config out of date" with **Update** when the port, the key or the context changed since.
- **Snippet** shows the same configuration as text to copy, with the path of the file it belongs in; it is the only action for agents that are not installed and for those whose configuration the app cannot write safely (11.6).
- A card shows a compatibility note where one applies, from the catalog: "Needs a model with tools", "Unofficial: the vendor does not support other models", "Its background requests share the one model; expect a pause when they overlap" (12).
- **Rescan** runs detection again; detection also runs when the page opens, off the UI thread, and never blocks the page (cards fill in as results arrive).

Error states: the executable disappeared between detection and Launch (the card returns to "not installed"); the terminal could not start (the error with the command line to copy); the configuration file does not parse or changed on disk while the preview was open (nothing is written; Snippet is offered); a Revert whose entry the user has since edited (the diff shows what will be removed and asks).

## 4. Models page, models and loading

### 4.1 Models page (the landing screen)

The Models page is the landing screen of earlier builds, and the code keeps that name (`LandingView`, `LandingViewModel`). It shows:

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

The icon is the app icon's bottle as a one-colour glyph (`assets/app-icon`), black on a light taskbar and white on a dark one, with four states drawn in the glyph itself rather than in colour: a solid bottle with the star cut out (the server listens with a model), an empty bottle (the server is off, or there is no model), an empty bottle with a small star (loading or generating), and an empty bottle with an exclamation mark (an error). The tooltip has the model and its state, the server status and the last decode speed.

`Platform.TrayIcon` loads `Assets\tray-light*.ico` or `tray-dark*.ico` with `LoadImage` at the small-icon size (`SM_CXSMICON`: 16 px at 100%, 20 at 125%, 24 at 150%; each .ico has the pixel-fitted drawings for those sizes). The taskbar follows the system theme, not the app's, so the choice comes from `SystemUsesLightTheme` under `HKCU\Software\Microsoft\Windows\CurrentVersion\Themes\Personalize`, read again when a `WM_SETTINGCHANGE` names `ImmersiveColorSet` (a hidden top-level window on the UI thread receives the broadcast). `TrayGlyph` in App.Core maps the state and the theme to the file name.

The menu, built by `TrayViewModel`:

```
DirectLLM - Qwen3.5-9B (not loaded)    disabled: model and state, or "No model"
Listening on 127.0.0.1:3556            disabled status line
-----------------------------------
Open DirectLLM                         also a double-click on the icon; opens the Server page
Stop server                            or Start server
Load now                               or Unload
Copy endpoint URL
Copy API key                           only when a key is set
-----------------------------------
Launch Claude Code                     installed agents launched before, up to 3, in their last folder
Launch Codex
-----------------------------------
* Qwen3.5-9B Q4_K_M                    models on this PC, up to 5; * = in use
  Qwen3-0.6B Q8_0
  More models...                       opens the Models page
-----------------------------------
v Start at sign-in
Quit DirectLLM
```

The menu is flat on purpose: H.NotifyIcon's native popup mode does not clearly support submenus. An agent appears in it only after its first Launch from the window, so the folder is known and the tray never opens a picker.

### 6.2 Lifecycle

| Event | Result |
|---|---|
| Normal launch | The window opens on the Server page; the tray icon appears; nothing is loaded; the server listens if it was on last time |
| First launch ever | The same, with the server off and the Get a model card. The server starts on the user's first click on Start (or on Launch), and is remembered from then on (decision D4) |
| Launch at sign-in (startup task) or `--tray` | No window. The server listens if it was on. Nothing is loaded, unless "load the model when the server starts" is on |
| Server start with "load the model when the server starts" | The load is enqueued as Load now does; a failure shows as a failed load, and the server keeps listening |
| First HTTP request that needs the model | The model loads, then the request runs (6.4) |
| N idle minutes with "unload after N idle minutes" on | The model is unloaded through the queue (no request running or waiting, no chat turn, no download using the host); the next request loads it again. Agents then pay the load and a full prefill, which is why it is off by default |
| Second launch | One process per data folder (`AppInstance.FindOrRegisterForKey`): the second launch hands its activation to the running one, which shows its window, and exits |
| Window closed with the server on or a download running, "keep running in the tray" on | The window hides; the first time, a notification says DirectLLM is still running in the tray |
| Window closed otherwise | The app quits |
| Quit DirectLLM | With requests running, asks first. Removes the tray icon, stops the server, disposes the engine and the services, exits. Agents the app launched are separate processes and keep running; their next request fails to connect |
| Launch of an agent | The server starts if it is off. The app keeps no handle on the agent: it is the user's terminal |

Choosing another model in the tray menu makes it the model in use with no plan dialog (there is no window) and loads nothing until the next use or Load now. A model change while an agent session is open is allowed: the agent's next request runs on the new model, because the server does not match the request's model name (11.3).

### 6.3 Notifications

Windows app notifications through `AppNotificationManager`, which works packaged and unpackaged (not elevated). The app sends four kinds: a download finished, a model loaded, a load failed, the server started; plus the one-time "still running in the tray". None is sent while the window is in the foreground (the window shows the same thing), and the same kind at most once every 10 s. Where toasts are not available (an elevated process, a failed registration, a toast Windows did not show) the tray balloon carries the same text. These cover what happens while the window is hidden; governor, device-loss and port-in-use toasts and toast buttons are not built.

### 6.4 One process, one engine, loaded on demand

```
                 +---------------------- DirectLLM.App.exe ----------------------+
 MainWindow ---> | ChatViewModel --+                                             |
 Tray icon ----> | TrayViewModel --+--> EngineHost                               |
 127.0.0.1:3556->| HostedServer ---+      state (NoModel, Unloaded, ...)         |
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

The loopback rule decides what the Agents page can serve: an agent inside WSL 2 reaches a Windows loopback server only with WSL's mirrored networking mode, and an agent on another PC not at all. Both would need the non-loopback bind this section rules out; it is decision D3 (section 14), and until it is taken the Agents page lists Windows agents only.

### 6.7 Request observer

The dashboard and the request log need more than the one log line per request the server writes today, and `HostState.Generating` does not show HTTP requests. The server gets one hook:

```csharp
// DirectLLM.Server
public interface IRequestObserver
{
    void Started(RequestStart start);      // id, time, path, user agent, streaming
    void Progress(long id, RequestPhase phase, int promptTokens, int cachedTokens, int outputTokens);
                                           // Queued, Loading, Prefill, Decode; at most 4 calls a second per request
    void Finished(RequestRecord record);   // id, status, error code and message, finish reason, GenerationStats, duration
}
public sealed record DirectLlmServerOptions { ...; public IRequestObserver? Observer { get; init; } }
```

- The server calls it from the request pipeline for every endpoint except `/health` and `/v1/models` (pollers would fill the log). `Finished` is raised exactly once per `Started`, on every path: success, `ApiException`, cancellation by the client, device loss, a failed load, a server stop.
- The records carry no request or response text and no header value except the `User-Agent`.
- `HostedServer.StartAsync` takes the observer and passes it on; `dllm serve` passes none.
- `RequestLog` (App.Core) implements it: a ring of 200 records, the running requests, counters since the server started, and a `Changed` event throttled to four a second. `EngineHost.ChatAsync` reports the chat's turns to the same log through a second small interface on the host (`IEngineHost.Activity`), so the Now card and the log show the chat as a client.
- `ServerDashboardViewModel` reads `RequestLog` and `IEngineHost.ReadMemory()` on the window's one-second timer, which stops while the window is hidden (section 5).

### 6.8 Chat and agents on one engine

Nothing changes in how the two share the model: one `EngineHost`, one session, one FIFO queue (6.4, 6.5). What the server-centred app adds is that an agent session is now the normal case, so the cost of sharing is stated where the user meets it:

- **The KV prefix.** An agent's prompt is 10,000 to 25,000 tokens of system text and tool definitions before the first user word, reused from the KV cache on every later request of that session. A chat turn in between replaces the session's prefix; the prefix cache parks it in RAM and the agent's next request restores it in a fraction of a second instead of reading its whole prompt again (12, S6). The Chat page used to warn while an agent was active ("Chatting here makes its next request slower"); with the prefix cache the warning was removed, with its five-minute tracking.
- **Background requests of the agent itself** (titles, the auto-mode classifier, summaries on a "small" model) hit the same single session and have the same effect, and the prefix cache handles them the same way; the Claude Code launch no longer turns them off, while opencode's title stays off for its unbounded thinking (11.2, 12).
- **Order.** FIFO stays. A chat turn behind an agent request waits and says so (3.4), and the other way round.
- **Tools.** The chat's three built-in tools stay in the chat. Agents bring their own tools through the API; the app runs none for them.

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
                         server on, keep in tray, load at server start, idle unload, tools,
                         Hugging Face endpoint and token (DPAPI), mmproj per model, measured speed per model,
                         recent agent folders
  agents\applied.json    the agent configurations the app wrote (11.5)
  agents\backups\        the files as they were before each write, five per file
  agents\                app-owned files a launch passes to an agent (11.2)
  catalog.json           optional override of the embedded catalog (4.4)
  conversations\<id>.json   one file per conversation
  conversations\images\  attached images, once each, named by hash, pruned when no conversation uses them
  logs\app.log           rolling, 2 MiB, the previous kept as app.1.log
  logs\crash-*.log       one per crash, the last five kept
  calibration\, shaders\, hot-experts\, prefix-cache\   the engine's caches (CachePaths)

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
                        Markdown/ (MarkdownBlocks), Services/ (interfaces, ModelService, RequestLog),
                        Agents/ (AgentCatalog, AgentDetector, LaunchPlan, AgentEndpoint),
                        Agents/Config/ (ConfigPatch, JsoncEditor, MarkedBlock, AppliedConfigStore),
                        Localization/ (Loc, ReswStrings, AppLanguages)
  DirectLLM.App/        net10.0-windows10.0.19041.0, WinUI 3; references App.Core and Server
                        App, MainWindow, AppServices, SingleInstance, Views/, Controls/,
                        Platform/ (tray, notifier, dialogs, clipboard, DPAPI, startup, dispatcher,
                        terminal launcher, agent environment),
                        Strings/<language>/Resources.resw, Package.appxmanifest, Assets/
tests/
  DirectLLM.App.Tests/  view models over a fake host, the stores, the agents (detection, launch plans,
                        config golden files), the smoke launch
```

`DirectLLM.Models` sits below Hosting so that `dllm pull` and `dllm recommend` need neither ASP.NET nor a UI; it uses the engine only for the GGUF reader, `ModelInventory` and the solver. `PlanSummary` and `LoadSummary` give the plan dialog, the status bar and the CLI the same facts and the same "Loaded …" line. Hosting holds the chat pipeline, so the server, the CLI and the app run every chat turn the same way. `DirectLLM.App` is in `DirectLLM.slnx`.

### 7.8 Localization

The UI is in English (the source), Simplified Chinese (`zh-Hans`), Traditional Chinese (`zh-Hant`, Taiwan usage) and Japanese (`ja`). The strings are in `src/DirectLLM.App/Strings/<language>/Resources.resw`, the Windows App SDK's resource format: the build compiles them into `resources.pri`, XAML elements take theirs through `x:Uid` (`Server_StartButton.Content`, `X.[using:Microsoft.UI.Xaml.Automation]AutomationProperties.Name`), and code asks `Loc.Get("Key")` or `Loc.Format("Key", args)` (composite format, `{0}`).

`Loc` lives in App.Core, which has no WinUI: it reads an `IStringProvider`. The app sets it at start to one over the Windows App SDK's `ResourceLoader`, so code and `x:Uid` read the same `resources.pri` in the same language. App.Core embeds the English `.resw`, its default provider, and the fallback for a key a provider lacks: view models show English in tests, and the tests assert English text. One set of files for both sides keeps one key namespace and lets one test check every language; a `.resx` per assembly would have split the strings across two formats and two lookups.

The language is the Windows display language (MRT matches `zh-CN` to `zh-Hans`, `zh-TW` to `zh-Hant`, anything without strings to English) unless Settings > Language (`language` in `settings.json`) or `--lang` names one. The app applies it once, before the first window: `ApplicationLanguages.PrimaryLanguageOverride` for MRT and `CultureInfo.CurrentUICulture`; a change applies at the next start, as the setting says. Numbers and dates keep the regional format. Product names, model ids, commands, paths, API paths, environment variables and protocol names stay as they are in every language; messages from the engine (an exception's text inside an app sentence) stay English. Logs and what the app writes into agents' configuration files are not localized. The MSIX manifest's description is `ms-resource:AppDescription` and its languages `x-generate` (one per `Strings` folder).

`LocalizationTests` checks that every language has exactly English's keys, none empty, with the same placeholders, that every key the code (`Loc.Get`/`Loc.Format` literals) and the manifest use exists, that every `x:Uid` has keys, and that no key is unused.
## 8. Microsoft Store

This section records what the package does and what Store policy (Store Policies 7.20) asks of it. The submission itself is not done; its open items are on the [roadmap](roadmap.md).

### 8.1 Package and manifest

A full-trust (medium integrity) packaged desktop app: WinUI 3 apps packaged as MSIX run at medium integrity, not in an AppContainer. `Package.appxmanifest` declares `runFullTrust`, `TargetDeviceFamily Windows.Desktop` with `MinVersion 10.0.19041.0`, and the `windows.startupTask` extension (8.6). The identity (`63575stdlib.DirectLLM`, publisher `CN=818DF042-6AA0-4023-9048-18A87D80B6D3`) is the one Partner Center assigned to Store ID `9NBG99WDNF59`. The logos are the app icon rendered by `assets/app-icon/render.ps1` and committed in `src/DirectLLM.App/Assets` (the build does not run the renderer): the manifest names `Square44x44Logo.png` and the others without qualifiers, and the resource index resolves them to the `scale-` files and to `Square44x44Logo.targetsize-N` (with its `altform-unplated` and `altform-lightunplated` copies) for the taskbar, Start and Explorer. The unpackaged build embeds `DirectLLM.ico` in the exe (`ApplicationIcon`, which notifications use as well) and sets it on the window (`AppWindow.SetIcon`).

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

### 8.9 Launching agents and writing their configuration

- **Policy.** Launching a program the user installed, on a click, is ordinary for a full-trust app. Writing another program's configuration is covered by the consent rule (10.2.8): it happens only from the preview dialog's confirm button, never at install, start or update, and Revert undoes it. The app installs no agent and offers no installer (10.2.3: no secondary software); "How to install" opens the vendor's page in the browser.
- **Package context of a launched agent.** A process started by a packaged app inherits the package context, and its writes under `AppData` are redirected to the package's storage (7.6). An agent that keeps state there (opencode and Crush under `%LOCALAPPDATA%`) would then run on a private copy of its state. The packaged app therefore starts agents outside the package context: `CreateProcess` with `PROC_THREAD_ATTRIBUTE_DESKTOP_APP_POLICY` and `PROCESS_CREATION_DESKTOP_APP_BREAKAWAY_ENABLE_PROCESS_TREE`. To verify in the packaged smoke test: the launched agent sees the user's real `%LOCALAPPDATA%`.
- **Configuration files under `AppData`.** For the same reason the packaged app cannot edit a file under `%APPDATA%` or `%LOCALAPPDATA%` in place (Zed's `settings.json`, VS Code's user settings): its write lands in the package's copy. Files under `%USERPROFILE%` outside `AppData` are not redirected, and every agent with Launch keeps its configuration there (11.4). For the `AppData` ones the packaged app offers Snippet only, unless a helper started outside the package context (the app's own exe with `--apply-config <job>`) proves reliable; the unpackaged build writes them directly.
- **Privacy statement.** One more sentence: the app reads the configuration files of the listed agents to detect them and writes them only when asked.

## 9. Out of scope

Deliberately not in the app:

- More than one loaded model, or a model per conversation or per agent. A conversation records which model wrote each answer; it does not reload it.
- An agent of our own: no file access, no code execution, no MCP in the app. The app starts and configures other people's agents; the chat keeps its three built-in tools.
- Installing, updating or removing agents; managing their sign-ins; running them inside the window (no embedded terminal); tracking or stopping a launched agent.
- Changing an agent's default model or provider. Apply config adds an entry named `directllm` beside what the user has; the user selects it in the agent, or uses Launch.
- Storing request or response bodies in the request log, exporting it, or keeping it across restarts.
- Model search or browsing on Hugging Face, model cards, ratings. The catalog and a pasted repository are the ways in.
- Parallel download connections, bandwidth limits, scheduled downloads, moving the model folder's contents.
- Documents, RAG, web search as a feature.
- Sampling controls, a system-prompt editor, prompt templates, personas.
- Editing an earlier message, branching, conversation search, export and import, folders or tags.
- Automatic context management (summarising or dropping old turns).
- Syntax highlighting, math, images and raw HTML in markdown.
- LAN serving (decision D3), TLS, multiple API keys, per-client limits, CORS switches.
- Localisation (the Store listing can still be localised), themes beyond the system light and dark setting.
- An in-app updater, telemetry, crash upload.
- ARM64 and x86 packages.

## 10. Test strategy

In `tests/DirectLLM.App.Tests` (xunit, `net10.0`, no WinUI) and the Models and Server tests. Nothing in the automated tests starts a real agent or touches a real agent's configuration: every agent test runs against a temporary directory standing in for the user profile.

- **`DirectLLM.Models`** (no GPU, no model, no internet): the downloader against an in-process HTTP server that can ignore ranges, expire redirects, cut connections and serve wrong bytes; the recommender on synthetic `HardwareInfo` and a small test catalog; the catalog's schema; plans from the stored headers equal plans from the files. A gated `Network` test checks every entry's repository, commit, size and hash against the Hub.
- **View models**: a fake `IEngineHost` with scripted states, pieces with delays and failures; a fake model service; an immediate `IUiDispatcher` and a manual `IClock`. Stores run against a temporary directory. New: `ShellViewModel` page selection and `--page`; `ServerDashboardViewModel` over a scripted `RequestLog` (counters, the running row, throttling with the manual clock, the context warning and its fix); `AgentsViewModel` over a fake detector, launcher and config store (states of a card, Launch starting the server first, out-of-date after a port change).
- **Agents** (`AgentsTests`, no process started, no real profile):
  - *Detection*: `AgentDetector` over a fake `IAgentEnvironment` (files, PATH, registry values, the output of `--version`): each agent found by each of its probes, not found, a `--version` that hangs (timeout) or prints garbage.
  - *Launch plans*: for each agent, `BuildLaunch(endpoint)` equals a checked-in table of executable, arguments and variables, with and without an API key, for two context sizes. The key never appears in the arguments.
  - *Config patches*: golden files per agent under `tests/DirectLLM.App.Tests/AgentConfigs/<agent>/`: `before.*`, `after.*`, plus `empty`, `missing file`, `with comments`, `already applied (other port)`, `entry edited by the user`. Each case asserts apply(before) = after byte for byte outside the entry, revert(apply(before)) = before byte for byte, apply twice = apply once, and a file that does not parse is refused untouched.
  - *Backups*: the backup exists before the write, the manifest names it, a write that fails midway leaves the original (`AtomicFile`), Restore puts the backup's bytes back.
- **Server** (`tests/DirectLLM.Server.Tests`): the observer contract of 6.7 (one `Finished` per `Started` on every path, with `TestServer` and the fake engine); and **agent fixtures**: request bodies recorded from each real agent in phase 0 (13), sanitised, replayed against the fake engine, asserting 200 and a well-formed stream. Each compatibility fix of section 12 lands with its fixture.
- **Host** (`Category=Model`): as built, plus the load at server start and the idle unload with a manual clock.
- **Smoke launch**: `DirectLLM.App.exe --smoke` builds every page in turn (Server, Agents with detection faked off, Chat, Models, Settings), runs a layout pass on each and exits 0; binding failures and unhandled exceptions set a non-zero exit code. In a smoke run the agent detector returns a fixed list and the launcher is a no-op, so the test neither reads the profile nor starts anything.
- **Screenshots** (`tools/app-screenshot.ps1`, not assertions): `-AppArgs '--page','server'` and `'--page','agents'` with `--demo-agents` (a fixed detector result, so the picture does not depend on the machine) produce `docs/images/app-server.png` and `app-agents.png`; the existing chat, landing, catalog and settings shots are retaken through `--page`. A reviewer of a UI task looks at these pictures; they are the only visual check.
- **Manual checklist per release**, added to the built one: on a machine with the agents installed, Launch each tier-1 agent from the unpackaged and the packaged app and complete one tool-using task ("create hello.txt in this folder"); Apply and Revert each writable configuration and diff the file against its original; Launch with a key set and with none; a port change followed by Update; quit the app under a running agent.

## 11. Agent integration

### 11.1 The catalog

`AgentCatalog` (App.Core, `Agents/`) is a fixed list of `AgentDefinition` records in code: id, name, the API it uses, its detection probes, whether it needs tool calling, its minimum useful context, its `User-Agent` prefix for the request log, how to build its launch, its configuration patch or snippet, its notes and its documentation link. Adding an agent is adding a record and its golden files. The catalog is code, not a downloaded file: a remote list that says which programs to start and which files to write would be a way to run code on every user's PC.

Three constants live beside it: the context below which the pages warn (32,768), the context the fix suggests (65,536), and the output limit written into configurations (8,192, or a quarter of the context when that is smaller).

Each fact below was taken from the agent's own documentation or source in December 2026; "to verify" marks what the documentation did not settle and phase 0 (section 13) must try on a real install. Agent tools change monthly; the phase 0 fixtures are what keeps this table honest.

| Agent | Detection | Launch | Persistent configuration | API |
|---|---|---|---|---|
| **Claude Code** | `claude.exe` on PATH or in `%USERPROFILE%\.local\bin`; `claude --version` | Variables only (11.2) | Snippet (the `env` block of `%USERPROFILE%\.claude\settings.json` redirects every Claude Code session; decision D2) | Anthropic Messages |
| **Codex** | `codex.exe` on PATH, in `%LOCALAPPDATA%\Programs\OpenAI\Codex\bin` or WinGet's Links folder | `codex --profile directllm` over an app-owned profile file | The same profile file, `%USERPROFILE%\.codex\directllm.config.toml` (owned file) | OpenAI Responses (the only wire API Codex has since it dropped `wire_api = "chat"`) |
| **opencode** | `opencode` on PATH; the major version decides the schema | `OPENCODE_CONFIG_CONTENT` with `--standalone` (phase 0: 2.4.3 takes the v1 `provider` schema in it; without `--standalone` v2 talks to its background service, which does not see our variables) | A `directllm` provider in `%USERPROFILE%\.config\opencode\opencode.json(c)` (`provider` in v1, `providers` in v2) | OpenAI Chat Completions |
| **Crush** | `crush` on PATH | `CRUSH_GLOBAL_CONFIG` and `CRUSH_GLOBAL_DATA` pointing at app-owned folders with a `crush.json`, plus `-m directllm/directllm` (phase 0, 0.105) | A marked block in `%USERPROFILE%\.config\crush\crushrc`, or `providers.directllm` in the older `crush.json` when that is the file in use | OpenAI Chat Completions |
| **Grok Build** | `grok` on PATH, in `GROK_BIN_DIR` or `%USERPROFILE%\.grok\bin`, or npm's folder | `GROK_MODELS_BASE_URL`, `GROK_DEFAULT_MODEL`, `XAI_API_KEY`, plus `--model directllm` | A `[model.directllm]` table between DirectLLM's markers in `config.toml` of `GROK_HOME` or `%USERPROFILE%\.grok` | OpenAI Chat Completions |
| **Continue** | `cn` on PATH; the extension folder `continue.continue-*` under `%USERPROFILE%\.vscode\extensions` | `cn --config <app-owned yaml>` | Snippet for `%USERPROFILE%\.continue\config.yaml` (a merge into a YAML list is not safely reversible) | OpenAI Chat Completions |
| **Zed** | Its uninstall registry entry or `%LOCALAPPDATA%\Programs\Zed` | None (no per-launch provider) | `language_models.openai_compatible.directllm` in `%APPDATA%\Zed\settings.json` (unpackaged app; Snippet in the packaged one, 8.9); the key through `DIRECTLLM_API_KEY` or Zed's own key store | OpenAI Chat Completions |
| **Kilo Code** | Its extension folder; `%USERPROFILE%\.config\kilo` | None | `provider.directllm` in `%USERPROFILE%\.config\kilo\kilo.jsonc` (to verify) | OpenAI Chat Completions |
| **Cline** | The extension folder `saoudrizwan.claude-dev-*`; `cline` on PATH | To verify: `CLINE_DIR=<app-owned>` and `cline auth -b …` | Snippet: the fields of its OpenAI Compatible provider (its file's schema is undocumented) | OpenAI Chat Completions |
| **Claude Code for VS Code** | The extension folder `anthropic.claude-code-*` | None | Snippet: `claudeCode.environmentVariables` for VS Code's settings | Anthropic Messages |
| **GitHub Copilot Chat** | VS Code itself | None | Snippet for `chatLanguageModels.json` (Custom Endpoint; the key sits in VS Code's secret storage) | Chat Completions, Responses or Messages |
| Gemini CLI | - | Listed as **not supported**: it speaks only the Gemini API | | |
| Cursor (desktop) | - | Listed as **not supported**: its requests go through the vendor's servers, which cannot reach 127.0.0.1 | | |
| Roo Code | - | Listed as **discontinued** (archived 2026-05); its fork Zoo Code gets a snippet in Roo's import format, to verify | | |

The first five are tier 1 (D1): they get Launch, and they are the release's test matrix. The order of work follows what is installed on the development machine (2026-12-13: Claude Code 2.1.346, Codex 0.174.0, opencode 2.4.3, Crush 0.105.0, the Claude Code extension for VS Code), then Grok Build.

### 11.2 Launch

Launch builds a `LaunchPlan` (executable, arguments, variables, working folder, app-owned files to write first) from the agent's definition and an `AgentEndpoint`, and hands it to `ITerminalLauncher`.

**`AgentEndpoint`** is what every builder reads: the OpenAI base (`http://127.0.0.1:3556/v1`), the Anthropic base (`http://127.0.0.1:3556`), the API key (the literal `directllm` when none is set, because most agents refuse an empty key), the model alias (11.3), the context (the loaded model's; else the plan's for the model in use), the output limit, and whether the model takes tools and images.

**The terminal.** The launcher starts `cmd.exe /d /k <agent command>` as a child process with the plan's variables in its environment block and the folder as its working directory. A console child of a window app gets a new console window, which Windows opens in the user's default terminal (Windows Terminal where it is the default); `/k` keeps the window after the agent exits, so a start-up error stays readable, and `cmd` runs the `.cmd` shims npm installs. The variables travel in the environment block of that one process, not on a command line and not in a script file, and nothing is set for the user or the machine. `wt.exe` is not used to start it: a `wt` invocation hands the tab to the running Windows Terminal process, whose environment the tab then inherits instead of ours. In the packaged app the child leaves the package context (8.9).

**Per agent:**

| Agent | Variables and arguments |
|---|---|
| Claude Code | `ANTHROPIC_BASE_URL` (no `/v1`), `ANTHROPIC_AUTH_TOKEN` (not `ANTHROPIC_API_KEY`: the token is sent at once as a bearer header and the saved claude.ai sign-in is neither sent nor changed; the base URL without a token would send that sign-in's token to us, so both are always set together), `ANTHROPIC_MODEL`, `ANTHROPIC_DEFAULT_OPUS_MODEL`, `ANTHROPIC_DEFAULT_SONNET_MODEL`, `ANTHROPIC_DEFAULT_HAIKU_MODEL` and `CLAUDE_CODE_SUBAGENT_MODEL` (all the alias), `CLAUDE_CODE_MAX_CONTEXT_TOKENS` (the context: an unknown model is otherwise assumed to have a million tokens), `CLAUDE_CODE_MAX_OUTPUT_TOKENS`, `CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=1`, `CLAUDE_CODE_ATTRIBUTION_HEADER=0` (the attribution block at the head of the system prompt changes per request and would defeat the KV prefix cache). `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC` and `CLAUDE_CODE_DISABLE_TERMINAL_TITLE` were set until the prefix cache was built and are no longer: Claude Code's background requests (the session title, the auto-mode classifier) run, and the main conversation is restored after them (12, S6). The same variables go once more in the `env` block of an app-owned settings file passed with `--settings`, which ranks above the user's `settings.json` (phase 0). Command: `claude --settings <app data>\agents\claude-settings.json` |
| Codex | Writes `%USERPROFILE%\.codex\directllm.config.toml` (`model`, `model_provider = "directllm"`, `model_context_window`, `[model_providers.directllm]` with `base_url` including `/v1`, `wire_api = "responses"`, `env_key = "DIRECTLLM_API_KEY"`, `stream_idle_timeout_ms`), sets `DIRECTLLM_API_KEY`, runs `codex --profile directllm`. Needs Codex 0.134 or later (the first with profile files); older versions get Snippet. Phase 0 (0.174): `-c` overrides alone work and need no file: `codex -m directllm -c model_provider="directllm" -c model_providers.directllm={name="DirectLLM",base_url="http://127.0.0.1:3556/v1",wire_api="responses",env_key="DIRECTLLM_API_KEY"} -c model_context_window=<ctx>`; the profile file stays the persistent form. Codex warns "Model metadata for `directllm` not found" once; harmless |
| opencode | `OPENCODE_CONFIG_CONTENT` with the provider (`npm: "@ai-sdk/openai-compatible"`, `options.baseURL`, `options.apiKey`, the model with `tool_call` and `limit`), `model`, and `"agent": {"title": {"disable": true}}` (kept when the other agents' background requests were turned back on: the title request has no output limit and no reasoning effort, so a thinking model thinks about it for minutes before the first main request; S6), merged over the user's configuration for that process; command `opencode --standalone` (`opencode run --standalone -m directllm/directllm` non-interactively). Phase 0: v2.4.3 accepts the v1 `provider` schema here; `--standalone` is needed because v2 otherwise sends the run to its background service |
| Crush | `CRUSH_GLOBAL_CONFIG=<app data>\agents\crush` holding an app-owned `crush.json` (`providers.directllm`: `type: "openai-compat"`, `base_url`, `api_key`, `models` with `context_window` and `default_max_tokens`; `models.large` and `models.small`), `CRUSH_GLOBAL_DATA=<app data>\agents\crush-data`, `CRUSH_DISABLE_METRICS=1`, `CRUSH_DISABLE_PROVIDER_AUTO_UPDATE=1`; command `crush -m directllm/directllm`. Note: Crush still reads skills from the user's profile (`~/.claude/skills` among others) |
| Grok Build | `GROK_MODELS_BASE_URL` (with `/v1`), `GROK_DEFAULT_MODEL` (the alias), `XAI_API_KEY` (its last fallback, which also keeps it from starting the browser sign-in); command `grok --model directllm`. From its documentation, not yet run (section 15) |
| Continue (`cn`) | `cn --config <app data>\agents\continue.yaml`, an app-owned file with one model (`provider: openai`, `apiBase`, `capabilities: [tool_use]`, `contextLength`) |

App-owned files live in `%LOCALAPPDATA%\DirectLLM\agents\`, except where the agent only reads its own folder (Codex's profile file); they are rewritten at each launch and listed under the card's Details.

**A user configuration that overrides the launch.** Claude Code reads the `env` block of the user's `settings.json` over the process environment. The builder reads that file (read-only) and, when it sets any variable of the table, the card warns before the launch: "Your Claude Code settings set ANTHROPIC_BASE_URL; this launch will use that instead". Phase 0 settled the fix: with a `settings.json` whose `env` sets `ANTHROPIC_BASE_URL`, a launch with only the variables went to that URL, and the same launch with `claude --settings <app-owned json>` carrying the same `env` came to our server. So the launch passes its variables in an app-owned settings file through `--settings` as well, and the warning is not needed. Phase 0 also found that Claude Code reads `CLAUDE.md` files of the working folder's ancestors whatever `CLAUDE_CONFIG_DIR` says (a folder under the profile picks up `%USERPROFILE%\.claude\CLAUDE.md`); that is the agent's normal behaviour, not ours to change.

### 11.3 The model name

Every launch and every configuration names the model `directllm`, not the GGUF's id. The server does not compare a request's `model` with the model in use (it answers any name with the loaded model), so one configuration keeps working when the user changes the model in the app, and an agent that sends its own names for background work (Claude Code's `claude-…` ids) still gets an answer. Phase 5 pins this with a test and adds `directllm` to `/v1/models` beside the real id, for agents that validate their model against that list. What a written configuration cannot follow is the context: it records the context of the day it was written, and the card says "out of date" when the loaded model's differs (11.5).

### 11.4 Apply config

A persistent configuration is one `ConfigPatch` per agent, of three kinds:

| Kind | What it does | Revert | Used for |
|---|---|---|---|
| `OwnedFile` | Creates a file that is ours alone, named `directllm.*`, in the agent's folder | Deletes it (when its bytes are still ours; else asks) | Codex |
| `JsonEntry` | Sets one property named `directllm` (or one array item with `"id": "directllm"`) at a fixed path of a JSON or JSONC file, creating the parents and the file when missing | Removes that property or item, and the parents it created if they are empty again | opencode, Zed, Kilo Code, Crush's `crush.json` |
| `MarkedBlock` | Appends a block between `# >>> DirectLLM >>>` and `# <<< DirectLLM <<<` to a line-comment text file | Removes the block and the blank line before it | Crush's `crushrc`, Grok's `config.toml` |

Rules, the same for all three:

1. **Text-preserving.** `JsonEntry` does not parse and re-serialise the file: `JsoncEditor` finds the byte range of the target with `Utf8JsonReader` (comments and trailing commas allowed) and splices the new text in, with the file's own indentation and line endings. Comments, key order and formatting outside the entry are untouched; the golden tests compare bytes (section 10).
2. **One named entry.** The app writes only its `directllm` entry. It never sets the agent's default model or provider, never reorders, never removes anything else.
3. **Preview first.** The dialog shows the path, a line diff of the file before and after, the backup's path and the sentence Revert will act on. Nothing is written before **Apply**. The API key is masked in the preview and written in clear in the file (the agent needs it; the dialog says so when a key is set). Where the agent can read the key from a variable of its own configuration the entry uses the literal key anyway: a variable would exist only in a terminal the app launched.
4. **Refuse rather than guess.** A file that does not parse, is read-only, changed on disk since the preview was built (hash compared at write time), or already has a `directllm` entry the app has no record of: nothing is written, and the dialog offers Snippet (or, for the unrecorded entry, shows the diff to replace it and asks).
5. **Atomic.** The write goes through `AtomicFile` (a temporary file and a rename), after the backup exists.

**Paths** honour the agent's own relocation variables when they are set in the app's environment (`CODEX_HOME`, `CLAUDE_CONFIG_DIR`, `XDG_CONFIG_HOME` where the agent does).

### 11.5 Backup, revert and the manifest

- **Backup.** Before the first write to a file, and before each later write, the file's bytes are copied to `%LOCALAPPDATA%\DirectLLM\agents\backups\<agent>\<yyyyMMdd-HHmmss>-<file name>`; the last five per file are kept. A file that did not exist is recorded as "absent".
- **Manifest.** `%LOCALAPPDATA%\DirectLLM\agents\applied.json` has one record per applied configuration: agent, file, patch kind, the entry's text as written, the file's hash before and after, the backup's path, and the endpoint values it was written for (port, whether a key, context, alias). The card's states come from it: applied (the entry is in the file as written and the values are current), out of date (the values changed: **Update** re-runs the preview with the new values), modified (the entry is there but differs: the user edited it), gone (the user removed it: the record is dropped).
- **Revert** removes the entry (the inverse patch), so edits the user made elsewhere in the file since stay. It shows the same preview dialog. When the file still has the exact bytes the app wrote, **Restore the backup** is offered beside it, and gives back the original byte for byte (which matters only for whitespace).
- **Uninstall.** The packaged app's data folder goes with the package, manifest and backups included, and entries in agents' files stay behind, pointing at a server that is gone. The entry is inert (an extra provider nobody selects) and its name says where it came from; Settings has **Remove all agent configurations**, and the user guide says to use it before uninstalling.
- **A port or key change** on the Server page lists the applied configurations it makes stale and offers **Update all** (one preview per file).

### 11.6 Snippets

Every agent has a snippet: the text to paste, the file it belongs in, and one line on how to select the entry in the agent. It is generated by the same builder as the patch, from the current `AgentEndpoint`, so it cannot drift from what Apply writes. Agents with nothing else: those not installed; Claude Code's global redirect and Continue's (the file holds a list we cannot edit reversibly); the VS Code ones whose settings live in secret storage or under `AppData` in the packaged app; and Cline. The not-supported rows of 11.1 show the reason and no snippet.

### 11.7 Detection

`AgentDetector` runs each definition's probes through `IAgentEnvironment` (files, the PATH with `PATHEXT`, registry values, running a command with a timeout), so tests fake the machine:

- **An executable**: the PATH first, then the definition's known folders (`%USERPROFILE%\.local\bin`, `%LOCALAPPDATA%\Microsoft\WinGet\Links`, `%APPDATA%\npm`, the vendor's install folder). The version is `<exe> --version` with a 5 s timeout, run once per session and cached; an agent whose version call fails is still "installed", without a version.
- **A VS Code extension**: a folder `<id>-<version>` under `%USERPROFILE%\.vscode\extensions`. `code --list-extensions` is not run: it starts a Node process per call.
- **A desktop program**: its uninstall registry entry or install folder. A configuration folder alone does not count: it outlives an uninstall.

Detection reads names, versions and, for the override check of 11.2, the agent's settings file. It sends nothing anywhere and writes nothing.

## 12. What agents need from the server

Compared against the server as built ([`reference.md`](reference.md#http-server)). Streaming, tool calls (parallel included), `stream_options.include_usage`, `x-api-key` and bearer keys, `count_tokens`, keep-alives while a model loads, thinking blocks and `cache_control` tolerance were there. The gaps, and what phase 0 found and phase 5 did about each:

| # | Gap | Who hits it (phase 0) | State |
|---|---|---|---|
| S1 | `/v1/messages` refused a `system` role inside `messages` (400) | Claude Code 2.1.346 sends its environment block as `messages[1]`, role `system`, on every request; on the 400 it retried with the text folded into the user turn, so every turn cost a refused request | **Fixed.** The leading system messages join `system`; a later one is appended to the user message before it (`FoldSystem`, also used by Responses) |
| S2 | A `tool_result` whose content had a non-text block was a 400; so was a `document` block | Claude Code reading an image or a PDF (not seen in the hello-file task) | **Fixed.** Tool-result images follow the tool results in a user message when the model has an mmproj, else an `[image: ...]` placeholder; text documents are their text, others a placeholder naming the media type; `tool_reference` and `search_result` become text |
| S3 | A server tool in `tools` was a 400 on Messages; a non-function tool was a 400 on Responses | Codex 0.174 sends, for the model name `directllm`, eight function tools, a `namespace` tool (`multi_agent_v1`, holding the sub-agent functions) and `web_search`: its first request was a 400 and the run failed. No `custom` or `local_shell` tool for this name. Claude Code sends only client tools (its WebSearch is one) | **Fixed.** Server and Anthropic-defined tools (a versioned `type`) are left out on Messages; on Responses built-in tools are left out, a namespace's functions are offered under their names (the call item carries `namespace`), and `custom` tools are offered as a function of one string `input` whose call comes back as a `custom_tool_call` item, for a Codex that sends `apply_patch` as one |
| S4 | The context-overflow error had our wording | Claude Code matches `prompt is too long: N tokens > M maximum` (its binary holds `^prompt is too long: \d+ tokens > \d+ maximum$`); Codex looks for the code `context_length_exceeded` | **Fixed.** `/v1/messages` words it so (400 `invalid_request_error`). Checked live: on it Claude Code switched to "compacting" (the compaction itself then overflowed, the conversation being one huge tool result). The OpenAI APIs keep the code; a Responses stream that fails after its start now also sends `response.failed` with `error.code` |
| S5 | Responses: input items beyond message, function call, its output and reasoning were a 400; tool output took text only | Codex 0.174 for this model name sends only messages (two `developer` messages first, which Qwen3.5's template refused as a second system message), `function_call`, `function_call_output` and `reasoning` | **Fixed.** The leading developer messages join the instructions; `custom_tool_call`, `local_shell_call` and their outputs are read; the calls of built-in tools (`web_search_call`, ...) are skipped; `input_image` parts in a tool output go to the model or become a placeholder |
| S6 | One session, one KV prefix: an agent's background request evicts the main conversation's prefix, and the next main request prefills from the start | Measured below | **Fixed** by the prefix cache ([`design-prefix-cache.md`](design-prefix-cache.md): the lost prefix is parked in host RAM and restored on a match). The launch settings that turned Claude Code's background requests off are removed (re-measured below); opencode's title stays off for its thinking cost, not its eviction |
| S7 | Request bodies above 4 MiB were a 413 | Long agent sessions with pasted images | **Fixed.** The default `MaxRequestBodyBytes` is 32 MiB, for the app and `dllm serve` |
| S8 | No structured request events | The Server page | The observer of 6.7 (phase 2) |
| S9 | `/v1/models` listed only the GGUF's id | None of the four agents called `/v1/models` in phase 0 | **Fixed** anyway: `directllm` is listed beside the real id; a test pins that any model name is served |
| S10 | Tool arguments are not grammar-constrained | Every tool-calling agent on a small model. Qwen3.5-9B Q4_K_M drove all four agents through the task; once it misspelled the folder in an absolute path (`dlll-agent-probe`) and wrote the file elsewhere | The roadmap's grammar-constrained tool arguments; until then the Agents page notes "small models call tools less reliably" |
| S11 | `auto` context can settle below what an agent's system prompt needs | Prompts of the first request: Claude Code 20.5K tokens, Codex 9.1K, Crush 17.2K, opencode 6.8K (Qwen3.5 tokenizer) | The 32K warning and the Use 64K fix (3.8); no server change |
| S12 | No Gemini API | Gemini CLI | Not planned |

**Phase 0 runs** (`tools/agent-probe.ps1`, Qwen3.5-9B Q4_K_M, 64K context, task "create hello.txt containing hi", each agent started with variables, flags or app-owned files only; fixtures in `tests/DirectLLM.Server.Tests/Fixtures/Agents`, replayed by `AgentCompatTests`):

| Agent | Before phase 5 | After |
|---|---|---|
| Claude Code 2.1.346 (`claude -p`) | Worked, at the cost of a refused first request per turn (S1) | Works; 2 requests, about 27 s, nearly all the first prefill (20.5K tokens at about 850 tok/s) |
| Codex 0.174 (`codex exec`, `-c` overrides) | Failed at once: 400 on the `namespace` and `web_search` tools (S3) | Works; 2 requests, 13 s |
| opencode 2.4.3 (`opencode run --standalone`) | Worked | Works; 2 main requests, 10 s with the title off (98 s with it, S6) |
| Crush 0.105 (`crush run`) | Worked | Works; 4 requests, 42 s, half of it a re-prefill after a title request (S6) |

**S6, measured.** Requests that are not the main conversation, per agent, and what they cost on this model (prefill about 900 tok/s, decode about 60 tok/s):

- **Claude Code** in `-p` mode sent none (one main request per step, the prefix reused: 20.5K of 20.6K tokens cached on the second request). Its interactive mode makes calls of its own (terminal title, prompt suggestions, away summary) that phase 0 could not drive non-interactively; the launch sets `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1` and `CLAUDE_CODE_DISABLE_TERMINAL_TITLE=1` (both in 2.1.346's binary) and leaves `CLAUDE_CODE_ENABLE_PROMPT_SUGGESTION` and `CLAUDE_CODE_ENABLE_AWAY_SUMMARY` unset. To measure on the manual checklist.
- **Crush** sends a title request (`max_tokens` 40, no tools, 175 tokens) twice per new session, the second while the first main request runs; it queues behind it and evicts the 17K-token prefix, so the session's second main request prefills it all again: 20 s instead of under 1 s. A `--continue` turn sends no title. Crush 0.105 has no switch to turn titles off, and `crush run` used the large model for the title even with `models.small` pointing at a separate no-thinking entry. Cost: one full re-prefill per session.
- **opencode** sends one title request per session (476 tokens, `reasoning_effort: "low"`, no `max_tokens`). On a thinking model it thinks without limit: 4,052 to 5,673 tokens, 64 to 294 s, and the main request waits behind it in the FIFO queue. It runs before the first main request, so it evicts nothing. `"agent": {"title": {"disable": true}}` in the launch configuration removes it (98 s to 10 s for the task); a small-model entry with `options.reasoningEffort: "off"` did not (opencode still sent `low`).
- **Codex** sent none.

So the eviction that remains after the launch settings is Crush's, once per session; and every session's chat-page turn beside an agent (6.8). The design note for S6 should start from these numbers.

**S6 after the prefix cache (2026-12-14).** Claude Code 2.1.346 interactive (driven through a pseudo console: `claude --settings <file>`, the launch's variables, a dummy token, an isolated `CLAUDE_CONFIG_DIR`) and opencode 2.4.3 (`opencode run --standalone`) against `dllm serve --context auto:64K` with the prefix cache on, two turns each. Qwen3.5-0.8B on the CPU (the GPU was busy), so the request log is the result, not the times: CPU prefill (30 to 200 tok/s) made Claude Code cancel its first 20K-token request at 300 s and retry in both setups.

- **Claude Code, background requests off** (`CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1`, `CLAUDE_CODE_DISABLE_TERMINAL_TITLE=1`): main requests and the auto-mode classifier (a "security monitor" request of 7.4K tokens, `max_tokens` 2112, no `thinking` field) after a Bash call. The classifier is not turned off by either variable. The main conversation came back after it: `restored 23053 of 23053 tokens from RAM`.
- **Claude Code, background requests on**: the same plus a session-title request ("You are naming a coding session...", about 790 tokens, no tools, `max_tokens` 8192, no `thinking` field) before the first main request and again after each user turn; the main request carries one more tool (DesignSync). No other request in 60 s idle, no failure from the dummy token. The server used to treat a missing `thinking` as its default (thinking on): the title took 7,452 tokens of thinking and 281 s, and the classifier timed out at 60 s. `/v1/messages` now treats a missing `thinking` as off, as Anthropic's API does (main requests send `adaptive`): the title is 2 tokens in 4.0 s (0.2 s when it repeats, restored from RAM), and the next main request `restored 25531 of 26289 tokens from RAM`. The 760 tokens it read again are Claude Code's: at a new user turn it drops the previous turn's thinking from the history, so the prompt differs from the parked one there.
- **opencode, title on**: one title request at the start of a new session (476 tokens, no `max_tokens`, and in this run no `reasoning_effort` either), 5,265 tokens of thinking, 189 s, with the first main request waiting behind it; a `--continue` turn sends none. Nothing is evicted (it comes first), so the prefix cache does not help; the launch keeps `"agent": {"title": {"disable": true}}`. Turning the title's thinking off through the configuration (an agent `options` entry) was not tried.

The server-side items are small and independent of the window; phase 5 did S1 to S5, S7 and S9. S6 is roadmap-sized and tracked there; its design is [`design-prefix-cache.md`](design-prefix-cache.md).

## 13. Implementation plan

Six phases. Each task names its files and its check; a task is done when its tests pass, `dotnet build -c Release` is clean, the smoke launch passes and, for UI tasks, the screenshot was retaken and looked at. Build and test in the worktree's own output folders; never start or stop the user's running app.

### Phase 0: agents against the server as it is (a spike, no product code)

| Task | What | Output |
|---|---|---|
| 0.1 | A script `tools/agent-probe.ps1` that starts `dllm serve` with a small tool-capable model on a free port and a request dump (a debug option writing each request body to a folder), then runs one agent non-interactively with an isolated configuration folder (`CLAUDE_CONFIG_DIR`, `CODEX_HOME`, an app-owned opencode and Crush configuration) on the task "create hello.txt containing hi" | The script; the user's own agent configuration is never read or written |
| 0.2 | Run it for Claude Code, Codex, opencode and Crush (installed on the development machine); record what fails and why | A findings table added to section 12 (replacing each "to verify"), and sanitised request fixtures under `tests/DirectLLM.Server.Tests/Fixtures/Agents/` |
| 0.3 | Settle the per-launch questions of 11.1 and 11.2: Codex `-c` overrides, opencode v2, Crush's `CRUSH_GLOBAL_CONFIG`, Claude Code's `--settings`, and that a `cmd /k` child of a window process opens in the default terminal with our environment | The launch table of 11.2 corrected |

Done: `tools/agent-probe.ps1` with `dllm serve --dump-requests`; the findings are in sections 11.1, 11.2 and 12, the fixtures in `tests/DirectLLM.Server.Tests/Fixtures/Agents`. Of 0.3, the `cmd /k` launch from a window process stays with task 3.4 (it needs the app). Kilo Code, Cline and Zoo Code were not installed and keep their "to verify".

### Phase 1: the window around the server

| Task | Files | Check |
|---|---|---|
| 1.1 Page model | `App.Core/ViewModels/ShellViewModel.cs` (`AppPage`, `Page`, `NavigateCommand`), `App.Core/AppArguments.cs` (`--page`; the old flags map to pages) | `ShellViewModelTests`, `AppArgumentsTests` |
| 1.2 Side pane | `App/MainWindow.xaml(.cs)`: four page buttons, the server dot, the conversation list visible on Chat only, the page host | Smoke launch over every page |
| 1.3 Server page, static cards | New `App/Views/ServerView.xaml(.cs)`; new `App.Core/ViewModels/ServerDashboardViewModel.cs` over `ServerViewModel`, `ShellViewModel` and `LandingViewModel` (the Get a model card); the stop confirmation; Try another port | New `ServerDashboardTests`; screenshot `app-server.png` |
| 1.4 Settings | Remove the Server group from `SettingsView.xaml` and `SettingsViewModel.cs`, rename Tools to Chat, add the two Startup options to `AppSettings` (`loadOnServerStart`, `idleUnloadMinutes`) | `StatusAndSettingsTests` |
| 1.5 Context warning | `ServerDashboardViewModel`: the warning and Use 64K through the plan dialog | Unit test with the fake host |
| 1.6 Tray | `TrayViewModel`: Open goes to Server, menu order | `TrayViewModelTests` |

### Phase 2: live status and the request log

| Task | Files | Check |
|---|---|---|
| 2.1 Observer | `Server/DirectLlmServer.cs` (`IRequestObserver`, the calls on every path), `Server/HostedServer.cs` and `Hosting/IServerControl.cs` (pass it through) | New `RequestObserverTests` in Server.Tests: one `Finished` per `Started` for success, 400, 503 queue full, client cancel, failed load, stop |
| 2.2 `RequestLog` | New `App.Core/Services/RequestLog.cs`; chat turns reported from `Hosting/EngineHost.cs` | Unit tests: ring size, counters, throttling with `IClock` |
| 2.3 Now card and log | `ServerView.xaml`, `ServerDashboardViewModel` (rows, Copy, Clear, client names from `AgentCatalog` user agents) | View-model tests; screenshot with `--demo-requests` (a scripted log) |
| 2.4 The agent-active line in chat | `ChatViewModel` reads `RequestLog` | `ChatViewModelTests`. Removed again with the prefix cache (6.8) |

### Phase 3: Agents page with Launch and Snippet

| Task | Files | Check |
|---|---|---|
| 3.1 Catalog and endpoint | New `App.Core/Agents/AgentDefinition.cs`, `AgentCatalog.cs`, `AgentEndpoint.cs` | Catalog tests (unique ids, every agent has a snippet) |
| 3.2 Detection | New `App.Core/Agents/AgentDetector.cs`, `IAgentEnvironment.cs`; `App/Platform/AgentEnvironment.cs` (the real one) | Detection tests of section 10 |
| 3.3 Launch plans | New `App.Core/Agents/LaunchPlan.cs` and one builder per tier-1 agent | The launch tables |
| 3.4 Terminal launcher | New `App.Core/Services/ITerminalLauncher.cs`; `App/Platform/TerminalLauncher.cs` (`CreateProcess` with the environment block, the package breakaway of 8.9) | Manual: launch from the unpackaged build; a test-only launch of `cmd /c set` into a file proves the variables arrive |
| 3.5 Page | New `App/Views/AgentsView.xaml(.cs)`, `App.Core/ViewModels/AgentsViewModel.cs` (cards, the strip, recent folders in `AppSettings.agentFolders`, Details, Snippet dialog via `IDialogs.ShowTextAsync`) | `AgentsViewModelTests`; screenshot `app-agents.png` with `--demo-agents` |
| 3.6 Tray entries | `TrayViewModel`: launched agents | `TrayViewModelTests` |

### Phase 4: Apply config and Revert

| Task | Files | Check |
|---|---|---|
| 4.1 Editors | New `App.Core/Agents/Config/JsoncEditor.cs`, `MarkedBlock.cs`, `ConfigPatch.cs`, `LineDiff.cs` | Golden tests on synthetic files, including comments, CRLF and LF, tabs, trailing commas, an empty file |
| 4.2 Store | New `App.Core/Agents/Config/AppliedConfigStore.cs` (manifest, backups, states) over `AtomicFile` | Backup tests of section 10 |
| 4.3 Preview dialog | `IDialogs.ShowConfigPreviewAsync`, `App/Platform/Dialogs.cs`, new `App/Views/ConfigPreviewView.xaml` | View-model test for the refuse cases; screenshot |
| 4.4 Per agent | Patches for Codex, opencode (both schemas), Crush (both files), Grok, then Zed and Kilo Code | Golden files per agent |
| 4.5 Staleness | Out of date and Update on the cards; Update all from the port and key change; Remove all in Settings | View-model tests |

### Phase 5: server compatibility (parallel to 1 to 4)

One task per row S1 to S5, S7 and S9 of section 12, each in `Server/MessagesApi.cs`, `ResponsesApi.cs` or `DirectLlmServer.cs`, each landing with its fixture test from phase 0 and its line in [`reference.md`](reference.md#http-server). S6 gets its own design note before any code. Done for S1 to S5, S7 and S9 (`AgentCompatTests`); with them the default port of `dllm serve` became 3556 and `--host ::` binds every interface (IPv4 and IPv6, a warning without an API key).

### Phase 6: lifecycle and documents

| Task | Files | Check |
|---|---|---|
| 6.1 Load at server start, idle unload | `ServerViewModel`, `Hosting/EngineHost.cs` (an idle timer on the queue) | Host tests with a manual clock |
| 6.2 Packaged run | The breakaway launch and the `AppData` rule of 8.9 in the MSIX | The manual checklist of section 10 on the installed package |
| 6.3 User guide and reference | `docs/app.md` rewritten around Server and Agents, `docs/reference.md` (desktop app, `--page`), `README.md`, new screenshots; the roadmap's App list updated | Links checked; pictures retaken with `tools/app-screenshot.ps1` |
| 6.4 Code comments | Comments citing sections of this document that moved (the Settings groups of 3.7, the tray of 6.1) | `grep "design-app.md"` |

Phases 1 and 2 give a usable server-first app without any agent code; phase 3 is the first agent release (Launch and Snippet); phase 4 adds the writes. Each phase leaves master shippable.

## 14. Decisions for the owner

Defaults are chosen; each line says what changes if the answer is different.

| # | Question | Default taken here |
|---|---|---|
| D1 | Which agents are tier 1 (Launch, tested each release)? | **Decided:** Claude Code, Codex, opencode, Crush and Grok (xAI Grok Build). Qwen Code and Aider are dropped from the catalog. Others get Apply config or Snippet |
| D2 | May the app write Claude Code's global `settings.json` `env` block? It sends every Claude Code session on the PC, the VS Code extension included, to the local model until reverted | No: Launch and Snippet only. Yes would add an `env` patch behind a stronger warning |
| D3 | Serving beyond loopback (agents in WSL 2 without mirrored networking, another PC)? | **Decided:** a "Network access (listen on ::)" switch on the Server page, off by default (127.0.0.1). On, the server binds `::` (dual stack), an API key is required (generated if none is set, and it cannot be cleared while the switch is on), the page lists the LAN URLs and warns about the firewall prompt. Agents on this PC keep 127.0.0.1 |
| D4 | Is the server on from the first launch? | No: off until the first click on Start or Launch, then remembered. Yes would make a fresh install listen on 3556 at once |
| D5 | The default port stays 8080? llama.cpp's server and many dev tools use it too, and applied configurations record the port | **Decided:** 3556 for the app (with Try another port); `dllm serve`'s default follows in the server work |

## 15. As built

Phases 1 to 4 and 6.1, 6.3 are implemented; this section records where the build differs from the text above.

- **Agents.** Qwen Code and Aider are not in the catalog (D1). Grok Build (xAI's `grok` CLI) is tier 1: Launch runs `grok --model directllm` with `GROK_MODELS_BASE_URL`, `GROK_DEFAULT_MODEL` and `XAI_API_KEY`; Apply config writes a `[model.directllm]` table (`base_url`, `api_backend = "chat_completions"`, the key, the context and output limits) between DirectLLM's markers in `GROK_HOME` or `~/.grok/config.toml`. Codex's profile file (Apply config) carries the key as `experimental_bearer_token` rather than through `env_key`, so a Codex started by hand works without the variable. Crush's Apply config edits `crush.json` only (not `crushrc`). The launch recipes of Claude Code, Codex, opencode and Crush are the ones phase 0 ran; Grok's launch and the persistent files of opencode 2 (`providers`), Crush, Kilo Code and Grok are from their documentation and not yet run against.
- **The request observer** (6.7): `IRequestObserver`, `RequestStart`, `RequestRecord` and `RequestPhase` live in `DirectLLM.Hosting` (App.Core references Hosting, not Server); the server side is one middleware (`Server/RequestObservation.cs`) plus a handful of calls in `DirectLlmServer.cs`. Health and model-list polls and CORS preflights are not reported. A client that disconnects before an answer is recorded as 499 `client_closed`.
- **Chat turns in the log** are reported by `ChatViewModel` (start and finish of each turn) rather than by `EngineHost`, so Hosting gains no activity event.
- **Network access** is plumbed as an optional `address` argument of `IServerControl.StartAsync` (null: 127.0.0.1; `IServerControl.AnyAddress` is `::`); `HostedServer` passes it to `DirectLlmServerOptions.Host` (the server checks the Host header on loopback binds only).
- **Idle unload** (6.1) is `App.Core/Services/IdleUnloader.cs`, checked once a minute by a timer `AppServices` owns (so it runs in the tray too), not a timer inside `EngineHost`.
- **The preview dialog** is built in code in `Platform/Dialogs.cs` (`ShowConfigPreviewAsync`, `ShowTextAsync`) instead of a separate `ConfigPreviewView.xaml`. Its buttons: Apply (or Revert), Show the snippet (or Restore the backup), Cancel.
- **Launch recipes** follow 11.2 as revised by phase 0: Claude Code with `--settings <app data>\agents\claude-settings.json` (so no override warning is shown), Codex with `-c` overrides only (TOML literal strings, so the command line carries no double quotes; the profile file is Apply config's), opencode with `OPENCODE_CONFIG_CONTENT` (the v1 schema, titles off) and `--standalone` for v2, Crush with `CRUSH_GLOBAL_CONFIG`/`CRUSH_GLOBAL_DATA` at app-owned folders. No tier-1 agent needs Apply config before Launch any more; the card keeps the mechanism (`LaunchNeedsConfig`).
- **Launch** runs `cmd.exe /d /k <command>` with `UseShellExecute = false`, the plan's variables in that process's environment and the agent's folder as the working folder; the command uses the executable detection found (so an agent in a known folder that is not on the PATH starts too). The packaged app's breakaway (8.9, task 6.2) is not done: the MSIX build is untested for Launch, and in it agents whose files are under `AppData` get the snippet instead of Apply config.
- **Known limits of the text edits:** reverting into a JSON object written as `{ }` gives `{}` (Restore the backup gives the exact bytes back). A marked block appended to a file without a final newline follows a line break instead of a blank line, so its revert is byte-exact too.
- **Settings:** the Server group moved to the Server page; Tools is now Chat; Startup gained "Load the model when the server starts" and "Unload the model after N idle minutes"; a new Agents group has Remove all agent configurations.
- **Arguments:** `--page NAME`, `--demo-requests` and `--demo-agents` (a fixed detection result; nothing is probed or launched). Either demo flag starts the server and loads the model in use with a 64K context, so the screenshots show one coherent state: `docs/images/app-server.png` and `app-agents.png` are taken with `--use Qwen4-35B-A3B-Q4_K_M.gguf --demo-requests --demo-agents --size 1180x800` on the default port 3556. `--settings`, `--about`, `--catalog`, `--add-model` and `--send` select their page.
