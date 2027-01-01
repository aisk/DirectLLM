# DirectLLM app design

The desktop app, `DirectLLM.App`, is one Windows process whose main job is to run the local server (OpenAI chat and completions, OpenAI Responses, Anthropic Messages) and to connect code agents to it. Its window opens on the **Server** page: start and stop, the model, the endpoint, live status and a request log. The **Agents** page starts an installed code agent against the server with one click, or writes the agent's configuration, reversibly. **Chat** talks to the same loaded model; **Models** recommends and downloads models. A tray icon keeps the server listening while the window is closed. Releases go through the Microsoft Store (MSIX); development uses the dotnet CLI and an unpackaged build.

Using the app: [`app.md`](app.md). Its arguments, files and packaging commands: [`reference.md`](reference.md#desktop-app) and [`reference.md`](reference.md#msix-package). The engine, the chat pipeline and the module map: [`design.md`](design.md). Alternatives that were rejected, and measurements: [`decisions.md`](decisions.md). Open work: [`roadmap.md`](roadmap.md).

## Design summary

| Subject | Choice | Main reason |
|---|---|---|
| Product shape | One exe, one process, at most one loaded model. The window and the tray icon are two views of it | One engine needs no IPC and no second copy of the weights |
| Centre of the app | The local server. The window opens on the Server page; chat is one page among four | The engine's users are mostly agents and editors; a chat window is one more client of the same endpoint |
| Agents | A catalog of known agents in the app: detection, a per-launch start with the endpoint injected into that process only, and an optional persistent configuration with preview, backup and revert | Pointing an agent at a local endpoint takes a different file, variable and URL shape for each agent; that is the part users get wrong |
| Touching other programs' files | Only on an explicit click, after a diff preview, with a backup, as one named entry that Revert removes again. Launch never writes to a file the user owns | The user's agent setup must survive DirectLLM, including its uninstall |
| Getting a model | The Models page surveys the PC, recommends up to two models from a shipped catalog with estimated speeds, and downloads from Hugging Face. With no model, the Server page shows the top recommendation | A new user has no GGUF; neither has a Store reviewer |
| Loading | Nothing loads at startup. The first HTTP request or chat message loads the model; Load now does it explicitly; "Load the model when the server starts" is an option, off by default | Starting at sign-in must not occupy VRAM |
| Engine hosting | In-process, the server included (`HostedServer` over `EngineHost`) | Single-project MSIX packs one executable; no HTTP hop for the chat; the dashboard reads the engine directly |
| Binding | 127.0.0.1 with an optional API key; a Network access switch binds every interface and requires a key | Safe by default |
| Packaging | One project, two modes: unpackaged for `dotnet run`, MSIX for release | The Store needs MSIX; the dev loop needs no package registration |
| Runtime deployment | Windows App SDK self-contained; .NET self-contained in the package | No runtime to install on the dev machine or the user's |
| Chat and server concurrency | One session, one FIFO queue shared by the chat page and HTTP requests; replaced prompt prefixes are parked in RAM | No second KV cache |
| Chat pipeline | Every chat turn (server, CLI, app) goes through Hosting's `ChatTurnBuilder` and `ChatRunner` | One implementation of prompt, reasoning, tool calls and stop strings |
| Tray icon | H.NotifyIcon (core package), native popup menu | Less code than Win32 interop; works packaged and unpackaged |
| MVVM | CommunityToolkit.Mvvm, view models in a plain `net10.0` library | Unit tests without a UI thread |
| Markdown | Markdig plus a block renderer of our own | Streaming needs per-block updates |
| Load options | The CLI's `LoadSettings`, exposed whole in Settings | One mapping for `dllm` and the app |
| Persistence | JSON files under `%LOCALAPPDATA%\DirectLLM` | Small data, no native dependency, removed with the package on uninstall |
| Model files | Outside the package: the download folder (`%USERPROFILE%\DirectLLM\models` by default) and model folders, listed in `%USERPROFILE%\DirectLLM\models.json`, shared with `dllm` | A full-trust app reads and writes wherever the user can; models survive an uninstall; the packaged app's AppData is invisible to `dllm` |
| Model code | `DirectLLM.Models`, a library the CLI uses too (`dllm pull`, `dllm recommend`) | One downloader and one recommender |

## Users and use cases

**The agent user** (the main case) has a code agent installed (Claude Code, Codex, opencode, ...) and wants it to run on a local model: opens the app, clicks Start, opens Agents, clicks **Launch** on the agent's card and picks a project folder. A terminal opens with the agent talking to the local model; nothing in the agent's own configuration changed. Later they turn on Start at sign-in, and the endpoint is there whenever an agent asks for it. They watch the Server page to see what the agent sends, how fast the model answers and why a request failed.

**The developer** wants `http://127.0.0.1:3556/v1` for an editor plugin or a script: copies the endpoint and the key from the Server page or the tray menu, or a ready configuration snippet from the Agents page.

**The chatting user** wants to talk to a local model: downloads the recommended model, opens Chat, types, reads a streamed answer, and finds yesterday's conversations the next day.

All three are the same person on some days, so the chat page and the server share the loaded model.

## Main window

### Layout and navigation

A side pane on the left with four pages and Settings at the bottom; the right pane shows the selected page. A status bar runs along the bottom on every page. The window opens at 1100x760, at least 800x560.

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
| **Server** (home) | Start and stop, the model, the endpoint and key, live status, the request log | `ServerView`, `ServerDashboardViewModel` over `ServerViewModel` |
| **Agents** | Detected agents with Launch and Apply config, snippets for the rest | `AgentsView`, `AgentsViewModel` |
| **Chat** | The conversation. The conversation list and New chat show in the side pane while Chat is selected | `ChatView`, `ChatViewModel`, `SessionsViewModel` |
| **Models** | Survey, recommendation, downloads, library | `LandingView`, `LandingViewModel` |
| **Settings** | Options that are not about the server | `SettingsView`, `SettingsViewModel` |

- The window opens on **Server**. `ShellViewModel.Page` (`AppPage`) holds the selection; `--page NAME` selects one at start (screenshots, tests), and `--settings`, `--about`, `--catalog`, `--add-model` and `--send` select theirs. Opening a conversation switches to Chat.
- A small dot beside **Server** shows the server state on every page: grey off, blue listening, green serving a request, red failed to start.
- The model menu is in the header of the Chat page. The Server page has the model on a card of its own; its **Change model…** opens the Models page.
- With no model in use, the Server page's model card offers the top recommendation with Download (the same item the Models page shows, from `LandingViewModel`), and **More models**. Start works before a model exists; requests then answer 503 `no_model`.
- The pane is plain buttons and a `ListView`, not a `NavigationView`: the conversation list needs its grouping and context menus, and the pane has five fixed entries.

### Session list

- Conversations, newest first, grouped under Today, Yesterday and Earlier.
- **New chat** opens an empty conversation; it is written to disk with its first message.
- **Rename** and **Delete** from the context menu; Delete asks first and has no undo.
- **Switch** by clicking, also while another conversation generates: that one keeps going. The prefix cache ([design-prefix-cache.md](design-prefix-cache.md)) parks the conversation a turn replaces in RAM and restores it when the next turn continues it, so switching does not cost a re-read of the whole prompt.
- Title: the first line of the first user message, at most 48 characters ("Image" for an image-only message). No model-written titles: that would take a turn on the one engine.

### Transcript

One item per message; the view follows the bottom while streaming unless the user scrolled up. Pieces from the queue's worker are batched and posted to the UI thread about every 30 ms, so a fast model does not flood it.

- **User messages**: plain text (not markdown) in a right-aligned bubble, with their images.
- **Assistant messages**: markdown. While streaming, only the last block is rebuilt.
- **Code blocks**: monospace, a header with the language and a Copy button, horizontal scrolling, no syntax highlighting.
- **Reasoning**: a collapsed expander above the answer, whose text streams in while the model thinks; it reads "Thought for N s" afterwards. Plain text.
- **Tool calls**: each call is one collapsed line ("Used calculate: 123456 * 789") above the answer text; expanding it shows the arguments and the result. The app offers three built-in tools (`get_current_time`, `calculate`, `fetch_url`), switchable in Settings; the tool loop is in the chat pipeline ([`design.md`](design.md)), the user-facing rules in [`app.md`](app.md#tools).
- **Copy** and the **stats** (generated tokens and decode speed, dim) under each answer.
- **Notice**: a reply that ran into the end of the context says so under the answer, and the notice is stored with the message.
- **Errors** (context overflow, a failed load, a device loss the engine could not recover from) appear as an `InfoBar` "The answer failed" under the answer. An image question to a model without its mmproj gets "Choose the mmproj file…" or, for a catalog model, a download of the mmproj the catalog pins. A long conversation is not truncated: `ContextOverflowException` is shown as it is.

### Input box

- A multi-line box that grows to about 200 px. Enter sends, Shift+Enter adds a line.
- **Send** becomes **Stop** while this conversation generates. Stop cancels the turn; the partial answer is kept.
- **Regenerate** drops the last answer and runs the turn again. The prompt is unchanged, so the KV prefix is reused.
- The reasoning-effort box sits in the input row.
- Images: the paperclip button, or paste images or image files; up to 8 per message.
- Behind HTTP requests in the queue, the answer shows "Waiting for N requests"; a turn that loads the model shows "Loading …", then "Reading the prompt…".
- Sending the first message loads the model in use if needed. With no model in use the box is disabled and the Models page is where one is chosen.

### Model menu and plan dialog

The model name in the Chat header opens a menu: the model in use, the opened files and the library, then **Open a GGUF…**, **Load now** and **Unload**.

Choosing a model that is not the one in use opens the plan dialog. It runs `Engine.Plan`, which reads the GGUF header and probes the hardware without loading weights, and shows the facts `dllm plan` prints: the model line, the device and VRAM budget, the placement (GPU layers, expert mode, weight, KV and RAM bytes), the context, the estimated speed (with the speculation figure in parentheses where the model drafts by default), what a code agent gets (window and output, the speed with the context full, the time of a 20K first request, and what is slow or too short) and the plan's notes. Both come from one `PlanSummary` record in Hosting, so the dialog and `dllm plan` cannot drift; the dialog writes its rows from the values in the UI language, `dllm plan` in English. Only the planner's notes and a plan's error stay as the engine writes them, in English. Buttons: **Cancel**, **Use** (makes it the model in use, loads nothing) and **Load now**. A model that cannot be planned (unsupported architecture, unreadable file) shows the error with only Cancel.

There is no "don't show this again": choosing a model is rare enough.

### Reasoning effort

A box in the input row, kept per conversation, with the same choices for every model:

| Choice | `ReasoningEffort` | Effect |
|---|---|---|
| Think | `Default` | The model's default (thinking on) |
| Don't think | `Off` | Answers directly |
| Think a little | `Low` | Muse Glimmer and Qwen4 think briefly |
| Think moderately | `Medium` | Muse Glimmer's level; Qwen4 takes it as `High` |
| Think hard | `High` | Qwen4's default |
| Think hardest | `XHigh` | Muse Glimmer 1.5's default |

Qwen3, Qwen3.5 and Granite treat every level as Think; Qwen2.5 and Llama 3 do not think whatever the choice. One list for every family beats per-family lists; it is the server's and the CLI's set of levels. A conversation stores each reply as the engine returns it, whitespace included (the view trims it), so a Muse Glimmer history renders to the tokens in the KV cache. Sampling follows the model's preset for the thinking mode; the app has no sampling controls.

### Settings page

Edits apply on **Save** (Cancel reverts); folder and language changes are saved at once. The server's switch, port, key and network access are on the Server page, because they are what that page is for.

| Group | Settings |
|---|---|
| Model | Context size, VRAM and RAM limits, the conversation cache and its disk part (size, writes per day, folder, Measure, Clear), warm expert cache, device, CPU threads, speculative decoding, LoRA adapter and scale, debug keys |
| Models | Download folder, model folders, Hugging Face endpoint (a mirror), access token, Calibrate this PC |
| Chat | Allow tools, web fetch |
| Startup | Start at sign-in (installed app only), keep running in the tray when the window is closed, load the model when the server starts, unload the model after N idle minutes (off by default) |
| Language | Display language: System default (Windows') or one of the UI languages; applies at the next start |
| Agents | Remove all agent configurations (before uninstalling) |
| About | Version, license (BSD-3-Clause), third-party notices, Open logs folder, one privacy sentence: no telemetry; the only outbound requests are model downloads and the pages the web fetch tool reads |

**Context size** is a choice: Automatic (the default: the goal for code agents while the server is on, the chat goal otherwise), For code agents, For chat, Maximum, or Custom, which takes any `--context` value. The server switch is the sign that agents are in use: a chat-only user never pays for a context they do not need. What the goals mean: [Context for code agents](design.md#context-for-code-agents).

The Model group is the CLI's `LoadSettings` (stored as `load` in `settings.json`): the same strings map to `EngineOptions` for `dllm` and the app, so every CLI load option is there, which helps bug reports. The values apply at the next load; with a model loaded, Save offers **Reload the model now**.

### Server page

The home page: cards in two columns when the window is wide and one when it is narrow, then the request log.

```
+-------------------------------+----------------------------------+
| (o) Server is running  [Stop] | Connect                          |
|     http://127.0.0.1:3556/v1  |  OpenAI     http://...:3556/v1   |
+-------------------------------+  Anthropic  http://...:3556      |
| Model                         |  Model id   directllm            |
|  Qwen4-35B-A3B · Q4_K_M       |  API key    none [Generate]      |
|  GPU 36/36 layers · ctx 65536 |  Port       [3556]               |
|  tools: yes   images: yes     |  Network access  ( off)          |
|  [Unload] [Change model...]   |  Set up a code agent ->          |
+-------------------------------+----------------------------------+
| Now    1 running · 0 waiting · 48.2 tok/s decode · 410 prefill   |
|        Since start: 212 requests · 1.9 M prompt · 86 K output    |
|        VRAM 13.1 / 15.2 GiB · RAM free 9.8 GiB · prefix cache    |
+------------------------------------------------------------------+
| Requests                                        [Copy] [Clear]   |
| 14:02:11  Claude Code  /v1/messages   200  18.4K (17.9K cached)  |
|           -> 412 tok · 47 tok/s · 9.8 s · tool_use               |
| 14:01:58  Claude Code  /v1/messages   400                        |
|           the error message                                      |
+------------------------------------------------------------------+
```

**Server card.** One button with the state in words: off, starting, running, or the failure ("Port 3556 is in use") with **Try another port**, which starts on the next free port. The switch is remembered (`serverOn`), so the server is back after a restart or a sign-in start. Stopping while requests run asks first; stopping cancels them.

**Model card.** The model in use with its placement and context (once loaded) or the context planned or promised to an agent (before), the window agents are told, Load now or Unload, and Change model…. Two capability badges are read without loading: `tools` (the chat template takes tool definitions) and `images` (an mmproj is known for the model), because agents need the first.

A line under the card appears when the context does not suit agents. With an agent goal it says what is wrong (slow, short or unfit) and offers **Models for agents…** (the Models page); with a chat goal that gives less than 32,768 tokens it also offers **Reload for agents**, which shows the plan dialog for the agent goal, saves it and reloads.

**Connect card.** The two base URLs differ on purpose: OpenAI clients want the `/v1` suffix, Anthropic clients (Claude Code) want none; showing both removes the most common mistake. The model id shown is the stable alias `directllm`, with the real id in its tooltip. The port box applies on Enter by restarting a running server. When a port or key change makes applied agent configurations stale, a dialog lists them and offers to update them.

**Now card.** Refreshed once a second while the page is visible, from the request observer and `IEngineHost.ReadMemory()`: running and waiting requests, the client that is being read for or answered, the last decode and prefill speeds, VRAM, RAM and the prefix cache, and totals since the server started. A chat turn counts as a request from "Chat".

**Request log.** The last 200 finished requests and the running ones, newest first: time, client (the agent the `User-Agent` maps to, else the header's first token), endpoint, HTTP status, prompt tokens with the part that came from the cache (kept in VRAM, restored from RAM or from disk), output tokens, decode speed, duration, and the finish reason or the error. The log holds metadata only: no prompt, no answer, no header values. It lives in memory and is gone with the process. Copy puts all rows on the clipboard as tab-separated text for bug reports.

Error states of the page:

| State | What shows |
|---|---|
| Port in use | The server card's error with **Try another port** |
| No model in use | The model card offers the top recommendation; the server can still run |
| The model file is gone | The model card says "File not found: choose another model." |
| Load failed | The model card shows the reason and Load now tries again; requests answer 503 `model_load_failed` and retry the load |
| Device lost | The failed request's row carries `device_lost`; the engine recovers by itself |
| Queue full | Rows with 503; the Now card shows 16 waiting |
| Memory pressure | The governor's `InfoBar`, on this page as on the others |

### Agents page

One card per agent of the catalog: those on this PC, then the rest folded under "Not installed (N)" (unfolded when none was found). Above the cards, one strip repeats what an agent needs from the server: running or not, the model, the window and output agents are told, and whether the model takes tools; each missing item comes with its fix (Start the server, Choose a model, Reload for agents, Models for agents…, Change model…).

```
+------------------------------------------------------------------+
| Server running · Qwen4-35B-A3B · window 61440 of 65536 · ...     |
+------------------------------------------------------------------+
| Claude Code            2.1.346 · installed                       |
| Anthropic Messages API                                           |
| [ Launch ]   [ myproject v ]   [ More v ]                        |
| ---------------------------------------------------------------- |
| Claude Desktop         not installed                             |
| [ Save config to import... ]   How to install                    |
+------------------------------------------------------------------+
| Codex                  0.174.0 · installed · config applied      |
| OpenAI Responses API                                             |
| [ Launch ]   [ myproject v ]   [ Revert config ]   [ More v ]    |
| ---------------------------------------------------------------- |
| ChatGPT desktop app (Codex)   installed · connected to DirectLLM |
| [ Restore... ]   [ Open ]                                        |
+------------------------------------------------------------------+
| > Not installed (6)                                              |
+------------------------------------------------------------------+
```

- **Launch** starts the agent in a new terminal window, in a folder, with the endpoint, the key and the model injected into that process only. It is the card's one accent button; the button beside it shows the folder it opens in, and its menu (the last ten folders and **Browse…**) only sets that folder. With no folder yet, Launch asks for one. When the server is off, Launch starts it first. Launch changes no file the user owns; what it will run is under **More > Details** (the command line and the variables, the key masked).
- **Apply config…** writes the agent's persistent configuration so the agent reaches DirectLLM when started from anywhere, after a preview dialog: the file's path, a diff, where the backup goes, and what Revert will do. **Revert config** removes the entry again. The card says "config applied", or "config out of date" with **Update** when the port, the key or the context changed since.
- **More** holds Apply config…, Snippet and Details on a card with Launch; a card without Launch shows Apply config… and Snippet as buttons. Update and Revert are buttons whenever they apply.
- **The desktop app** of an agent has a part of its own on the agent's card.
- **Snippet** shows the same configuration as text to copy, with the path of the file it belongs in; it is the only action for agents whose configuration the app cannot write safely.
- **Room.** A card says how many tokens of conversation are left after the agent's own first prompt, where that prompt was recorded (`BasePromptTokens`), or warns that the window is smaller than it needs. Catalog notes ("Unofficial: …") follow.
- **What an agent is told** depends on the context, so Launch, Apply, Snippet and Export wait for a plan when the model is not loaded and then promise that context to its next load; they are off when there is no model or the plan failed ([Context for code agents](design.md#context-for-code-agents)). An agent launched with a larger window than the model now gives is listed as needing a restart, on the page and in the tray menu.
- **Rescan** runs detection again, versions included. Detection also runs when the page opens, off the UI thread; cards fill in as results arrive.

Error states: the executable disappeared between detection and Launch (the card returns to "not installed"); the terminal could not start (the error with the command line to copy); the configuration file does not parse or changed on disk while the preview was open (nothing is written; Snippet is offered); a Revert whose entry the user has since edited (the diff shows what will be removed and asks).

## Models and loading

### Models page

The code calls it the landing screen (`LandingView`, `LandingViewModel`). It shows:

- **This PC** in one line: adapter and VRAM, RAM, the download volume and its free space, and "calibrated" or "not calibrated".
- **The recommendation**: up to two cards, Most capable and Best experience, or one card titled "Recommended" when they are the same model. Each card has the model's name, its [quantization](#quantization), the download size, the estimated decode speed and the fit in words. A model already on this PC shows **Use** instead of **Download**.
- **New here?**: the starter model (Qwen3-0.6B, about 0.6 GB) while it is not on this PC and not one of the cards. It is the one-click path for a Store reviewer and for anyone who wants to see the app work before a 20 GB download, and it runs on the CPU.
- **Already have models?**: on the first run, an offer to add a folder of GGUF files as a model folder.
- **Browse all models**, **Add from Hugging Face…** and **Open a GGUF…** (a file anywhere, not copied).
- **Downloads**: progress, speed and time left, with Pause, Resume and Cancel. A finished download offers Use.
- **On this PC**: the library, each row with Use.
- **Refresh**.

Download starts on the click, with no confirmation. Use goes through the plan dialog.

**Browse all models** is a dialog with one row per model: name, quantization, size, estimate, fit and Use, Download, the download's progress or Resume. A model with several catalog entries (quantizations, or publishers) has a menu of these variants, and the row's columns and button follow the one shown. The default is an installed variant that runs here, else the highest-ranked one that runs here, else the highest-ranked one; it is marked in the menu, and a PC with room to spare is not moved to Q8_0. A download of a variant that is not shown has its own line in the row.

The dialog filters by family and download size. A model passes when one of its variants does, and then shows a variant that passes; the menu still has them all. Variants below the recommendation's floor, or without the disk space, appear only with "Everything (also models too slow here)" ticked, greyed with the reason. The fit's tooltip has the plan's line and says the speed is for a short context.

The fit is one of five kinds (`FitKind`), from the plan: **VRAM** (every layer and expert on the GPU), **GPU + RAM** (some layers or experts read from RAM), **GPU + RAM + disk** and **RAM + disk** (the plan reads the SSD per token), and **CPU** (no GPU layers, everything from RAM).

### Quantization

The tag is the primary text everywhere, with the file's average width beside it: "Q4_K_M · 4.9 bits/weight". The average is the tensor data's bits over the number of weights, from the tensor table (`QuantMix`), not the file size.

An info button beside it opens the explanation (`QuantInfoViewModel`, `QuantInfoCard`), in a flyout: on hover while the pointer is there (not a tooltip, which Windows closes after a few seconds), and on click, touch or Enter until it is dismissed. The card takes the focus then, so a screen reader reads it:

| Section | Content |
|---|---|
| Title | The tag taken apart (`QuantTag`): "Q4_K_M: 4-bit K-quant, M (medium) mix" |
| Method | How the type that the tag names stores a block of weights, what the prefix or suffix means, and that some tensors may use other types. Fixed text |
| This file | The types by share of the weights, the average width and the size, from the header |
| Cost | One sentence without figures |
| Comparison | The size and both estimates against the model's other variants; absent without one |

- **Method never says which tensors get which type.** Publishers mix differently under one tag: ggml-org's Q8_0 of Qwen4-35B-A3B has 37% of its weights in IQ4_NL (7.1 bits/weight). Only This file, computed, speaks about contents. For a `UD-` tag, Method says that the mix is the publisher's own.
- An unknown tag shows as it is, with This file only.
- No perplexity or percentage quality figures: they depend on the model and the mix, and the app has measured none.

**Names.** A file that is a catalog entry shows the catalog's name with the tag as secondary text; any other file shows its file name (`ModelNames`). When two models on this PC would show the same name, the tag joins it, then the publisher, and for two copies of one file the folder. The full path is in the tooltips. Only the screen uses these names: saved chats, settings and HTTP model IDs keep the path or file name.

A CPU without AVX2 and FMA is not detected at start: the load fails with an `UnsupportedModelException` naming the CPU requirement (`CpuCapabilities`).

### Hardware survey and calibration

The survey (`MachineSurvey.Probe`) uses what the planner uses: the first hardware adapter (opened briefly, nothing allocated), `HardwareInfo.Probe` for VRAM and RAM, the cached calibration (`CostCalibration.TryLoad`), the SSD rates of the download volume where measured, and the volume's free space (`DriveInfo`).

**Calibration comes before the recommendation.** When no calibration matches this machine, the Models page measures it first ("Measuring this PC before recommending a model (a few seconds)…") through the host's queue, because it needs the GPU to itself, then recommends again. When calibration has not run or failed, the recommendation still appears from the fitted default cost model, every speed is labelled "rough est.", and **Calibrate this PC** is offered on the page and in Settings.

The disk class of the download volume is not detected: it counts as an SSD (`DiskKind.Unknown`), and the recommendation's HDD rule applies only when a caller sets the class.

### Recommendation

Every catalog entry gets a plan from the real solver with no file and no network: the catalog stores each file's reduced GGUF header, and `Engine.Plan` builds the inventory from it and runs the solver on this machine (on the CPU when a MoE model is estimated faster there). The plan gives the decode estimate, the fit, and VRAM and RAM use.

The recommendation plans against steadier figures than a load does, so it does not change because a browser is open (`Recommender.Steady`): the adapter's dedicated VRAM as the budget, nothing in use (the planner's margin still applies), and total RAM minus a reserve of the larger of 4 GiB and a quarter of RAM. The plan dialog uses the live figures.

| Pick | Rule |
|---|---|
| **Most capable** | The highest-ranked entry whose counted speed is at least **5 tok/s** (`FloorTokensPerSecond`) |
| **Best experience** | The highest-ranked entry whose counted speed is at least **25 tok/s** (`ComfortTokensPerSecond`) and whose plan reads no disk per token |

- **Rank** is set by hand in the catalog: larger and newer models first, and within a model the default quant before larger ones. Rank encodes quality; the solver supplies speed. When another quant of the picked model is on this PC already, it is preferred.
- **Counted speed** is the estimate times 0.8 (`SafetyFactor`), because an estimate can be wrong on hardware unlike the machines it was fitted on.
- An entry must fit the disk: its size plus 2 GiB (`DiskHeadroom`) free on the download volume, unless it is on this PC already. A plan that reads the disk per token is never picked on an HDD.
- Nothing at 25 tok/s: only Most capable, with "No model reaches a comfortable speed on this PC". Nothing at 5 tok/s: the starter model, with its estimate as it is.
- The thresholds are starting points, not measured preferences.

The recommender also picks a **Best for agents** model from the plan with the agent goal; `dllm recommend` prints it and the app does not show it.

The reason line on a card is the fit in words: "Fits entirely in VRAM", "GPU, experts partly in RAM; no disk reads while writing", "Larger than RAM: reads the SSD while writing", "Runs on the CPU". The number shown is the plain estimate, always marked "est." ("rough est." when uncalibrated), and holds for a short context. The app stores the measured decode speed of the last turn per model file (`measuredSpeed` in `settings.json`) but does not show it.

### Model catalog

`catalog.json`, embedded in `DirectLLM.Models`, lists the models the app offers, one entry per model and quant: id, name, architecture, quant, rank, starter flag, licence, repository, pinned `revision` (a commit), `files` (path, size, SHA-256, reduced header), the mmproj a vision model needs, and `minAppVersion`.

- **`revision` and `sha256`.** A catalog download is verified against a hash that shipped with the app, whichever endpoint or mirror served the bytes.
- **`header`** is the file's GGUF header reduced (string arrays such as the vocabulary emptied, long strings such as the chat template cut, the tensor table with its original offsets kept), gzipped and base64: 10-30 KB per file. `GgufFile.FromHeaders` opens it as a header-only model, so each build derives the inventory with its own planner code; a test checks that the inventory and plans from the stored headers equal those from the files.
- **`files`** is a list, so a split GGUF is one entry.
- Entries whose architecture this build does not know, or whose `minAppVersion` is newer than the app, are ignored, so the file is safe to update ahead of the app.
- `dllm dev catalog <sources.json>` writes it: it resolves each source's commit, sizes and hashes with the Hub API and fetches the headers with range requests; `--verify` checks a catalog against the Hub.
- An override file, `%LOCALAPPDATA%\DirectLLM\catalog.json`, wins when it exists and parses (for manual updates and tests). Otherwise a model arrives with an app update.

**Add from Hugging Face.** A dialog with one text box that takes what `dllm pull` takes: `owner/repo` (the usual case), `owner/repo:QUANT`, or a `huggingface.co` or `hf.co` link to a repository or a file. **List files** resolves the revision to a commit and lists the repository's GGUF models by size, each with its tag, size and file name (split files grouped as one model, because the engine loads them; mmproj and draft files left out). For the chosen one it reads the header separately (a few MiB, through `RemoteModel.FromChoiceAsync`), checks the architecture and tensor types against this build, refuses an unsupported file with the reason before anything large is downloaded, and shows the plan's estimate and fit and the [quantization](#quantization)'s explanation. When the input names no quant or file, one model is marked Recommended and preselected (`RepoFiles.Recommended`): the Q4_K_M when there is exactly one, else the smallest whose tag is at least 4 bits wide, else the smallest; the mark goes when the header says that this build cannot run it. A file the catalog lists downloads as the catalog entry (pinned commit, with its mmproj). Any other is verified against the hash the endpoint reports, which catches corruption but not a dishonest mirror, and is marked "Not from the DirectLLM catalog".

### Downloader and model folders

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

### Loading on first use

Nothing loads when the app starts, with or without the window. The model in use loads on the first thing that needs it: the first chat message, the first HTTP request that needs a model, or **Load now** (model menu, Server page, plan dialog, tray). A message that triggers the load shows "Loading …" where the answer will appear; no plan dialog gets in the way, because the plan was shown when the model was chosen.

The load runs on the host's queue. A determinate bar in the status bar follows `EngineOptions.LoadProgress`.

Host states (`HostState`): `NoModel`, `Unloaded` (a model is in use but not in memory), `Calibrating`, `Loading`, `Ready`, `Generating`, `Failed`. The status bar, the input box, the Models page and the tray bind to it. There is no recovering state: device recovery happens inside the engine, which raises `EngineFaultedException` only when nothing builds.

## Status bar

Left to right:

| Item | Source | Update |
|---|---|---|
| State and load bar | host state, `InferenceQueue` waiting and busy | on change |
| Placement ("GPU 36/36 layers", "CPU, 8 threads"), memory, context and load time | the load's `LoadSummary` | on load |
| VRAM used of the DXGI budget (a button) | `MemoryStatus.Snapshot` | every second while the window is visible |
| RAM free | `MemoryStatus.Snapshot` | same |
| Speed: live while generating, the last turn's otherwise | the view model; `GenerationStats` at the end | while generating |

`Engine.MemoryStatus` is the call `/health` uses, read without waiting for a running request. The timer stops while the window is hidden, so the tray-only mode does no polling.

The VRAM button opens the memory governor's full report: budget, physically free, our dedicated and shared bytes, demoted bytes, expert-cache pages live and total, the governor's checks and releases, its last action and when. The VRAM item gets a warning sign while something of ours is demoted to system memory.

**Governor events.** When the governor acts, an `InfoBar` above the status bar says so in words for 15 s, for example "DirectLLM released 2.0 GiB of cache pages and is running slower: 3 of 5 cache pages left." `MemoryEventText`, a small unit-tested formatter, turns the engine's `MemoryEvent` into the sentence.

**Device loss.** The engine recovers by itself; the turn that hit it fails, and its error shows in the transcript.

## Tray and server

### Tray icon and menu

The icon is the app icon's bottle as a one-colour glyph (`assets/app-icon`), black on a light taskbar and white on a dark one, with four states drawn in the glyph itself rather than in colour: a solid bottle with the star cut out (the server listens and a model is in use), an empty bottle (the server is off, or there is no model), an empty bottle with a small star (loading or generating), and an empty bottle with an exclamation mark (an error). The tooltip has the model and its state, the server status and the last decode speed.

`Platform.TrayIcon` loads `Assets\tray-light*.ico` or `tray-dark*.ico` with `LoadImage` at the small-icon size (`SM_CXSMICON`: 16 px at 100%, 20 at 125%, 24 at 150%; each .ico has the pixel-fitted drawings for those sizes). The taskbar follows the system theme, not the app's, so the choice comes from `SystemUsesLightTheme` under `HKCU\Software\Microsoft\Windows\CurrentVersion\Themes\Personalize`, read again when a `WM_SETTINGCHANGE` names `ImmersiveColorSet` (a hidden top-level window on the UI thread receives the broadcast). `TrayGlyph` in App.Core maps the state and the theme to the file name.

The menu, built by `TrayViewModel`:

```
DirectLLM - Qwen3.5-9B (not loaded)    disabled: model and state, or "No model"
Listening on 127.0.0.1:3556            disabled status line
                                       (a disabled line per launched agent that needs a restart)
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
* Qwen3.5-9B · Q4_K_M                  models on this PC, up to 5; * = in use
  Qwen3-0.6B · Q8_0
  More models...                       opens the Models page
-----------------------------------
v Start at sign-in                     disabled in the unpackaged build
Quit DirectLLM
```

The menu is flat on purpose: H.NotifyIcon's native popup mode does not clearly support submenus. An agent appears in it only after its first Launch from the window, so the folder is known and the tray never opens a picker.

### Lifecycle

| Event | Result |
|---|---|
| Normal launch | The window opens on the Server page; the tray icon appears; nothing is loaded; the server listens if it was on last time |
| First launch ever | The same, with the server off. It starts on the user's first click on Start or Launch, and is remembered from then on |
| Launch at sign-in (startup task) or `--tray` | No window. The server listens if it was on. Nothing is loaded, unless "load the model when the server starts" is on |
| Server start with "load the model when the server starts" | The load is enqueued as Load now does; a failure shows as a failed load, and the server keeps listening |
| First HTTP request that needs the model | The model loads, then the request runs |
| N idle minutes with "unload after N idle minutes" on | The model is unloaded through the queue (`IdleUnloader`, checked once a minute, in the tray too; idle means loaded, no request running or waiting, no chat turn); the next request loads it again. Agents then pay the load and a full prefill, which is why it is off by default |
| Second launch | One process per data folder (`AppInstance.FindOrRegisterForKey`, keyed by a hash of the folder): the second launch hands its activation to the running one, which shows its window, and exits |
| Window closed with the server on or a download running, "keep running in the tray" on | The window hides; the first time, a notification says DirectLLM is still running in the tray |
| Window closed otherwise | The app quits |
| Quit DirectLLM | Removes the tray icon, stops the server, disposes the engine and the services, exits. Asks first only when a desktop app is connected. Agents the app launched are separate processes and keep running; their next request fails to connect |
| Launch of an agent | The server starts if it is off. The app keeps no handle on the agent: it is the user's terminal |

Choosing another model in the tray menu makes it the model in use with no plan dialog (there is no window) and loads nothing until the next use or Load now. A model change while an agent session is open is allowed: the agent's next request runs on the new model, because the server does not match the request's model name.

### Notifications

Windows app notifications through `AppNotificationManager`, which works packaged and unpackaged (not elevated). The app sends four kinds: a download finished, a model loaded, a load failed, the server started; plus the one-time "still running in the tray". None is sent while the window is in the foreground (the window shows the same thing), and the same kind at most once every 10 s. Where toasts are not available (an elevated process, a failed registration, a toast Windows did not show) the tray balloon carries the same text.

### One engine, loaded on demand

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
| `GET /v1/models` | Answers at once with the id of the model in use and `directllm`. Never loads: clients poll it, and a poll must not fill the VRAM |
| Generation and tokenizer endpoints | Load the model, waiting in the queue, then run |
| The same, with no model in use | `503`, code `no_model`, "choose one in DirectLLM" |

The first request waits for the whole load: seconds for a small model, possibly a minute for a 20 GB one from a cold disk. A streaming request gets its response headers at once and the server's keep-alive comments every 10 s while it waits, so SSE clients do not time out. A non-streaming client with a short timeout fails its first call and succeeds on the retry, because the load continues. A failed load answers `503` with code `model_load_failed` and the reason.

Changing the model in use takes effect for the next job; the old model is released by a job of its own, and the server keeps listening throughout. Starting and stopping the server does not touch the engine.

### Request queue

The server runs requests one at a time from a bounded FIFO queue (`InferenceQueue`) and returns 503 with `Retry-After` when more than 16 are waiting. The chat page enqueues its turns in the same queue.

- Order is arrival order. A chat turn behind three HTTP requests waits for them, and says so.
- Whichever client comes first while the model is unloaded triggers the load; everything behind it waits for the same load.
- A chat turn never gets a 503: the app enqueues through a path that ignores the capacity (one extra waiter at most, because the input box allows one pending turn per conversation).
- Stop cancels only the chat's own job. Cancelling the job that triggered a load does not cancel the load.

### Network binding and the API key

- By default the server binds to `127.0.0.1` only, with the server's Host-header check (localhost, 127.0.0.1, ::1) and CORS off. A page on another origin cannot read responses, and a DNS-rebinding page fails the Host check.
- **Network access (listen on ::)**, a switch on the Server page, binds every interface, IPv4 and IPv6 (`IServerControl.AnyAddress` as the `address` of `StartAsync`). Turning it on asks first. An API key is then required: one is generated if none is set, and it cannot be cleared while the switch is on. The page lists up to four LAN URLs and says what to answer when the Windows firewall asks. The Host-header check applies to loopback binds only. There is no TLS.
- **API key**: optional on loopback. When set, every endpoint except `/health` requires it. Generate makes 32 random bytes as base64url. It is stored encrypted with DPAPI (current user) in `settings.json`, as is the Hugging Face token.
- Without a key, any process of any user on the machine can use the endpoint, as with `dllm serve`.

An agent inside WSL 2 reaches a Windows loopback server only with WSL's mirrored networking mode, and an agent on another PC not at all; both need Network access. The Agents page serves Windows agents only, and those keep `127.0.0.1` whatever the switch says.

### Request observer

The dashboard and the request log get structured events through `IRequestObserver` (`src/DirectLLM.Hosting/RequestObserver.cs`): `Started` (id, time, method, path, user agent), `Progress` (the phase `Queued`, `Loading`, `Prefill` or `Decode` and the token counts, at most four times a second per request) and `Finished` (status, error code and message, finish reason, `GenerationStats`, duration).

- One middleware in the server (`RequestObservation`) reports every endpoint except `/health`, `/v1/models` and CORS preflights: pollers would fill the log. `Finished` is raised exactly once per `Started`, on every path: success, an error answer, cancellation by the client (recorded as 499 `client_closed`), device loss, a failed load, a server stop. An observer that throws never fails the request.
- The records carry no request or response text and no header value except the `User-Agent`.
- `HostedServer` is built with the observer; `dllm serve` passes none.
- `RequestLog` (App.Core) implements it: a ring of 200 records, the running requests, counters since the server started, and a `Changed` event at most every 250 ms. `ChatViewModel` reports the chat's turns to the same log.
- `ServerDashboardViewModel` reads `RequestLog` and `IEngineHost.ReadMemory()` on the window's one-second timer, which stops while the window is hidden.

### Chat and agents on one engine

An agent session beside the chat is the normal case, and both use one session:

- **The KV prefix.** An agent's prompt is 7,000 to 20,000 tokens of system text and tool definitions before the first user word, reused from the KV cache on every later request of that session. A chat turn in between replaces the session's prefix; the prefix cache ([design-prefix-cache.md](design-prefix-cache.md)) parks it in RAM, and the agent's next request restores it in a fraction of a second instead of reading its whole prompt again.
- **Background requests of the agent itself** (titles, the auto-mode classifier) hit the same session and are handled the same way.
- **Order.** First in, first out. A chat turn behind an agent request waits and says so, and the other way round.
- **Tools.** The chat's three built-in tools stay in the chat. Agents bring their own tools through the API; the app runs none for them.

## Architecture

### Packaging modes

WinUI 3 on the Windows App SDK 2.7.2 (the 2.x line is supported until 2027-04-29), one project with two modes. The commands are in [`reference.md`](reference.md#desktop-app) and [`reference.md`](reference.md#msix-package).

| | Development | Release |
|---|---|---|
| Build | `dotnet build` / `dotnet run --project src/DirectLLM.App` | `tools\pack-msix.ps1` (`WindowsPackageType=MSIX`, `GenerateAppxPackageOnBuild=true`) |
| `WindowsPackageType` | `None` (the project default) | `MSIX` |
| Identity | none | from `Package.appxmanifest` |
| Output | a folder with `DirectLLM.App.exe` | one `.msix`, about 105 MB |

Project settings that matter:

- `<RuntimeIdentifier>win-x64</RuntimeIdentifier>` and `<Platforms>x64</Platforms>` in the project, so no `-p:Platform=x64` is needed and `dotnet build` at the solution root builds the app, XAML compiler included, with no Visual Studio.
- `WindowsAppSDKSelfContained=true` copies the Windows App SDK next to the exe: no runtime installer and no bootstrapper on any machine.
- `SelfContained=true` (.NET) in the package, because a Store user has no .NET 10 runtime; the server's ASP.NET Core framework is carried too.
- `EnableMsixTooling=true`: single-project MSIX, no packaging project.
- The app references the SDK's component packages (`Microsoft.WindowsAppSDK.WinUI`, `.Foundation`, `.Runtime`, `.DWrite`), not the `Microsoft.WindowsAppSDK` metapackage, whose ML and AI parts bring a second `DirectML.dll` to where the engine's goes.
- `UapAppxPackageBuildMode=StoreUpload` fails under the dotnet CLI (the `WinAppSdkCreateAppStoreContainer` task cannot load `System.Security.Permissions`). The `.msix` is built before that task, and Partner Center accepts a plain `.msix`; the cost is no symbols for Store crash analytics.
- The app must not be started with `dotnet exec`: WinUI resolves its resources relative to the process path.

With the display off (power saving), the compositor does not compose a WinUI window's content, so `PrintWindow`, a screen copy and Windows Graphics Capture all capture an empty white area. `tools/AppShot` and `tools/app-screenshot.ps1` turn the display on before capturing.

### Engine in-process

The engine and the server run in the app's process, so the window reads memory status, queue, load progress and plans directly. The price is crash isolation: an engine crash (a driver access violation, an OOM) takes the window with it. That is softened by saving conversations after every completed message and by the logs: a rolling `logs\app.log` and a `logs\crash-*.log` per crash, written by handlers for unhandled and unobserved exceptions on every thread. The host interface (`IEngineHost`) is the seam where an out-of-process host could replace it without touching the view models.

All engine calls run off the UI thread; generation runs on the queue's worker.

### Tray icon library

H.NotifyIcon 2.4.1 (the core package, MIT) with the native popup menu, behind `Platform.TrayIcon`; it creates the icon without a window, so a tray-only start works. A Win32 implementation can replace it behind the same class.

Windows ties the icon's "always show" setting to the exe path, which changes with each MSIX version, so that choice may not survive updates.

### View models

CommunityToolkit.Mvvm (`ObservableObject`, `[ObservableProperty]`, `[RelayCommand]`, source-generated). No DI container: `AppServices` builds the host, the server, the stores, `ModelService` and the view models by hand, once per process; the window and the tray are two views of them.

The view models live in `DirectLLM.App.Core`, a `net10.0` library with no WinUI reference. They take an `IUiDispatcher` (`Post(Action)`) instead of `DispatcherQueue`, an `IClock`, and interfaces for dialogs and file pickers, the clipboard, notifications, secrets and startup registration. That is what makes them testable from xunit.

### Markdown rendering

The renderer covers what chat answers use: paragraphs, headings, emphasis and strikethrough, inline code, fenced code, lists, block quotes, links (opened in the browser after confirming the URL), thematic breaks and pipe tables. Raw HTML is shown as text. No images, math or syntax highlighting.

`MarkdownBlocks.Parse(text)` in App.Core parses with Markdig and returns plain block records (`MdBlock`: kind, source, inlines, language, code), unit-tested including the streaming case (an unclosed fence is one open code block). The WinUI side (`MarkdownView`) turns records into controls and keeps the controls of a block whose source did not change, so a streaming answer rebuilds only its last block.

### Persistence

App data is under `%LOCALAPPDATA%\DirectLLM\` (`AppPaths`; `--data-dir` moves it, `models.json` included); models are in the download folder and the model folders.

```
%LOCALAPPDATA%\DirectLLM\
  settings.json          model in use, opened files, load options (LoadSettings), port, API key (DPAPI),
                         network access, server on, keep in tray, load at server start, idle unload, tools,
                         language, Hugging Face endpoint and token (DPAPI), mmproj per model,
                         measured speed per model, recent agent folders and launched agents
  agents\applied.json    the agent configurations the app wrote
  agents\backups\        the files as they were before each write
  agents\                app-owned files a launch passes to an agent
  catalog.json           optional override of the embedded catalog
  conversations\<id>.json   one file per conversation
  conversations\images\  attached images, once each, named by hash, pruned when no conversation uses them
  logs\app.log           rolling, 2 MiB, the previous kept as app.1.log
  logs\crash-*.log       one per crash, the last five kept
  calibration\, shaders\, hot-experts\, prefix-cache\   the engine's caches (CachePaths)

%USERPROFILE%\DirectLLM\
  models.json            download folder and model folders, shared with dllm
  models\<owner>\<repo>\ downloads, with .part files and their .part.json sidecars
```

- **Conversation format**: `{ schema, id, title, titleSet, created, updated, reasoning, messages: [{ role, content, images?, reasoning, toolTurns?, thoughtSeconds, stats, error, notice?, model, time }] }`. The app stores what it shows (thinking time, stats, errors); the chat pipeline builds the prompt from it. `toolTurns` keeps an answer's tool steps (assistant calls and tool results) so a reopened conversation continues with them. `ConversationStore` skips files whose `schema` is newer than the build's.
- **Writes**: whole files through a temporary file and a rename (`AtomicFile`), after each completed or stopped answer, not token by token.
- **In the package**: a packaged app's writes under `AppData\Local` are redirected to `%LOCALAPPDATA%\Packages\<package>\LocalCache\Local\DirectLLM` and removed on uninstall, which is what Store policy 10.2.7 (clean uninstall) expects. So the packaged app and an unpackaged `dllm` do not share calibration files or settings; they do share `models.json` and the models, which are outside `AppData` for that reason. The package folder is read-only; the engine's shader cache tolerates an unwritable location.

### Project layout

```
src/
  DirectLLM/            engine
  DirectLLM.Models/     net10.0, references DirectLLM; no UI, no ASP.NET
                        Catalog, Recommender (survey, picks, fit), HuggingFaceClient, Downloader,
                        ModelReference, RemoteModel, ModelLibrary, ModelLocations, catalog.json
  DirectLLM.Hosting/    net10.0, references DirectLLM and DirectLLM.Models
                        EngineHost, IEngineHost, IServerControl, engine source, LoadedModel,
                        InferenceQueue, IRequestObserver, LoadSettings, PlanSummary, LoadSummary,
                        AgentWindow, AutoCalibration,
                        Chat/ (ChatTurnBuilder, ChatRunner, ThinkParser, ToolCallParser, filters, Tools/)
  DirectLLM.Server/     references Hosting; DirectLlmServer, HostedServer (the app's server)
  DirectLLM.Cli/        dllm, including pull, recommend and dev catalog over DirectLLM.Models
  DirectLLM.App.Core/   net10.0; references Hosting, CommunityToolkit.Mvvm, Markdig
                        ViewModels/, Storage/ (ConversationStore, SettingsStore, AppPaths),
                        Markdown/ (MarkdownBlocks),
                        Services/ (interfaces, ModelService, RequestLog, IdleUnloader),
                        Agents/ (AgentCatalog, AgentDetector, LaunchPlan, AgentEndpoint, ContextPromise),
                        Agents/Config/ (ConfigPatch, JsoncEditor, MarkedBlock, CodexDefaultPatch,
                        AppliedConfigStore),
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

`DirectLLM.Models` sits below Hosting so that `dllm pull` and `dllm recommend` need neither ASP.NET nor a UI; it uses the engine only for the GGUF reader, `ModelInventory` and the solver. `PlanSummary` and `LoadSummary` give the plan dialog, the status bar and the CLI the same facts and the same "Loaded …" line. App.Core references Hosting and not the server, which is why the observer and server-control interfaces are in Hosting.

### Localization

The UI is in English (the source), Simplified Chinese (`zh-Hans`), Traditional Chinese (`zh-Hant`, Taiwan usage) and Japanese (`ja`). The strings are in `src/DirectLLM.App/Strings/<language>/Resources.resw`, the Windows App SDK's resource format: the build compiles them into `resources.pri`, XAML elements take theirs through `x:Uid` (`Server_StartButton.Content`, `X.[using:Microsoft.UI.Xaml.Automation]AutomationProperties.Name`), and code asks `Loc.Get("Key")` or `Loc.Format("Key", args)` (composite format, `{0}`).

`Loc` lives in App.Core, which has no WinUI: it reads an `IStringProvider`. The app sets it at start to one over the Windows App SDK's `ResourceLoader`, so code and `x:Uid` read the same `resources.pri` in the same language. App.Core embeds the English `.resw`, its default provider, and the fallback for a key a provider lacks: view models show English in tests, and the tests assert English text.

The language is the Windows display language (MRT matches `zh-CN` to `zh-Hans`, `zh-TW` to `zh-Hant`, anything without strings to English) unless Settings > Language (`language` in `settings.json`) or `--lang` names one. The app applies it once, before the first window: `ApplicationLanguages.PrimaryLanguageOverride` for MRT and `CultureInfo.CurrentUICulture`; a change applies at the next start, as the setting says. Numbers and dates keep the regional format. Product names, model ids, commands, paths, API paths, environment variables and protocol names stay as they are in every language; messages from the engine (an exception's text inside an app sentence) stay English. Logs and what the app writes into agents' configuration files are not localized. The MSIX manifest's description is `ms-resource:AppDescription` and its languages `x-generate` (one per `Strings` folder).

`LocalizationTests` checks that every language has exactly English's keys, none empty, with the same placeholders, that every key the code (`Loc.Get`/`Loc.Format` literals) and the manifest use exists, that every `x:Uid` has keys, and that no key is unused.

## Microsoft Store

What the package does and what Store policy (Store Policies 7.20) asks of it. The app is [in the Store](https://apps.microsoft.com/detail/9NBG99WDNF59); what is left is on the [roadmap](roadmap.md#release).

The submission in Partner Center has listings in en-US, zh-Hans, zh-Hant and ja, an IARC rating of 3+, the generative-AI disclosure, the privacy policy as a text in its Properties, and certification notes that explain `runFullTrust`. `tools\pack-msix.ps1 -Store` builds the upload.

### Package and manifest

A full-trust (medium integrity) packaged desktop app: WinUI 3 apps packaged as MSIX run at medium integrity, not in an AppContainer. `Package.appxmanifest` declares `runFullTrust`, `TargetDeviceFamily Windows.Desktop` with `MinVersion 10.0.19041.0`, and the `windows.startupTask` extension. The identity (`63575stdlib.DirectLLM`, publisher `CN=818DF042-6AA0-4023-9048-18A87D80B6D3`) is the one Partner Center assigned to Store ID `9NBG99WDNF59`. The logos are the app icon rendered by `assets/app-icon/render.ps1` and committed in `src/DirectLLM.App/Assets` (the build does not run the renderer): the manifest names `Square44x44Logo.png` and the others without qualifiers, and the resource index resolves them to the `scale-` files and to `Square44x44Logo.targetsize-N` (with its `altform-unplated` and `altform-lightunplated` copies) for the taskbar, Start and Explorer. The unpackaged build embeds `DirectLLM.ico` in the exe (`ApplicationIcon`, which notifications use as well) and sets it on the window (`AppWindow.SetIcon`).

- **Identity** (`Name`, `Publisher`, `PublisherDisplayName`) must match exactly what Partner Center assigns to the reserved app name.
- **Version**: the fourth part stays 0 (the Store reserves it). `tools\pack-msix.ps1` writes `VersionPrefix` from `Directory.Build.props` as `a.b.c.0`.
- **Signing**: not needed for the Store, which re-signs packages. The script can sign with a certificate or a self-signed test certificate for local installs.
- **Architecture**: x64 only (the engine needs AVX2). No bundle: single-project MSIX does not produce bundles and one architecture does not need one.
- **Size**: far below the 25 GB limit; models are not in the package.

### Capabilities

| Capability | Declared | Why |
|---|---|---|
| `runFullTrust` (restricted) | Yes | A medium-IL app needs it. The tray icon, Kestrel, D3D12 and file access need nothing more |
| `internetClient`, `internetClientServer`, `privateNetworkClientServer` | No | They apply only to AppContainer apps; a medium-IL app runs as the user, with Network access on too |
| `broadFileSystemAccess` (restricted) | No | It widens `Windows.Storage` APIs, which the app does not use for model files |

`runFullTrust` needs approval at submission: explained on the Submission options page in Partner Center, in one sentence (a WinUI 3 desktop app that uses Direct3D 12 and hosts a local HTTP server); it may add review time and is generally not repeated for updates.

### GPU and D3D12 in the package

The packaged process is an ordinary medium-integrity Win32 process, so D3D12, DXGI, DirectML, DXC shader compilation, PDH counters, memory-mapped files and unbuffered reads work as in `dllm.exe`. `DirectML.dll`, `dxcompiler.dll` and `dxil.dll` load from the package folder, next to the exe; the shader cache and calibration files land in the redirected `AppData`.

Two policy points for review: `D3DKMTQueryStatistics`, which the memory probe uses for demoted bytes, is an undocumented API guarded by a layout check and the `DLLM_KMT` switch (policy speaks about unsupported APIs only for changing Windows settings, 10.2.8; if certification objects, the Store build turns it off and PDH still shows demotion a second later). Shaders are compiled at run time from sources embedded in the app, which does not change the described functionality (10.2.2).

### Loopback in the package

- The tray icon is plain `Shell_NotifyIcon` and needs only full trust.
- Kestrel on 127.0.0.1 needs no capability and no loopback exemption: network isolation is an AppContainer mechanism. Checked on 2026-12-11 on the dev machine: an unpackaged `curl` reached `/health` and `/v1/models` of the registered package's server with nothing declared.
- A client that is itself an AppContainer app (a UWP app, a sandboxed extension host) cannot reach any loopback server without its own exemption. That is the client's limit.

### Model files and the package

- Models stay outside the package: packages are read-only after install, and a 20 GB model does not belong in one.
- The user picks files and folders with the WinRT pickers initialised with the window handle (`InitializeWithWindow`); the app then opens the path with ordinary .NET file APIs. A full-trust packaged app may read and write outside the package wherever the user has permissions, so reopening a model next week needs no stored permission token.
- The download folder and the model folders are the only folders scanned; other models are the files the user opened.

### Start at sign-in and updates

**Startup.** `IStartupRegistration` has two implementations (`StartupRegistration`).

- **Packaged**: the manifest's `windows.startupTask` (`DirectLLMStartup`, `Enabled="false"`), enabled through `StartupTask` when the user ticks the box in Settings or the tray. A packaged desktop app's `RequestEnableAsync` shows no consent dialog; the user stays in control through Settings > Apps > Startup and Task Manager, and a task the user disabled there cannot be re-enabled by the app (`DisabledByUser`), so the setting then says where to turn it back on. Starting disabled and enabling only on the user's click satisfies policy 10.2.8 (consent before changing the user's Windows experience).
- A startup activation (`ExtendedActivationKind.StartupTask`) starts the app in the tray with no window, as `--tray` does; the server listens if it was on, and nothing loads by default, so starting at sign-in costs the process's own memory and no VRAM until something calls the endpoint.
- **Unpackaged** (development): no startup task; the setting is disabled with a note that it works in the installed app. `--tray` simulates the startup launch.

**Updates.** The Store delivers them; the app has no updater and must not have one. Each submission needs a higher `a.b.c` and passes certification again. Windows normally updates a packaged app when it is not running, and a tray app that starts at sign-in almost always is, so updates may arrive late.

### Certification and policy notes

| Policy | What it asks | How the app meets it |
|---|---|---|
| 10.1.1 | Metadata describes features and important limitations; the value is clear on first run | The description's first lines: runs language models on this PC, downloads them from Hugging Face (several GB) or opens your own GGUF files, needs an x64 CPU with AVX2, a D3D12 GPU recommended |
| 10.1.2 | Fully functional | The starter model in one click; the certification notes say: start, Download on the starter line, type a message. It runs on the CPU, so a reviewer needs no GPU |
| 10.2.2 | No dynamic code that changes the described functionality | No plugins, no downloaded scripts; a GGUF is data |
| 10.2.4 | Dependencies on other services disclosed at the beginning of the description | The model download and its source are in the first sentences |
| 10.2.7 | Clean uninstall | App data is in the package's redirected storage |
| 10.2.8 | Consent before changing Windows settings | Start at sign-in is off until the user turns it on |
| 10.4.1 | Detect an incompatible device at launch and say what is required | Not at launch: a CPU without AVX2 and FMA is named when a load fails ([roadmap](roadmap.md#app)) |
| 10.4.2 | Start promptly, stay responsive, shut down gracefully, handle exceptions | No engine call on the UI thread; load and calibration run on the queue; exception handlers on every thread log and keep the window where they can |
| 10.5.1 | A privacy policy for Win32 products | No account, no telemetry; conversations stay in local files; the only outbound requests are model downloads from Hugging Face or the endpoint the user sets (and, with tools on, the pages `fetch_url` reads); the app reads the listed agents' configuration files to detect them and writes them only when asked |
| 11.11 | An IARC age rating from the questionnaire | Answered for an app whose content comes from a user-chosen model |
| 11.16 | Generative-AI content: disclose it in the metadata and Partner Center, keep it within policy, and give users a way to report inappropriate content to the developer | The listing states that answers are AI-generated; the app has no report action yet ([roadmap](roadmap.md#release)) |

The app filters no output, so keeping content within policy (11.16) rests on the catalog: general-purpose assistant models from their original publishers, with their licences. The position for the certification notes: the app is a runtime, its catalog lists only such models, and any other model is one the user chose to add.

Before each submission: the Windows App Certification Kit on the package, and the manual checklist under [Testing](#testing) on the installed package.

### Policy on model downloads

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

### Agents and the package

- **Policy.** Launching a program the user installed, on a click, is ordinary for a full-trust app. Writing another program's configuration is covered by the consent rule (10.2.8): it happens only from the preview dialog's confirm button (or, for removal, from Remove all in Settings), never at install, start or update, and Revert undoes it. The app installs no agent and offers no installer (10.2.3); "How to install" opens the vendor's page in the browser.
- **Package context of a launched agent.** A process started by a packaged app inherits the package context, and its writes under `AppData` are redirected to the package's storage. An agent that keeps state there (opencode and Crush under `%LOCALAPPDATA%`) then runs on a private copy of its state. The launcher does nothing about it yet, and Launch is not tested from the installed package ([roadmap](roadmap.md#app)); the way out is `CreateProcess` with `PROC_THREAD_ATTRIBUTE_DESKTOP_APP_POLICY` and `PROCESS_CREATION_DESKTOP_APP_BREAKAWAY_ENABLE_PROCESS_TREE`.
- **Configuration files under `AppData`.** For the same reason the packaged app cannot edit a file under `%APPDATA%` or `%LOCALAPPDATA%` in place (Zed's `settings.json`): its write lands in the package's copy. It offers the snippet instead; the unpackaged build writes such files directly. Files under `%USERPROFILE%` outside `AppData` are not redirected, and every agent with Launch keeps its configuration there.

## Agent integration

### Agent catalog

`AgentCatalog` (App.Core, `Agents/`) is a fixed list of `AgentDefinition` records in code: id, name, the API it uses, its detection probes, whether it needs tool calling, the size of its own first prompt, its `User-Agent` prefix for the request log, how to build its launch, its configuration patch or snippet, its notes and its documentation link. Adding an agent is adding a record and its golden files. The catalog is code, not a downloaded file: a remote list that says which programs to start and which files to write would be a way to run code on every user's PC.

The facts below come from each agent's documentation or source and, where the text says so, from runs. Agent tools change monthly; the recorded requests under `tests/DirectLLM.Server.Tests/Fixtures/Agents` keep the server's side honest. "On PATH" includes the known folders listed under [Detection](#detection).

| Agent | Detection | Launch | Persistent configuration | API |
|---|---|---|---|---|
| **Claude Code** | `claude` on PATH | Variables and an app-owned settings file | Snippet only: the `env` block of `%USERPROFILE%\.claude\settings.json` redirects every Claude Code session | Anthropic Messages |
| **Codex** | `codex` on PATH or in `%LOCALAPPDATA%\Programs\OpenAI\Codex\bin` | `-c` overrides, no file | A profile file, `%USERPROFILE%\.codex\directllm.config.toml` (Codex 0.134 or later) | OpenAI Responses (its only wire API) |
| **opencode** | `opencode` on PATH; the major version decides the schema | `OPENCODE_CONFIG_CONTENT`, with `--standalone` for v2 | A `directllm` provider in `%USERPROFILE%\.config\opencode\opencode.jsonc` if it exists, else `opencode.json` (`provider` in v1, `providers` in v2) | OpenAI Chat Completions |
| **Crush** | `crush` on PATH | `CRUSH_GLOBAL_CONFIG` and `CRUSH_GLOBAL_DATA` at app-owned folders | `providers.directllm` in `%USERPROFILE%\.config\crush\crush.json` | OpenAI Chat Completions |
| **Grok Build** | `grok` on PATH, in `GROK_BIN_DIR` or `%USERPROFILE%\.grok\bin` | Variables and `--model directllm` | A `[model.directllm]` table between DirectLLM's markers in `config.toml` of `GROK_HOME` or `%USERPROFILE%\.grok` | OpenAI Chat Completions |
| **DeepSeek Harness** | `dsh` on PATH (its desktop app puts it there from its menu) | `dsh web --patch <app-owned yml>` | A provider row between DirectLLM's markers in `cordis.patch.yml` of `DSH_HOME` or `%USERPROFILE%\.dsh` | OpenAI Chat Completions |
| **Claude Code for VS Code** | The extension folder `anthropic.claude-code-*` | None | Snippet: `claudeCode.environmentVariables` for VS Code's settings | Anthropic Messages |
| **Zed** | `%LOCALAPPDATA%\Programs\Zed\Zed.exe` | None (no per-launch provider) | `language_models.openai_compatible.directllm` in `%APPDATA%\Zed\settings.json` (snippet in the packaged app); the key through `DIRECTLLM_API_KEY` or Zed's own key store | OpenAI Chat Completions |
| **Kilo Code** | `kilo` on PATH or its extension folder | None | `provider.directllm` in `%USERPROFILE%\.config\kilo\kilo.jsonc` | OpenAI Chat Completions |
| **Continue** | `cn` on PATH or the extension folder `continue.continue-*` | None | Snippet for `%USERPROFILE%\.continue\config.yaml` (a merge into a YAML list is not safely reversible) | OpenAI Chat Completions |
| **Cline** | `cline` on PATH or the extension folder `saoudrizwan.claude-dev-*` | None | Snippet: the fields of its OpenAI Compatible provider (its file's schema is undocumented) | OpenAI Chat Completions |
| **GitHub Copilot Chat** | VS Code itself (`code`) | None | Snippet for `chatLanguageModels.json` (Custom Endpoint; the key sits in VS Code's secret storage) | Chat Completions, Responses or Messages |

An agent that cannot use this server is not on the page: a card whose only content is "not supported" helps nobody. That leaves out Gemini CLI and Antigravity's command line (Gemini API only), Antigravity's desktop app (takes no other server), Cursor (the vendor's servers call the model) and Roo Code (archived 2026-05).

The first six get Launch and are the release's test matrix. The launch recipes of Claude Code, Codex, opencode and Crush were run against the server; Grok's and DeepSeek Harness's, and the persistent files of opencode 2, Crush, Kilo Code and Grok, are from documentation or source and not run yet ([roadmap](roadmap.md#app)).

### Launch

Launch builds a `LaunchPlan` (executable, arguments, variables, working folder, app-owned files to write first) from the agent's definition and an `AgentEndpoint`, and hands it to `ITerminalLauncher`. The command uses the executable detection found, so an agent in a known folder that is not on the PATH starts too.

**`AgentEndpoint`** is what every builder reads: the OpenAI base (`http://127.0.0.1:3556/v1`), the Anthropic base (`http://127.0.0.1:3556`), the API key (the literal `directllm` when none is set, because most agents refuse an empty key), the model alias, the window and output limit ([Context for code agents](design.md#context-for-code-agents)), and whether the model takes tools and images.

**The terminal.** The launcher starts `cmd.exe /d /k <agent command>` as a child process with the plan's variables in its environment block and the folder as its working directory. A console child of a window app gets a new console window, which Windows opens in the user's default terminal (Windows Terminal where it is the default); `/k` keeps the window after the agent exits, so a start-up error stays readable, and `cmd` runs the `.cmd` shims npm installs. The variables travel in the environment block of that one process, not on a command line and not in a script file, and nothing is set for the user or the machine.

**Per agent:**

| Agent | Variables and arguments |
|---|---|
| Claude Code | `ANTHROPIC_BASE_URL` (no `/v1`), `ANTHROPIC_AUTH_TOKEN` (not `ANTHROPIC_API_KEY`: the token is sent at once as a bearer header and the saved claude.ai sign-in is neither sent nor changed; the base URL without a token would send that sign-in's token to us, so both are always set together), `ANTHROPIC_MODEL`, `ANTHROPIC_DEFAULT_OPUS_MODEL`, `ANTHROPIC_DEFAULT_SONNET_MODEL`, `ANTHROPIC_DEFAULT_HAIKU_MODEL` and `CLAUDE_CODE_SUBAGENT_MODEL` (all the alias), `CLAUDE_CODE_MAX_CONTEXT_TOKENS` (an unknown model is otherwise assumed to have a million tokens), `CLAUDE_CODE_MAX_OUTPUT_TOKENS`, `CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=1`, `CLAUDE_CODE_ATTRIBUTION_HEADER=0` (the attribution block at the head of the system prompt changes per request and would defeat the KV prefix cache). The same variables go once more in the `env` block of an app-owned file: `claude --settings <app data>\agents\claude-settings.json` |
| Codex | `DIRECTLLM_API_KEY`; `codex -m directllm -c model_provider='directllm' -c model_providers.directllm={...} -c model_context_window=N`, the provider naming the base URL with `/v1`, `wire_api='responses'` and `env_key='DIRECTLLM_API_KEY'`. TOML literal strings, so the command line carries no double quotes. Codex warns once that it has no metadata for the model; harmless |
| opencode | `OPENCODE_CONFIG_CONTENT` with the provider (`npm: "@ai-sdk/openai-compatible"`, `options.baseURL`, `options.apiKey`, the model with `tool_call` and `limit`), `model`, and `"agent": {"title": {"disable": true}}`, merged over the user's configuration for that process. 2.4.3 takes the v1 `provider` schema here; v2 needs `--standalone`, because it otherwise sends the run to its background service, which does not see our variables |
| Crush | `CRUSH_GLOBAL_CONFIG=<app data>\agents\crush` holding an app-owned `crush.json` (`providers.directllm`: `type: "openai-compat"`, `base_url`, `api_key`, `models` with `context_window` and `default_max_tokens`; `models.large` and `models.small`), `CRUSH_GLOBAL_DATA=<app data>\agents\crush-data`, `CRUSH_DISABLE_METRICS=1`, `CRUSH_DISABLE_PROVIDER_AUTO_UPDATE=1`; `crush -m directllm/directllm`. Crush still reads skills from the user's profile (`~/.claude/skills` among others) |
| Grok Build | `GROK_MODELS_BASE_URL` (with `/v1`), `GROK_DEFAULT_MODEL` (the alias), `XAI_API_KEY` (its last fallback, which also keeps it from starting the browser sign-in); `grok --model directllm` |
| DeepSeek Harness | `DIRECTLLM_API_KEY`; `dsh web --patch <app data>\agents\deepseek-harness.yml`. The overlay ranks above every file of the user. It inserts a row of `@deepseek-ai/dsh-llm-pi-ai/provider` (setting `providers` instead would replace the user's own), sets `agent-default-model`, and sets `auxiliary-model`: left on automatic, session titles go to DeepSeek's servers whenever the user has a key or an account there. From its source at a27af8b2 (2026-12-26) |

App-owned files live in `%LOCALAPPDATA%\DirectLLM\agents\`; they are rewritten at each launch and listed under the card's Details.

**The user's own Claude Code settings.** The `env` block of the user's `settings.json` ranks above the process environment, so variables alone would lose to an `ANTHROPIC_BASE_URL` set there; a file passed with `--settings` ranks above both, which is why the launch passes one (checked with 2.1.346). Claude Code reads the `CLAUDE.md` files of the working folder's ancestors whatever `CLAUDE_CONFIG_DIR` says (a folder under the profile picks up `%USERPROFILE%\.claude\CLAUDE.md`); that is the agent's normal behaviour, not ours to change.

### Model name

Every launch and every configuration names the model `directllm`, not the GGUF's id. The server does not compare a request's `model` with the model in use (it answers any name with the loaded model), so one configuration keeps working when the user changes the model in the app, and an agent that sends its own names for background work (Claude Code's `claude-…` ids) still gets an answer. `/v1/models` lists `directllm` beside the real id, for agents that validate their model against that list. What a written configuration cannot follow is the context: it records the window of the day it was written, and the card says "out of date" when the current one differs.

### Apply config

A persistent configuration is one `ConfigPatch` per agent, of four kinds:

| Kind | What it does | Revert | Used for |
|---|---|---|---|
| `OwnedFile` | Creates a file that is ours alone, named `directllm.*`, in the agent's folder | Deletes it (when its bytes are still ours; else asks) | Codex |
| `JsonEntry` | Sets one property named `directllm` at a fixed path of a JSON or JSONC file, creating the parents and the file when missing | Removes that property, and the parents it created if they are empty again | opencode, Crush, Zed, Kilo Code |
| `MarkedBlock` | Appends a block between `# >>> DirectLLM >>>` and `# <<< DirectLLM <<<` to a line-comment text file | Removes the block and the blank line before it | Grok's `config.toml`, DeepSeek Harness's `cordis.patch.yml` (refused unless it is a plain unindented YAML list) |
| `TomlDefault` | Sets the default model of a TOML file, line by line | Removes our lines and restores the user's | The Codex desktop app ([Desktop apps](#desktop-apps)) |

Rules:

1. **Text-preserving.** `JsonEntry` does not parse and re-serialise the file: `JsoncEditor` finds the byte range of the target with `Utf8JsonReader` (comments and trailing commas allowed) and splices the new text in, with the file's own indentation, line endings and byte order mark. Comments, key order and formatting outside the entry are untouched; the golden tests compare bytes. One limit: reverting into an object written as `{ }` gives `{}` (Restore the backup gives the exact bytes back).
2. **One named entry.** The app writes only its `directllm` entry. It never sets the agent's default model or provider (`TomlDefault` is the one exception), never reorders, never removes anything else.
3. **Preview first.** The dialog shows the path, a line diff of the file before and after, the backup's path and what Revert will do, with the buttons Apply (or Revert), Show the snippet (or Restore the backup) and Cancel. Nothing is written before the first. The API key is masked in the preview and written in clear in the file (the agent needs it; the dialog says so when a key is set): a variable would exist only in a terminal the app launched. Codex's profile carries it as `experimental_bearer_token` for the same reason.
4. **Refuse rather than guess.** A file that does not parse, is read-only, or changed on disk since the preview was built (hash compared at write time) is not written, and the dialog offers Snippet. A `directllm` entry the app has no record of, or that the user edited, can be replaced; the preview warns about it.
5. **Atomic.** The write goes through `AtomicFile` (a temporary file and a rename), after the backup exists.

**Paths** honour the agent's own relocation variables when they are set in the app's environment (`CODEX_HOME`, `CLAUDE_CONFIG_DIR`, `XDG_CONFIG_HOME`, `GROK_HOME`, `DSH_HOME`, each where the agent does).

### Backup, revert and the manifest

- **Backup.** Before each write and each revert, the file's bytes are copied to `%LOCALAPPDATA%\DirectLLM\agents\backups\<agent>\<yyyyMMdd-HHmmss>-<file name>`; the last five per file are kept, and the one from before the first write always.
- **Manifest.** `%LOCALAPPDATA%\DirectLLM\agents\applied.json` has one record per applied configuration: agent, file, patch kind, the entry's text as written, the file's hash before and after, the backup's path, and the endpoint values it was written for (port, whether a key, context, window, output). The card's states come from it: applied, out of date (what would be written now differs: **Update** shows the preview with the new values), modified (the entry is there but the user edited it), none (the user removed it: the record is dropped).
- **Revert** removes the entry (the inverse patch), so edits the user made elsewhere in the file since stay. When nobody else has written the file, **Restore the backup** is offered beside it and gives back the original byte for byte.
- **Uninstall.** The packaged app's data folder goes with the package, manifest and backups included, and entries in agents' files stay behind, pointing at a server that is gone. Such an entry is inert (an extra provider nobody selects) and its name says where it came from; Settings has **Remove all agent configurations**, which reverts every record without a preview, edited entries included, and the user guide says to use it before uninstalling.
- **A port or key change** on the Server page lists the applied configurations it makes stale and offers **Update all**.

### Snippets

Every agent has a snippet: the text to paste, the file it belongs in, and one line on how to select the entry in the agent. It is generated by the same builder as the patch, from the current `AgentEndpoint`, so it cannot drift from what Apply writes.

### Detection

`AgentDetector` runs each definition's probes through `IAgentEnvironment` (files, variables, the PATH with `PATHEXT`, app packages, running a command with a timeout), so tests fake the machine:

- **An executable**: the PATH first, then known folders (`%APPDATA%\npm`, `%USERPROFILE%\.local\bin`, `%LOCALAPPDATA%\Microsoft\WinGet\Links`, the vendor's install folder). The version is `<exe> --version` with a 5 s timeout, run once per session and cached; an agent whose version call fails is still "installed", without a version.
- **A VS Code extension**: a folder `<id>-<version>` under `%USERPROFILE%\.vscode\extensions`. `code --list-extensions` is not run: it starts a Node process per call.
- **A desktop program**: its app package (`PackageManager`, by family name) or its executable in its install folder. A configuration folder alone does not count: it outlives an uninstall.

Detection sends nothing anywhere and writes nothing.

### Desktop apps

A vendor's desktop app is an `AgentDefinition` of its own in its agent's `Desktop`, shown on that agent's card, with the same patch, manifest and update machinery. It has no Launch: a desktop app cannot be told a model for one run, and changing the agent's default as a side effect of Launch would switch every other use of the agent without saying so. So the user connects it and restores it, each behind the preview.

| App | How it is connected | State |
|---|---|---|
| **ChatGPT desktop (Codex)**, Store ID `9PLM9XGG6VKS`, package family `OpenAI.Codex_2p2nqsd0c76g0` | `TomlDefault` in `CODEX_HOME` or `~/.codex/config.toml`, and the catalog `directllm-models.json` beside it; Open uses `codex://threads/new?path=` | Run against 26.1218: with no account signed in, a message sent in the app was answered by the local model |
| **Claude Desktop** (package family `Claude_pzs8sxrjxfjjc`, or `%LOCALAPPDATA%\AnthropicClaude\claude.exe`) | The user imports a JSON file (the gateway keys of Anthropic's documentation). The app never writes into Claude Desktop's configuration library: a key there is encrypted per user | From the documentation; not run. Not documented: whether it accepts `http://127.0.0.1` |

**`TomlDefault`** (`CodexDefaultPatch`) sets the default model, because the app has no other way to select one.

- Four top-level keys (`model`, `model_provider`, `model_context_window`, `model_catalog_json`) go first in the file, the user's own lines of those keys become `# DirectLLM keeps: ` comments where they stand, and `[model_providers.directllm]` goes last. `TomlLines` finds the statements without parsing values, so every other byte is kept.
- The app rewrites the file at each start: it was seen to put `notify` between our lines and to append `[plugins.*]`, `[marketplaces.*]` and `[mcp_servers.*]`. A marked block would swallow those, so each line of ours carries a mark of its own and Restore removes those lines alone. Restoring a file nobody changed gives the original bytes.
- A `[model_providers.directllm]` that is not ours, a value over several lines or a file that is not TOML is refused. In a file without our marks every line counts as the user's. Without the marks (a rewrite that drops comments) our table and a default that names it are still recognised, so Restore stays available.
- Without the catalog Codex takes the unknown model for its newest own one: the picker shows that name, and the request carries that model's tools.
- `model_reasoning_effort` stays the user's: the catalog's entry has no levels.

**Stopping the server** (Server page, tray, Quit) while such an app is connected asks: restore and stop, stop without restoring, or cancel.

## What agents need from the server

What the server does ([`reference.md`](reference.md#http-server)) because an agent depends on it. The agent facts were recorded with Claude Code 2.1.346, Codex 0.174, opencode 2.4.3 and Crush 0.105 (`tools/agent-probe.ps1`); `AgentCompatTests` replays their requests.

| The server | Why |
|---|---|
| Folds `system` messages inside the conversation: the leading ones join the system prompt, a later one is appended to the user message before it (`FoldSystem`, Messages and Responses) | Claude Code sends its environment block as `messages[1]` with role `system` on every request. Codex sends two `developer` messages first, and Qwen3.5's template refuses a second system message |
| Takes images and documents in a tool result: images go to the model when it has an mmproj, else a placeholder; text documents are their text, others a placeholder; `tool_reference` and `search_result` become text | Claude Code reading an image or a PDF |
| Leaves out tools it cannot run (Anthropic's server tools, Responses' built-in ones), offers a `namespace` tool's functions under their names, and a `custom` tool as a function of one string `input` whose call comes back as a `custom_tool_call` item | Codex sends, for the model name `directllm`, eight function tools, the `namespace` tool `multi_agent_v1` and `web_search`, and stops at the first 400 |
| Reads `custom_tool_call`, `local_shell_call` and their outputs in a Responses history, skips the calls of built-in tools, and takes `input_image` in a tool output | Codex replays its history on every request |
| Words a context overflow on `/v1/messages` as `prompt is too long: N tokens > M maximum`; the OpenAI APIs send the code `context_length_exceeded`, also as `response.failed` in a stream that has started | Claude Code matches that sentence, Codex that code, and both then compact the conversation |
| Treats a missing `thinking` on `/v1/messages` as off, as Anthropic's API does | Claude Code sends `adaptive` on its main requests and nothing on its title and classifier requests, which would otherwise think for minutes |
| Accepts bodies up to 32 MiB | Long sessions with pasted images |
| Lists `directllm` beside the real model id, and answers any model name | Agents that validate their model against `/v1/models`; none of the four recorded ones calls it |
| Parks a replaced prompt prefix in RAM and restores it ([design-prefix-cache.md](design-prefix-cache.md)) | An agent's background requests run on the same session as its conversation |

**First prompts.** Before the first user word an agent sends (Qwen3.5 tokenizer): Claude Code 20.5K tokens, Crush 17.2K, Codex 9.1K, opencode 6.8K. A context that cannot hold that and the conversation is useless at any speed, hence the agent goal for the context ([Context for code agents](design.md#context-for-code-agents)).

**Background requests** (those that are not the main conversation):

- **Claude Code** sends a session-title request before the first main request and after each user turn (about 790 tokens, no tools), and the auto-mode classifier after a Bash call (7.4K tokens). The launch leaves them on: the main conversation is restored from RAM after them. At a new user turn it drops the previous turn's thinking from the history, so the last few hundred tokens are read again.
- **Crush** sends a title request (`max_tokens` 40, 175 tokens) twice per new session, the second behind the first main request. It has no switch for it, and uses the large model whatever `models.small` says.
- **opencode** sends one title request at the start of a session (476 tokens, no output limit), and the first main request waits behind it. A thinking model thinks about the title for minutes, which the prefix cache cannot help, so the launch turns titles off.
- **Codex** sends none.

**Limits.** Tool arguments are not grammar-constrained, so a small model can misspell one: Qwen3.5-9B once wrote a file to a misspelled folder ([roadmap](roadmap.md#app)). There is no Gemini API.

## Out of scope

Deliberately not in the app:

- More than one loaded model, or a model per conversation or per agent. A conversation records which model wrote each answer; it does not reload it.
- An agent of our own: no file access, no code execution, no MCP in the app. The app starts and configures other people's agents; the chat keeps its three built-in tools.
- Installing, updating or removing agents; managing their sign-ins; running them inside the window (no embedded terminal); tracking or stopping a launched agent.
- Changing an agent's default model or provider, except for a desktop app the user connects. Apply config adds an entry named `directllm` beside what the user has; the user selects it in the agent, or uses Launch.
- Storing request or response bodies in the request log, exporting it, or keeping it across restarts.
- Model search or browsing on Hugging Face, model cards, ratings. The catalog and a pasted repository are the ways in.
- Parallel download connections, bandwidth limits, scheduled downloads, moving the model folder's contents.
- Documents, RAG, web search as a feature.
- Sampling controls, a system-prompt editor, prompt templates, personas.
- Editing an earlier message, branching, conversation search, export and import, folders or tags.
- Automatic context management (summarising or dropping old turns).
- Syntax highlighting, math, images and raw HTML in markdown.
- TLS, multiple API keys, per-client limits, CORS switches.
- Themes beyond the system light and dark setting.
- An in-app updater, telemetry, crash upload.
- ARM64 and x86 packages.

## Testing

The automated tests are in `tests/DirectLLM.App.Tests` (xunit, `net10.0`, no WinUI) and the Models and Server tests. None starts a real agent or touches a real agent's configuration: every agent test runs against a temporary directory standing in for the user profile.

- **Models** (no GPU, no model, no internet): the downloader against an in-process HTTP server that can ignore ranges, expire redirects, cut connections and serve wrong bytes; the recommender on synthetic `HardwareInfo` and a small test catalog; the catalog's schema. A gated `Network` test checks every entry's repository, commit, size and hash against the Hub.
- **View models** run over a fake `IEngineHost` with scripted states, pieces, delays and failures, a fake model service, an immediate `IUiDispatcher` and a manual `IClock`; stores against a temporary directory.
- **Agents**: detection over a fake `IAgentEnvironment` (found by each probe, not found, a `--version` that hangs or prints garbage); launch plans against expected commands and variables, the key never in the arguments; configuration patches against golden files under `AgentConfigs/<agent>/`, byte for byte: apply, apply twice, revert, a file that does not parse refused untouched; backups and the manifest.
- **Server**: the observer contract (one `Finished` per `Started` on every path, over a fake engine) and the recorded agent requests (`AgentCompatTests`).
- **Host** (`Category=Model`): loads and generates with a real model.
- **Smoke launch**: `DirectLLM.App.exe --smoke` shows the main window on the Server page, runs a layout pass and exits 0; binding failures and unhandled exceptions set a non-zero exit code. The other pages are not built in it.
- **Screenshots** (`tools/app-screenshot.ps1`, not assertions) with `--page`, `--demo-requests` and `--demo-agents` (a scripted log and a fixed detection result, so the picture does not depend on the machine) produce the pictures in `docs/images`. They are the only visual check: retake and look at them after a UI change.

**Manual checklist per release**, on a machine with the agents installed:

- Launch each agent that has Launch, from the unpackaged and from the installed packaged app, and complete one tool-using task ("create hello.txt in this folder"). In the packaged app, check that the agent sees the user's real `%LOCALAPPDATA%`.
- Launch with a key set and with none.
- Apply and Revert each writable configuration and compare the file with its original.
- Change the port, then Update.
- Quit the app under a running agent.
