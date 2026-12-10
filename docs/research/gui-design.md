# DirectLLM GUI design

Written 2026-12-10 against master `83e6e51`. Design only; nothing here is built.

The product is one Windows app, `DirectLLM.App`, with two faces: a chat window and a tray icon that keeps the OpenAI-compatible server running. The release target is the Microsoft Store (MSIX). Development stays on the dotnet CLI with an unpackaged build.

Provenance tags:

- **[doc]** stated by Microsoft documentation (links in [Sources](#sources)).
- **[spike]** built and run on the dev machine while writing this: a blank WinUI 3 app in the scratchpad, .NET SDK 10.0.404, Windows App SDK 2.7.2, no Visual Studio installed. No model was loaded.
- **[code]** read from this repository.
- **[inferred]** my reading; not confirmed by a document or an experiment. Each one is repeated under [Open questions and risks](#open-questions-and-risks).

## 1. Summary

| Decision | Choice | Main reason |
|---|---|---|
| Product shape | One exe, one process, one loaded model. The window and the tray icon are two views of it | "One engine" needs no IPC and no second copy of the weights |
| Engine hosting | In-process | Single-project MSIX packs one executable **[doc]**; no HTTP hop for the chat; device loss is already recovered in-process **[code]** |
| Packaging | One project, two modes: unpackaged for `dotnet run`, MSIX for release | Store needs MSIX; the dev loop needs no package registration. Both verified from the dotnet CLI **[spike]** |
| Runtime deployment | Windows App SDK self-contained, .NET self-contained in the package | No runtime to install on the dev machine or the user's |
| Chat and server concurrency | One session, one FIFO queue shared by the chat window and HTTP requests | No second KV cache; the queue already exists (`InferenceQueue`) |
| Tray icon | H.NotifyIcon.WinUI, native popup menu | Less code than Win32 interop; works packaged and unpackaged |
| MVVM | CommunityToolkit.Mvvm, view models in a plain `net10.0` library | Unit tests without a UI thread |
| Markdown | Markdig plus a small block renderer of our own | Streaming needs per-block updates; the Labs control is prerelease-only; WebView2 costs a browser process |
| Persistence | JSON files under `%LOCALAPPDATA%\DirectLLM` | Small data, no native dependency, removed with the package on uninstall |
| Model files | Outside the package, chosen with the file picker | A full-trust app reads any file the user can; no extra capability |

Not in v1: a model downloader, multiple loaded models, tools/MCP execution, attachments, sampling controls, LAN serving. The full list is in [section 9](#9-what-not-to-build-in-v1).

## 2. Users and use cases

**The chatting user** has a GGUF file and wants to talk to it.

1. Starts the app, picks the file, sees what the planner will do with it, loads it.
2. Types, reads a streamed answer, stops or regenerates it.
3. Comes back tomorrow and finds yesterday's conversations in the list.
4. Never sees a flag. Sees one line when memory pressure made the model slower.

**The developer** wants `http://127.0.0.1:8080/v1` for an editor plugin, an agent or a script.

1. Turns on "Start at sign-in" once. After that the icon is in the tray and the endpoint is up.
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
- **Tool calls**: a compact card with the function name and the arguments as formatted JSON, and the tool result under it when the conversation has one. See the note below.
- **Message actions**, under the last assistant message: Copy, Regenerate, and a "..." menu with **Report content** (section 8.7). Older messages show Copy on hover.
- **Per-message stats**: generated tokens and decode tok/s from `GenerationStats`, right-aligned and dim.
- **Errors** (context overflow, device lost, load failure) appear as an `InfoBar` in the transcript at the point where they happened, with one action: "Retry", or "Open settings" for a context overflow. No automatic truncation of long conversations in v1; `ContextOverflowException` is shown as it is.

Tool calls in v1: the chat window sends no tool definitions, so the model never produces a call there. The message format and the card exist so that the stored conversation format matches OpenAI messages and a later tools feature needs no migration. Whether to build the card in v1 at all is a question for the user ([Open questions](#open-questions-and-risks)).

### 3.4 Input box

- A multi-line `TextBox` that grows to 8 lines. Enter sends, Shift+Enter adds a line.
- **Send** becomes **Stop** while this conversation generates. Stop cancels the turn's `CancellationToken`; the partial answer is kept and marked "stopped".
- **Regenerate** drops the last assistant message and runs the turn again. The prompt is unchanged, so the KV prefix is reused and only the answer is recomputed.
- While HTTP requests are ahead in the queue, Send is still enabled; the new message shows "Waiting for 2 requests" until its turn comes.
- Disabled, with a reason in the placeholder, when no model is loaded ("Choose a model to start") or one is loading.

### 3.5 Model picker

The model name in the header opens a flyout:

```
+----------------------------------------------+
| Recent models                                |
|  * Qwen3-8B-Q4_K_M.gguf          4.7 GiB     |
|    Qwen3-30B-A3B-Q4_K_M.gguf    17.3 GiB     |
|    Qwen4-35B-A3B-Q4_K_M.gguf    19.9 GiB     |
| -------------------------------------------- |
|  Open a GGUF file...                         |
|  Unload model                                |
+----------------------------------------------+
```

Choosing a file that is not loaded opens the plan dialog before anything is loaded. It runs `Engine.Plan`, which reads the GGUF header and probes the hardware without loading weights **[code]**:

```
+------------------------------------------------------------------+
| Load Qwen3-30B-A3B-Q4_K_M?                                       |
|                                                                  |
| Model     qwen3moe, 48 layers, 128 experts top-8, 17.3 GiB       |
| Device    AMD Radeon RX 6800                                     |
| Placement 48/48 layers on the GPU, experts cached (12 pages)     |
| VRAM      12.1 of 12.9 GiB usable (bound by the DXGI budget)     |
| RAM       6.2 GiB; 23.2 GiB free                                 |
| Context   4096 tokens                                            |
| Speed     about 66 tok/s (CPU only: about 11)                    |
|                                                                  |
| ! The file is larger than free RAM: cold parts are read from     |
|   the SSD on demand.                                             |
|                                                                  |
| [ ] Don't show this for models I have loaded before              |
|                                     [Cancel]  [Load]             |
+------------------------------------------------------------------+
```

The rows are the facts `dllm plan` prints: the model line, the hardware line with `DescribeVram()`, `PlacementPlan` (GPU layers, expert mode and slots, weight, KV and RAM bytes, the two speed estimates) and its `Notes` **[code]**. They come from one `PlanSummary` record built in the shared hosting layer, which `dllm plan` should print from as well, so the two cannot drift.

A model that cannot be loaded (unsupported architecture, unreadable file) shows the error in the same dialog with only Cancel. Missing recent files are shown dimmed with "file not found" and can be removed from the list.

### 3.6 Reasoning effort

A `ComboBox` in the header, stored per conversation.

| Model | Choices | Maps to `ReasoningEffort` |
|---|---|---|
| Qwen4 | Default, Off, Low, High, XHigh | the same names |
| Qwen3, Qwen3.5 | On, Off | `Default`, `Off` (these templates only think or not **[code]**) |

Sampling follows the model card's preset for the chosen thinking mode. There are no sampling controls in v1.

### 3.7 Settings page

One page, four groups. Changes to the first group need a reload; the page then shows "Apply and reload model".

```
Model
  Context size        [ Auto v ]   Auto, Max, or a number of tokens
  VRAM limit          [ None  v ]  None, or a size (e.g. 8 GiB)
  RAM limit           [ None  v ]  None, or a size

Server
  Port                [ 8080 ]
  API key             [ ********** ] [Generate] [Copy] [Clear]
  Endpoint            http://127.0.0.1:8080/v1          [Copy]

Startup
  [ ] Start DirectLLM when I sign in (tray only, server on)
  [x] Keep running in the tray when the window is closed

About
  Version, licenses, privacy statement, "Report a problem"
```

The three model options are the ones `docs/reviews/options-review.md` section 5.1 keeps for users, with its 2026-12-10 decisions: context `auto|max|N`, `--vram-limit` and `--ram-limit`. In today's code `EngineOptions` has only `ContextSize` as an integer and no limits (`HardwareInfo.VramLimit` exists for the planner) **[code]**. Until options-review items 5 and 6 land, the page shows Context as a number (default 4096) and hides the two limits. Device choice, threads and every mechanism flag stay out of the GUI.

The server always binds to 127.0.0.1 in v1; there is no host field.

## 4. First run and loading

### 4.1 First run

There is no model, so the window opens on a single centered panel instead of the transcript:

```
+----------------------------------------------------------------+
|                           DirectLLM                            |
|        Runs GGUF language models on this PC's GPU and CPU.     |
|        Everything stays on this computer.                      |
|                                                                |
|                    [ Choose a GGUF file... ]                   |
|                                                                |
|   Supported: Qwen3, Qwen3.5, Qwen4 (GGUF).  Where to get one   |
|   Answers are written by an AI model and can be wrong.         |
+----------------------------------------------------------------+
```

- "Where to get one" opens a documentation page in the browser. The app downloads nothing in v1.
- If the CPU lacks AVX2/FMA, this panel is replaced by a message that names the requirement. Store policy 10.4.1 requires that for unsupported devices **[doc]**.
- Without a D3D12 GPU the app runs on the CPU and says so in the plan dialog.

### 4.2 Calibration

The planner needs a cost model for this machine and the SSD holding the model. `Engine.Plan` reports `Hardware.Cost.Calibrated` and `SsdCalibrated` **[code]**. When either is false, the plan dialog first shows a calibration step:

```
| Measuring this PC (once, a few seconds)                          |
| [==========>              ]  GPU read bandwidth                  |
```

It calls `HardwareCalibration.Measure(device, threads, log, modelPath)` on a background thread and shows the log lines as step names; the measurement takes about 2 s (`docs/history.md`, cited in the options review). The result is saved by the engine under `%LOCALAPPDATA%\DirectLLM\calibration` **[code]**. Then the plan is computed and shown. Calibration needs the GPU to itself, so it goes through the same queue as generation.

If options-review item 7 (calibrate inside the first load) lands first, this step becomes a status line and the GUI code for it is deleted.

### 4.3 Load progress

`Engine.Load` is synchronous and reports only log lines through `EngineOptions.Log` **[code]**. v1 runs it on a background thread and shows an indeterminate progress bar in the status bar with the last log line ("GPU: uploaded 4712 MiB of weights"). A real percentage needs a small engine addition, `IProgress<LoadProgress>` with bytes placed and total bytes; it is a separate step in the plan (phase 9) and the bar becomes determinate when it exists.

Load states, one enum in the host: `NoModel`, `Calibrating`, `Planning`, `Loading`, `Ready`, `Generating`, `Recovering` (device lost), `Failed`. The status bar, the input box, the tray icon and its tooltip all bind to it.

## 5. Status

The status bar shows, left to right:

| Item | Source | Update |
|---|---|---|
| Placement: "GPU 36/36 layers" or "CPU, 8 threads" | `Engine.Placement`, `Engine.DeviceSummary` | on load and after device recovery |
| VRAM: "12.9/14.9 GiB" | `MemoryStatus.Snapshot` (DXGI usage and budget) | every second while the window is visible |
| RAM free | `MemoryStatus.Snapshot` | same |
| Speed: live tok/s while generating, the last turn's otherwise | counted by the view model; `GenerationStats` at the end | every 250 ms while generating |
| State text: Ready, Loading, "Waiting for 2 requests", "Serving a request" | host state, `InferenceQueue.Waiting` and `Busy` | on change |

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
|  DirectLLM - Qwen3-8B-Q4_K_M         |   (disabled header: model, or "No model")
|  Serving on 127.0.0.1:8080           |   (disabled status line)
| ------------------------------------ |
|  Open chat window                    |   (also: double-click the icon)
|  Stop server                         |   (or "Start server")
|  Copy endpoint URL                   |
|  Copy API key                        |   (only when a key is set)
| ------------------------------------ |
|  * Qwen3-8B-Q4_K_M                   |   (recent models, up to 5; * = loaded)
|    Qwen3-30B-A3B-Q4_K_M              |
|    Choose a model...                 |   (opens the file picker)
| ------------------------------------ |
|  v Start at sign-in                  |
|  Quit DirectLLM                      |
+--------------------------------------+
```

The menu is flat on purpose: the recent models are top-level items, not a submenu, because H.NotifyIcon's native popup mode does not clearly support submenus (its README marks them with an undefined symbol).

The icon has four states: idle, serving a request (animated or a dot), loading, and error. The tooltip is the two header lines plus the last decode speed.

### 6.2 Lifecycle

| Event | Result |
|---|---|
| Normal launch | Window opens. The tray icon appears. The last model loads if "load last model" history exists. The server starts if it was on last time |
| Launch at sign-in (startup task), or `--tray` | No window. The last model loads, the server starts |
| Second launch while running | The running instance shows its window (single instance through `AppInstance.FindOrRegisterForKey` and `RedirectActivationToAsync` **[doc]**) |
| Window closed, server on, "keep running" on | Window hides. First time: a notification "DirectLLM is still running in the tray" |
| Window closed, server off | The app exits |
| Quit from the tray | Stops the server, waits up to 5 s for the running request, disposes the engine, exits |

A model switch from the tray shows no plan dialog (there is no window): it loads directly and reports the result as a notification. The plan dialog is for the chat window only.

Loading at sign-in is eager in v1: the model occupies VRAM as soon as the user signs in. That is simple and makes the endpoint ready, but it is unfriendly to someone who then starts a game. Loading on the first request and unloading when idle is the better behaviour and is listed for after v1; which one the user wants first is an open question.

### 6.3 Notifications

Windows app notifications through `AppNotificationManager` (Windows App SDK). They work packaged and unpackaged, and not in elevated processes **[doc]**. Each kind is rate-limited and none is sent while the window is in the foreground.

| When | Text |
|---|---|
| Server started at sign-in | "Serving Qwen3-8B on 127.0.0.1:8080" (once per sign-in) |
| Window hidden to tray | "DirectLLM is still running in the tray" (first time only) |
| Model loaded or failed from the tray menu | "Qwen3-30B loaded: about 66 tok/s" / "Could not load X: reason" |
| Governor released memory | as in section 5 (at most one per 10 min) |
| GPU device lost and recovered | "The GPU was reset; the model was reloaded" |
| Port in use | "Port 8080 is in use. Change it in Settings." with an "Open settings" button |

### 6.4 One process, one engine

```
                    +----------------------- DirectLLM.App.exe ------------------------+
                    |                                                                  |
   MainWindow ----> | ChatViewModel --+                                                |
                    |                 |      EngineHost                                |
   Tray icon -----> | TrayViewModel --+--->   state machine (NoModel..Ready..)         |
                    |                 |       Engine  (one)                            |
   127.0.0.1:8080 ->| DirectLlmServer-+       Session (one, one KV cache)              |
   (other apps)     |  (Kestrel)              InferenceQueue<Session>  (FIFO, bounded) |
                    +------------------------------------------------------------------+
```

`EngineHost` owns the engine, the session and the queue. The chat view model and the HTTP server are two clients of the same queue; neither owns the model.

- **Model switch or unload**: the host stops the HTTP server (clients get connection refused, then the new model), cancels or waits for the running job, disposes the session and the engine, loads the new one, and starts a new `DirectLlmServer` on the same port. `DirectLlmServer` is bound to one engine at construction (model id, prompt size limit) **[code]**, so recreating it is simpler than making it swappable. The port is down for the length of the load.
- **Server start/stop** does not touch the engine: it creates or disposes the `DirectLlmServer` only.
- **No model**: the server cannot start; "Start server" in the tray is disabled with "Choose a model first".

### 6.5 Concurrency

The server already runs requests one at a time from a bounded FIFO queue, `InferenceQueue<Session>`, and returns 503 with `Retry-After` when more than `MaxQueue` (16) are waiting **[code]**. The chat window enqueues its turns in the same queue.

- Order is arrival order. A chat turn behind three HTTP requests waits for them; the UI says so.
- A chat turn never gets a 503: the GUI enqueues through a path that ignores the capacity limit (one extra waiter at most, because the input box allows one pending turn per conversation and the UI blocks a second).
- Stop cancels only the chat's own job.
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

In-process wins on everything but crash isolation, and the crash case is softened by two rules: conversations are saved after every completed message (section 7.6), and a start after an unclean exit does not auto-load the last model but shows "DirectLLM closed unexpectedly while loading X" with Load and Choose another. If field data later shows frequent hard crashes, the host interface (section 7.7) is the seam where an out-of-process host can be substituted without touching the view models.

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

Recommendation: Markdig with our own renderer, limited to what chat answers use: paragraphs, headings, emphasis, inline code, fenced code, lists, block quotes, links (opened in the browser after a confirmation of the URL), thematic breaks and pipe tables. Raw HTML is shown as text. No images, no math and no syntax highlighting in v1.

The split that keeps it testable: `MarkdownBlocks.Parse(text)` in `App.Core` returns a list of plain block records (kind, inlines, language, text) and is unit-tested, including the streaming case (an unclosed code fence is one open code block). The WinUI side only turns records into controls. The Labs control is MIT and built on the same parser, so it serves as a reference when a construct is awkward.

WebView2 is rejected for v1: it adds a second process tree to an app whose point is to leave memory for the model.

### 7.6 Persistence

Everything is under `%LOCALAPPDATA%\DirectLLM\`:

```
%LOCALAPPDATA%\DirectLLM\
  settings.json            port, API key (DPAPI), context, limits, startup choices,
                           recent models, last model, last window placement
  conversations\
    2026-12-10T09-14-03Z-7f3a.json     one file per conversation
  calibration\             written by the engine today
  state.json               "clean exit" marker and what was loading
```

- **Format**: JSON, one file per conversation: `{ id, title, created, updated, model, reasoningEffort, messages: [{ role, content, reasoning_content?, tool_calls?, tool_call_id?, stats?, stopped? }] }`. The message fields are the OpenAI chat message fields the server already parses, so a conversation can be replayed against the endpoint.
- **Why not SQLite**: a few hundred small documents need no queries; JSON adds no native library to the package and a user can read or back up the files. The list is built by reading headers at startup; an index file is added only if that is measurably slow.
- **Writes**: after each completed or stopped assistant message, to a temporary file and then `File.Move(overwrite: true)`. Streaming text is not written token by token.
- **Recent models**: up to 10 paths in `settings.json` with file size and last-used time.
- **In the package**: a packaged desktop app's new files under `AppData\Local` are redirected to a private per-package location and are removed on uninstall **[doc]**. The same code path therefore works in both modes, and uninstalling removes conversations and settings, which is what Store policy 10.2.7 (clean uninstall) expects. Consequences: the packaged app and the unpackaged `dllm` do not share calibration files or settings, and model files are never deleted because they are not ours.
- The package folder is read-only **[doc]**. The engine's shader cache already tolerates an unwritable location **[code]**; phase 0 checks that nothing else writes next to the exe.

### 7.7 Project layout

```
src/
  DirectLLM/              engine (unchanged)
  DirectLLM.Server/       OpenAI server (small change, below)
  DirectLLM.Hosting/      NEW  net10.0; references DirectLLM and DirectLLM.Server
    EngineHost.cs           state machine: calibrate, plan, load, unload, recover; owns Engine,
                            Session, InferenceQueue and the DirectLlmServer's lifetime
    IEngineHost.cs          what the view models see (and what tests fake)
    PlanSummary.cs          the facts of `dllm plan` as a record
    LoadSummary.cs          the "Loaded ..." line as a record
    ChatTurn.cs             one chat turn through the queue: IAsyncEnumerable of pieces, stats
  DirectLLM.Cli/          uses PlanSummary and LoadSummary for its printing
  DirectLLM.App.Core/     NEW  net10.0; references Hosting, CommunityToolkit.Mvvm, Markdig
    ViewModels/             Shell, ConversationList, Chat, Message, ModelPicker, Plan, Settings, Tray, Status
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
| `DirectLLM.Server/DirectLlmServer`: creating its own `Session` and `InferenceQueue` in the constructor | A second constructor that takes them from the host and does not dispose them | The chat window and the server share one queue. `dllm serve` keeps the existing constructor |
| `DirectLLM.Server/InferenceQueue.cs` | Stays, with one addition: an enqueue that ignores the capacity (for the GUI's own turn) | Section 6.5 |

`ThinkParser`, `ToolCallParser`, `OutputFilter` and `GenerationRunner` stay in the server: the chat window uses `Session.ChatAsync`, whose pieces already carry `IsReasoning`. They move to Hosting only when the chat window gets tools.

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
- Kestrel listening on 127.0.0.1 opens no firewall prompt and needs no capability for a full-trust process **[inferred]**. Network isolation and the loopback block are AppContainer mechanisms, and Microsoft's capability reference says medium-IL apps do not run in an AppContainer **[doc]**. Microsoft's IPC page words its loopback rule for "packaged applications" in general (blocked by default; `privateNetworkClientServer`; `CheckNetIsolation` for unpackaged peers) while also stating that Windows App SDK desktop apps "run as full-trust Win32 processes" with "direct access to all OS-level IPC mechanisms" **[doc]**. The two readings are settled by a test, not by argument: phase 8 installs the MSIX and calls `/health` with `curl` from an unpackaged terminal. If it fails, declare `privateNetworkClientServer` and retest; if that still fails, the tray-server feature cannot ship in the Store package and the user must decide (EXE/MSI submission is the fallback).
- A client that is itself an AppContainer app (a UWP app, a sandboxed browser extension host) cannot reach any loopback server without its own exemption **[doc]**. That is the client's limit and goes in the documentation.

### 8.5 Model files

- Models stay outside the package. Packages are read-only after install, and a 20 GB model does not belong in one.
- The user picks a file with the Windows App SDK file picker (`Microsoft.Windows.Storage.Pickers.FileOpenPicker`, which returns a path and needs no window-handle interop **[inferred]**; the WinRT picker with `InitializeWithWindow` is the fallback).
- The app then opens the path with ordinary .NET file APIs. A full-trust packaged app may read and write outside the package wherever "the user has permissions" **[doc]**. Reopening a recent model next week needs no stored permission token.
- `broadFileSystemAccess` is not declared: it grants `Windows.Storage` APIs wide access, is restricted, is off by default for users, and "is not required to access files that the user has already chosen using the FilePicker" **[doc]**. We do not use `Windows.Storage` for model I/O.
- No default models folder is scanned in v1. Recent models are the files the user opened.

### 8.6 Run at sign-in and updates

**Startup.** `IStartupRegistration` has two implementations.

- Packaged: the `windows.startupTask` extension in the manifest with `Enabled="false"`, and `StartupTask.GetAsync("DirectLLMStartup")` behind the tray and settings toggles. For a packaged desktop app `RequestEnableAsync` shows no consent dialog; the user stays in control through Settings > Apps > Startup and Task Manager, and a task the user disabled there cannot be re-enabled by the app (`DisabledByUser`), so the toggle then shows where to turn it back on **[doc]**. Starting disabled and enabling only on the user's click satisfies policy 10.2.8 (consent before changing the user's Windows experience) **[doc]**.
- The app learns it was started at sign-in from `AppInstance.GetCurrent().GetActivatedEventArgs().Kind == ExtendedActivationKind.StartupTask` **[inferred]** and then opens no window.
- Unpackaged (development): the toggle is disabled with "available in the installed app". `--tray` simulates the startup launch.

**Updates.** The Store delivers them; the app has no updater, and must not have one. Each submission needs a higher `a.b.c` and passes certification again. Open point: Windows normally updates a packaged app when it is not running, and a tray app that starts at sign-in is almost always running **[inferred]**. v1 accepts late updates. If that proves to be a problem, the fix is small and Store-native: check with `StoreContext` on start and offer "Restart to update" in the tray.

### 8.7 Certification and policy notes (Store Policies 7.20)

| Policy | What it asks **[doc]** | What we do |
|---|---|---|
| 10.1.1 | Metadata describes features and "any important limitations"; the value must be clear in the first run | The description's first lines say: runs local GGUF models, you supply the model file, needs an x64 CPU with AVX2, a D3D12 GPU recommended. The first-run panel says the same |
| 10.1.2 | "Fully functional" | The app does nothing without a model, so the certification notes give a direct link to a small supported GGUF (Qwen3-0.6B) and three steps to load it. See the open question on this |
| 10.2.2 | No dynamic code that changes the described functionality | No plugins, no downloaded scripts. A GGUF is data |
| 10.2.4 | A dependency on non-integrated software or modules is disclosed at the beginning of the description | The model-file dependency is the first sentence |
| 10.2.7 | Clean uninstall | All app data is in the package's redirected storage |
| 10.2.8 | Consent before changing Windows settings | Start at sign-in is off until the user turns it on |
| 10.4.1 | Detect an incompatible device at launch and say what is required | AVX2/FMA check before anything else |
| 10.4.2 | Start promptly, stay responsive, shut down gracefully, handle exceptions | No engine call on the UI thread; load, plan and calibration are cancellable; global exception handler shows an error and keeps the window |
| 10.5.1 | A privacy policy, always, for "Desktop Bridge and Win32 products" | A hosted page: no account, no telemetry, no network use except the loopback server; conversations stay in local files. The URL goes in Partner Center and the About section |
| 11.11 | An IARC age rating from the questionnaire, kept accurate | Answered for an app whose content is produced by a user-supplied model. The outcome is not predictable from the documentation; see open questions |
| 11.16 | Apps with "dynamic content created by generative AI models in response to user inputs" must disclose it in the metadata, note it in Partner Center, keep the content within Store policies, and "provide a means for users to report inappropriate content to the developer" | The description and the first-run panel state that answers are AI-generated. Each assistant message has **Report content**, which opens a prefilled report (model file name, app version; the user decides whether to paste the text) to the project's issue tracker or a support address. A reporting address must exist and be watched |

Before each submission: run the Windows App Certification Kit on the package **[doc]**, and the packaged smoke test of phase 8.

The app ships no model and steers none, so "ensure that dynamic content ... complies with all applicable Store Policies" (11.16) cannot be met by filtering in v1. The honest position for the certification notes is: the app is a runtime for model files the user provides, it bundles and downloads no model, and it offers a report mechanism. Whether reviewers accept that is not something the documentation settles **[inferred]**.

## 9. What NOT to build in v1

- **A model downloader or catalog** (Hugging Face browsing, resumable downloads, disk management). The largest single source of scope, and it changes the Store conversation about content.
- **More than one loaded model**, or per-conversation models. A conversation remembers which model wrote it; it does not reload it.
- **Load on demand and idle unload** for the server. Wanted soon after v1.
- **Tools**: no tool definitions, no execution, no MCP. The card for stored tool calls is the most v1 has, and even that is optional.
- **Attachments, images, documents, RAG, web search.**
- **Sampling controls, a system prompt editor, prompt templates, personas.**
- **Editing an earlier message, branching, conversation search, export/import, folders or tags.**
- **Automatic context management** (summarising or dropping old turns).
- **Syntax highlighting, math, images and raw HTML** in markdown.
- **LAN serving, TLS, multiple API keys, per-client limits, CORS switches.**
- **A request log or dashboard** for the server. The tray tooltip and `/health` are enough.
- **Localisation.** English strings in a resource file so it can come later; the Store listing can still be localised.
- **Themes and layout options** beyond following the system light/dark setting.
- **An in-app updater, telemetry, crash upload.**
- **ARM64 and x86 packages.**
- **Every mechanism option** of the engine (`--debug` keys, expert modes, GPU layers, threads, device choice).

## 10. Phased plan

Each phase is one agent on one branch, leaves master building and passing tests, and ends with something a person can see. Phases 0 to 6 give a usable chat app; 7 and 8 add the tray and the package.

| # | Branch | Scope | Visible result | Tests |
|---|---|---|---|---|
| 0 | `gui-skeleton` | `DirectLLM.App` (empty window with the app title), `DirectLLM.App.Core`, `DirectLLM.App.Tests`, added to the solution. Project settings of 7.1. Resolve the `DirectML.dll` conflict (component packages). `--smoke` flag: start, show the window, exit 0 after 2 s. Check `SelfContained` with the ASP.NET framework reference | `dotnet run --project src/DirectLLM.App` opens a window | Smoke launch in the test project; root `dotnet build` and `dotnet test` unchanged in result |
| 1 | `gui-hosting` | `DirectLLM.Hosting`: `IEngineHost`, `EngineHost` (plan, load, unload, state machine), `PlanSummary`, `LoadSummary`; the CLI prints from them; `DirectLlmServer` constructor that takes a session and queue; capacity-free enqueue | `dllm plan` and `dllm run` print as before; nothing new in the window | Host state machine with a fake engine factory; `PlanSummary` against the tiny test models (`Category=Model`); existing CLI and server tests |
| 2 | `gui-load` | First-run panel, file picker, plan dialog, load on a background thread, status bar with state and placement, recent models in `settings.json` | Pick a GGUF, see the plan, load it, see "Ready" | `ModelPickerViewModel`, `PlanViewModel`, `SettingsStore` |
| 3 | `gui-chat` | Input box, plain-text transcript, streaming through the queue, Stop, reasoning expander, per-message stats, error bars | A streamed conversation with one model | `ChatViewModel` with a fake host: send, stream, stop, error, reasoning split, UI batching |
| 4 | `gui-conversations` | `ConversationStore`, the list (new, rename, delete, switch), titles, save after each message, Regenerate, reasoning-effort control, unclean-exit marker | Conversations survive a restart | Store round trip, atomic write, corrupt file skipped; list view model; regenerate |
| 5 | `gui-markdown` | `MarkdownBlocks` in Core, `MarkdownView` and `CodeBlock` controls, copy buttons, link confirmation | Formatted answers with code blocks | Block parser, including partial input while streaming |
| 6 | `gui-status-settings` | Memory items and flyout, governor `InfoBar`, device-loss handling, settings page (context, port, key with DPAPI; limits when the engine has them), calibration step | VRAM/RAM figures update; settings apply and reload | Status and settings view models; governor event formatter; key round trip |
| 7 | `gui-tray` | H.NotifyIcon, the menu, hide-to-tray rules, single instance, `--tray`, server start/stop on the shared queue, model switch from the tray, notifications | The icon serves `curl http://127.0.0.1:8080/v1/models` with no window | `TrayViewModel`; host test: chat turn and HTTP request interleave in FIFO order (TestServer, tiny model); server restarts on model switch |
| 8 | `gui-msix` | `Package.appxmanifest`, assets, startup task behind `IStartupRegistration`, notification activation entries, the release command as a script (`tools/pack-msix.ps1`), packaged smoke test: register the package layout, start it, call `/health` from outside, check file locations; WACK run; Store listing text, privacy page, report address | An installable `.msix`; "Start at sign-in" works | The packaged smoke script (manual or a `Slow`-style gated test); manifest lint |
| 9 | `load-progress` | Engine: `IProgress<LoadProgress>` in the model builder; determinate progress bar | A percentage while loading | Engine unit test for monotonic progress |

Order notes:

- 1 can run in parallel with 0. 5 is independent of 4 and 6. 9 is independent of everything after 2.
- 6's limits depend on options-review item 5; its calibration step disappears if item 7 lands first.
- 8 carries the two riskiest checks (loopback from a packaged app, the packaged file locations). Pulling a throwaway version of its smoke test forward, right after phase 0, costs an hour and removes the risk early.

### Test strategy

**View-model unit tests** (`tests/DirectLLM.App.Tests`, xunit, `net10.0`, no WinUI):

- A `FakeEngineHost` implements `IEngineHost`: scripted states, scripted pieces with delays, scripted failures (context overflow, device lost, cancelled).
- An immediate `IUiDispatcher` and a manual `IClock` make streaming, batching, the "Thought for N s" header and notification rate limits deterministic.
- Stores are tested against a temporary directory.
- These tests need no GPU and no model, so they run in the `Category!=Gpu&Category!=Model` set.

**Host tests** (same project, `Category=Model`): `EngineHost` with the generated tiny models on the CPU: load, unload, switch, one chat turn, one HTTP request through `TestServer`, FIFO order of the two.

**Smoke launch**: the test project starts the built `DirectLLM.App.exe --smoke` and expects exit code 0 within 30 s. With `--smoke` the app creates the main window, the view models and the tray icon, runs one layout pass, writes nothing outside a temporary data folder (`--data-dir`), and exits. It skips, with a reason, in a non-interactive session. The spike ran exactly this shape **[spike]**.

**Not automated in v1**: UI automation of the window, and visual checks. The risk that view-model tests miss, XAML binding errors, is covered by treating binding failures as fatal in `--smoke` (`DebugSettings.BindingFailed` and `UnhandledException` set a non-zero exit code).

**Manual checklist per release**: the packaged smoke test, start at sign-in, a model switch during an HTTP request, and a governor event forced with `dllm dev hog`.

## Open questions and risks

For the user to decide:

1. **Certification without a model.** A reviewer who starts the app has no GGUF. Is a link in the certification notes acceptable to you, or should v1 include a minimal "download the starter model" button after all? The button is the safer route through policy 10.1.2 and the first thing a real user needs, but it is the feature section 9 excludes first.
2. **Eager or lazy load at sign-in.** v1 loads the last model at sign-in and holds its VRAM all day. Load-on-first-request with idle unload is friendlier and is more work (the server must exist without an engine). Which goes first?
3. **Tool-call display.** The chat window sends no tools, so the tool-call card cannot be triggered in v1. Build it anyway for format parity, or leave it until tools exist?
4. **Report mechanism and publisher details.** Policy 11.16 needs a watched address for content reports, 10.5.1 a hosted privacy statement, and the manifest a Partner Center identity. Which account, name and address?
5. **Markdown.** Our own Markdig renderer (recommended) or try the Labs control first?

Unverified, with the phase that settles each:

6. **Loopback from the packaged app** (8.4). Documentation supports it for full-trust apps but one Microsoft page is worded broadly. Phase 8, or the early throwaway test.
7. **`SelfContained` .NET with the ASP.NET Core framework reference inside the MSIX**, and the package size with the engine and Vortice. Phase 0.
8. **Component packages instead of the Windows App SDK metapackage**, to remove the second `DirectML.dll`. Phase 0.
9. **H.NotifyIcon 2.4.1 on Windows App SDK 2.7**, window-less start, and the native menu's checks and disabled items. Phase 7; the Win32 fallback is section 7.3.
10. **The Windows App SDK file picker API** and startup-task activation kind as named in 8.5 and 8.6. Phases 2 and 8.
11. **Store update of an always-running tray app** (8.6).
12. **The IARC rating** an unfiltered local-model runtime receives, and whether reviewers accept the 11.16 position in 8.7.
13. **`D3DKMTQueryStatistics` in a Store app** (8.3).
14. **`.msixupload` from the dotnet CLI** fails today; uploading the `.msix` loses Store crash symbolication. Acceptable for v1; revisit if crash reports matter.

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

Libraries:

- [H.NotifyIcon](https://github.com/HavenDV/H.NotifyIcon) and [H.NotifyIcon.WinUI on NuGet](https://www.nuget.org/packages/H.NotifyIcon.WinUI) (2.4.1 stable, MIT).
- [CommunityToolkit.Labs.WinUI.Controls.MarkdownTextBlock on NuGet](https://www.nuget.org/packages/CommunityToolkit.Labs.WinUI.Controls.MarkdownTextBlock) (prerelease 0.1.251217; Markdig 0.38, Windows App SDK 1.6) and its [Labs component](https://github.com/CommunityToolkit/Labs-Windows/tree/main/components/MarkdownTextBlock).

Repository:

- `docs/reference.md` (CLI, server, library), `docs/reviews/options-review.md` sections 5 to 7 (user options and decisions), `docs/research/adaptive-memory.md` (governor and telemetry).
- `src/DirectLLM/Runtime/Engine.cs`, `Session.cs`, `Calibration.cs`, `Memory/MemoryGovernor.cs`, `Planning/PlacementPlan.cs`; `src/DirectLLM.Server/DirectLlmServer.cs`, `InferenceQueue.cs`; `src/DirectLLM.Cli/Commands/PlanCommand.cs`, `CommandSupport.cs`.
