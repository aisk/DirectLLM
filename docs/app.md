# DirectLLM app: user guide

DirectLLM is a Windows app that runs language models on your own PC and serves them to code agents (Claude Code, Codex, opencode, Crush, Grok and others) through a local server that speaks the OpenAI and Anthropic APIs. It also has a chat of its own. Nothing you type leaves the computer: there is no account and no telemetry. The app connects to the internet only to download models from Hugging Face (or a mirror you choose).

The window has five pages, on the left: **Server** (the server, the model in use, how to connect and the request log), **Agents** (the code agents on this PC: launch them or configure them for DirectLLM), **Chat**, **Models** and **Settings**. The dot beside Server is grey while the server is off, blue while it listens, green while it answers and red when it failed to start.

You need Windows 10 (version 2004) or later on an x64 CPU with AVX2 and FMA. A Direct3D 12 GPU makes models much faster, but the app also runs on the CPU alone.

For developers: the app's files, arguments and packaging are in [`reference.md`](reference.md#desktop-app), its design in [`design-app.md`](design-app.md).

## First run

The app opens on the **Server** page. With no model yet, its Model card offers the top recommendation for this PC (**Download** or **Use**) and **More models…**, which opens the **Models** page. The server does not start by itself: click **Start** when you want agents to use it.

The Models page looks at your PC (graphics card and its video memory, RAM, free disk space) and shows the result in one line at the top. If it has not measured this PC yet, it first does so ("Measuring this PC before recommending a model (a few seconds)…"). Until a measurement succeeds, every speed is marked "rough est." and **Calibrate this PC** is offered.

Then it recommends up to two models from its catalog, each with its download size, estimated speed and how it fits on this PC:

- **Most capable**: the strongest model that runs at a usable speed here (at least 5 tokens per second).
- **Best experience**: the strongest model that answers comfortably fast (at least 25 tokens per second) without reading the disk while it writes.

When both are the same model, you see one card, **Recommended**. When nothing is comfortable, only Most capable is shown. The speeds are estimates for a short conversation; long conversations are slower, and some models show a second figure in parentheses, the speed with speculative decoding, which depends on the text. A model you already have shows **Use** instead of **Download**.

Below the cards, **New here?** offers a small starter model (Qwen3-0.6B, about 0.6 GB) to try the app quickly.

If you already have GGUF model files, the screen offers **Add a folder…** under "Already have models?": the models in that folder appear under **On this PC**, and a recommended model found there needs no download.

![The Models screen](images/app-landing.png)

## Getting models

**Download** on a card or the starter line starts the download at once. Downloads show their progress, speed and time left, and can be paused, resumed and cancelled (cancel deletes the partial file). Every file is checked against its SHA-256 before it is used. When a download finishes, click **Use**. If you quit during a download, download the same model again later: it continues where it stopped.

Models that can see images (Qwen3.5, Qwen4) come with their vision file (an "mmproj" GGUF), downloaded next to them.

**Browse all models** lists every model in the catalog, one row each, with its quantization, size, estimated speed on this PC and fit, and filters by family and download size. Models too slow for this PC, or without the disk space, appear only with **Everything** ticked, greyed with the reason. Fit is one of:

| Fit | Meaning |
|---|---|
| VRAM | The whole model is in video memory: fastest |
| GPU + RAM | Some layers or experts are read from RAM |
| GPU + RAM + disk, RAM + disk | The model is larger than memory and parts are read from the SSD while it writes: slow |
| CPU | No usable GPU |

![Browse all models](images/app-catalog.png)

**Quantization.** Model files store their weights in fewer bits than the original, and the tag in a file's name (Q4_K_M, Q8_0) says how. The app shows the tag with the file's average, such as "Q4_K_M · 4.9 bits/weight": fewer bits make a smaller and usually faster file whose output deviates more from the original model. The **info button** beside it explains the method, what this file really contains, what it costs, and how it compares with the model's other files in size and estimated speed on this PC.

When a model comes in several quantizations, or from several publishers, its row in **Browse all models** has a menu of them, with the default marked.

**Add from Hugging Face…** takes any repository: `owner/name`, or a `huggingface.co` or `hf.co` link to a repository or a GGUF file. **List files** shows the repository's GGUF models from small to large (split files are grouped as one model), with one marked **Recommended**. To name one yourself, use `owner/name:Q8_0` or a link to the file. When you pick one, the app reads only its header (a few MB) and tells you whether this build can run it and how fast; an unsupported model is refused before anything large is downloaded. A file the catalog lists is downloaded as the catalog's version; any other is marked "Not from the DirectLLM catalog" and checked against the hash Hugging Face reports.

![Add from Hugging Face](images/app-add-model.png)

**Open a GGUF…** (on the Models screen and in the model menu) uses a file anywhere on your PC without copying it.

Choosing a model that is not in use opens the **plan** dialog: where the model will run, how much video memory and RAM it takes, the context size and the estimated speed. **Use** makes it the model in use; **Load now** also loads it. Nothing loads when the app starts: the model loads when you send the first message, when a program calls the server, or when you click **Load now** (model menu, tray). **Unload** frees its memory.

## Where models are kept

- **The download folder** receives every download, as `<folder>\<owner>\<repository>\<file>`. It is `%USERPROFILE%\DirectLLM\models` unless you change it in Settings. Models are not deleted when you uninstall the app; delete them in File Explorer.
- **Model folders** are folders with models you already have, in any layout (searched three levels deep). Add them on the Models screen or in Settings.
- Both are stored in `%USERPROFILE%\DirectLLM\models.json`, which the `dllm` command-line tool reads too, so the app and `dllm` see the same models.
- The environment variable `DLLM_MODEL_PATH` adds more folders, separated by `;`.

## The Server page

![The Server page](images/app-server.png)

- **The server card**: **Start** or **Stop**, and where it listens. Stopping while requests run asks first. If the port is taken, the card says so and offers **Try another port**, which picks a free one nearby and starts on it.
- **Model**: the model in use and its state (not loaded, loading, ready, writing), where it runs and its context size with the window agents are told (`ctx 40960 (agents: 38400)`; for a model that is not loaded, the planned context, or "promised to agents" once an agent was told it); whether its chat template takes tools and whether it can see images; **Load now**, **Unload** and **Change model…**. When the context was chosen for agents (Settings, Context: Automatic with the server on, or For code agents) and the plan is slow or short for them, a line under the card says so: "Slow for code agents: est. 6.3 tok/s with the context full", "Code agents get only 16K here; Claude Code's own prompt is 20.5K", or "This model cannot serve code agents on this PC", with **Models for agents…** (the Models page). When the context was chosen for chat and is below 32K, the line says code agents need more, with **Reload for agents**, which shows the plan with the agent goal (`auto:64K`) and saves it (reloading a loaded model). The card then shows the context the plan or the load gives, which can be less than 64K: Qwen3 models stop at their trained 40,960.
- **Connect**: the two base URLs agents ask for (the OpenAI one ends in `/v1`, the Anthropic one does not), the model id `directllm` (any model name works; this one stays the same when you change models), the API key (**Generate**, **Copy**, **Clear**) and the port (type a number and press Enter; a running server restarts on it). After a port or key change, agents configured with the old values are offered **Update all**.
- **Network access (listen on ::)**: off by default, so only programs on this PC can connect (127.0.0.1). Turned on (after a confirmation), the server listens on every network interface, IPv4 and IPv6, and needs the API key (one is generated if none is set; the key cannot be cleared while network access is on). The card lists the addresses other devices use. Windows may ask whether to let DirectLLM through the firewall: allow it on private networks only. Agents on this PC keep using 127.0.0.1.
- **Now**: requests running and waiting, what the active one is doing (reading the prompt or writing), the last decode and prefill speeds, totals since the server started, and memory (with the conversation cache: `prefix cache 2 · 1.6/8.0 GiB`, the conversations it holds and the RAM they take of its budget; `prefix cache: disk only` when no RAM is left for them and the disk keeps them).
- **Requests**: the last 200 requests, newest first: time, client (Claude Code, Codex, opencode and so on, from the request's User-Agent; Chat for the app's own chat), endpoint, status, prompt tokens and how many came from the cache (`17.9K cached`; `17.9K restored from RAM` when the conversation cache brought the conversation back; `18.2K restored from disk` when it came from the cache on disk, after a restart; `evicted from RAM` when it had to drop it and the prompt was read again), output tokens, speed, duration and how it ended (`stop`, `tool_calls`, `length`, with "the context is full (N tokens)" when the reply filled the context), or the error (such as `context_length_exceeded` for a prompt too long, `kv_cache_exhausted` when video memory ran out before the context was full). **Copy** copies the log as tab-separated text; **Clear** empties it. The log is not saved.

## Agents

![The Agents page](images/app-agents.png)

The Agents page shows a card for each agent DirectLLM knows, the ones installed on this PC first. The strip at the top shows what agents need from the server (running, a model, the window agents are told, the output limit, tools) with a button to fix what is missing. Each card of Claude Code, Codex, opencode and Crush says how much conversation the window leaves after the agent's own first request (its system prompt and tools: Claude Code 20.5K tokens, Crush 17.2K, Codex 9.1K, opencode 6.8K): "About 32K tokens of conversation after its own 20.5K prompt" at 64K, or a warning when the window is smaller than that prompt. **Rescan** looks for agents again (after you installed one).

| Agent | Launch | Apply config | Notes |
|---|---|---|---|
| Claude Code | yes | no (Snippet only) | Unofficial: Anthropic does not support other models in Claude Code. The launch passes its settings with `--settings`, which rank above your own `~/.claude/settings.json`. Claude Code's own background requests (session titles, the auto-mode safety check) stay on: the conversation cache brings the main conversation back after them |
| Codex (its desktop app: below) | yes | the app-owned file `~/.codex/directllm.config.toml` (Codex 0.134 or later), then start `codex --profile directllm` | The launch configures Codex with `-c` options alone |
| opencode | yes | `provider.directllm` in `~/.config/opencode/opencode.json` | The launch passes its configuration in `OPENCODE_CONFIG_CONTENT` (with `--standalone` for opencode 2). It turns opencode's session titles off: the title request sets no output limit, and a thinking model thinks about it for minutes before your first request runs |
| Crush | yes | `providers.directllm` in `~/.config/crush/crush.json` | The launch uses an app-owned configuration and data folder, so your own Crush settings are not read for it |
| Grok (xAI Grok Build) | yes | a `[model.directllm]` table in `~/.grok/config.toml` | |
| DeepSeek Harness (`dsh`, npm `@deepseek-ai/dsh`) | yes | a provider in `~/.dsh/cordis.patch.yml` | The launch runs `dsh web` with an overlay file of ours (`--patch`): its Web UI opens in the browser with the local model chosen, also for session titles. Apply config adds the model to the picker of the Web UI and of the desktop app, and leaves the default model alone. Written from the source of the project (a developer preview), not yet run |
| Claude Code for VS Code, Continue, Cline, GitHub Copilot | | | Snippet: the settings to paste |
| Zed, Kilo Code | | yes | Or the snippet |

- **Launch** opens the agent in a new terminal in a folder you choose (the button beside Launch shows it and lists recent folders and **Browse…**; asked the first time), with the server's URL, the model and the key set for that terminal only. It starts the server first if it is off. It changes none of your files. **More > Details** shows exactly what Launch runs (the key masked).
- **Apply config…** writes DirectLLM's entry into the agent's own configuration so the agent works when you start it yourself. A preview shows the file, the lines that change, where the backup goes and what Revert will do; nothing is written until you confirm. Comments and everything else in the file are kept. A file that does not parse, or one you changed since the preview, is not touched. The card then says "config applied"; "config out of date" after a port or key change (**Update config…**), and "config edited by you" if you changed DirectLLM's entry.
- **Revert config…** removes exactly what Apply wrote (and deletes a file the app created). **Restore the backup** puts back the file as it was before, when it still holds exactly what the app wrote. The backups and the record of what was written are in `%LOCALAPPDATA%\DirectLLM\agents`.
- **Snippet** shows the configuration to paste yourself, for agents the app does not edit.
- **The context agents are told.** Every launch, configuration and snippet tells the agent the real context of the model less a margin: a sixteenth of the context, between 1,024 and 4,096 tokens (61,440 of 65,536; 38,400 of 40,960). The margin leaves room for the agent's own extra requests, such as Claude Code's request to summarise a long conversation. The output limit is 8,192 tokens, or a quarter of the context when that is smaller. A model that is not loaded is planned first (Launch waits for it), and the next load keeps that context even if less video memory is free by then. With no model in use, or a model that cannot be planned, Launch, Apply config and Snippet are off and the card says why.
- **ChatGPT desktop app (Codex).** The ChatGPT app of the Microsoft Store holds Codex. It takes its model from Codex's own configuration and from nowhere else, so Launch cannot start it on the local model. **Connect to DirectLLM…** on the Codex card makes DirectLLM the default in `~/.codex/config.toml`, after a preview: your own `model` and `model_provider` lines stay in the file as comments, and `directllm-models.json` is written beside it. **Restore…** takes DirectLLM's lines out and puts yours back; whatever you or the app changed elsewhere in the file since stays. Codex in a terminal and in editors reads the same file, so it switches too. Restart the app after either. The app's ordinary chats are not meant to change. No sign-in is needed for Codex on the local model. While it is connected it needs DirectLLM's server: stopping the server or quitting asks whether to restore it first.
- **Claude Desktop.** It imports its configuration itself: **Save config to import…** on the Claude Code card writes the file and lists the steps. Claude Desktop assumes a window of 200K tokens for a model it does not know, so a long conversation can exceed the local model's context. This path follows Anthropic's documentation and has not been run against Claude Desktop.
- **Not on the page**, because they cannot use a local server: Gemini CLI and Antigravity's command line speak only Google's API, Antigravity's desktop app takes no other server, Cursor's own servers call the model and cannot reach 127.0.0.1, and Roo Code is discontinued.
- **Agents that are not installed** are folded under one heading at the end of the page.
- **Restart after a smaller context.** A launched agent keeps the window it was told until it is restarted. When the model's window becomes smaller (another model, a smaller context setting, a load that could not keep the promised context), the page says which agents launched in this session need a restart, their card says "restart needed", and the tray menu has a line for each. Launch them again, or **Dismiss** the message. A configuration written by Apply config shows "config out of date" (**Update config…**) instead.
- **Settings > Agents > Remove all agent configurations** reverts everything the app wrote. Do it before uninstalling.

Agents send long prompts (system prompt, tool definitions, files): use a model with tools and a context of 32K or more, 64K for comfort. The agent and the chat share the one model and take turns.

## Chatting

Click **Chat**, then **New chat** (the Chat page starts one if none is open), type, and press **Enter** to send (**Shift+Enter** starts a new line). The first message loads the model if needed ("Loading …", then "Reading the prompt…"). Answers stream in and are shown as formatted text: code blocks with a Copy button, tables, lists and quotes. Links ask before they open in your browser.

- **Stop** ends the answer and keeps what was written.
- When the conversation fills the model's context, the answer stops and a notice under it says "The reply stopped: the context is full (N tokens)"; start a new chat or load the model with a larger context. Nothing is cut from the conversation to make room: a message too long for what is left is refused with the counts. If the answer fails part-way (for example video memory ran out before the context was full), the text so far stays and the error shows under it.
- **Copy** under an answer copies it.
- **Regenerate** writes the last answer again.
- The status bar shows where the model runs, video memory and RAM, and the speed. Click the video-memory figure for details.

**Thinking.** Models that think first show their thinking in a collapsed section, "Thought for N s"; click it to read it. The box under the input sets how much the model thinks in this conversation:

| Choice | Effect |
|---|---|
| Think | The model's default (thinking on) |
| Don't think | Answers directly: faster, sometimes less careful |
| Think a little | Muse Glimmer and Qwen4 think briefly; other models treat it as Think |
| Think moderately | Muse Glimmer thinks a moderate amount; Qwen4 treats it as Think hard, other models as Think |
| Think hard | Muse Glimmer and Qwen4 think at length; other models treat it as Think |
| Think hardest | The most Muse Glimmer (its default) and Qwen4 can think; other models treat it as Think |

Qwen2.5 and Llama 3 models do not think, whatever the choice. Muse Glimmer cannot be told not to think: with Don't think it answers directly, but it may still think briefly when tools are on, and rarely some of its thinking ends up in the answer.

**Images.** Click the paperclip, or paste an image or image files into the input box (up to 8 per message). Qwen3.5 and Qwen4 models see images when their vision file (`mmproj*.gguf`) is next to the model. If it is missing, the answer offers to download it (for catalog models) or **Choose the mmproj file…**. A text-only model says it cannot see images.

![A chat with the app](images/app-chat.png)

## Tools

While it answers, the model may use three built-in tools:

| Tool | What it does |
|---|---|
| `get_current_time` | Reads the local date, time and time zone |
| `calculate` | Evaluates an arithmetic expression (`+ - * / % ^`, parentheses, `pi`, `e`, `sqrt`, `ln`, `sin`, `round`, `min`, `max` and similar) with its own small parser |
| `fetch_url` | Reads a web page: HTTP(S) GET only, public sites only (local, private and link-local addresses are refused after the name is resolved, and on every redirect), at most 2 MB and 15 s, HTML reduced to text |

Each call shows in the answer as a collapsed line, such as "Used calculate: 123456 * 789", above the text; click it to see the arguments and the result. Calls run without asking. A result is cut to an eighth of the context (at most 4,096 tokens). One message allows at most 5 rounds of tool calls, after which the model answers with what it has; a call repeated with the same arguments is not run again. **Stop** works as usual, also while a tool runs. Conversations keep the calls and results, so a reopened conversation continues with them.

Tools are offered only to models whose chat template takes tool calls (Qwen3, Qwen3.5, Qwen4, Qwen2.5, Granite 4.2, Llama 3, Muse Glimmer). Small models call them less reliably. Switch them off, or only the web fetch, in Settings. There is no file access, no code execution and no MCP in the app; to give a model other tools, connect an agent to the [server](#server-and-tray), which passes tools through. `dllm run` has no tools.

![A tool call in an answer](images/app-tools.png)

## Conversations

On the Chat page, the list on the left keeps your conversations, newest first, under Today, Yesterday and Earlier. A new chat is saved with its first message and named after it. Right-click a conversation to **Rename** or **Delete** it (deleting asks first and cannot be undone). You can switch to another conversation while one is still answering; it keeps going.

Conversations are JSON files in `%LOCALAPPDATA%\DirectLLM\conversations`, and their images are in its `images` folder. All conversations share the one loaded model, and the conversation cache keeps the ones you leave in RAM (and long ones on disk), so coming back to one usually costs a moment. A conversation that is no longer in the cache is read again from the start when you next send.

## Settings

Open **Settings** at the bottom left. Change fields, then **Save** (folder changes apply at once).

| Group | Setting | What it does |
|---|---|---|
| Model | Context size | How much text a conversation can hold. **Automatic** (the default): for code agents while the server is on when the model loads, otherwise for chat. **For code agents**: a long context (up to 256K where the model and the PC allow and reading it again would take at most 10 minutes; 64K with Conversations first off), paying speed up front only to reach 32K. **For chat**: as much as stays fast on this PC. **Maximum**: the model's full length. **Custom**: `auto`, `auto:agents`, `auto:64K`, `max` or a number of tokens (`8192`, `32K`) |
| | VRAM limit, RAM limit | The most video memory or RAM a model may use (`8G`); empty for none. Use them to leave room for games or other programs |
| | Conversation cache | `auto` (the default), `off`, or a size (`4G`): RAM that keeps a conversation the model had to set aside (an agent's side request such as a title, a chat turn while an agent works, a second agent) and brings it back in a fraction of a second when its next request comes, instead of reading its whole prompt again. `auto` takes a quarter of the RAM the model leaves free, at most 8 GB; the app gives it back first when other programs need RAM. `off` does not turn off **Keep on disk** |
| | Keep on disk | `Conversations too` (the default), `System prompts and tools only`, or `Off`: also keeps long prompts on disk, so an agent's system prompt and tools (and conversations you came back to, that were open when the app closed, or that did not fit in memory beside another) outlast a reload or a restart. Its first request after a restart then takes a few seconds instead of reading its whole prompt again (Claude Code on Qwen3.5-9B: 5 s instead of 24 s on a SATA SSD). Requests sent with `cache_prompt: false` are never written |
| | Disk size | `auto` (the default: 16 GB or a tenth of the free space, whichever is smaller; off below 2 GB) or a size, for every model together, with the current use beside it |
| | Disk writes per day | `auto` (the default: twice the disk size) or a size (`32G`): the most the disk cache writes in a day (UTC), to spare the SSD, with what was written today beside it. The count survives a restart and covers every program on the folder. Past it only system prompts and tools are written |
| | Folder | Where the disk cache lives (empty: the default under your profile, `%LOCALAPPDATA%\DirectLLM\prefix-cache`, which the packaged app redirects into its own storage): Browse picks another, preferably your fastest drive. Beside it the drive's read speed (Measure reads it again) and how long a 20K-token prompt takes to restore there; a warning on a hard disk (the default folder there leaves the disk cache off) and when the folder is outside your profile. **Clear** deletes what it holds. The files can be turned back into your prompts by someone with them and the model, and are not encrypted: treat the folder like your conversation files. The app and `dllm` share it only when both are pointed at the same folder |
| | Conversations first | On (the default) or off. A long conversation stays in video memory beside a short request (a title, a side question). With the conversation cache on `auto`, a MoE model's experts also give RAM to conversations set aside, where that costs at most a tenth of the speed; when the experts fill the RAM, often none. Recommended for code agents |
| | Conversation memory format | `f16` (the default) or `q8`, which takes about half the memory for the same conversation length, so a longer context fits. In our measurements the most likely token differed at fewer than 1 to about 7 of 100 positions, depending on the model, and the speed can change either way. Applies at the next load |
| | Warm expert cache | On (the default) or off. MoE models only: the experts the GPU kept last time are listed at unload, and after the next load they are uploaded while the app is idle. The first reply then decodes about as fast as later ones instead of at half speed. It never delays a request |
| | Device | `auto`, `cpu`, `gpu`, or `gpu:N` for graphics adapter N |
| | CPU threads | Threads for the parts that run on the CPU; empty for the physical cores |
| | Speculative decoding | `auto`, `on` or `off`: the model drafts a few tokens ahead with its own prediction layer, where it has one (auto: while it is faster, and not when that layer does not fit in video memory beside the model) |
| | LoRA adapter | A LoRA adapter (llama.cpp's GGUF adapter format) made for the model, picked with Choose… and applied at the scale beside it (1: as trained), as `--lora-scaled FILE:SCALE` does; Clear removes it. An adapter for another model fails the load with a message naming it |
| | Debug keys | `key=value`, separated by commas, for troubleshooting when asked; `dllm dev keys` lists them. Leave empty |
| Models | Download folder, Model folders | See [Where models are kept](#where-models-are-kept) |
| | Hugging Face endpoint | A mirror URL, if huggingface.co is slow or blocked where you are |
| | Access token | Only for gated repositories; stored encrypted for your Windows account |
| | Calibrate this PC | Measures the GPU and CPU again for the speed estimates |
| Chat | Allow tools, Web fetch | The app's own chat only; on by default; see [Tools](#tools). Applies from the next message |
| Startup | Start DirectLLM when I sign in | Starts in the tray with the server on and nothing loaded (installed app only) |
| | Keep running in the tray when the window is closed | While the server is on or a download runs |
| | Load the model when the server starts | Off by default: the first request loads it |
| | Unload the model after N idle minutes | Off by default; frees the memory when nothing used the model for N minutes (the next request loads it again) |
| Language | Display language | The language of the app: System default (the Windows display language), English, 简体中文 (Simplified Chinese), 繁體中文 (Traditional Chinese) or 日本語 (Japanese). Saved at once; applies the next time DirectLLM starts |
| Agents | Remove all agent configurations | Reverts what Apply config wrote, for every agent |

The server's port, API key and network access are on the [Server page](#the-server-page).

Model settings apply the next time the model loads; if one is loaded, Save offers **Reload the model now**. The settings are the same as the `dllm` options `--context`, `--vram-limit`, `--ram-limit`, `--device`, `--threads`, `--speculative` and `--debug`. Sampling and thinking are set per conversation, not here.

**About**, at the end of Settings, shows the version, the license (BSD-3-Clause), the third-party notices, and **Open logs folder**.

![Settings, About](images/app-about.png)

## Server and tray

**Start** on the Server page makes the model available to other programs at `http://127.0.0.1:3556/v1` (the port is on the Server page). It speaks the OpenAI chat and completions API, the OpenAI Responses API and the Anthropic Messages API, so agents, editor plugins and scripts that use those APIs work with it: set their base URL to the endpoint, or use the Agents page. It listens on this PC only unless Network access is on. Without an API key, any program on this PC can use it; **Generate** creates a key, which clients then send as a bearer token (or `x-api-key`). The server remembers whether it was on. The chat window and the server share one model and take turns, in the order requests arrive; the first request loads the model if needed.

The app has an icon in the notification area, a small bottle in black or white to match the taskbar: solid while the server is on with a model, an empty outline when the server is off or no model is chosen, with a small star inside while loading or answering, and with an exclamation mark after an error. Its menu shows the model and server state, and has Open DirectLLM (or double-click the icon; it opens the Server page), Start or Stop server, Load now or Unload, Copy endpoint URL, Copy API key, Launch for up to three agents you launched from the window (in their last folder), a line for each launched agent that needs a restart because the context became smaller, up to five models to switch to, More models…, Start at sign-in and Quit DirectLLM.

Closing the window hides it to the tray while the server is on or a download runs (a notification says so the first time); otherwise closing quits. Use **Quit DirectLLM** in the tray menu to stop it. Starting the app again while it runs shows the running window. Notifications tell you when a download finished, a model loaded or failed, and the server started, unless the window is in front.

## Logs

**Settings > About > Open logs folder** opens `%LOCALAPPDATA%\DirectLLM\logs` (for the Microsoft Store app, the same folder under the package's storage). `app.log` records model loads, errors and notifications; it is capped at 2 MB, with the previous file kept as `app.1.log`. A crash writes a `crash-*.log` (the last five are kept). Logs stay on your PC; attach them when you report a problem.

## Troubleshooting

| Problem | What to do |
|---|---|
| Speeds say "rough est." | Click **Calibrate this PC** (Models screen or Settings); it takes a few seconds |
| A model is slow, or the status bar warns that another program took video memory | Close games or other GPU programs, choose a smaller model or quantization, or lower the context size. The app gives memory back when other programs need it and gets slower until it returns |
| A model does not load ("out of memory") | Pick a smaller model, set a smaller context size, or set a VRAM or RAM limit so the plan keeps more on the CPU |
| "Cannot run here" when adding a model | This build does not support that model's architecture or file type; choose another file |
| The load fails on an older CPU | The engine needs AVX2 and FMA |
| Image questions fail | Qwen3.5 and Qwen4 need their mmproj next to the model: use the answer's download offer or **Choose the mmproj file…**. Other models are text-only |
| Downloads fail or are slow | Set a Hugging Face mirror in Settings; gated repositories need an access token |
| The server does not start | The Server page says why; if the port is in use, click **Try another port** |
| An agent says the model's context is too small, or its first request fails with `context_length_exceeded` | Click **Reload for agents** on the Server page (or set Context to For code agents in Settings), and use a model with enough memory for it (**Models for agents…**). An agent launched before the change needs a restart (the Agents page says so) |
| A request or an answer fails with `kv_cache_exhausted` | The conversation needed more video memory than was left before it reached the context size (another program took some, or the context is larger than the card holds comfortably). Close other GPU programs, start a new conversation, or set a smaller context size |
| An agent cannot call tools | The model in use has no tool calls (the Server page shows "tools: no"); choose another model |
| Other devices cannot connect with Network access on | Allow DirectLLM through Windows Firewall on private networks, use one of the addresses the Server page lists, and send the API key |
| Apply config refuses a file | The file does not parse (fix it first) or is read-only; the snippet shows what to paste instead |
| Start at sign-in is greyed out | It works only in the installed (MSIX) app |
| The window closed but the app is still running | It is in the tray because the server is on or a download runs; use **Quit DirectLLM**, or turn off "Keep running in the tray" |
| Something else went wrong | Open the logs folder and look at `app.log` and any `crash-*.log` |
