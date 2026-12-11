# Next models for DirectLLM (survey of 2026-12-10)

> **Status (2026-12-11):** Section 1 item 1 and section 5 are done: Q4_1, Q5_0, Q5_1, Q2_K, Q3_K, IQ2_XXS/XS/S, IQ3_XXS/S, IQ4_NL/XS and MXFP4 run on the CPU and the GPU (`5c78c87`, `4d05194`). IQ1_S/IQ1_M are not supported, and Qwen3.5-122B-A10B and Qwen3.8-Flash-Next have not been run. Section 8's re-ranking replaced section 6's order. The dense families Qwen2.5 (`qwen2`), Llama 3 (`llama`) and Granite 4.2 (`granite`) shipped in `380de00` (`Runtime/Architectures/DenseArchitectures.cs`). Their tool calls are parsed too (Llama 3's bare JSON since `04d113b`). Next by section 8: `mistral3` (Tekken, YaRN). DeepSeek-V4-Flash (sections 3-4) is not started; section 8 drops it from the small-change ranking.

Scope: which open-weight architectures to add after qwen3 / qwen3moe / qwen35 / qwen35moe / qwen4exp, and whether a 100B+ DeepSeek model is feasible on consumer hardware.

How to read the evidence:

- **[HF]** = Hugging Face API / `config.json` fetched 2026-12-10 (parameter counts are the safetensors totals, download counts are HF's rolling counter).
- **[llama.cpp]** = local checkout at `5e01c729d` (2026-12-09), `src/models/*.cpp` and `src/llama-arch.cpp`.
- **[ds4]** = local checkout at `68112aa` (2026-12-09). **[strata]** = local checkout at `015b075` (2026-09-08).
- **[web]** = secondary press / blog coverage found by search; treat as unverified unless a primary source is also cited.
- **(est.)** = my arithmetic, not a measurement.

## 1. Short answers

1. **Add low-bit quant types first** (Q2_K, Q3_K, IQ2/IQ3/IQ4 family, MXFP4). It is 4-6 agent-days and it immediately unlocks two 100B+ MoEs on architectures DirectLLM already has: Qwen3.5-122B-A10B (`qwen35moe`) and Qwen3.8-Flash-Next (`qwen4exp`).
2. **Next architectures, in order:** `gemma4`, a generic dense pack (`mistral3` + `granite`), `gpt-oss`, `inkling2_loop`, and the MLA pack (`deepseek2` / `mistral4`).
3. **No DeepSeek model of 100-200B exists.** The smallest current DeepSeek chat model is DeepSeek-V4-Flash at 284B total / 13B active; its 4-bit files are 145-153 GiB, which is probably what "100多B" refers to. It can run here only at about 2 bits and only slowly: roughly 0.5-1 tok/s on this machine's SATA SSD, 2-6 tok/s with NVMe, 4-7 tok/s with 64 GB RAM and NVMe (est., section 4). It costs 12-18 agent-days and should come after everything above.

## 2. Landscape: small and medium open-weight models

Columns: total / active parameters, license, llama.cpp architecture name, what is new relative to DirectLLM, adoption signal, fit for 4-16 GB VRAM with 16-32 GB RAM.

### 2.1 Already covered by DirectLLM's architectures

| Model | Released | Params (total / active) | License | llama.cpp arch | Adoption [HF] | Notes |
|---|---|---|---|---|---|---|
| Qwen4-35B-A3B | 2026-12-03 | 35B main / ~3.8B active; HF counts 56.8B with n-gram table | Apache-2.0 | `qwen4exp` | unsloth GGUF 19.7M downloads | Supported today |
| Qwen3.8-27B (dense) | 2026-08-05 | 27.8B | Apache-2.0 | `qwen35` (config says `Qwen3_5ForConditionalGeneration`) | unsloth GGUF 9.1M | Same graph as Qwen3.5-27B: 64 layers, 3:1 linear/full attention. Should load today; verify |
| Qwen3.6-27B / 35B-A3B | 2026-04-21 / 04-15 | 27.8B / 35.95B | Apache-2.0 | `qwen35` / `qwen35moe` | 1.8M / 3.1M (base repos) | Same parameter counts as 3.5; should load today |
| Qwen3.5-0.8B / 2B / 4B / 9B | 2026-02-27..28 | 0.87B / 2.27B / 4.66B / 9.65B | Apache-2.0 | `qwen35` | 1.8M-4.8M each | The 4-8 GB VRAM tier |
| Qwen3.5-122B-A10B | 2026-02-24 | 125B / 10B | Apache-2.0 | `qwen35moe` | unsloth GGUF 121k | 100B+ on an existing arch; needs low-bit quants to fit (section 5) |
| Qwen3.8-Flash-Next | 2026-08-24 | HF: 180B incl. n-gram table (about 125B main, est.) | "other" (custom) | `qwen4exp` (config says `Qwen4ExpForConditionalGeneration`) | unsloth GGUF 7.2M | 512 experts, top-10, hidden 2560. Same arch family as Qwen4; needs low-bit quants |
| DeepSeek-R1-0528-Qwen3-8B | 2025-05-29 | 8B | MIT | `qwen3` | 475k | Loads today |

Sources: [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B), [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next), [Qwen3.5-122B-A10B](https://huggingface.co/Qwen/Qwen3.5-122B-A10B), [unsloth/Qwen3.8-Flash-Next-GGUF](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF), ds4 `docs/MODELS.md` (Qwen3.8 sizes), [heise on Qwen4](https://www.heise.de/en/news/Qwen4-opens-up-Alibaba-releases-model-with-open-weights-11549776.html). Qwen4-27B / Flash / Plus are announced but unreleased [web].

### 2.2 Not yet supported

| Model | Released | Params (total / active) | License | llama.cpp arch | New work for DirectLLM | Adoption [HF] | Fit |
|---|---|---|---|---|---|---|---|
| **Gemma 4** E2B / E4B / 12B / 26B-A4B / 31B | 2026-04-02 (12B: 2026-05-23) | E4B about 7.7B stored (read off a derivative repo, unverified); 11.96B; 25.8B / 3.8B; 31.3B | Apache-2.0 | `gemma4` | Interleaved sliding-window (1024) and global attention with different head dims and KV-head counts; QK-norm; post-norms; logit soft-capping; per-layer token embeddings and shared-KV tail layers (E2B/E4B); MoE that runs a dense FFN beside 128 experts (top-8) with per-expert scale; Gemma tokenizer and chat format | 31B-it 5.2M, 26B-A4B-it 3.6M, unsloth 26B GGUF 5.5M, 12B GGUF 2.1M | Best match for the whole 4-16 GB range |
| **gpt-oss-20b** (and 120b) | 2025-08-05 | 20.9B / 3.6B (117B / 5.1B) | Apache-2.0 | `gpt-oss` | Alternating sliding-window (128) / full attention, attention sinks, YaRN, 32 experts top-4 with biases, o200k tokenizer, Harmony chat format; common GGUFs are MXFP4 | 20b 5.6M, ggml-org GGUF 612k | 20b fits 16 GB; 120b is another 100B+ MoE |
| **Ministral 3** 3B / 8B / 14B, **Devstral Small 2** 24B, Magistral Small 24B | 2025-12 | 3.85B / 8.9B / 13.95B / 24B | Apache-2.0 | `mistral3` (plain llama-style graph) | Standard pre-norm RoPE/GQA transformer; Tekken tokenizer; Mistral chat template | 14B 236k-268k; Devstral GGUF 132k | 3B-14B cover 4-12 GB |
| **Granite 4.2** 3B / 8B / 30B | 2026-08-07 | 3.66B / 8.79B / 29.3B | Apache-2.0 | `granite` (`GraniteForCausalLM`, dense) | Standard dense transformer plus Granite scaling factors; tokenizer | 8b GGUF 322k | Good; 512K context claimed [web] |
| **Inkling-2-Mini** (Thinking Machines) | 2026-11-17..20 | 26.4B / 3.1-3.4B (sources differ) | Apache-2.0 | `inkling2` / `inkling2_loop` | Looped core (layers 6-18 run 3 passes: 48 layer visits from 24 layers), relative-position bias instead of RoPE, log-scaled positions, short conv, sliding window 1024, 128 experts top-8 without shared expert, soft-capped gates | unsloth GGUF 6.8M in three weeks | Q4_K_M 15.5 GiB; fits with expert offload |
| **GLM-4.7-Flash** | 2026-01-19 | 31.2B / about 3B (est.) | MIT | `deepseek2` (`Glm4MoeLite`) | MLA (q_lora 768, kv_lora 512, split rope/nope key dims), 64 experts top-4 + 1 shared, `noaux_tc` routing, MTP layer | base 903k, unsloth GGUF 242k | Fits 16 GB at Q4 |
| **Mistral Small 4** | 2026-03-16 | 119B / 6-6.5B | Apache-2.0 | `mistral4` (reuses the MLA graph) | MLA + YaRN (factor 128), 128 experts top-4 + 1 shared | base 31k; GGUFs about 68k | 100B+; needs low-bit quants |
| **Muse Glimmer 30B** (Meta) | 2026-08-09 | 30B dense | Apache-2.0 [web] | `muse-glimmer` | Sliding-window pattern of 4, gated attention output, QK-norm, post-norms, logit scale | unsloth GGUF 365k | Q4 just under 16 GB [web] |
| **Kimi-Linear-48B-A3B** | 2025-10-30 | 49.1B / 3B | MIT | `kimi-linear` | Kimi Delta Attention (linear) + MLA KV cache | GGUF 58k | Niche |
| **LFM2.5-24B-A2B** (Liquid) | 2026-10-12 | 24B / 2B | "other" (LFM licence) | `lfm2moe` | Conv blocks mixed with attention, 64 experts top-4 | unsloth GGUF 748k | Fits; licence limits value |
| **Granite 4.0-H** Micro / Tiny / Small | 2025-10 | 3B / 7B-A1B / 32B-A9B | Apache-2.0 | `granitehybrid` | Mamba2 + attention hybrid | superseded by 4.1 / 4.2 [web] | Low priority |
| **Laguna-XS 2.1** (poolside) | 2026-06-20 | 30B / 3B (llama.cpp type label) | not checked | `laguna` | 1:3 global/sliding, per-head softplus output gate, YaRN on global layers [strata] | GGUF 10k | Low adoption |
| DeepSeek R1 distills (Qwen 1.5B-32B, Llama 8B/70B) | 2025-01-20 | 1.5B-70B | MIT | `qwen2` / `llama` | Qwen2 / Llama 3 dense graphs | Qwen-32B 656k | Old; covered if the dense pack lands |

No new model in scope from: **Microsoft Phi** (no Phi-5; the latest are the Phi-4 family and Phi-4-reasoning-vision-15B [web]), **OpenAI** (no successor to gpt-oss), **Meta Llama** (Meta's 2026 open releases are the Muse line [web]).

Too large for the target (listed for completeness): DeepSeek-V4-Pro 1.6T / 49B, DeepSeek-V4.1-Flash 552B + 196B Engram, GLM-5.3-Flash 320B / 18B (MIT), GLM-5.2 / 5.3 about 750B, MiniMax-M3 428B / 23B and M3.1-Flash (220B per HF), Kimi-K3 2.8T, Mistral Large 4 1T-A52B, Muse Spark Open 816B-A42B, Qwen3.8-2.4T-A95B.

Sources: [Gemma 4 blog](https://blog.google/innovation-and-ai/technology/developers-tools/gemma-4/), [Gemma 4 model card](https://ai.google.dev/gemma/docs/core/model_card_4), [gemma-4-26B-A4B-it config](https://huggingface.co/google/gemma-4-26B-A4B-it), [gpt-oss announcement](https://openai.com/index/introducing-gpt-oss/), [gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b), [Mistral Small 4](https://mistral.ai/news/mistral-small-4/), [Mistral 3](https://mistral.ai/news/mistral-3), [Granite 4.2](https://research.ibm.com/blog/introducing-granite-4-2), [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini), [Inkling 2 Mini coverage](https://www.testingcatalog.com/thinking-machines-releases-inkling-2-mini-looped-open-model/), [GLM-4.7-Flash](https://huggingface.co/zai-org/GLM-4.7-Flash), [GLM-5.3-Flash docs](https://docs.z.ai/guides/llm/glm-5.3-flash), [Muse Glimmer coverage](https://www.constellationr.com/insights/news/meta-releases-open-weight-muse-glimmer-model-open-muse-spark-12-tap), [MiniMax-M3](https://huggingface.co/MiniMaxAI/MiniMax-M3), [Kimi-Linear](https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Instruct), [LFM2.5-24B-A2B](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B); architecture details from llama.cpp `src/models/{gemma4,openai-moe,inkling2,deepseek2,mistral4,muse-glimmer,kimi-linear,laguna}.cpp`.

Quality signals are thin and mostly vendor-reported: Thinking Machines claims Inkling-2-Mini leads open models under 100B on DeepSWE v1.1 (48.2%) and matches Qwen3.8-27B on the Artificial Analysis index at about 2.8x less compute [web, vendor]; guides for 16 GB cards still name gpt-oss-20b and Gemma 4 26B-A4B as defaults [web]. Download counts above are the firmer signal.

## 3. DeepSeek models

| Model | Released | Params (total / active) | Architecture | llama.cpp arch | Licence |
|---|---|---|---|---|---|
| DeepSeek-V3 / V3-0324 / R1 / R1-0528 | 2024-12 .. 2025-05 | 671B / 37B | MLA + MoE (256 experts, top-8, 1 shared), MTP | `deepseek2` | MIT |
| R1 distills | 2025-01-20 | 1.5B-70B | Qwen2.5 / Llama 3 dense students | `qwen2` / `llama` | MIT |
| R1-0528-Qwen3-8B | 2025-05-29 | 8B | Qwen3 dense | `qwen3` | MIT |
| DeepSeek-V3.1 / V3.1-Terminus | 2025-08 / 09 | 671B class | Same as V3 | `deepseek2` | MIT |
| DeepSeek-V3.2-Exp / V3.2 | 2025-09-29 / 12-01 | 685B / 37B | V3 + DeepSeek Sparse Attention (lightning indexer) | `deepseek32` | MIT |
| DeepSeek-V4-Flash (preview), **-0731** (GA) | 2026-04-22, 2026-07-31 | **284B / 13B** (HF counter: 304B with DSpark stages) | CSA + HCA compressed attention, mHC, MoE | `deepseek4` (PR #24162, 2026-06-29) | MIT |
| DeepSeek-V4-Pro, -0813 | 2026-04-22, 2026-08-13 | 1.6T / 49B | Same family | `deepseek4` | MIT |
| DeepSeek-V4-Flash-Vision-Exp | 2026-08-31 | 305B | V4 Flash + vision | `deepseek4` | MIT |
| DeepSeek-V4.1-Flash, -1017 | 2026-09-10, 2026-10-17 | 552B backbone + 196B Engram (HF: 763B) | New V4.1 graph + Engram lookup tables | `deepseek41` (PR #31086) | MIT |

Sources: [deepseek-ai on HF](https://huggingface.co/deepseek-ai) (repo list with creation dates), [DeepSeek-V4 paper](https://arxiv.org/abs/2606.19348), [DeepSeek-V4-Flash-0731](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731), [DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017), ds4 `MODEL_CARD.md`, llama.cpp `src/models/deepseek*.cpp`. The V4.1 552B / 196B split comes from secondary coverage ([example](https://www.morphllm.com/deepseek-v4-1-flash)); the config confirms 384 experts x 40 layers and two Engram tables of about 384M rows.

**There is no DeepSeek "lite" in the 100-200B range**, released or (as far as I could find) rumoured. The candidates for "the earlier 100多B one" are:

- **DeepSeek-V4-Flash** (284B): the smallest DeepSeek chat model, and the predecessor of V4.1 Flash. Its native-precision checkpoint is 167 GB and its 4-bit GGUFs are 145-153 GiB. This is the reading used below.
- If the number matters more than the vendor: Qwen3.5-122B-A10B, Mistral Small 4 (119B), gpt-oss-120b (117B) and Qwen3.8-Flash-Next (about 125B main) are the actual 100-200B MoEs. Two of them already match DirectLLM's architectures.

V4.1 Flash is out of reach: the smallest GGUF is 217 GiB (IQ1_S) and ds4's Q2 build is 341 GiB with 152 GiB of main weights ([unsloth](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF), ds4 `docs/MODELS.md`).

## 4. DeepSeek-V4-Flash in detail

### 4.1 Architecture

From the official `config.json` [HF], llama.cpp `deepseek4.cpp`, ds4 `MODEL_CARD.md` and strata `docs/deepseek-v4-runtime.md`:

| Aspect | Value |
|---|---|
| Trunk | 43 layers, hidden 4096, vocab 129,280, 1M context |
| Attention | 64 query heads x 512 dims, **one shared KV head** (K and V come from a single `wkv` projection); low-rank query (`q_lora_rank` 1024); grouped low-rank output (8 groups, rank 1024); attention sinks; RoPE on 64 dims with YaRN (factor 16, original 65,536) |
| Local context | Raw sliding window of 128 tokens in every layer |
| Long context | Layers 0-1: window only. Even layers from 2: **CSA**, one compressed KV row per 4 tokens plus a lightning indexer (64 heads x 128 dims) that picks the top 512 compressed rows. Odd layers from 3: **HCA**, one row per 128 tokens, no indexer |
| Residual | mHC: 4 hyper-connection lanes, 20 Sinkhorn iterations |
| MoE | 256 routed experts + 1 shared, **top-6**, expert FFN width 2048, sqrt-softplus scoring, `noaux_tc`, routed scale 1.5, SwiGLU clamp 10; layers 0-2 are hash-routed from the token id |
| Expert size | 3 x 4096 x 2048 = 25.2M params; 11,008 experts = 277B of the 284B |
| Extras | 1 MTP layer; 3 DSpark draft stages (block size 5) |
| Native precision | FP4 (E2M1) experts, FP8 (E4M3) elsewhere |

This is **not classic MLA**. V3-style MLA caches a low-rank latent and splits rope/nope key dims; V4 caches a single 512-dim KV head and moves the savings to time-axis compression. `deepseek2` work therefore does not transfer to `deepseek4` beyond the low-rank query projection.

### 4.2 GGUF sizes

| Quant | Size | Source |
|---|---|---|
| IQ1_S / IQ1_M | 76.9 / 80.9 GiB | unsloth |
| ds4 Q2 recipe (IQ2_XXS gate/up, Q2_K down, Q8 spine) | 80.8 GiB | antirez |
| IQ2_XXS / IQ2_M | 84.6 / 84.7 GiB | unsloth |
| Q2_K_XL | 90.2 GiB | unsloth |
| ds4 Q2 with last six expert layers at Q4_K | 90.9 GiB | antirez |
| IQ3_XXS / IQ3_S | 97.1 / 108.1 GiB | unsloth |
| Q3_K_M / Q3_K_XL | 119.3 / 119.4 GiB | unsloth |
| IQ4_XS / IQ4_NL | 127.3 GiB | unsloth |
| Q4_K_XL | 144.4 GiB | unsloth |
| MXFP4 experts (native) | 145.3 GiB (antirez), 145.3 GiB in 4 shards (bartowski) | |
| Q4_K experts | 153.3 GiB | antirez |

Sources: [unsloth/DeepSeek-V4-Flash-0731-GGUF](https://huggingface.co/unsloth/DeepSeek-V4-Flash-0731-GGUF), [antirez/deepseek-v4-gguf](https://huggingface.co/antirez/deepseek-v4-gguf), [bartowski/DeepSeek-V4-Flash-GGUF](https://huggingface.co/bartowski/DeepSeek-V4-Flash-GGUF). The unsloth files carry no plain Q4_K_M; Q4_K_XL is the nearest. The antirez files are built for ds4's loader and may not match llama.cpp's tensor layout.

### 4.3 Feasibility

Bytes that matter (est., from block sizes: IQ2_XXS 66 B and Q2_K 84 B per 256 weights, Q4_K 144 B):

| | ds4 Q2 recipe | Q3_K | Q4_K |
|---|---|---|---|
| One expert | 6.75 MiB | 10.3 MiB | 13.5 MiB |
| All routed experts | 72.6 GiB | 110.9 GiB | 145.1 GiB |
| Routed bytes per token (43 x 6 = 258 experts) | 1.83 GB | 2.79 GB | 3.65 GB |
| Non-routed (resident) | 8.2 GiB with Q8 spine | same | same |

Only the Q2 recipe is worth modelling; Q4 keeps at most 40% of experts in memory even with 64 GB RAM and needs over 2 GB of SSD reads per token.

Placement (est.): resident spine 8.2 GiB in VRAM, about 1 GiB KV and workspace at short context, leaving about 5.5 GiB of VRAM expert cache (834 experts, 7.6%). RAM arena: about 22 GiB on a 32 GB machine (30% of experts), about 52 GiB on a 64 GB machine (72%).

Fixed compute per token (est.): the non-routed half of the model is about 6 GB at Q8 and is read every token, which is about 45 ms on the RX 6800 at the roughly 150 GB/s implied by DirectLLM's Qwen3-30B-A3B figure. CPU experts cost 2x the 35 GB/s bandwidth floor, since IQ2 decoding is not free. That gives a ceiling near 10 tok/s, consistent with strata's measured 8.6-9.2 tok/s with all experts in DRAM on 2x RTX 3090 (strata `docs/models/deepseek.md`).

Two routing assumptions bracket the result:

- **Uniform**: every expert equally likely (worst case).
- **Skewed**: 38% of experts cached covers 70% of routes; 79% cached covers 95%. This is an assumption. The only evidence is indirect: ds4 reports 11.9-19.3 tok/s on a 128 GB M5 Max with an 86 GiB expert cache over the 145 GiB MXFP4 file (ds4 `docs/SSD_STREAMING.md`), which is impossible under uniform routing and implies a miss rate under about 15%.

| Machine | Routing | SSD bytes / token | SATA 0.56 GB/s | NVMe 3 GB/s | NVMe 6 GB/s |
|---|---|---|---|---|---|
| 16 GB VRAM + 32 GB RAM (this machine) | uniform, 62% miss | 1.13 GB | 0.5 tok/s | 2.2 tok/s | 3.8 tok/s |
| 16 GB VRAM + 32 GB RAM | skewed, 30% miss | 0.55 GB | 0.9 tok/s | 3.8 tok/s | 5.9 tok/s |
| 16 GB VRAM + 64 GB RAM | uniform, 21% miss | 0.38 GB | 1.3 tok/s | 4.0 tok/s | 5.5 tok/s |
| 16 GB VRAM + 64 GB RAM | skewed, 5% miss | 0.09 GB | 3.5 tok/s | 6.7 tok/s | 7.4 tok/s |

Formula: `t = ssd_bytes / ssd_rate + 0.045 + 2 * ram_expert_bytes / 35e9`, with RAM expert bytes of 0.55 GB (32 GB machine) and 1.31 GB (64 GB machine).

Caveats: 2-bit expert quality is asserted by ds4 ("tolerate aggressive routed-expert quantization") but not benchmarked here; prefill is much slower than decode when most experts miss; the 81 GiB file must live on the fast SSD; thinking mode multiplies the token count.

**Verdict:** it would run, and on this machine's SATA SSD it would not be usable (under 1 tok/s). With NVMe it is a 2-6 tok/s demo; with 64 GB RAM and NVMe it reaches 4-7 tok/s. Qwen4-35B-A3B at 52 tok/s is the better product for the target users.

### 4.4 What DirectLLM would need

| Piece | Work | Reuse from existing code |
|---|---|---|
| Quant types | IQ2_XXS and Q2_K on CPU and GPU at minimum; unsloth "UD" mixes also need IQ1/IQ3/IQ4/Q3_K | none |
| Attention kernel | Single-KV-head attention over three row sources (raw window, compressed rows, sinks), low-rank Q, grouped low-rank O, YaRN | flash-attention shader skeleton |
| KV cache | Per-layer 128-row ring; CSA state (overlapping 2 x ratio rows) and HCA state with learned gated pooling and positional terms; separate indexer key stream. llama.cpp's `llama-kv-cache-dsv4.cpp` is 2,473 lines | none; this is the largest item |
| Lightning indexer | 64 heads x 128 dims over compressed rows, weighted-ReLU score, tie-stable top-512 | **QSA** indexer from `qwen4exp` (4 heads x 128, ratio 4, budget 2048) is the same idea at smaller scale; scoring and top-k kernels should carry over, row selection differs because DSv4 selects pooled rows |
| mHC | Full mixing matrix with 20 Sinkhorn iterations per branch | `qwen4exp` hyper-connections (low-rank variant); lane plumbing carries over |
| MoE routing | sqrt-softplus scoring, `noaux_tc` bias, top-6, routed scale, SwiGLU clamp, hash routing table for layers 0-2 | expert cache, placement planner, CPU miss path, SSD arena all reusable |
| Tokenizer / template | DeepSeek BPE; chat rendering is Python code (`encoding_dsv4.py`), not Jinja; DSML tool calls | none |
| MTP / DSpark | Optional; skip at first | - |

Estimated 12-18 agent-days for the architecture, on top of the quant work.

### 4.5 What ds4 and strata do, and what is reusable

| | ds4 (C, Metal / CUDA / ROCm) | strata (C++20 / CUDA) |
|---|---|---|
| Weights | Own GGUFs: IQ2_XXS gate/up + Q2_K down with imatrix, Q8 spine; also MXFP4 and Q4_K | Reads the native FP4 / FP8 safetensors; refuses anything under 4 bits |
| Placement | Non-routed resident; routed experts through an LRU slot cache; SSD streaming with O_DIRECT, 4 staging buffers, prefetch thread | Spine in VRAM, experts canonical in DRAM, bounded VRAM expert tier (saturates near 5 GB), zero NVMe reads in steady state or the request fails |
| Decode tricks | Miss reads start as soon as the route is known while the shared expert runs; next-layer router lookahead; offline hot-expert lists (`ds4_streaming_hotlist.inc`); Q8_K activations for integer dot products | Routed experts computed on CPU from DRAM; static hot-expert tier (9.17 vs 8.57 tok/s) |
| Measured | 11.9-19.3 tok/s, M5 Max 128 GB, MXFP4 with SSD streaming | 8.6-9.2 tok/s decode, 2x RTX 3090 + 251 GiB RAM |

Reusable for DirectLLM: no code (different language and GPU API), but ds4's Q2 GGUF recipe and hot-list idea, its read/compute overlap, and strata's notes on the indexer (tie-stable top-512), compact KV block layout and the mHC orientation bug (rows are sources, columns are destinations) are direct design input. The porting reference for graph and KV cache is llama.cpp `deepseek4.cpp` (1,476 lines) plus `llama-kv-cache-dsv4.*`. Placement, the expert cache and the SSD arena already follow the strata/ds4 shape (see `strata-ds4.md`).

## 5. Low-bit quants first

Why before any new architecture:

- Every large-MoE GGUF set that fits consumer memory is low-bit: the unsloth sets for DeepSeek-V4-Flash, Qwen3.8-Flash-Next and Qwen3.5-122B-A10B all ship IQ1 / IQ2 / IQ3 / Q2_K / Q3_K, and their "UD" files mix types per tensor, so one missing type blocks the whole file.
- It makes two 100B+ models work on existing architectures:

| Model | Quant | Size | On 16 GB VRAM + 32 GB RAM |
|---|---|---|---|
| Qwen3.5-122B-A10B | IQ2_XXS / Q2_K_XL | 34.1 / 39.0 GiB | Fits in VRAM + RAM; no steady-state SSD reads |
| Qwen3.5-122B-A10B | Q3_K_M / Q4_K_M | 52.6 / 71.3 GiB | Q3 fits with 64 GB RAM; Q4_K_M works today but streams from SSD on 32 GB |
| Qwen3.8-Flash-Next | Q2_K_XL / IQ3_XXS | 74.1 / 77.9 GiB incl. n-gram table | ds4's Q2 build has 41.7 GiB of main weights, so about three quarters of experts stay in memory; the n-gram table stays on disk |

Sources: [unsloth/Qwen3.5-122B-A10B-GGUF](https://huggingface.co/unsloth/Qwen3.5-122B-A10B-GGUF), [unsloth/Qwen3.8-Flash-Next-GGUF](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF), ds4 `docs/MODELS.md`.

- Routed bytes per token are also smaller than DeepSeek's: Qwen3.5-122B reads 48 x 8 experts of 9.4M params (about 1 GB per token at 2.25 bpw, est.), Qwen3.8-Flash-Next 48 x 10 experts of 4.9M params (about 0.7 GB, est.), against 1.83 GB for DeepSeek-V4-Flash.

Suggested order: Q2_K and Q3_K (K-quant layouts close to the existing Q4_K / Q5_K code), then IQ4_NL / IQ4_XS, IQ3_XXS / IQ3_S, IQ2_XXS / IQ2_XS / IQ2_S (codebook tables in HLSL), IQ1_S / IQ1_M, and MXFP4 (needed for the ggml-org gpt-oss files and native DeepSeek experts). CPU and GPU both. About 4-6 agent-days.

Unverified: whether DirectLLM's `qwen4exp` path handles Qwen3.8-Flash-Next's shape (512 experts, top-10, `hc_lowrank` 320) without changes. llama.cpp and ds4 both run it on the Qwen4 graph, so differences should be configuration only.

## 6. Ranking

Value is weighted toward users with 4-16 GB VRAM; cost assumes the existing MoE cache, planner, QSA, hyper-connections and Gated DeltaNet code.

| # | Item | Why | Effort (agent-days) |
|---|---|---|---|
| 0 | Low-bit quant types (prerequisite, not an architecture) | Unlocks Qwen3.5-122B-A10B and Qwen3.8-Flash-Next now; required by ranks 3 and 5 and by DeepSeek | 4-6 |
| 1 | `gemma4` | Highest adoption outside Qwen; Apache-2.0; five sizes spanning 4-16 GB; the E2B / E4B models suit Intel and Qualcomm GPUs | 5-7 |
| 2 | Dense pack: `mistral3` + `granite` (Ministral 3, Devstral Small 2, Granite 4.2; R1 distills follow) | Cheapest: a standard transformer, mostly tokenizer and template work; fills the 3B-14B tier with Apache-2.0 models | 2-3 |
| 3 | `gpt-oss` | 20b is the standard 16 GB recommendation; small graph (161 lines in llama.cpp); adds sliding window, sinks and YaRN, which rank 5 and DeepSeek reuse | 3-4 |
| 4 | `inkling2_loop` (Inkling-2-Mini) | Fastest-growing 2026 model in this size class, Apache-2.0, about 3B active; but the loop, relative-position bias and short conv are all new | 6-8 |
| 5 | MLA pack: `deepseek2` + `mistral4` (GLM-4.7-Flash, Mistral Small 4) | One MLA kernel covers a 31B MIT model that fits 16 GB and a 119B Apache-2.0 MoE; moderate adoption | 4-5 |
| - | `deepseek4` (DeepSeek-V4-Flash) | Outside the top five: 12-18 days for 0.5-7 tok/s and an 81 GiB download | 12-18 |

Muse Glimmer 30B (about 2 days once `gemma4` exists, since it shares sliding-window, QK-norm and post-norm pieces) and LFM2.5-24B-A2B (licence) are the next candidates after these.

## 7. Open questions

- Routing skew for DeepSeek-V4-Flash is inferred, not measured. Logging expert hit counts with llama.cpp or ds4 on a rented machine would replace the two-scenario bracket with a number.
- Quality of 2-bit routed experts versus Q4 for any of these models: no independent benchmark found.
- Active-parameter count for Inkling-2-Mini differs between sources (3.1B vs 3.4B).
- Licence text for Qwen3.8-Flash-Next ("other") and Laguna-XS was not read.
- Several release dates differ by a day or two between HF repo creation and press coverage; HF creation dates are used where both exist, except Gemma 4 (blog date).

## 8. Re-ranking for small structural changes (2026-12-11)

DeepSeek is dropped. The question here is narrower than section 6: which families DirectLLM can add with a small change to its existing blocks (Qwen3's attention and dense FFN), ranked by use. Download counts are HF's rolling counter, read 2026-12-11 from the API (`/api/models?filter=gguf&sort=downloads`).

| Rank | Family (llama.cpp arch) | GGUF downloads [HF] | Change against Qwen3's blocks | Verdict |
|---|---|---|---|---|
| 1 | Qwen2.5 (`qwen2`) | Qwen/Qwen2.5-1.5B-Instruct-GGUF 1.06M, 0.5B 705k, Coder-7B 569k; the R1 Qwen distills | q/k/v biases, no QK norm; the same tokenizer and ChatML (Hermes tool calls) | Done |
| 2 | Llama 3.x (`llama`) | bartowski Llama-3.1-8B 416k, 3.2-1B 307k, 3.2-3B 185k; many finetunes and the R1 Llama distills | No QK norm, interleaved (NORM) RoPE with `rope_freqs` factors, BOS, `llama-bpe` pre-tokenizer (digit runs of 3), Llama 3 template | Done (tool calls not parsed) |
| 3 | Granite 4.2 (`granite`) | ibm-granite 3b 316k, 8b 330k, 30b 291k | Llama's graph plus `attention.scale` (folded into Q); the embedding, residual and logit scales are 1 in 4.2; GPT-2 pre-tokenizer (`granite-docling`); ChatML with `<think>` and Qwen3-Coder XML tool calls | Done |
| 4 | Ministral 3 / Mistral Small 3.2 (`mistral3`) | 75-95k each | YaRN, Llama 4 attention temperature scaling, Tekken pre-tokenizer (case classes), Pixtral vision tower | Next: the text graph is small, Tekken and YaRN are the work |
| 5 | Phi-4-mini (`phi3`) | 222k | Fused QKV and gate/up, partial RoPE with LongRoPE factors | Small, less used |
| 6 | SmolLM3 (`smollm3`), OLMo 2 (`olmo2`) | 92k, less | NoPE layers; post-norms with QK norm over the whole projection | Small, little used |
| - | gemma4, gpt-oss | 630k and more | Sliding window, sinks, soft-capping, MoE variants | Not small (section 6) |

Notes on the three that were added:

- Qwen2.5 shares Qwen3's tokenizer (`qwen2` pre-tokenizer) and ChatML, so its template is Qwen3's without thinking; the attention needs only the q/k/v biases.
- Llama 3.2's `rope_freqs.weight` divides each pair's angle (`ggml_rope_cache_init`), so it folds into the shared RoPE table. llama-perplexity replaces the first token of each chunk with BOS when the vocabulary adds one but saves the text's tokens; the parity comparison has to do the same, or the second chunk's KL comes out ten times too high.
- Granite 4.2-3B's `attention.scale` is 1/64 = 1/head_dim, not 1/sqrt(head_dim): Q is multiplied by 0.125 before the usual 1/sqrt(64), so no attention kernel changes. llama.cpp against itself (flash attention on vs off) already spreads to a mean KL of 8.7e-3 on the Q4_K_M file.
