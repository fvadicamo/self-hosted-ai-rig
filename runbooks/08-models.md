# 08 - Models

Comprehensive reference for choosing, downloading, and managing AI models on a self-hosted workstation. Covers inference tools, VRAM budgeting, model formats, quantization, best picks by use case, and storage management.

Updated: April 2026. Review quarterly - the landscape changes fast.

---

## Inference tools

Three distinct tools with different trade-offs. The choice of tool determines which models and formats are available.

| Tool | Backend | CPU offload | Format | API | Use case |
|---|---|---|---|---|---|
| **vLLM** | CUDA native | No (VRAM only) | safetensors / HF | OpenAI-compatible | Production, multi-user, throughput |
| **LM Studio** (`lms`) | llama.cpp | Yes (VRAM + RAM) | GGUF | OpenAI-compatible | Exploration, experimentation, large models |
| **Ollama** | llama.cpp | Yes (VRAM + RAM) | GGUF | OpenAI-compatible | Scripting, lightweight tool integrations |

**vLLM**: all weights must fit entirely in VRAM. Maximum throughput, continuous batching, ideal for APIs served to multiple clients (n8n, Claude Code, Open WebUI). The tool of choice for 24/7 services.

**LM Studio**: since 2026 includes `llmster`, a headless daemon installable on Linux servers via CLI (`lms`). Uses llama.cpp as backend and supports splitting layers between GPU and system RAM. OpenAI-compatible API. Great for experimenting with large models that don't fit entirely in VRAM, with granular control over which layers go to GPU.

**Ollama**: lightweight daemon, scriptable, same CPU offload capability as LM Studio but more minimal interface. 10-20% faster than LM Studio in inference. Good for quick integrations and CLI usage.

**Rule of thumb:** vLLM for stable services; LM Studio for exploring and testing large models; Ollama as a lightweight alternative when LM Studio's UX is not needed.

---

## VRAM budget

### Weight size by precision (excluding KV cache)

| Precision | Bits/param | 7B | 14B | 32B | 70B | 100B | 235B |
|---|---|---|---|---|---|---|---|
| BF16 | 16 | 14 GB | 28 GB | 64 GB | 140 GB | 200 GB | 470 GB |
| FP8 | 8 | 7 GB | 14 GB | 32 GB | 70 GB | 100 GB | 235 GB |
| INT4 / Q4 | 4 | 3.5 GB | 7 GB | 16 GB | 35 GB | 50 GB | 118 GB |
| Q2_K (GGUF) | ~2.6 | ~2.3 GB | ~4.5 GB | ~10 GB | ~23 GB | ~33 GB | ~76 GB |

KV cache adds 10-20 GB depending on batch size and context window length.

### Practical thresholds by GPU tier (vLLM, VRAM only)

| GPU VRAM | BF16 (full quality) | FP8 | INT4 / Q4 |
|---|---|---|---|
| **24 GB** | Up to ~7B | Up to ~14B | Up to ~32B |
| **48 GB** | Up to ~14B | Up to ~32B | Up to ~70B |
| **80 GB** | Up to ~32B | Up to ~70B | Up to ~120B MoE |
| **96 GB** | Up to ~40B | Up to ~80B | Up to ~150B MoE |

**With LM Studio / Ollama (VRAM + system RAM):**
- Total pool: GPU VRAM + system RAM (e.g., 96 GB VRAM + 256 GB RAM = ~352 GB)
- GGUF models up to ~300 GB fit with partial CPU offload
- Speed depends on how many layers stay on GPU: layers on CPU = bottleneck (5-15 tok/s vs 50-100+ tok/s)

**MoE note:** all weights for all experts must be in memory (VRAM or RAM), not just the ones active per token.

---

## Formats: safetensors vs GGUF

Models are distributed in two incompatible formats, each designed for a different backend.

**Safetensors** (HuggingFace): native format for vLLM, HF Transformers, TGI. Weights are loaded entirely into VRAM and executed via CUDA. Original precision (BF16) can be reduced to FP8 or INT4 with standard quantization schemes (GPTQ, AWQ, NVFP4, FP8 native). Maximum throughput, continuous batching, suitable for serving multi-user APIs.

**GGUF** (llama.cpp): single-file format (or few shards) containing weights, tokenizer, and metadata. Backend: llama.cpp, LM Studio, Ollama. The key difference is **CPU offload**: layers that don't fit in VRAM are mapped to system RAM and processed by the CPU. This allows loading models larger than VRAM at the cost of speed (layers on CPU: 5-15 tok/s instead of 50-100+ tok/s). GGUF has proprietary aggressive quantizations that compress weights well beyond FP8.

---

## GGUF quantization reference

| Code | Bits/param | Quality | Notes |
|---|---|---|---|
| Q8_0 | 8.0 | Nearly identical to BF16 | Same footprint as FP8, rarely used for large models |
| Q6_K | ~6.5 | Excellent | When space allows; differences from BF16 negligible |
| Q5_K_M | ~5.5 | Very good | Good trade-off for medium-large models |
| **Q4_K_M** | ~4.5 | **Very good** | **Recommended default** - minimal loss, half the VRAM vs BF16 |
| Q3_K_M | ~3.5 | Good | Slight loss, acceptable for most tasks |
| Q2_K | ~2.6 | Adequate | Visible loss on complex tasks; first entry point for very large models |
| IQ2_XXS | ~2.0 | Degraded | Last attempt before giving up on the model |
| IQ1_S / IQ1_M | ~1.5 | Severely degraded | Purely experimental |

The "K" indicates the k-quant method (block quantization with non-uniform bit allocation to more important layers). "M" = medium (balanced), "S" = small (more compressed), "L" = large (more precise). "IQ" variants use importance quantization, a more aggressive method.

**Rule of thumb:** start with Q4_K_M. If it doesn't fit, go down to Q3_K_M or Q2_K. Below Q2_K the degradation is significant and must be evaluated case by case.

---

## Best models by use case

### Models for vLLM (production, throughput)

| Use case | Model | Vendor | Architecture | VRAM (approx) | Precision |
|---|---|---|---|---|---|
| **Reasoning** | GPT-OSS-120B AWQ | OpenAI | 117B MoE | ~33 GB | AWQ W4A16 (community) |
| **Reasoning** | Nemotron 3 Super 120B | NVIDIA | 120B MoE hybrid | ~77 GB | NVFP4 native |
| **General purpose** | Qwen3.5-122B-A10B | Alibaba | 122B MoE | ~74 GB | Q4 |
| **General purpose** | Qwen3.5-27B | Alibaba | 27B dense | ~54 GB | BF16 |
| **Coding** | Qwen3-Coder-Next | Alibaba | 80B MoE hybrid | ~46 GB | Q4 |
| **Coding** | Devstral Small 2 | Mistral | 24B dense | ~48 GB | BF16 |
| **Multimodal** | InternVL3.5-38B | OpenGVLab | ~38B VLM | ~76 GB | FP8 |
| **Multimodal** | Llama 4 Scout | Meta | 109B MoE | ~55 GB | INT4 |
| **Speech (STT)** | Whisper large-v3 | OpenAI | 1.5B dense | ~6 GB | BF16 |
| **Speech (STT)** | Cohere Transcribe | Cohere | 2B dense | ~4 GB | BF16 |
| **Speech (TTS)** | Voxtral TTS 4B | Mistral | 4B | ~16 GB | BF16 |
| **Speech (TTS)** | Kokoro | Hexgrad | 82M | <1 GB | BF16 |
| **Small multimodal** | Phi-4-multimodal | Microsoft | 5.6B dense | ~12 GB | BF16 |
| **Video generation** | Wan2.2-T2V-A14B | Wan-AI | 27B MoE (14B active) | ~30-40 GB | BF16 |
| **Small / efficient** | Ministral 3 14B Reasoning | Mistral | 14B dense | ~28 GB | BF16 |
| **Small / efficient** | Qwen3.5-9B | Alibaba | 9B dense | ~18 GB | BF16 |

### Models for GGUF (experimentation, large models with CPU offload)

| Use case | Model | Vendor | Parameters | GGUF quant | VRAM/RAM needed |
|---|---|---|---|---|---|
| **Unified** | Mistral Small 4 | Mistral | 119B MoE | Q6_K ~92 GB | Fits 96 GB GPU entirely |
| **Coding** | Devstral 2 123B | Mistral | 123B dense | Q5_K_M ~87 GB | Fits 96 GB GPU entirely |
| **Reasoning** | MiMo-V2-Flash | Xiaomi | 309B MoE | Q3 ~120 GB | 96 GB GPU + ~24 GB RAM |
| **General** | Qwen3.5-397B-A17B | Alibaba | 397B MoE | Q3 ~150 GB | 96 GB GPU + ~54 GB RAM |
| **General** | Qwen3-235B-A22B | Alibaba | 235B MoE | Q2_K ~77 GB | Fits 96 GB GPU entirely |
| **Reasoning** | GLM-4.7 | Zhipu AI | 358B MoE | Q4 ~219 GB | 96 GB GPU + ~123 GB RAM |
| **Reasoning** | Step-3.5-Flash | StepFun | 196B MoE (11B active) | Q4 ~120 GB | 96 GB GPU + ~24 GB RAM |
| **General** | Arcee Trinity Large | Arcee | 398B MoE | Q3 ~130 GB | 96 GB GPU + ~34 GB RAM |

---

## TTS models catalog

Dedicated text-to-speech models. These do not run on vLLM - they are used via Python/torch, each with its own library. All lightweight in VRAM, they can coexist with a loaded LLM without issues.

| Model | Vendor | Parameters | VRAM | Italian | Voice cloning | License | Strength |
|---|---|---|---|---|---|---|---|
| **Voxtral TTS 4B** | Mistral | 4B | ~16 GB | Yes (native: it_male, it_female) | Yes (5-30s audio) | CC-BY-NC-4.0 | Most capable. Beats ElevenLabs in benchmarks. Native Italian voices, voice cloning. 10 languages |
| **Kokoro** | Hexgrad | 82M | <1 GB | Partial (via G2P misaki, not dedicated training) | No | Apache 2.0 | Ultra-lightweight, surprising quality for 82M params. Sub-0.3s latency. Ideal for edge/production |
| **F5-TTS** | SWivid | ~330M | ~8 GB | Yes (community model: `alien79/F5-TTS-italian`) | Yes (zero-shot, 10-30s audio) | CC-BY-NC-4.0 | Voice cloning from a few seconds of reference. Diffusion-based, very expressive |
| **Fish Speech 1.5** | Fish Audio | ~500M | ~4 GB | Yes (13 languages incl. IT) | Yes (zero-shot) | CC-BY-NC-SA-4.0 | #1 open-source on TTS-Arena. Latency <150ms. DualAR architecture |
| **CosyVoice2** | Alibaba | 500M | ~4 GB | Yes (9 languages incl. IT) | Yes | Apache 2.0 | Streaming ultra-low latency. Great for real-time |
| **Sesame CSM** | Sesame Labs | 1B | ~4 GB | No (English only) | Yes | CC-BY-NC-4.0 | Multi-speaker conversational. MOS 4.7, most natural for dialogues |
| **VibeVoice** | Microsoft | 1.5B | ~3 GB | No (en, zh only) | Yes (multi-speaker) | MIT | Long-form up to 90 min, 4 distinct speakers. LLM+Diffusion |

**Voice cloning:** F5-TTS, Fish Speech, Sesame CSM, and VibeVoice support zero-shot voice cloning (reproduce a voice from a few seconds of audio sample). Kokoro does not have cloning but has high-quality preset voices.

**Backend:** all install via pip in a dedicated venv. No Docker containers needed. The GPU is shared - with vLLM at `gpu-mem-util 0.65` (~32 GB free on a 96 GB GPU) any TTS model fits comfortably alongside.

---

## STT models catalog

| Model | Vendor | Parameters | VRAM | Italian | License | Strength |
|---|---|---|---|---|---|---|
| **Whisper large-v3** | OpenAI | 1.5B | ~6 GB | Yes | MIT | De facto standard. 99 languages, robust |
| **IBM Granite Speech 3.3 8B** | IBM | 8B | ~16 GB | No (en, fr, de, es, pt) | Apache 2.0 | Top Open ASR Leaderboard. 5 languages only |
| **Cohere Transcribe** | Cohere | 2B | ~4 GB | Yes (13 languages) | Gated (HF approval) | #1 Open ASR Leaderboard (WER 5.42%) |

**Pyannote** (speaker diarization): not a standalone model - it installs via pip and is used in a pipeline with an STT model to separate speakers.

---

## Model families

### Qwen (Alibaba)

The broadest family of open-weight models. Qwen3.5 (Feb 2026) supersedes Qwen3 with significantly higher benchmarks. Strengths: multilingual (including Italian), 262K context, thinking mode on/off (`/think` and `/no_think`), tool use.

#### Current generation (Qwen3.5 + Qwen3 specialists)

| Model | Architecture | Precision | Backend | HF repo |
|---|---|---|---|---|
| **Qwen3.5-27B** | 27B dense | BF16 | vLLM | `Qwen/Qwen3.5-27B` |
| **Qwen3.5-122B-A10B** | 122B MoE (10B active) | Q4 | vLLM | `Qwen/Qwen3.5-122B-A10B` |
| **Qwen3.5-9B** | 9B dense | BF16 | vLLM | `Qwen/Qwen3.5-9B` |
| **Qwen3-Coder-Next** | 80B MoE hybrid (3B active) | Q4 | vLLM | `Qwen/Qwen3-Coder-Next` |
| **Qwen3-VL-32B** | 32B dense VLM | BF16 | vLLM | `Qwen/Qwen3-VL-32B-Instruct` |
| **Qwen3.5-397B-A17B** | 397B MoE (17B active) | GGUF Q3 | llama.cpp | `Qwen/Qwen3.5-397B-A17B` |
| **Qwen3-235B-A22B** | 235B MoE (22B active) | GGUF Q2_K | llama.cpp | `unsloth/Qwen3-235B-A22B-GGUF` |

**Qwen3.5-27B** (MMLU-Pro 86.1%, SWE-bench 72.4%): successor to Qwen3-32B. Higher benchmarks with fewer parameters and 262K context. Recommended general purpose model for vLLM.

**Qwen3.5-122B-A10B** (BFCL-V4 72.2): tool-use leader, beats GPT-5 mini on function calling. Fits vLLM with Q4 quantization.

**Qwen3-Coder-Next** (SWE-bench 70.6%): #1 for coding under 100B. Hybrid DeltaNet+Attention architecture, 512 experts, 256K context.

**Qwen3-235B-A22B**: the Q2_K (~77 GB) fits entirely in 96 GB VRAM with full throughput. Recommended starting point for experimenting with large models via llama.cpp. MoE offload strategy for higher quantizations: `-ot ".ffn_.*_exps.=CPU"`.

**Superseded:** Qwen3-32B (by Qwen3.5-27B), Qwen3-72B (by Qwen3.5-122B), Qwen3-8B (by Qwen3.5-9B), Qwen3-30B-A3B (by Qwen3.5-122B), Qwen3-Coder-32B (by Qwen3-Coder-Next).

### Mistral

European models (France). Good support for European languages including Italian. Current generation: "Mistral 3" (Dec 2025) with Ministral for small models, and "Mistral Small 4" (Mar 2026) as unified MoE model. All Apache 2.0 unless noted.

#### Unified tier: Mistral Small 4

Released March 16, 2026. 119B MoE, 128 experts, ~6.5B active per token, 256K context. Unifies instruct, reasoning (with configurable `reasoning_effort` parameter), vision, and coding in a single model. Surpasses the previous generation (Small 3.x) on all benchmarks with 40% less latency and 3x throughput.

| Option | Format | Size | Backend | Quality | Notes |
|---|---|---|---|---|---|
| **NVFP4** | safetensors | ~60 GB | vLLM | Very good | Requires Blackwell GPU |
| **GGUF Q6_K** | GGUF | ~92 GB | llama.cpp | Excellent | Fits entirely in 96 GB VRAM, nearly lossless |
| **GGUF Q4_K_M** | GGUF | ~67 GB | llama.cpp | Very good | Fits 80 GB+ GPUs with room to spare |
| GGUF Q8_0 | GGUF | ~126 GB | llama.cpp | Near BF16 | Requires ~30 GB CPU offload on 96 GB GPU |

HF repo: `mistralai/Mistral-Small-4-119B-2603`, NVFP4: `mistralai/Mistral-Small-4-119B-2603-NVFP4`, GGUF: `unsloth/Mistral-Small-4-119B-2603-GGUF`

**NVFP4 on Blackwell:** Blackwell architecture (CC 12.0 / SM120) has native FP4 tensor cores. NVFP4 uses E2M1 FP4 with E4M3 two-level scaling (micro-block of 16 values + tensor), achieving <1% loss vs FP8. Compared to INT4, NVFP4 has superior dynamic range and lower quantization error. Check vLLM compatibility for your specific GPU before deploying.

#### 24B tier: specializations

Same 24B dense base, 128K context, vision included, Apache 2.0. Differ in fine-tuning.

| Model | Role | Key benchmark | HF repo |
|---|---|---|---|
| **Magistral Small** | Reasoning (CoT) | AIME 2024 70.7% | `mistralai/Magistral-Small-2506` |
| **Devstral Small 2** | Agentic coding | SWE-bench 68%, 256K ctx | `mistralai/Devstral-Small-2-24B-Instruct-2512` |

All fit in vLLM at **full BF16** (~48 GB). Useful as lightweight models to coexist with other workloads, or for maximum throughput on vLLM.

#### Ministral 3: efficient models

All with vision, 128K context, Apache 2.0. Each size has 3 variants: Base, Instruct, Reasoning.

| Model | VRAM BF16 | Strength | HF repo |
|---|---|---|---|
| **Ministral 3 14B Instruct** | ~28 GB | General + vision | `mistralai/Ministral-3-14B-Instruct-2512` |
| **Ministral 3 14B Reasoning** | ~28 GB | AIME 2025 85% with just 14B params | `mistralai/Ministral-3-14B-Reasoning-2512` |
| **Ministral 3 8B** | ~16 GB | Lightweight, when 80+ GB VRAM must stay free | `mistralai/Ministral-3-8B-Instruct-2512` |
| **Ministral 3 3B** | ~6 GB | Edge, fallback, testing | `mistralai/Ministral-3-3B-Instruct-2512` |

The **14B Reasoning** is the standout: 85% on AIME 2025 with only 28 GB of VRAM, beating models 5-10x its size.

#### Devstral 2: maximum coding

| Model | Architecture | GGUF size | Backend | HF repo |
|---|---|---|---|---|
| **Devstral 2 123B** | 123B dense | Q5_K_M ~87 GB | llama.cpp | `mistralai/Devstral-2-123B-Instruct-2512` |

SWE-bench 72.2%, 256K context. License: Modified MIT (revenue cap $20M/month, irrelevant for personal use). Q5_K_M fits entirely in 96 GB VRAM.

#### Voxtral: speech

Speech-to-text models. Transcription, audio translation, spoken language understanding. Apache 2.0.

| Model | VRAM BF16 | Capability | HF repo |
|---|---|---|---|
| **Voxtral Small 24B** | ~55 GB | High quality, ~30 min audio (32K ctx) | `mistralai/Voxtral-Small-24B-2507` |
| **Voxtral Mini 3B** | ~9.5 GB | Real-time, lightweight | `mistralai/Voxtral-Mini-3B-2507` |

Both run on vLLM at BF16. Voxtral Mini 4B Realtime (`mistralai/Voxtral-Mini-4B-Realtime-2602`) available as a low-latency variant.

**Superseded:** Mistral 7B v0.3, Mistral Nemo 12B, Pixtral 12B, Mistral Small 3.1/3.2, Mixtral 8x7B/8x22B, Codestral 22B (MNPL license), Codestral Mamba, Pixtral Large, Mistral Large 2.

### OpenAI (GPT-OSS)

First open models from OpenAI (August 2025). Apache 2.0. Native **MXFP4** format (Microscaling FP4): quantization that requires no post-processing - the model ships pre-quantized with quality optimized for that format.

| Model | Architecture | Disk size | Key benchmark | HF repo |
|---|---|---|---|---|
| **GPT-OSS-120B** | 117B MoE (5.1B active) | **183 GB** (MXFP4) | AIME 97.9%, MMLU-Pro 90.0% | `openai/gpt-oss-120b` |
| **GPT-OSS-120B AWQ** | 117B MoE (5.1B active) | ~33 GB | Same (verify degradation) | `twhitworth/gpt-oss-120b-awq-w4a16` |
| **GPT-OSS-20B** | 21B MoE (3.6B active) | ~16 GB | Comparable to o3-mini | `openai/gpt-oss-20b` |

GPT-OSS-120B: performance close to o4-mini. The native MXFP4 format weighs **183 GB on disk** (all experts + non-quantized modules in BF16) - does not fit in a single 96 GB GPU. The AWQ W4A16 variant (~33 GB, community: `twhitworth`) fits easily but requires vLLM compatibility verification. GPT-OSS-20B fits without issues.

### NVIDIA (Nemotron)

Hybrid **Mamba-Transformer** architecture: combines attention (for reasoning) with Mamba SSM (for throughput on long sequences). Result: 2-4x throughput vs pure transformers at equivalent parameter count.

| Model | Architecture | Size | Key benchmark | HF repo |
|---|---|---|---|---|
| **Nemotron 3 Super 120B-A12B FP8** | 120B MoE hybrid (12B active) | **120 GB** | SWE-bench 60.5%, GPQA 82.7% | `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-FP8` |
| **Nemotron 3 Super 120B NVFP4** | 120B MoE hybrid (12B active) | **~77 GB** | Same | `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4` |
| **Nemotron 3 Nano 30B-A3B** | 31.6B MoE hybrid (3.6B active) | ~60 GB (BF16) | Top agentic efficiency | `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16` |

Super FP8: **120 GB**, does not fit in a single 96 GB GPU. Super NVFP4: **~77 GB VRAM** (with MTP disabled), fits 96 GB with ~19 GB left for KV cache. Requires Blackwell (SM120). Nano: 1M context window, suitable for interactive use.

Upcoming: **Nemotron 3 Ultra** (~500B MoE, ~50B active), expected H1 2026.

### Meta (Llama)

The most widely adopted open-weight family. Llama 4 (Apr 2025) introduced MoE architecture and native multimodality. Meta license (permissive but requires acceptance on hf.co).

| Model | Architecture | Precision | Backend | HF repo |
|---|---|---|---|---|
| **Llama 4 Scout** | 109B MoE (17B active) | INT4 official | vLLM | `meta-llama/Llama-4-Scout-17B-16E-Instruct` |
| **Llama 3.3 70B** | 70B dense | FP8 | vLLM | `meta-llama/Llama-3.3-70B-Instruct` |
| **Llama 4 Maverick** | 400B MoE (17B active) | GGUF IQ2_XXS | llama.cpp | `unsloth/Llama-4-Maverick-17B-128E-Instruct-GGUF` |

Llama 4 Scout: 10M context window, native multimodal. Fits vLLM only at INT4 (~55 GB). Llama 3.3 70B: remains the reference dense model for the 70B tier. Maverick: 128 experts, throughput limited by CPU offload.

Llama 4 Behemoth (2T, 288B active): not released, will not fit any single-GPU setup.

### DeepSeek

Chinese models, strong on reasoning and coding. The full R1 model (671B) is the most powerful open-weight reasoning model available. Distilled versions are compact models with explicit reasoning (long chain-of-thought).

| Model | Architecture | Precision | Backend | HF repo |
|---|---|---|---|---|
| **DS-R1-Distill-Llama-70B** | 70B dense | FP8 | vLLM | `deepseek-ai/DeepSeek-R1-Distill-Llama-70B` |
| **DS-R1-Distill-Qwen-32B** | 32B dense | BF16 | vLLM | `deepseek-ai/DeepSeek-R1-Distill-Qwen-32B` |
| **DeepSeek-R1-0528** | 671B MoE | GGUF IQ2_XXS | llama.cpp | `bartowski/DeepSeek-R1-GGUF` |

R1 full (671B): fits only via llama.cpp with massive CPU offload. IQ2_XXS ~174 GB (~3-8 tok/s), Q2_K ~244 GB (~2-5 tok/s). Useful for experimentation, not daily use.

> **Italian:** DS-R1-Distill-Qwen-32B is weak in Italian (training predominantly Chinese/English). For Italian reasoning, prefer Qwen3.5 or Mistral.

### Zhipu AI (GLM)

| Model | Architecture | Precision | Backend | HF repo |
|---|---|---|---|---|
| **GLM-4.7-Flash** | 31B MoE (3B active) | BF16 | vLLM | `zai-org/GLM-4.7-Flash` |
| **GLM-4.7** | 358B MoE (32B active) | GGUF Q4_K_M | llama.cpp | `bartowski/zai-org_GLM-4.7-GGUF` |

GLM-4.7 full: frontier-class benchmarks (AIME 95.7%, SWE-bench 73.8%, LiveCodeBench 84.9%), but requires 4-8 GPUs in safetensors. Via GGUF with CPU offload: Q4_K_M ~219 GB (96 GPU + 123 RAM), Q2_K ~128 GB (96 GPU + 32 RAM). MoE architecture makes CPU offload less efficient (constant shuffling between RAM and VRAM).

GLM-4.7-Flash: efficient variant designed for single GPU, agentic coding.

### Google (Gemma)

| Model | Architecture | VRAM (BF16) | HF repo |
|---|---|---|---|
| **Gemma 3 27B** | 27B dense | ~54 GB | `google/gemma-3-27b-it` |
| **Gemma 3 12B** | 12B dense | ~24 GB | `google/gemma-3-12b-it` |

Solid general purpose models. Gemma 3 27B supports multimodality (text + images).

### Microsoft (Phi)

| Model | Architecture | VRAM (BF16) | HF repo |
|---|---|---|---|
| **Phi-4-reasoning-vision** | 15B dense | ~30 GB | `microsoft/Phi-4-reasoning-vision-15B` |
| **Phi-4-reasoning** | 14B dense | ~28 GB | `microsoft/Phi-4-reasoning` |

Small but performant models. Phi-4-reasoning-vision: mid-fusion vision (SigLIP-2) + selective reasoning (chooses when to think). MIT license. Excellent when less than 30 GB VRAM is available.

### Xiaomi (MiMo)

| Model | Architecture | GGUF size | Backend | HF repo |
|---|---|---|---|---|
| **MiMo-V2-Flash** | 309B MoE (15B active) | Q3 ~120 GB | llama.cpp | `XiaomiMiMo/MiMo-V2-Flash` |

Reasoning model. AIME 2025 94.1%, GPQA Diamond 83.7%. Beats DeepSeek V3 on reasoning. 256K context, Apache 2.0. Community GGUF available.

### Others

| Model | Vendor | Architecture | Notes | HF repo |
|---|---|---|---|---|
| **InternVL3.5-38B** | OpenGVLab | ~38B VLM | SOTA among open-source VLMs (avg 84.4 on 9 multimodal benchmarks) | `OpenGVLab/InternVL3_5-38B` |
| **Arcee Trinity Large** | Arcee | 398B MoE (13B active) | 256 experts, 2-3x inference speed, Apache 2.0 | `arcee-ai/Trinity-Large-Preview` |
| **SmolLM3-3B** | HuggingFace | 3B dense | Tiny, edge use | `HuggingFaceTB/SmolLM3-3B` |

---

## Uncensored / abliterated variants

Variants with safety alignment removed. Same architecture and VRAM as the base model, different behavior. Community repos - check update date and base model before downloading.

### Techniques

**Abliteration** (Maxime Labonne): projects out the direction responsible for refusals from the residual stream, without retraining. No additional data required.

**Lorablation**: creates a LoRA adapter from the difference between censored and abliterated models, then applies it to the target model. Allows transferring abliteration between models of the same family.

**Fine-tuning on uncensored datasets**: training on examples of direct responses to normally-refused prompts (Dolphin/Hermes method).

### Variants for vLLM (safetensors)

| Base model | Repo | VRAM | Precision | Provider |
|---|---|---|---|---|
| Llama 3.3 70B | `huihui-ai/Llama-3.3-70B-Instruct-abliterated` | ~70 GB | FP8 | huihui-ai |
| DS-R1-Distill Llama 70B | `huihui-ai/DeepSeek-R1-Distill-Llama-70B-abliterated` | ~70 GB | FP8 | huihui-ai |
| DS-R1-Distill Qwen 32B | `huihui-ai/DeepSeek-R1-Distill-Qwen-32B-abliterated` | ~64 GB | BF16 | huihui-ai |
| Qwen3.5-27B | `huihui-ai/Huihui-Qwen3.5-27B-abliterated` | ~54 GB | BF16 | huihui-ai |
| Qwen3.5-35B-A3B MoE | `huihui-ai/Huihui-Qwen3.5-35B-A3B-abliterated` | ~70 GB | BF16 | huihui-ai |
| Dolphin3.0-Mistral-24B | `cognitivecomputations/Dolphin3.0-Mistral-24B` | ~48 GB | BF16 | cognitive-comp. |
| Dolphin3.0-R1-Mistral-24B | `cognitivecomputations/Dolphin3.0-R1-Mistral-24B` | ~48 GB | BF16 | cognitive-comp. |

### Variants for LM Studio / Ollama (GGUF)

GGUF repos of abliterated models are available primarily through `bartowski` and `mradermacher` on HuggingFace.

| Base model | GGUF repo | Notes |
|---|---|---|
| Llama 3.3 70B abliterated | `bartowski/Llama-3.3-70B-Instruct-abliterated-GGUF` | Q4_K_M ~42 GB |
| DS-R1 671B (full) | `bartowski/DeepSeek-R1-GGUF` | Not abliterated but already very direct |
| Qwen3-235B (base) | `unsloth/Qwen3-235B-A22B-GGUF` | Base Qwen3 is already relatively unfiltered |

### Community providers on HuggingFace

| Provider | Specialization |
|---|---|
| `huihui-ai` | Rapid abliteration of recent models (Qwen3.5, DeepSeek, Llama) |
| `mlabonne` | Lorablation, original technique, Llama and Hermes models |
| `cognitive-computations` | Dolphin series, fine-tuning on uncensored datasets |
| `NousResearch` | Hermes series, curated instruction following + uncensored versions |
| `bartowski` | High-quality GGUF of abliterated and non-abliterated models |
| `mradermacher` | Community GGUF, broad coverage |

---

## Model management

### Anti-duplication rules

vLLM does not read GGUF, llama.cpp does not read safetensors. The same model in two different formats is not a duplicate - it is necessary if you want to use it on both backends.

| Format | Tool | Storage path |
|---------|------|---------|
| safetensors (HF) | vLLM | `/mnt/ai/models/<model-name>/` |
| GGUF | LM Studio + Ollama | `/mnt/ai/models/gguf/` (shared) |

**Rules to avoid same-format duplicates:**

1. **Safetensors**: always download with `hf download --local-dir /mnt/ai/models/<name>`. In vLLM, use the local path (`--model /models/<name>`), never the HF repo name (otherwise it re-downloads to the HF cache).

2. **GGUF**: download with `hf download --local-dir /mnt/ai/models/gguf/` or `lms get` (which saves to `modelsDir`, already pointed at `/mnt/ai/models/gguf/`). LM Studio sees files automatically. Ollama references them via Modelfile `FROM /mnt/ai/models/gguf/<file>.gguf` (creates only lightweight metadata, does not copy weights). **Never use `ollama pull`** for models already downloaded: `ollama pull` downloads into its own blob structure and duplicates the data.

3. **HF cache** (`/mnt/ai/huggingface/`): intermediate cache for HF downloads. Not the definitive storage for production models - those go in `/mnt/ai/models/`.

### Directory structure

```
/mnt/ai/models/
├── <model-name>/           # safetensors for vLLM (one dir per model)
├── <model-name>-fp8/       # safetensors FP8 variant
├── gguf/                   # shared GGUF directory (LM Studio reads, Ollama references)
│   └── ...
├── ollama/                 # Ollama metadata only (manifests, few KB per model)
├── shared/                 # shared diffusion models (ComfyUI, training)
├── torchhub/               # PyTorch cache (TORCH_HOME)
└── vllm_cache/             # compiled ops for vLLM (bind mount for container)
```

> **Sharded GGUF files:** large models are distributed as multiple files (e.g., `-00001-of-00002.gguf`). **llama.cpp** (and therefore **LM Studio**) automatically loads all shards when pointing to the first file. **Ollama** has partial shard support (vision models only, Dec 2025): for sharded LLM models, merge shards with `llama-gguf-split --merge` before importing, or use `ollama pull` which handles the download internally. Check support status at time of installation. Always download all shards into the same directory.

---

## Download instructions

### hf CLI (safetensors, for vLLM)

Prerequisite: `pipx install huggingface_hub`

```bash
# Models without token (Qwen, DeepSeek, Mistral, Gemma, Phi, OpenAI, NVIDIA)
hf download Qwen/Qwen3.5-27B \
  --local-dir /mnt/ai/models/qwen35-27b

hf download Qwen/Qwen3.5-27B-FP8 \
  --local-dir /mnt/ai/models/qwen35-27b-fp8

hf download openai/gpt-oss-120b \
  --local-dir /mnt/ai/models/gpt-oss-120b

# Gated models (accept license on hf.co first)
hf download meta-llama/Llama-4-Scout-17B-16E-Instruct \
  --local-dir /mnt/ai/models/llama4-scout \
  --token hf_xxxxxxxxxxxxxxxxxxxx
```

Downloads resume automatically if interrupted. For large downloads (70 GB+) use `screen` or `tmux`.

### hf CLI (GGUF, for LM Studio and Ollama)

Large GGUF files are sharded (multiple files). Download all shards with `--include`:

```bash
# Mistral Small 4 Q6_K
hf download unsloth/Mistral-Small-4-119B-2603-GGUF \
  --include "Q6_K/*" \
  --local-dir /mnt/ai/models/gguf

# Qwen3-235B Q2_K (2 shards, ~86 GB total)
hf download unsloth/Qwen3-235B-A22B-GGUF \
  --include "Q2_K/*" \
  --local-dir /mnt/ai/models/gguf
```

Alternatively, `lms get` downloads directly into the configured directory (`modelsDir`):
```bash
lms get unsloth/Qwen3-235B-A22B-GGUF@Q2_K
```

### Ollama (reference already-downloaded GGUF files)

Ollama has partial support for sharded GGUF. Two strategies:

**A) Single-file GGUF (small models, or after merge):**
```bash
cat > /tmp/modelfile << 'EOF'
FROM /mnt/ai/models/gguf/<model-name>.gguf
EOF
ollama create <alias> -f /tmp/modelfile
```

**B) Sharded GGUF (large models): merge first with llama-gguf-split:**
```bash
llama-gguf-split --merge \
  /mnt/ai/models/gguf/<model>-00001-of-00002.gguf \
  /mnt/ai/models/gguf/<model>.gguf

cat > /tmp/modelfile << 'EOF'
FROM /mnt/ai/models/gguf/<model>.gguf
EOF
ollama create <alias> -f /tmp/modelfile
```

> Check if your installed Ollama version supports sharded GGUF natively (`FROM` with first shard). If so, the merge step is unnecessary.

---

## vLLM launch flags

Quick reference for common vLLM flags:

```bash
# Local model path (path inside container, bind mount /mnt/ai/models:/models)
--model /models/qwen35-27b

# Runtime FP8 quantization (BF16 -> FP8 at load time, ~50% VRAM savings)
--quantization fp8

# NVFP4 (models distributed in NVFP4, Blackwell native)
--model /models/mistral-small-4-nvfp4

# Reduced context window (to avoid exhausting KV cache)
--max-model-len 32768

# GPU memory utilization (fraction of VRAM vLLM is allowed to use)
--gpu-memory-utilization 0.90   # default, use most of VRAM
--gpu-memory-utilization 0.65   # leave ~35% free for other GPU workloads (TTS, STT, etc.)

# Served model name (alias exposed via API)
--served-model-name qwen35-27b-fp8
```

---

## Models out of reach by VRAM tier

Models that do not fit even with aggressive CPU offload, or only at unacceptable quality.

### Single GPU (up to 96 GB VRAM + 256 GB RAM, ~352 GB pool)

| Model | Parameters | Why it doesn't fit |
|---|---|---|
| Kimi K2 full | 1T MoE | IQ1 experimental only, severely degraded quality |
| MiniMax M1/Text-01 | 456B MoE | Exceeds VRAM+RAM pool |
| Mistral Large 3 | 675B MoE (41B active) | Q4_K_M ~400 GB, exceeds 352 GB pool |
| DeepSeek-R1 Q4_K_M | 671B | ~357 GB, exceeds 352 GB pool |
| GLM-5 | 744B MoE (40B active) | FP8 ~860 GB, only GGUF with heavy offload |
| Kimi K2.5 | 1T MoE (32B active, 384 experts) | Multi-GPU or aggressively quantized GGUF only |
| Llama 4 Behemoth | 2T MoE (288B active) | Not released, will not fit any single-GPU setup |

### Single GPU (up to 48 GB VRAM)

All 70B+ dense models and 120B+ MoE models in safetensors are out of reach for vLLM. GGUF with CPU offload is the only option for models above ~70B.

### Single GPU (up to 24 GB VRAM)

Models above ~32B (even at INT4) exceed vLLM capacity. GGUF with CPU offload is required for anything above ~14B at full precision.
