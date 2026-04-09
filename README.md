# Self-hosted AI rig

> Build an AI workstation with consumer GPUs: NVIDIA drivers, Docker with GPU support, vLLM inference server, Open WebUI, and a curated model catalog. Includes LLM-executable runbooks for AI assistants.

Turn a desktop PC with an NVIDIA GPU into a local AI inference server. Serve large language models via an OpenAI-compatible API, chat with them through a web interface, and manage a catalog of open-weight models.

Every runbook follows a Precondition / Action / Verify pattern designed for [Claude Code](https://claude.ai/code) or any AI coding assistant. Give a runbook to your assistant and it will execute the setup for you. Also works perfectly fine as a guide for humans.

## What you build

```
Your AI workstation
├── NVIDIA drivers + CUDA toolkit
├── Docker (rootful + rootless multi-user) + NVIDIA Container Toolkit (CDI)
├── vLLM inference server (OpenAI-compatible API, tool calling, reasoning)
├── Open WebUI (ChatGPT-like interface, connects to vLLM)
├── Model catalog (LLM, vision, speech, with VRAM budget tables)
└── Conventions (permissions, systemd+Docker, env vars, storage layout)
```

## Who is this for

- You have a PC with an **NVIDIA GPU** (16+ GB VRAM) and want to run LLMs locally
- You want a **production-grade local inference stack**: systemd services, proper permissions, multi-user support
- You want an **OpenAI-compatible API** that your tools (n8n, Claude Code, custom scripts) can call
- You want something you can hand to an AI assistant and say "set this up for me"

## What this is NOT

- **Not a cloud/VPS guide.** This targets physical machines with GPUs. For VPS setup, see [self-hosted-ai-lab](https://github.com/fvadicamo/self-hosted-ai-lab).
- **Not a training guide.** This covers inference (serving models), not fine-tuning or training from scratch.

## Requirements

- **Ubuntu 24.04 LTS** (Server recommended, headless)
- **NVIDIA GPU** with 16+ GB VRAM (24 GB+ recommended for 7B+ models)
- **SSH access** from your local machine (for headless setup)
- Separate storage recommended: one drive for OS, one for AI data (models, outputs)

## Quick start

Follow the runbooks in order. Each one is self-contained - you can stop at any step and have a working setup.

| # | Runbook | What it does | Status |
|---|---------|-------------|--------|
| 01 | [Hardware planning](runbooks/01-hardware.md) | VRAM sizing, storage layout, BIOS settings | From scratch |
| 02 | [OS install](runbooks/02-os-install.md) | Ubuntu Server headless, partitions, storage, users | From scratch |
| 03 | [NVIDIA drivers](runbooks/03-nvidia.md) | Drivers, CUDA toolkit, verification | From scratch |
| 04 | [Docker](runbooks/04-docker.md) | Docker rootful + rootless, NVIDIA Container Toolkit, CDI | From scratch |
| 05 | [vLLM](runbooks/05-vllm.md) | Inference server, systemd service, tool calling, model switching | From existing docs |
| 06 | [Open WebUI](runbooks/06-openwebui.md) | Web chat interface connected to vLLM | From existing docs |
| 08 | [Models](runbooks/08-models.md) | Model catalog, VRAM budgets, download instructions | From existing docs |
| - | [Conventions](runbooks/conventions.md) | Permissions, systemd+Docker, env vars, storage, ports | Reference |

Runbooks 01-04 give you a GPU-ready server with Docker. Add 05 for LLM inference, 06 for a web chat interface, 08 for model selection guidance.

### Coming later

| # | Runbook | What it covers |
|---|---------|---------------|
| 07 | ComfyUI | Image generation server |
| 09 | Dagster | Pipeline orchestration for AI workflows |
| - | Ollama | Lightweight LLM daemon with CPU offload |

## Runbook format

Every runbook follows this structure:

```
## Step name

Precondition: what must be true before this step
Action: exact commands to run
Verify: command + expected output to confirm success

> Note: optional context for humans (why this choice was made)
```

Commands use `<PLACEHOLDER>` format for values you must customize. All placeholders are listed at the top of each runbook.

## VRAM quick reference

How much VRAM do you need? This table shows model weights only (add 10-20 GB for KV cache during inference).

| Precision | 7B | 14B | 27B | 70B |
|---|---|---|---|---|
| BF16 (full) | 14 GB | 28 GB | 54 GB | 140 GB |
| FP8 | 7 GB | 14 GB | 27 GB | 70 GB |
| INT4 / Q4 | 4 GB | 7 GB | 14 GB | 35 GB |

See [08-models.md](runbooks/08-models.md) for detailed model recommendations by GPU tier.

## Related projects

| Project | What it covers |
|---------|---------------|
| [self-hosted-ai-lab](https://github.com/fvadicamo/self-hosted-ai-lab) | VPS provisioning, hardening, Docker, Caddy, n8n, OpenClaw |
| [self-hosted-ai-ops](https://github.com/fvadicamo/self-hosted-ai-ops) | Dev environment, networking, conventions |
| **self-hosted-ai-rig** (this repo) | GPU workstation: NVIDIA drivers, vLLM, Open WebUI, model catalog |

The three repos are complementary. ai-lab gives you a hardened VPS. ai-ops gives you the dev environment and networking layer. ai-rig gives you a local AI inference stack. Use ai-ops networking (Tailscale) to connect your rig to your VPS.

## For AI assistants

If you are an AI coding assistant executing these runbooks:

- Read the full runbook before starting
- Execute steps sequentially - each depends on the previous
- Always run the "Verify" step and check output matches expected
- If a verify step fails, stop and diagnose before continuing
- Placeholders (`<VALUE>`) must be resolved before execution
- Never skip verify steps, even if the command appeared to succeed
- GPU operations can take minutes (driver install, model loading) - be patient
- After completing a runbook, report which steps succeeded and which need attention

## License

MIT

## Contributing

Issues and PRs welcome.
