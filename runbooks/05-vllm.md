# 05 - vLLM

vLLM inference server: OpenAI-compatible API with continuous batching, PagedAttention, tool calling, and reasoning support. Deploys as a systemd-managed Docker container.

## Placeholders

| Placeholder | Description | Example |
|---|---|---|
| `<HF_TOKEN>` | HuggingFace access token (for gated models) | `hf_xxxxxxxxxxxxxxxxxxxx` |
| `<API_KEY>` | vLLM API key (defense-in-depth) | Output of `openssl rand -hex 32` |
| `<MODEL_PATH>` | Model path inside the container bind mount | `/models/Qwen3.5-32B` |
| `<MODEL_NAME>` | Clean alias exposed by `/v1/models` (no slashes) | `qwen35-32b` |
| `<GPU_MEM_UTIL>` | Fraction of VRAM reserved for vLLM (0.0-1.0) | `0.90` |
| `<VLLM_TAG>` | Pinned vLLM image tag | `v0.17.1` |

## Prerequisites

- Docker installed with NVIDIA Container Toolkit and CDI configured (see [04-docker.md](04-docker.md))
- GPU accessible via CDI: `docker run --rm --device nvidia.com/gpu=all ubuntu nvidia-smi`
- Models directory exists: `/mnt/ai/models`
- HuggingFace token available if downloading gated models

---

## 1. Quick test with Docker

Before setting up the systemd service, verify vLLM runs correctly with a manual `docker run`.

### 1a. Download a model from HuggingFace (first time)

Precondition: `HF_TOKEN` is set in your shell environment (required only for gated models).

```bash
docker run --network=host \
  --device nvidia.com/gpu=all \
  -v /mnt/ai/huggingface:/root/.cache/huggingface \
  -v /mnt/scratch/vllm-cache:/root/.cache/vllm \
  --env HF_TOKEN \
  --ipc=host \
  vllm/vllm-openai:<VLLM_TAG> \
  --host 0.0.0.0 --port 8000 \
  --model <HF_MODEL_ID>
```

The model downloads to the HuggingFace cache on first run. Subsequent runs reuse it.

### 1b. Run a model already on disk

Precondition: model files exist under `/mnt/ai/models/<model-dir>`.

```bash
docker run --network=host \
  --device nvidia.com/gpu=all \
  -v /mnt/ai/models:/models \
  -v /mnt/ai/huggingface:/root/.cache/huggingface \
  -v /mnt/scratch/vllm-cache:/root/.cache/vllm \
  --ipc=host \
  vllm/vllm-openai:<VLLM_TAG> \
  --host 0.0.0.0 --port 8000 \
  --model <MODEL_PATH>
```

Verify:
```bash
curl -s http://127.0.0.1:8000/v1/models | python3 -c "import sys,json; print(json.dumps(json.load(sys.stdin), indent=2))"
```

Expected: JSON with the model listed under `data[0].id`.

### Key Docker flags

| Flag | Why |
|---|---|
| `--network=host` | Container shares host network stack. UFW rules apply normally. Docker bridge mode (`-p 8000:8000`) bypasses UFW via iptables, which is undesirable. |
| `--ipc=host` | PyTorch requires shared memory for tensor operations between processes. Alternative: `--shm-size=64g`. |
| `--device nvidia.com/gpu=all` | CDI syntax for GPU access. Works with both rootful and rootless Docker. Avoid `--gpus all` (rootful only). |
| `-v /mnt/scratch/vllm-cache:/root/.cache/vllm` | Persists compiled vLLM ops (the `torch.compile` graph) across restarts. Without this, every restart recompiles from scratch (several minutes of cold start). Lives on the scratch disk: it is build cache, not model data. |

---

## 2. Tuning parameters

These flags go after the image tag in the `docker run` command:

```bash
--gpu-memory-utilization <GPU_MEM_UTIL>   # fraction of VRAM (default: 0.90)
--max-model-len -1                        # auto: largest context that fits in remaining VRAM
--served-model-name <MODEL_NAME>          # clean alias without path slashes
--enable-auto-tool-choice                 # enable OpenAI-compatible tool calling
--tool-call-parser <PARSER>               # model-specific parser (see table below)
--reasoning-parser <PARSER>               # separates <think> tags into the `reasoning` field
--quantization fp8                        # runtime FP8 quantization from BF16 weights
```

### `--gpu-memory-utilization`

Fraction of VRAM reserved for vLLM. Use `0.90` when vLLM is the only GPU workload. Lower to `0.65`-`0.70` if sharing the GPU with other processes (Whisper, image generation, etc.). The KV cache is pre-allocated at startup and does not resize at runtime, so changing this value requires a restart.

Some models use custom Triton kernels (e.g., gated delta rule layers in hybrid architectures). Triton's autotuner allocates temporary VRAM buffers for benchmarking at startup. If `--gpu-memory-utilization` is too high (e.g., 0.95), there may not be enough free VRAM for autotuning, causing OOM crashes. 0.90 provides sufficient headroom.

### `--max-model-len -1`

vLLM automatically calculates the maximum context length that fits in the remaining VRAM after model weights are loaded. KV cache is allocated dynamically per request, not pre-allocated at maximum. Requests that exceed the available pool are queued and served when space frees up.

### `--served-model-name`

Without this flag, vLLM exposes the model ID with the full bind mount path (e.g., `/models/qwen35-32b`). The leading slash breaks clients that parse `provider/model-id` format. This flag sets a clean alias; the original path still works as a fallback.

### `--enable-auto-tool-choice` and `--tool-call-parser`

Enable OpenAI-compatible tool calling. Without these flags, vLLM returns 400 for requests with `tool_choice: "auto"`. The parser interprets the model's text output when generating a tool call. Each model family uses a different format:

| Model family | `--tool-call-parser` | `--reasoning-parser` |
|---|---|---|
| Qwen 3.x / 3.5 | `qwen3_xml` | `qwen3` |
| Hermes-based (Nous, abliterated distills) | `hermes` | - |
| DeepSeek-V3 / R1 | `deepseek_v3` | `deepseek_r1` |
| Gemma 4 | `gemma4` | - |

### `--reasoning-parser`

Separates `<think>...</think>` content into the `reasoning` field of the API response (`choices[0].message.reasoning`, and `delta.reasoning` when streaming), keeping only final output in `content`. Without this flag, reasoning tokens appear as raw text in the response. Only needed for reasoning models (Qwen3 with thinking, DeepSeek-R1).

> Note: older vLLM releases called this field `reasoning_content` and kept it as a deprecated alias of `reasoning`. The alias was removed in v0.19.0 ([release notes](https://github.com/vllm-project/vllm/releases/tag/v0.19.0): "`reasoning_content` message field removed", [#37480](https://github.com/vllm-project/vllm/pull/37480)). A client that still reads `reasoning_content` gets nothing from v0.19.0 on, without an error: read `reasoning` instead ([reasoning outputs docs](https://docs.vllm.ai/en/latest/features/reasoning_outputs/)).

### `--quantization fp8`

Runtime FP8 quantization from BF16 model weights. Halves VRAM usage compared to BF16 with minimal quality loss. Useful when you have a BF16 model and want to fit it in less VRAM without downloading a pre-quantized version. Not needed if the model is already distributed as FP8.

---

## 3. Create the environment file

Precondition: none.

```bash
sudo mkdir -p /srv/docker/vllm
sudo chmod 700 /srv/docker/vllm
```

```bash
sudo tee /srv/docker/vllm/vllm.env << 'EOF'
# HuggingFace token (required only for gated models)
HF_TOKEN=<HF_TOKEN>

# API key for defense-in-depth (generate with: openssl rand -hex 32)
VLLM_API_KEY=<API_KEY>

# Model path inside the /models bind mount
VLLM_MODEL=<MODEL_PATH>

# Clean alias exposed by /v1/models (no slashes)
VLLM_SERVED_NAME=<MODEL_NAME>

# Tool calling parser (model-specific: qwen3_xml, hermes, deepseek_v3, gemma4)
VLLM_TOOL_PARSER=qwen3_xml

# Reasoning parser (separates <think> tags: qwen3, deepseek_r1, or empty)
VLLM_REASONING_PARSER=qwen3

# VRAM fraction reserved for vLLM (0.90 = sole workload, 0.65 = shared GPU)
VLLM_GPU_MEM_UTIL=<GPU_MEM_UTIL>

# Extra CLI args per model (e.g., --quantization fp8). Leave empty if not needed.
VLLM_EXTRA_ARGS=
EOF

sudo chmod 600 /srv/docker/vllm/vllm.env
```

> All variables are interpolated by systemd (via `EnvironmentFile`), not passed directly to the container. Changing models means updating these variables and restarting the service, with no `daemon-reload` needed.

---

## 4. Create the systemd service

Precondition: environment file exists at `/srv/docker/vllm/vllm.env`.

```bash
sudo tee /etc/systemd/system/vllm.service << 'EOF'
[Unit]
Description=vLLM inference server
After=docker.service network.target
Requires=docker.service

[Service]
Restart=on-failure
RestartSec=10
KillMode=mixed
TimeoutStopSec=120
EnvironmentFile=/srv/docker/vllm/vllm.env
ExecStartPre=-/usr/bin/docker stop vllm
ExecStartPre=-/usr/bin/docker rm vllm
ExecStart=/usr/bin/docker run --name vllm \
  --init \
  --network=host \
  --device nvidia.com/gpu=all \
  -v /mnt/ai/models:/models \
  -v /mnt/ai/huggingface:/root/.cache/huggingface \
  -v /mnt/scratch/vllm-cache:/root/.cache/vllm \
  -v /mnt/scratch/triton-cache:/root/.triton \
  --env HF_TOKEN \
  --env VLLM_API_KEY \
  --ipc=host \
  vllm/vllm-openai:<VLLM_TAG> \
  --host 0.0.0.0 \
  --port 8000 \
  --api-key $VLLM_API_KEY \
  --gpu-memory-utilization $VLLM_GPU_MEM_UTIL \
  --max-model-len -1 \
  --model $VLLM_MODEL \
  --served-model-name $VLLM_SERVED_NAME \
  --enable-auto-tool-choice \
  --tool-call-parser $VLLM_TOOL_PARSER \
  $VLLM_EXTRA_ARGS \
  --reasoning-parser $VLLM_REASONING_PARSER
ExecStop=/usr/bin/docker stop --time 60 vllm

[Install]
WantedBy=multi-user.target
EOF
```

Enable and start:
```bash
sudo systemctl daemon-reload
sudo systemctl enable vllm
sudo systemctl start vllm
```

Verify:
```bash
# Wait ~60-90 seconds for model loading, then:
sudo systemctl status vllm
curl -s http://127.0.0.1:8000/v1/models -H "Authorization: Bearer <API_KEY>"
```

Expected: service active, API returns the model listed under `data[0].id` matching `<MODEL_NAME>`.

### Service design notes

**`KillMode=mixed`:** sends SIGTERM to the main process (`docker run`) and SIGKILL to remaining processes after the timeout. This prevents zombie containers: if `ExecStop` fails, systemd kills the entire cgroup. Do not use `KillMode=none`, which leaves orphaned containers that hold GPU memory until reboot.

**`--init`:** runs `tini` as PID 1 inside the container. Without `--init`, the vLLM process is PID 1 and does not reap child processes: if a worker crashes, it stays as a zombie holding GPU memory. With `tini`, signals propagate correctly and zombie children are reaped.

**`TimeoutStopSec=120`:** gives systemd up to 2 minutes to wait for the stop sequence. `docker stop --time 60` gives the container 60 seconds for graceful shutdown. The systemd timeout is higher to account for Docker's own overhead.

**`--env HF_TOKEN`:** `EnvironmentFile` loads `HF_TOKEN` into systemd's environment, but `docker run` does not automatically inherit parent environment variables. `--env HF_TOKEN` (without a value) tells Docker to pass through the variable from the launching process's environment. Only needed for gated HuggingFace models.

**`-v /mnt/scratch/triton-cache:/root/.triton`:** persists the Triton autotuner cache across restarts. Without this mount, every restart re-benchmarks Triton kernels for each input shape, allocating temporary VRAM buffers (OOM risk with models that use custom Triton kernels). This is separate from the `/root/.cache/vllm` mount, which persists vLLM's compiled ops.

---

## 5. Generate the API key

Precondition: the env file exists at `/srv/docker/vllm/vllm.env`.

vLLM is already protected by your firewall (UFW). The API key is defense-in-depth: even if a device on your network is compromised, it cannot use the API without the token. It costs nothing to add.

```bash
API_KEY=$(openssl rand -hex 32)
echo "Generated API key: $API_KEY"
sudo sed -i "s|^VLLM_API_KEY=.*|VLLM_API_KEY=$API_KEY|" /srv/docker/vllm/vllm.env
sudo systemctl restart vllm
```

Verify:
```bash
# Without key - should return 401:
curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8000/v1/models

# With key - should return 200:
curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8000/v1/models -H "Authorization: Bearer $API_KEY"
```

---

## 6. Model switch script

Install `vllm-switch` to change the active model without editing files manually. The script reads the currently loaded model via the API, updates `vllm.env`, and restarts the service.

Precondition: systemd service and env file from steps 3-4.

```bash
sudo tee /usr/local/bin/vllm-switch << 'SCRIPT'
#!/bin/bash
# vllm-switch - switch the active vLLM model
#
# Add your models to the five arrays below.
# For each model, define the same key across all arrays.

declare -A MODELS=(
  [qwen35]="/models/Qwen3.5-32B"
  [qwen35-fp8]="/models/Qwen3.5-32B-FP8"
  [gemma4]="/models/gemma4-27b-it"
  [deepseek-r1]="/models/DeepSeek-R1-Distill-Qwen-32B"
)

declare -A SERVED_NAMES=(
  [qwen35]="qwen35-32b"
  [qwen35-fp8]="qwen35-32b-fp8"
  [gemma4]="gemma4-27b-it"
  [deepseek-r1]="deepseek-r1-32b"
)

declare -A TOOL_PARSERS=(
  [qwen35]="qwen3_xml"
  [qwen35-fp8]="qwen3_xml"
  [gemma4]="gemma4"
  [deepseek-r1]="hermes"
)

declare -A REASONING_PARSERS=(
  [qwen35]="qwen3"
  [qwen35-fp8]="qwen3"
  [gemma4]=""
  [deepseek-r1]="deepseek_r1"
)

declare -A EXTRA_ARGS=(
  [qwen35]=""
  [qwen35-fp8]=""
  [gemma4]="--quantization fp8"
  [deepseek-r1]=""
)

ALIAS="$1"
if [[ -z "$ALIAS" ]]; then
  echo "Usage: vllm-switch <alias>"
  echo ""
  echo "Available models:"
  for key in "${!MODELS[@]}"; do
    extra=""
    [[ -n "${EXTRA_ARGS[$key]}" ]] && extra=", extra: ${EXTRA_ARGS[$key]}"
    echo "  $key -> ${SERVED_NAMES[$key]} (${MODELS[$key]}, tool: ${TOOL_PARSERS[$key]}, reasoning: ${REASONING_PARSERS[$key]:-none}${extra})"
  done
  exit 1
fi

MODEL_PATH="${MODELS[$ALIAS]}"
if [[ -z "$MODEL_PATH" ]]; then
  echo "Unknown alias: '$ALIAS'"
  exit 1
fi

VLLM_API_KEY=$(sudo grep -oP '(?<=^VLLM_API_KEY=).*' /srv/docker/vllm/vllm.env)
CURRENT=$(curl -s http://127.0.0.1:8000/v1/models \
  -H "Authorization: Bearer $VLLM_API_KEY" 2>/dev/null \
  | python3 -c "import sys,json; d=json.load(sys.stdin)['data']; print(d[0]['id'] if d else '')" 2>/dev/null)
echo "Current: ${CURRENT:-unknown}"
echo "Target:  ${SERVED_NAMES[$ALIAS]} (${MODELS[$ALIAS]}, tool: ${TOOL_PARSERS[$ALIAS]}, reasoning: ${REASONING_PARSERS[$ALIAS]:-none})"

[[ "$CURRENT" == "${SERVED_NAMES[$ALIAS]}" ]] && echo "Already loaded." && exit 0

sudo sed -i "s|^VLLM_MODEL=.*|VLLM_MODEL=$MODEL_PATH|" /srv/docker/vllm/vllm.env
sudo sed -i "s|^VLLM_SERVED_NAME=.*|VLLM_SERVED_NAME=${SERVED_NAMES[$ALIAS]}|" /srv/docker/vllm/vllm.env
sudo sed -i "s|^VLLM_TOOL_PARSER=.*|VLLM_TOOL_PARSER=${TOOL_PARSERS[$ALIAS]}|" /srv/docker/vllm/vllm.env
sudo sed -i "s|^VLLM_REASONING_PARSER=.*|VLLM_REASONING_PARSER=${REASONING_PARSERS[$ALIAS]}|" /srv/docker/vllm/vllm.env
sudo sed -i "s|^VLLM_EXTRA_ARGS=.*|VLLM_EXTRA_ARGS=${EXTRA_ARGS[$ALIAS]}|" /srv/docker/vllm/vllm.env
sudo systemctl restart vllm
echo "Restarting (~60-90s for model loading)..."
SCRIPT

sudo chmod +x /usr/local/bin/vllm-switch
```

Verify:
```bash
vllm-switch
```

Expected: lists all configured model aliases with their paths and parsers.

Usage:
```bash
vllm-switch qwen35       # load Qwen3.5-32B BF16
vllm-switch gemma4       # load Gemma 4 27B with runtime FP8 quantization
vllm-switch deepseek-r1  # load DeepSeek-R1-Distill-32B
```

To add a new model, add an entry with the same key to all five arrays (`MODELS`, `SERVED_NAMES`, `TOOL_PARSERS`, `REASONING_PARSERS`, `EXTRA_ARGS`).

---

## 7. Why not the NVIDIA NGC image

The NVIDIA NGC image (`nvcr.io/nvidia/vllm`) includes proprietary NVIDIA kernels and newer CUDA, but its monthly release cycle puts it far behind the community image. For example, NGC 26.02 shipped vLLM 0.10.2 while the community image was at 0.17.1. The upstream optimizations from 7+ minor versions outweigh NGC's proprietary additions. NGC also lacks a pre-configured entrypoint (requires `python3 -m vllm.entrypoints.openai.api_server` explicitly). Re-evaluate if NGC closes the version gap.

---

## 8. Image updates

To update vLLM to a new version:

1. Check the [vLLM changelog](https://github.com/vllm-project/vllm/releases) for breaking changes
2. Pull the new image: `docker pull vllm/vllm-openai:v<NEW_VERSION>`
3. Update the tag in `/etc/systemd/system/vllm.service`
4. Reload and restart:
   ```bash
   sudo systemctl daemon-reload
   sudo systemctl restart vllm
   ```
5. Verify: `curl -s http://127.0.0.1:8000/v1/models -H "Authorization: Bearer <API_KEY>"`

Never use `:latest` in the service file. Pinned tags ensure reproducible behavior and make rollbacks straightforward.

---

## 9. Firewall

vLLM binds on `0.0.0.0:8000` via `--network=host`. Restrict access with UFW to your trusted network:

```bash
sudo ufw allow from <TRUSTED_SUBNET> to any port 8000 comment "vLLM API"
```

For Tailscale users:
```bash
sudo ufw allow from 100.64.0.0/10 to any port 8000 comment "vLLM - Tailscale"
```

The API is then reachable from:
- Localhost (`127.0.0.1:8000`) for local scripts and testing
- Trusted network peers via the allowed subnet
- Remote machines via SSH tunnel

> **Why `--network=host` instead of port mapping:** Docker bridge mode (`-p 8000:8000`) writes iptables rules that bypass UFW entirely. With `--network=host`, the process binds directly on the host network stack and UFW applies normally. The trade-off is less network isolation, which is acceptable for a trusted service on a dedicated machine.
