# Conventions

Reference document for infrastructure conventions on a self-hosted AI workstation. These are architectural decisions and best practices, not step-by-step instructions.

---

## Linux permissions (crew model)

Multi-user workstations need a shared group (e.g. `crew`) so that all authorized users can access AI data directories without root.

| Permission | Use |
|------------|-----|
| `2770` (SGID) | Crew-writable directories: all files created inside inherit the group |
| `3770` (SGID + sticky) | Shared directories where users should not delete each other's files |
| `750` | Group-readable but not writable (e.g. shared models, read-only access) |
| `700` | Private root directories (e.g. service configs with credentials) |

**SGID on directories - common mistake:**

```bash
# WRONG: chmod -R 2770 sets SGID on regular files too, which is meaningless
# and can cause confusing behavior
sudo chmod -R 2770 /mnt/ai/models

# CORRECT: SGID only on directories
sudo find /mnt/ai/models -type d -exec chmod 2770 {} +
sudo find /mnt/ai/models -type f -exec chmod 660 {} +
```

The SGID bit on a directory means new files and subdirectories inherit the directory's group. On a regular file it has a different (and rarely useful) meaning. Always use `find -type d` when applying SGID recursively.

---

## systemd + Docker pattern

For AI services managed by systemd (vLLM, ComfyUI, Ollama, etc.), use this service unit template:

```ini
[Unit]
Description=<service-name>
After=docker.service
Requires=docker.service

[Service]
Restart=on-failure
KillMode=mixed
TimeoutStopSec=120
EnvironmentFile=/srv/docker/<service>/<service>.env

ExecStartPre=-/usr/bin/docker stop <service>
ExecStartPre=-/usr/bin/docker rm <service>

ExecStart=/usr/bin/docker run --name <service> \
  --init \
  --env HF_TOKEN \
  --env OTHER_SECRET \
  <other-flags> \
  <image>

ExecStop=/usr/bin/docker stop --time 60 <service>

[Install]
WantedBy=multi-user.target
```

### Key design decisions

**`KillMode=mixed`** (not `none`): sends SIGTERM to the main process (`docker run`), then SIGKILL to any residual processes after `TimeoutStopSec`. The old convention was `KillMode=none`, which fully delegates shutdown to `ExecStop`. The problem with `none` is that if `ExecStop` fails or times out, systemd has no fallback and the container can become a zombie. `mixed` gives you clean shutdown via `ExecStop` with a safety net.

**`--init` flag**: runs tini as PID 1 inside the container. This provides proper signal handling and zombie process reaping. Without it, your application runs as PID 1 and may not handle signals correctly (e.g. ignoring SIGTERM, leaving zombie child processes).

**`TimeoutStopSec`**: how long systemd waits before force-killing. Use 120 for heavy workloads like LLM inference (models need time to unload from VRAM). Use 60 for lighter services.

**`ExecStartPre=-docker stop/rm`**: the `-` prefix means "ignore errors". This cleans up any leftover container from a previous crash before starting fresh. Without it, `docker run --name <service>` fails if a container with that name already exists.

**`ExecStop=docker stop --time`**: the `--time` flag sets how long Docker waits for the container to stop gracefully before sending SIGKILL. Set it lower than `TimeoutStopSec` to give systemd room to act if Docker's own stop fails.

### Credential pattern

Credentials never appear on the command line (visible via `ps aux`). Instead:

1. Store secrets in the env file (`/srv/docker/<service>/<service>.env`), permissions `600 root:root`:
   ```
   HF_TOKEN=hf_abc123...
   OTHER_SECRET=xyz
   ```

2. `EnvironmentFile=` loads these into the systemd process environment.

3. `--env HF_TOKEN` (without `=value`) tells Docker to pass the variable from the parent process environment into the container. The value never appears in the command line.

For manual testing without systemd, use `--env-file` directly:
```bash
docker run --env-file /srv/docker/<service>/<service>.env ...
```

---

## AI environment variables

Define shared cache paths in `/etc/environment`, which is read by PAM for all interactive login sessions:

```
HF_HOME="/mnt/ai/huggingface"
TORCH_HOME="/mnt/ai/models/cache/torchhub"
VLLM_CACHE_ROOT="/mnt/scratch/vllm-cache"
PIP_CACHE_DIR="/mnt/scratch/pip-cache"
TRITON_CACHE_DIR="/mnt/scratch/triton-cache"
```

This ensures all users share the same model cache on the AI data disk instead of downloading duplicates into their home directories.

### Limits of `/etc/environment`

- **Not a shell script**: no `export`, no variable expansion (`$VAR`), no comments on the same line as a value. Each line is simply `KEY="value"`.
- **Not available in systemd services**: systemd does not read `/etc/environment`. Use `EnvironmentFile=` in the service unit to load the variables you need.
- **Not available in cron**: cron jobs run with a minimal environment. Source the variables explicitly or use a wrapper script.

### `sudo -E` for pip in system venvs

`sudo` without `-E` resets the environment. This means `PIP_CACHE_DIR` is lost and pip writes its cache to root's default location. Always use:

```bash
sudo -E /opt/<service>/venv/bin/pip install <package>
```

### Tokens and secrets

`HF_TOKEN` and similar secrets should go in the user's `.bashrc` (for interactive use) or in the service-specific env file (for systemd). Never put secrets in `/etc/environment`, which is readable by all users on the system.

---

## Scratch disk structure

Scratch storage (`/mnt/scratch/`) holds temporary and cache data that can be deleted without losing work. Use a flat pattern: each tool gets its own directory directly under the mount point.

```
/mnt/scratch/
├── comfyui-temp/     # intermediate tensors, preview frames
├── pip-cache/        # pip wheel cache
└── triton-cache/     # compiled Triton kernels
```

**Rule**: if a tool produces a single type of scratch data, name it `<tool>-temp/`. If a tool later needs multiple distinct scratch areas, switch to `<tool>/type1/`, `<tool>/type2/`.

Cache directories pointed to by environment variables (like `PIP_CACHE_DIR`, `TRITON_CACHE_DIR`) are created automatically by the respective tools.

---

## Docker bind mount structure for AI data

Large data (models, inputs, outputs) never goes inside the Docker image. Use bind mounts with a consistent structure:

| Host path | Container path | Access | Purpose |
|-----------|---------------|--------|---------|
| `/mnt/ai/<tool>/` | `/mnt/ai/<tool>/` | read-write | Tool base directory (config, state) |
| `/mnt/ai/models/diffusion/` | `/mnt/ai/models/diffusion/` | `:ro` | Diffusion/SD model assets, read-only |
| `/mnt/ai/inputs/<tool>/` | `/mnt/ai/inputs/<tool>/` | read-write | Source files to process |
| `/mnt/ai/outputs/<tool>/` | `/mnt/ai/outputs/<tool>/` | read-write | Permanent output |
| `/mnt/scratch/<tool>-temp/` | `/mnt/scratch/<tool>-temp/` | read-write | Temporary/cache data |

**Principle: same paths on host and in container.** Mounting `/mnt/ai/comfyui` to `/mnt/ai/comfyui` (not `/data` or `/workspace`) avoids path translation headaches. Logs, error messages, and config files all reference the same paths regardless of whether you are inside or outside the container.

Example:
```bash
docker run \
  -v /mnt/ai/comfyui:/mnt/ai/comfyui \
  -v /mnt/ai/models/diffusion:/mnt/ai/models/diffusion:ro \
  -v /mnt/ai/outputs/comfyui:/mnt/ai/outputs/comfyui \
  -v /mnt/scratch/comfyui-temp:/mnt/scratch/comfyui-temp \
  ...
```

---

## `--ipc=host` for PyTorch/vLLM

PyTorch uses shared memory (`/dev/shm`) for inter-process tensor operations. Docker's default shared memory limit is 64 MB, which is far too small for large models. Without enough shared memory, you get cryptic crashes or silent data corruption.

Two solutions:

| Option | Command | When to use |
|--------|---------|-------------|
| `--ipc=host` | `docker run --ipc=host ...` | Preferred. Shares the host's `/dev/shm` with the container. Simple and no sizing guesswork. |
| `--shm-size` | `docker run --shm-size=64g ...` | When you need network isolation and cannot share the host IPC namespace. Pick a size larger than your model. |

Use `--ipc=host` unless you have a specific reason to isolate the IPC namespace.

---

## Port allocation

Schema to avoid conflicts in a multi-user environment where each user runs their own Docker rootless daemon.

### Ranges

| Range | Assignment |
|-------|------------|
| < 1024 | Reserved by the kernel (root only) |
| 1024 - 9999 | System services and tools with canonical ports. Managed by `<ADMIN>` / root. |
| 10000 - 10999 | User A personal experiments |
| 11000 - 11999 | User B personal experiments |
| 12000 - 12999 | User C personal experiments |

Each additional user gets the next 1000-port block.

### Canonical ports (system services)

| Port | Service |
|------|---------|
| 1234 | LM Studio |
| 7860 | Gradio |
| 8000 | vLLM |
| 8080 | Open WebUI |
| 8188 | ComfyUI |
| 11434 | Ollama |

### Enforcement

There is no native Linux mechanism to restrict port ranges per user. This schema is convention-based. When a conflict occurs, check who occupies a port with:

```bash
ss -tlnp | grep <port>
```

### Rootless Docker port visibility

Ports exposed by rootless Docker containers are visible to all local users (and from the network if the firewall allows it). Docker rootless isolates the container lifecycle and filesystem, not the network. Do not assume that a service running in a rootless container is only accessible to the user who started it.
