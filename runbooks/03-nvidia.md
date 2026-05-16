# 03 - NVIDIA drivers

NVIDIA driver, CUDA toolkit, and GPU environment setup for AI workloads.

## Installation order

The order matters. Installing out of order causes problems with `nvidia-fs` (the GPUDirect Storage kernel module) and DKMS dependency chains.

```
1. NVIDIA driver (open kernel modules)
2. CUDA toolkit
3. Docker (separate runbook)
4. NVIDIA Container Toolkit (separate runbook)
5. nvidia-gds (optional, last)
```

## Preconditions

- Ubuntu 24.04 Server installed
- Secure Boot disabled in BIOS (NVIDIA kernel modules require it; with Secure Boot enabled, DKMS needs manual MOK key signing, which is fragile and breaks after kernel updates)
- System fully updated and rebooted if the kernel was upgraded:
  ```bash
  sudo apt update && sudo apt upgrade -y
  sudo reboot  # if kernel was upgraded
  ```
  NVIDIA drivers compile against the running kernel via DKMS, so the kernel must be at its final version before installing.

## NVIDIA driver (open kernel modules)

For Turing and newer GPUs (Compute Capability 7.5+), NVIDIA recommends the open-source kernel modules as default since driver 560. Volta (CC 7.0) and earlier must use the proprietary modules.

Do NOT use `ubuntu-drivers autoinstall`. Ubuntu packages lag behind NVIDIA's own repo, especially for recently released GPUs.

### Action

Install via the NVIDIA direct repository (network method):

```bash
# Install kernel headers (required by DKMS to recompile modules on kernel updates)
sudo apt install linux-headers-$(uname -r)

# Add the NVIDIA repository
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt update

# Install the driver with open kernel modules
sudo apt install nvidia-open

# Reboot to load the new kernel modules
sudo reboot
```

### Verify

```bash
nvidia-smi
```

The output should show your GPU name, total VRAM, driver version, and CUDA version. If the CUDA Version field is present, the driver is active.

### Notes

- **Nouveau**: the open-source nouveau driver is blacklisted automatically by the NVIDIA package. No manual intervention needed.
- **Kernel updates**: after a kernel update, DKMS recompiles the NVIDIA modules automatically. If `nvidia-smi` fails after a reboot, check `dkms status` to verify all nvidia modules show as "installed".

## CUDA toolkit

The CUDA toolkit (compiler `nvcc`, CUDA libraries) is separate from the driver. Install it only after `nvidia-smi` works.

### Precondition

`nvidia-smi` returns successfully.

### Action

```bash
sudo apt install cuda-toolkit
```

Add the CUDA binaries to PATH. Append to `/etc/environment` so all users and login sessions see it:

```bash
sudo sed -i 's|^PATH="\(.*\)"|PATH="\1:/usr/local/cuda/bin"|' /etc/environment
```

Log out and back in (or start a new shell) for the change to take effect.

### Verify

```bash
nvcc --version
```

Should print the CUDA toolkit version and build info.

## AI environment variables

Framework-specific variables control where models, caches, and compiled artifacts are stored. Set them system-wide in `/etc/environment` so all users see them at login.

### Action

```bash
sudo tee -a /etc/environment << 'EOF'

# AI data paths
HF_HOME="/mnt/ai/huggingface"
TORCH_HOME="/mnt/ai/models/cache/torchhub"

# Tool caches on scratch disk (avoids GB of cache in home directories)
VLLM_CACHE_ROOT="/mnt/scratch/vllm-cache"
PIP_CACHE_DIR="/mnt/scratch/pip-cache"
TRITON_CACHE_DIR="/mnt/scratch/triton-cache"
EOF
```

### Verify

Log out and back in, then:

```bash
printenv HF_HOME TORCH_HOME VLLM_CACHE_ROOT PIP_CACHE_DIR TRITON_CACHE_DIR
```

All five variables should print their `/mnt/ai` or `/mnt/scratch` paths.

### Notes

**`/etc/environment` limits**: this file is read by PAM at login. It is not a shell script: no `export`, no variable expansion, no command substitution. Each line is `KEY="value"`. Systemd services do NOT read `/etc/environment` automatically; they receive these variables only if the unit file declares `EnvironmentFile=/etc/environment`.

**`HF_TOKEN`**: this is a credential for gated models (Llama, Gemma, etc.). Do NOT put it in `/etc/environment`. Place it where it is actually needed:

```bash
# For interactive sessions of a single user:
echo 'export HF_TOKEN="hf_xxxxxxxxxxxxxxxxxxxx"' >> ~/.bashrc

# For a systemd service: add to the service's EnvironmentFile (chmod 600)
```

**`TORCH_HOME`**: without this, frameworks download models to `~/.cache/torch/hub`. Setting it to a shared path on the data disk keeps home directories clean.

**`PIP_CACHE_DIR` and `TRITON_CACHE_DIR`**: pip downloads wheels to `~/.cache/pip` (several GB for PyTorch CUDA builds). Triton compiles JIT kernels to `~/.triton`. Both are reproducible caches that belong on the scratch disk. Directories are created automatically on first use.

## GPUDirect Storage (optional)

GPUDirect Storage enables direct DMA transfers between NVMe storage and GPU VRAM, bypassing the CPU and system RAM:

```
Without GDS:  NVMe -> system RAM -> CPU copy -> VRAM
With GDS:     NVMe -> VRAM  (direct DMA)
```

This can speed up cold loading of very large models from disk. It is not transparent: applications must use the cuFile API explicitly. vLLM has experimental support (not enabled by default). Most other tools do not use it.

**Recommendation**: skip this unless model loading is a measured bottleneck. If not installed, there is zero overhead.

### Precondition

- Driver, CUDA toolkit, and Container Toolkit are all installed
- `dkms status` shows all nvidia modules as "installed"

### Action

```bash
# Verify DKMS state first
dkms status

sudo apt install nvidia-gds
sudo reboot
```

### Verify

```bash
lsmod | grep nvidia_fs
dkms status  # nvidia-fs should appear as "installed"
```

### Notes

**Post-kernel-update**: after any kernel update, verify `dkms status` before running workloads that use cuFile. If `nvidia-fs` was not recompiled, run `sudo dkms autoinstall` before proceeding.

**Installation order**: `nvidia-gds` installs the `nvidia-fs` kernel module, which DKMS compiles against the exact driver version. If installed before the driver, or if a kernel update leaves DKMS in an inconsistent state, cuFile calls can hang processes or cause kernel panics.
