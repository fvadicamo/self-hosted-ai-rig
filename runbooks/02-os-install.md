# 02 - OS install

Ubuntu Server installation, storage layout, users and permissions, basic hardening. Everything needed before the NVIDIA driver goes in.

## Preconditions

- Hardware assembled and POST-ing
- USB stick with Ubuntu 24.04 Server ISO (created with Rufus, Etcher, or `dd`)
- If dual boot: Windows partition already shrunk, free space available on the OS disk
- SSH public key uploaded to a GitHub account (used during install)

## 1. Ubuntu Server installation (Subiquity)

### Action

Boot from USB. At the GRUB menu of the installer, select **Ubuntu Server with the HWE kernel** (not the standard entry). The HWE kernel includes drivers for recent hardware: new GPU architectures, new CPUs, new NVMe controllers.

Walk through the Subiquity screens:

| Screen | Setting |
|--------|---------|
| Install type | **Ubuntu Server** (not minimized) |
| Third-party drivers | **Disabled** - NVIDIA drivers are installed manually in a later runbook |
| Network | Accept DHCP defaults for now; static IP is configured post-install |
| Proxy | None |
| Mirror | Accept auto-detected mirror |
| Storage | **Custom storage layout** (see below) |
| OpenSSH | **Enable**. Select "Import SSH key" and enter your GitHub username |
| Ubuntu Pro | Skip |
| Featured snaps | Select nothing, Done |

### Storage layout

Select **Custom storage layout**. The installer's "Use an entire disk" default may pick the wrong disk.

1. Select the OS disk, then **Use As Boot Device**. If dual booting with Windows, this shares the existing ESP partition at `/boot/efi` without erasing it.
2. Select the Linux partition (or free space), **Edit**: format as `ext4`, mount as `/`.
3. **Do not touch** AI data drives or scratch drives. They are configured in section 2.
4. **No LVM.** Plain partitions are simpler to manage and have no performance overhead.
5. **No swap** if the machine has 64 GB RAM or more. With large RAM, swap is unused and wastes SSD writes.

### Verify

After reboot, GRUB shows Ubuntu as the default entry (and Windows Boot Manager if dual boot). SSH in from another machine:

```bash
ssh <USER>@<IP>
```

> If `Permission denied (publickey)`: the GitHub import only adds keys present at install time. Fix by accessing the console physically and running `ssh-import-id gh:<github-username>`, or manually appending the public key to `~/.ssh/authorized_keys`.

---

## 2. Storage setup

### Preconditions

- Logged in via SSH or local console
- AI data disk and scratch disk identified (not yet formatted)

### Identify drives

```bash
lsblk -o NAME,SIZE,MODEL,TRAN
```

Map the output to your physical drives. Note the device names (e.g., `/dev/<AI_DISK>`, `/dev/<SCRATCH_DISK>`). Double-check model names and sizes before formatting.

### Format AI data disk (ext4)

ext4 for the main AI data disk: mature, reliable, good single-stream read performance for loading large model files.

```bash
sudo apt update && sudo apt install -y xfsprogs

sudo parted -s /dev/<AI_DISK> mklabel gpt
sudo parted -s -a optimal /dev/<AI_DISK> mkpart primary 0% 100%
sudo partprobe /dev/<AI_DISK>
sudo mkfs.ext4 -m 0 -F /dev/<AI_DISK>p1
```

`-m 0` disables the 5% reserved space for root. On a multi-terabyte data drive, 5% is a lot of wasted space, and there is no reason for root to reserve space on a data disk.

### Format scratch disk (xfs)

xfs for scratch: better sustained throughput for parallel writes and large temporary files.

```bash
sudo parted -s /dev/<SCRATCH_DISK> mklabel gpt
sudo parted -s -a optimal /dev/<SCRATCH_DISK> mkpart primary 0% 100%
sudo partprobe /dev/<SCRATCH_DISK>
sudo mkfs.xfs -f /dev/<SCRATCH_DISK>p1
```

### Mount points and fstab

```bash
sudo mkdir -p /mnt/ai /mnt/scratch
```

Get the UUIDs:

```bash
lsblk -o NAME,FSTYPE,UUID /dev/<AI_DISK> /dev/<SCRATCH_DISK>
```

Add entries to `/etc/fstab`:

```bash
sudo tee -a /etc/fstab << 'EOF'

# AI data disk (ext4)
UUID=<AI_UUID>      /mnt/ai       ext4  defaults,noatime,nofail  0  2

# Scratch disk (xfs) - pass=0: xfs does not use fsck, use xfs_repair instead
UUID=<SCRATCH_UUID> /mnt/scratch  xfs   defaults,noatime,nofail  0  0
EOF
```

- `noatime`: skip access-time updates on every read, reduces write wear on SSDs
- `nofail`: boot continues even if the disk is absent (prevents being locked out if a drive fails)

### Verify

```bash
sudo findmnt --verify
sudo systemctl daemon-reload
sudo mount -a
lsblk -o NAME,FSTYPE,SIZE,MOUNTPOINT /dev/<AI_DISK> /dev/<SCRATCH_DISK>
```

Both drives should show their mount points.

### Enable TRIM

```bash
sudo systemctl enable --now fstrim.timer
```

TRIM keeps SSD performance from degrading over time by informing the controller about freed blocks.

---

## 3. Users, groups, and permissions

### Admin user (optional)

A console-only admin account that cannot SSH in. Useful as a safety net: if SSH config breaks, this account still works from a physical console. Skip this if you are the only user.

```bash
sudo adduser <ADMIN_USER>
sudo usermod -aG sudo <ADMIN_USER>
```

### Crew group

A shared group for all AI users. Directories on `/mnt/ai` use this group for access control.

```bash
sudo groupadd crew
```

### Create crew user accounts

```bash
sudo adduser <CREW_USER>
sudo usermod -aG crew <CREW_USER>
```

Repeat for each additional user.

### Primary user

Add the primary user (created during install) to the `crew` group. The `docker` group is added later, after Docker is installed.

```bash
sudo usermod -aG crew <USER>
```

If using the optional admin user, add it to `crew` too so it can access shared directories without sudo:

```bash
sudo usermod -aG crew <ADMIN_USER>
```

### Directory structure on /mnt/ai

```bash
sudo mkdir -p /mnt/ai/{models,datasets,huggingface,inputs,outputs,labs}
```

### Permissions

| Directory | Mode | Meaning | Rationale |
|-----------|------|---------|-----------|
| `models/` | `750` | owner rwx, group rx | Crew can read models, only admin writes (download is an admin operation). Use `2770` temporarily during initial bulk download, then restrict. |
| `huggingface/` | `2770` | SGID | Shared HuggingFace cache (`HF_HOME`). SGID ensures new files inherit the group. |
| `datasets/` | `2770` | SGID | Shared training datasets |
| `inputs/` | `2770` | SGID | Source files to process with AI tools |
| `outputs/` | `2770` | SGID | Generated outputs |
| `labs/` | `3770` | SGID + sticky | Sandbox. Sticky bit prevents users from deleting each other's files. |
| `/mnt/scratch/` | `3770` | SGID + sticky | Temporary files, caches. Same sticky-bit protection. |

Apply permissions (substitute `<ADMIN_USER>` with the owner, or use `root` if no admin user):

```bash
# models: restricted (temporarily 2770 during bulk download, then chmod 750)
sudo chown <ADMIN_USER>:crew /mnt/ai/models
sudo chmod 750 /mnt/ai/models

# Standard shared directories (SGID)
for dir in huggingface datasets inputs outputs; do
  sudo chown <ADMIN_USER>:crew /mnt/ai/$dir
  sudo chmod 2770 /mnt/ai/$dir
done

# labs: SGID + sticky
sudo chown <ADMIN_USER>:crew /mnt/ai/labs
sudo chmod 3770 /mnt/ai/labs

# scratch: SGID + sticky
sudo chown root:crew /mnt/scratch
sudo chmod 3770 /mnt/scratch
```

### Model subdirectories

`models/` holds two kinds of content, kept separate:

- **Curated artifacts**: models you download deliberately (`hf download --local-dir ...`). They live at the top level `models/<name>/`, or `models/gguf/` for GGUF-format models, or `models/diffusion/<type>/` for diffusion/SD assets.
- **Tool-managed model caches**: directories a library populates itself with model weights, redirected from a home-default path via env var or symlink. They live under `models/cache/<tool>/`.

Build/compilation caches (pip wheels, Triton kernels, vLLM's `torch.compile` graph) are not model data: they go on the scratch disk, not under `models/`. See the environment-variable setup.

```bash
# Tool-managed model caches
sudo mkdir -p /mnt/ai/models/cache/torchhub
# GGUF-format models
sudo mkdir -p /mnt/ai/models/gguf

# Set ownership and SGID
sudo chown -R <ADMIN_USER>:crew /mnt/ai/models/cache /mnt/ai/models/gguf
sudo find /mnt/ai/models/cache /mnt/ai/models/gguf -type d -exec chmod 2770 {} +
```

| Subdirectory | Purpose |
|--------------|---------|
| `<name>/` | Curated model artifacts (LLM, STT, TTS, T2V, embedding) |
| `gguf/` | GGUF-format models for Ollama, LM Studio, llama.cpp |
| `cache/torchhub/` | PyTorch Hub cache (`TORCH_HOME`) |
| `cache/<tool>/` | Per-tool model caches (metrics, enhancement, ...) |
| `diffusion/<type>/` | Diffusion/SD assets (checkpoints, loras, vae, ...); create when installing ComfyUI |

### Verify

```bash
ls -la /mnt/ai/
ls -la /mnt/ai/models/
ls -la /mnt/ai/models/cache/
ls -la /mnt/scratch/
```

Check that group is `crew`, SGID bit (`s` in group execute) is set on shared directories, and sticky bit (`T` in other execute) is set on `labs/` and `/mnt/scratch/`.

---

## 4. SSH hardening and firewall

This section covers the essentials. For a complete hardening guide, see the network/security runbooks.

### SSH hardening drop-in

```bash
sudo tee /etc/ssh/sshd_config.d/99-hardening.conf << 'EOF'
PasswordAuthentication no
PermitRootLogin no
PubkeyAuthentication yes
ClientAliveInterval 300
ClientAliveCountMax 2
EOF
```

If using the optional admin user, deny SSH access to it:

```bash
echo 'DenyUsers <ADMIN_USER>' | sudo tee -a /etc/ssh/sshd_config.d/99-hardening.conf
```

To restrict SSH to specific users, add `AllowUsers <USER> <CREW_USER>` to the drop-in.

### Action

```bash
sudo sshd -t && sudo systemctl restart ssh
```

**Before closing your current session**, open a new terminal and verify SSH still works:

```bash
ssh <USER>@<IP>
```

### UFW

```bash
sudo ufw default deny incoming
sudo ufw default allow outgoing
sudo ufw allow ssh
sudo ufw enable
```

### Verify

```bash
sudo ufw status verbose
```

---

## 5. System dependencies

Packages needed by later runbooks (NVIDIA driver DKMS, model downloads).

### Kernel headers

Required for NVIDIA DKMS to compile kernel modules. Must match the running kernel.

```bash
sudo apt install -y linux-headers-$(uname -r)
```

### huggingface_hub CLI

The `hf` command for downloading models from Hugging Face Hub. Installed per-user via pipx to avoid polluting the system Python.

```bash
sudo apt install -y pipx
pipx ensurepath
pipx install huggingface_hub
```

After `pipx ensurepath`, log out and back in (or `source ~/.bashrc`) for the `hf` command to appear in `$PATH`.

### Verify

```bash
dpkg -l | grep linux-headers-$(uname -r)
hf version
```
