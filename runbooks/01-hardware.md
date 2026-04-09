# 01 - Hardware planning

Guidance for choosing and configuring hardware before installing the operating system. This runbook covers OS selection, GPU sizing, storage layout, BIOS settings, and optional dual boot preparation.

---

## Why Ubuntu Server

A dedicated AI workstation runs 24/7 headless. Ubuntu Server is the right choice for several reasons:

- **No GUI consuming VRAM.** Desktop environments (GNOME, KDE) allocate GPU memory for compositing. On a machine where every GB of VRAM matters, this is unacceptable.
- **Standard platform for AI tooling.** NVIDIA, vLLM, PyTorch, and most container images target Ubuntu as their primary test platform. Driver installation, CUDA setup, and container runtime integration work out of the box.
- **Best CUDA support.** NVIDIA publishes official `.deb` repos for Ubuntu. Other distros (Fedora, openSUSE) require more manual work and have smaller community support for deep learning issues.
- **LTS stability.** Ubuntu 24.04 LTS provides 5 years of security updates with a predictable kernel/library baseline.

---

## VRAM sizing guide

The single most important hardware decision is GPU VRAM. The table below shows what large language models fit at each tier. These are approximate values for transformer-based models served with vLLM or similar engines.

| VRAM | BF16 (full precision) | FP8 (quantized) | Example GPUs |
|------|----------------------|-----------------|--------------|
| 16 GB | 7B | 14B | RTX 4060 Ti 16GB, RTX 5060 Ti |
| 24 GB | 14B | 27B | RTX 4090, RTX 5090 |
| 48 GB | 27B | 70B | RTX A6000, dual 24 GB (tensor parallel) |
| 80 GB | 70B | - | A100 80GB, H100 |
| 96 GB | 70B+ | 120B+ (MoE) | RTX PRO 6000, B200 |

**KV cache overhead:** the values above account only for model weights. During inference, vLLM allocates KV cache for concurrent requests. Reserve 10-20 GB beyond the model weight size for KV cache, depending on context length and concurrency. A 70B BF16 model (~140 GB weights) needs a 96 GB card with `--gpu-memory-utilization` tuned to leave headroom.

**Multi-GPU:** tensor parallelism across 2 or more GPUs lets you serve models larger than a single card. NVLink is ideal but PCIe works too, with higher latency on the cross-card communication.

---

## Storage layout

The recommended approach uses three separate physical drives, each optimized for its role. All drives use native Linux filesystems, no NTFS or exFAT.

### Why separate drives

- **I/O isolation.** Model loading (sequential reads of 100+ GB files) does not compete with OS operations or scratch writes.
- **Different filesystem tuning.** The AI data drive benefits from ext4 with no reserved blocks. The scratch drive benefits from XFS, which handles parallel writes and large temporary files better.
- **Easy cleanup.** You can wipe scratch without touching models. You can reformat the OS drive without losing downloaded weights.

### Drive roles

#### Disk 1 - OS

The system drive. Holds the operating system, Docker data root (`/var/lib/docker`), container configs (`/srv/docker/`), application installs (`/opt/`, `/usr/local/src/`), and user home directories.

- **Filesystem:** ext4 (default Ubuntu)
- **Size:** 500 GB minimum. 1 TB recommended if you expect many Docker images or local git repos.
- **Mount:** `/` (root)

#### Disk 2 - AI data

The fastest drive in the system. Holds model weights, datasets, HuggingFace cache, and inference outputs. This is the drive that gets read during model loading, so sequential read speed matters most.

- **Filesystem:** ext4 with `-m 0` (no reserved blocks, since root does not need emergency space here)
- **Size:** depends on model count. Each 70B model is ~140 GB in BF16, ~70 GB in FP8. A working set of 5-10 models needs 1-2 TB minimum.
- **Mount:** `/mnt/ai`

Suggested directory structure:

```
/mnt/ai/
  models/          # model weights (safetensors, GGUF)
  datasets/        # training data
  huggingface/     # HF_HOME cache
  outputs/         # inference outputs, generated images
```

Format the drive during setup:

```bash
sudo mkfs.ext4 -m 0 /dev/<device>
```

#### Disk 3 - Scratch

Absorbs temporary and transient writes: intermediate tensors, pip cache, Triton compilation cache, temporary processing files. Everything on this drive can be deleted without data loss.

- **Filesystem:** XFS (better performance for parallel writes and large temporary files)
- **Size:** 1-2 TB recommended
- **Mount:** `/mnt/scratch`

Suggested directory structure:

```
/mnt/scratch/
  pip-cache/       # PIP_CACHE_DIR
  triton-cache/    # TRITON_CACHE_DIR
  tmp/             # overflow temp space
```

### fstab entries

After formatting and finding UUIDs with `blkid`:

```
# /etc/fstab additions
UUID=<ai-disk-uuid>      /mnt/ai      ext4  defaults,noatime  0  2
UUID=<scratch-disk-uuid>  /mnt/scratch  xfs   defaults,noatime  0  2
```

The `noatime` option avoids unnecessary write overhead from access time updates.

---

## BIOS settings

Enter BIOS setup at POST (usually `DEL` or `F2`, varies by motherboard). The following settings are relevant for AI workstations. Menu paths differ across vendors, but the setting names are standard.

### Secure Boot - disable

NVIDIA's open kernel modules (`nvidia-open`) are not signed with Microsoft's keys. With Secure Boot enabled, you must manually enroll MOK (Machine Owner Key) signatures after every kernel or driver update. This process is fragile and a common cause of black screens after upgrades. Disabling Secure Boot avoids the issue entirely.

On some boards, there is no direct "Disabled" toggle. Instead, set **OS Type** to "Other OS" (rather than "Windows UEFI mode"), which has the same effect.

### Fast Boot - disable

Fast Boot skips hardware initialization steps during POST. This can prevent USB keyboards from working in GRUB and cause issues with NVMe drive detection. Disable it to ensure reliable boot behavior.

### SVM / VT-x (CPU virtualization) - enable

AMD calls this **SVM Mode**, Intel calls it **VT-x**. Required by Docker (which uses kernel namespaces and cgroups, but some features depend on hardware virtualization support). Also required if you ever need to run VMs.

### IOMMU - enable

AMD: often under `AMD CBS > NBIO Common Options`. Intel: called **VT-d**.

IOMMU allows the kernel to isolate PCIe devices (GPU, NVMe controllers) in separate memory regions. This is important for:

- Correct GPU memory addressing in containerized workloads
- PCIe device passthrough if using VMs
- Security isolation between devices

If sub-options like "Pre-boot DMA Protection" appear after enabling, leave them on Auto.

### Resize BAR / Above 4G Decoding - enable

These are often two separate settings, though some boards merge them into one. Both should be enabled.

- **Above 4G Decoding** allows the system to map PCIe BARs (Base Address Registers) above the 4 GB boundary, which is necessary for GPUs with more than 4 GB of VRAM.
- **Resize BAR** allows the CPU to access the full VRAM as a contiguous address space. Without it, VRAM access is limited to 256 MB windows, which adds overhead for large memory transfers.

On workstation-class boards, these may already be enabled by default.

---

## Dual boot considerations (optional)

If you need to keep a Windows partition alongside Linux (for firmware updates, vendor tools, or fallback), prepare it before installing Ubuntu.

### Shrink the Windows partition

Use a third-party partition tool (AOMEI Partition Assistant or similar) rather than Windows Disk Management. The built-in tool cannot move immovable system files (MFT, pagefile) and typically offers only a few GB of shrinkable space.

Before shrinking:

1. Disable hibernation: `powercfg /h off` (admin CMD)
2. Disable the paging file temporarily (System Properties > Performance > Virtual Memory)
3. Disable System Restore on C:
4. Suspend or disable BitLocker if active

Shrink C: to ~300 GB, then re-enable the paging file.

### Create the Linux partition from Windows

The Ubuntu Server installer (Subiquity) may not show unallocated disk space as a selectable target in its custom storage layout. To work around this, create a partition in the free space using Windows Disk Management before booting the installer. Format it as NTFS (it will be reformatted to ext4 during Ubuntu installation). This ensures the installer can see and select it.

### Disable Fast Startup

Windows Fast Startup (a hybrid shutdown/hibernate mode) locks NTFS partitions, preventing Linux from mounting them cleanly. Disable it:

1. Control Panel > Power Options > Choose what the power buttons do
2. Click "Change settings that are currently unavailable"
3. Uncheck "Turn on fast startup"

### Keep hibernation off

With hibernation enabled, Windows writes a `hiberfil.sys` that locks the disk state. Leave it disabled (`powercfg /h off`) permanently in a dual boot setup.
