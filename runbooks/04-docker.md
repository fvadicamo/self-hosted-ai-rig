# 04 - Docker

Docker CE (rootful daemon for system services) and Docker rootless (per-user daemons for crew members). NVIDIA Container Toolkit with CDI for GPU access in containers.

## Placeholders

| Placeholder | Description | Example |
|---|---|---|
| `<USER>` | Primary admin user (sudoer, docker group member) | `admin` |
| `<CREW_USER>` | Additional user without root/docker group access | `dev1` |
| `<CUDA_TAG>` | CUDA base image tag from Docker Hub | `12.9.0` |

---

## 1. Docker CE (rootful, system daemon)

The system Docker daemon runs as root. Only the primary admin user gets docker group membership, which is equivalent to root access.

### Action

Follow the official Docker install for Ubuntu noble: https://docs.docker.com/engine/install/ubuntu/

In summary: add the Docker apt repository, then install:

```bash
sudo apt install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
```

Add the primary user to the docker group:

```bash
sudo usermod -aG docker <USER>
```

Log out and back in to activate the group (or use `newgrp docker` for the current session).

### Verify

```bash
docker run --rm hello-world
```

> Only `<USER>` should be in the docker group. Crew members must NOT have access to the system Docker socket - it is equivalent to root. They use Docker rootless instead (next section).

---

## 2. Docker rootless for additional users

The rootless daemon runs entirely in userspace. Each user gets their own daemon, images, and containers, with no root privileges and complete isolation from each other.

### Precondition

- Docker CE is installed on the system (section 1)
- `docker-ce-rootless-extras` is included with Docker CE

### Action

Install the uidmap prerequisite (once, as root):

```bash
sudo apt install -y uidmap
```

#### Setup for crew members

Run as each crew user (via SSH or `su - <CREW_USER>`):

```bash
dockerd-rootless-setuptool.sh install
```

The tool enables and starts the systemd user service automatically. No additional flags needed - rootless is their only context.

#### Setup for the primary admin

The primary admin is already in the docker group and has access to the rootful socket. The setup tool refuses to install if it detects a rootful socket is accessible.

```bash
dockerd-rootless-setuptool.sh install --force
```

The tool sets the CLI default context to `rootless`. Since the primary admin also manages system services, restore the system daemon as default immediately:

```bash
docker context use default
```

From this point:
- `docker ...` uses the system daemon (rootful)
- `docker --context rootless ...` uses the personal daemon (rootless)

#### Enable linger for persistent containers

Without linger, all containers stop when the user logs out. Enable linger for users who need 24/7 containers:

```bash
sudo loginctl enable-linger <CREW_USER>
```

With linger enabled, the user's systemd daemon starts at boot (via PAM) and survives logout. Containers with `restart: unless-stopped` in their compose file are restarted automatically, even after a machine reboot.

### Verify

As the crew user:

```bash
docker info | grep "Context:"
# Expected: rootless (or default, pointing to rootless)
docker run --rm hello-world
```

---

## 3. NVIDIA Container Toolkit

Allows Docker containers to access the GPU. This is a separate repository from the CUDA toolkit.

### Precondition

- Docker CE is installed (section 1)
- NVIDIA driver is installed and `nvidia-smi` works on the host

### Action

Add the NVIDIA Container Toolkit repository:

```bash
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | \
  sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg

curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
  sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
  sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
```

Install the toolkit:

```bash
sudo apt update
sudo apt install -y \
  nvidia-container-toolkit \
  nvidia-container-toolkit-base \
  libnvidia-container-tools \
  libnvidia-container1
```

Configure the Docker runtime and restart:

```bash
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

Generate the CDI (Container Device Interface) spec:

```bash
sudo mkdir -p /etc/cdi
sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml
```

### Verify

```bash
docker run --rm --device nvidia.com/gpu=all nvidia/cuda:<CUDA_TAG>-base-ubuntu24.04 nvidia-smi
```

Use a recent CUDA base image tag from https://hub.docker.com/r/nvidia/cuda/tags?name=base-ubuntu24.04. The output should match what `nvidia-smi` shows on the host.

> Use an official NVIDIA CUDA image (not generic `ubuntu:24.04`) because it includes the `nvidia-smi` binary. The tag is the CUDA toolkit version (e.g. `12.9.0`, `13.0`), not the GPU compute capability.

---

## 4. CDI vs NVIDIA runtime

Two methods exist for GPU access in containers. This guide uses CDI everywhere.

| Method | Syntax | Rootful | Rootless | Recommended |
|---|---|---|---|---|
| CDI | `--device nvidia.com/gpu=all` | Yes | Yes | Yes |
| NVIDIA runtime | `--runtime nvidia --gpus all` | Yes | No | No |

**CDI** is the modern standard from NVIDIA. It works with any container engine (Docker, Podman, rootful, rootless) because it uses the standard `runc` runtime. The CDI spec at `/etc/cdi/nvidia.yaml` is readable by all users.

**NVIDIA runtime** (`--gpus all`) works but is configured only in the rootful daemon. Rootless daemons do not have the NVIDIA runtime, so `--gpus all` fails silently or errors out.

Crew members running rootless Docker MUST use CDI syntax. For consistency, all containers in this guide use CDI.

---

## 5. Port exposure note

Ports published by rootless containers are visible to all local users on the machine and to the network (if the firewall allows it). Rootless Docker isolates container lifecycle (start, stop, exec) between users, not networking.

Follow port allocation conventions to avoid conflicts between users and services.
