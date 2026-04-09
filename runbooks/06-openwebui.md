# 06 - Open WebUI

ChatGPT-like web interface that connects to vLLM or any OpenAI-compatible endpoint. Browser-based, no native app needed. Accessible from any device on the network, including mobile.

## Preconditions

- vLLM running and serving models on port 8000 (see runbook 05)
- Docker installed
- `VLLM_API_KEY` set in `/srv/docker/vllm/vllm.env`
- Data directory `/mnt/ai/openwebui/` exists with appropriate permissions

## Directories

| Path | Contents |
|------|----------|
| `/srv/docker/openwebui/` | Docker config |
| `/mnt/ai/openwebui/` | Persistent data (user database, conversations, settings) |

```bash
sudo mkdir -p /srv/docker/openwebui
sudo chown root:root /srv/docker/openwebui
sudo chmod 700 /srv/docker/openwebui
```

## Manual test run

### Action

```bash
docker run --name openwebui-test \
  --network=host \
  -v /mnt/ai/openwebui:/app/backend/data \
  -e HOST=0.0.0.0 \
  -e OPENAI_API_BASE_URL=http://127.0.0.1:8000/v1 \
  -e OPENAI_API_KEY=<VLLM_API_KEY> \
  -e WEBUI_AUTH=true \
  ghcr.io/open-webui/open-webui:main
```

### Verify

Open `http://localhost:8080` in a browser. The registration page should appear.

### Cleanup

```bash
docker stop openwebui-test && docker rm openwebui-test
```

## Design notes

**`--network=host`**: Open WebUI runs on the same host as vLLM and reaches it via `127.0.0.1:8000`. Host networking is needed so the container sees the host loopback interface without a Docker bridge.

**`HOST=0.0.0.0`**: without this variable, Open WebUI binds only to loopback. Setting it to `0.0.0.0` binds all interfaces, which is required for Tailscale or remote access.

**`WEBUI_AUTH=true`**: enables user authentication. The first user to register becomes admin.

## Systemd service

### Action

```bash
sudo tee /etc/systemd/system/openwebui.service << 'EOF'
[Unit]
Description=Open WebUI - web interface for LLM
After=docker.service vllm.service
Requires=docker.service

[Service]
Restart=on-failure
RestartSec=10
KillMode=mixed
TimeoutStopSec=30
EnvironmentFile=/srv/docker/vllm/vllm.env
ExecStartPre=-/usr/bin/docker stop openwebui
ExecStartPre=-/usr/bin/docker rm openwebui
ExecStart=/usr/bin/docker run --name openwebui \
  --network=host \
  -v /mnt/ai/openwebui:/app/backend/data \
  -e HOST=0.0.0.0 \
  -e OPENAI_API_BASE_URL=http://127.0.0.1:8000/v1 \
  -e OPENAI_API_KEY=$VLLM_API_KEY \
  -e WEBUI_AUTH=true \
  ghcr.io/open-webui/open-webui:main
ExecStop=/usr/bin/docker stop --time 10 openwebui

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
sudo systemctl enable openwebui
sudo systemctl start openwebui
```

The service reuses `vllm.env` to read `VLLM_API_KEY`, so both services share the same API key without duplication.

`After=vllm.service` ensures Open WebUI starts after vLLM. If vLLM is not ready yet, Open WebUI shows a connection error but starts anyway and reconnects automatically.

### Verify

```bash
sudo systemctl status openwebui
curl -s http://localhost:8080 | head -5
```

## Firewall (UFW)

To allow access from the Tailscale network:

```bash
sudo ufw allow from 100.64.0.0/10 to any port 8080 comment "Open WebUI - Tailscale"
```

## Access methods

| Method | URL |
|--------|-----|
| Localhost | `http://localhost:8080` |
| Tailscale | `http://<TAILSCALE_IP>:8080` |
| SSH tunnel | Forward remote 8080 to a local port, then `http://localhost:<LOCAL_PORT>` |
