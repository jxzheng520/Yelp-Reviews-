# Deploying on an Oracle Cloud Free Tier 1 GB Micro VM

This web service is engineered to fit comfortably inside a **1 GB RAM / 1 OCPU** VPS (such as Oracle Cloud Always Free `VM.Standard.E2.1.Micro`) because **all 4,287 venue profiles and 32,357 review snippet vectors are precomputed and quantized to `int8`** (`14.48 MB` total on disk). At request time, the server only encodes the user's short query string.

---

## Hosting Options for a Resume Showcase

| Hosting Option | Free Tier RAM | Cold Start | Setup Complexity | Best Fit |
| :--- | :---: | :---: | :---: | :--- |
| **Oracle `VM.Standard.E2.1.Micro` + HF Inference API** | `1 GB` | None (always on) | Low | Lowest RAM (~70–90 MB RSS), zero PyTorch/ONNX on server |
| **Oracle `VM.Standard.E2.1.Micro` + Quantized ONNX** | `1 GB` (+ 2 GB swap) | None (always on) | Medium | 100% self-contained (~150–200 MB RSS), zero external API calls |
| **Oracle `VM.Standard.A1.Flex` (ARM)** | Up to `24 GB` | None (always on) | Medium | Runs any backend effortlessly (subject to region capacity) |
| **Hugging Face Spaces / Render / Fly.io** | `512 MB – 16 GB` | Sleeps on inactivity (free) | Very Low | Push-to-deploy Git/Docker workflow |

---

## Step-by-Step: Oracle 1 GB Micro Setup (Ubuntu)

### 1. Add a 2 GB Swap Safety Buffer
Even though steady-state RSS is under `200 MB` (ONNX) or `90 MB` (HF API), adding swap prevents OS update spikes from triggering an OOM kill:
```bash
sudo fallocate -l 2G /swapfile
sudo chmod 600 /swapfile
sudo mkswap /swapfile
sudo swapon /swapfile
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
```

### 2. Choose Your Lightweight Encoder Backend

#### Option A: Ultra-Light `hf_api` Mode (~70–90 MB Total RAM, Zero Model Files)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy
export EMBEDDING_BACKEND=hf_api
export HF_TOKEN=hf_your_read_token_here
python -m web.server
```

#### Option B: Fully Self-Contained Quantized ONNX Mode (~150–200 MB RAM)
Download the quantized `all-MiniLM-L6-v2` ONNX weights + `tokenizer.json` into `models/all-MiniLM-L6-v2/` (only ~24 MB total):
```bash
pip install -r requirements-prod.txt
mkdir -p models/all-MiniLM-L6-v2
curl -L -o models/all-MiniLM-L6-v2/model_quantized.onnx \
  https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/main/onnx/model_quantized.onnx
curl -L -o models/all-MiniLM-L6-v2/tokenizer.json \
  https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/main/tokenizer.json

export EMBEDDING_BACKEND=onnx
export OMP_NUM_THREADS=1
python -m web.server
```

### 3. Keep It Running with `systemd` + HTTPS via Caddy
Create `/etc/systemd/system/philly-vibe.service`:
```ini
[Unit]
Description=Philly Vibe & Food Semantic Recommender
After=network.target

[Service]
WorkingDirectory=/home/ubuntu/Yelp-Reviews-
Environment="EMBEDDING_BACKEND=onnx"
Environment="OMP_NUM_THREADS=1"
Environment="PORT=8000"
ExecStart=/home/ubuntu/Yelp-Reviews-/.venv/bin/python -m web.server
Restart=always

[Install]
WantedBy=multi-user.target
```
Enable the service and reverse-proxy port `80/443 -> 8000` with **Caddy** (plus open ports `80` and `443` in your Oracle Cloud Security List and `iptables`):
```bash
sudo systemctl enable --now philly-vibe
sudo apt-get install -y caddy
# In /etc/caddy/Caddyfile:
# your-domain.example.com {
#     reverse_proxy localhost:8000
# }
```
