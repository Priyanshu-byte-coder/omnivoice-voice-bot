#!/bin/bash
# OmniVoice TTS — Lightning.ai Studio Setup Script
# Run this inside your Lightning.ai Studio terminal

set -e

echo "=== OmniVoice TTS Setup ==="

# 1. System deps
sudo apt-get update -q
sudo apt-get install -y libsndfile1 ffmpeg

# 2. PyTorch with CUDA 12.8
pip install torch==2.8.0+cu128 torchaudio==2.8.0+cu128 \
    --extra-index-url https://download.pytorch.org/whl/cu128 \
    --quiet

# 3. Server deps
pip install \
    fastapi>=0.115.0 \
    "uvicorn[standard]>=0.32.0" \
    uvloop>=0.21.0 \
    python-multipart>=0.0.12 \
    soundfile>=0.12.1 \
    numpy>=1.26.0 \
    aiohttp>=3.10.0 \
    --quiet

# 4. OmniVoice
pip install omnivoice --quiet

# 5. Pre-download model weights (avoids cold start on first request)
python - <<'EOF'
from omnivoice import OmniVoice
import torch
print("Downloading model weights...")
m = OmniVoice.from_pretrained("k2-fsa/OmniVoice", device_map="cpu", dtype=torch.float32)
print("Model cached.")
EOF

echo ""
echo "=== Setup complete ==="
echo "Start server: python server.py"
echo "Health check: curl http://localhost:8000/health"
echo "Benchmark:    python benchmark.py --url http://localhost:8000 --max-workers 32"
