# OmniVoice Real-Time Voice Bot

Ultra-low latency voice conversation pipeline built on [OmniVoice](https://huggingface.co/k2-fsa/OmniVoice) (0.6B diffusion TTS), [Pipecat](https://github.com/pipecat-ai/pipecat) 1.3.0, and a fully free inference stack.

```
Browser mic → WebSocket → Silero VAD → faster-whisper STT → Groq LLM → OmniVoice TTS → speaker
```

**Measured RTF (Real-Time Factor):**

| GPU        | RTF    | Max safe concurrency |
|------------|--------|----------------------|
| RTX 3050   | ~0.51  | 2                    |
| L4 24 GB   | ~0.10  | 8                    |
| A100 80 GB | ~0.025 | 38                   |

RTF < 1.0 = faster than real-time. Run `benchmark.py` to measure your hardware.

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                      server.py                          │
│  POST /tts        — one-shot WAV response               │
│  GET  /ws/tts     — streaming WAV chunks (sentence)     │
│  GET  /health     — GPU info + status                   │
│  GET  /metrics    — live concurrency slot usage         │
└─────────────────────────────────────────────────────────┘
                          ↕ HTTP
┌─────────────────────────────────────────────────────────┐
│                    pipecat_bot.py                       │
│  WebsocketServerTransport  (port 8765)                  │
│  → SileroVAD → WhisperSTT → Groq LLM → OmniVoiceTTS   │
└─────────────────────────────────────────────────────────┘
                          ↕ WebSocket
┌─────────────────────────────────────────────────────────┐
│                     client.html                         │
│  Browser mic capture → raw int16 PCM → bot audio play  │
└─────────────────────────────────────────────────────────┘
```

---

## Quick Start (Local)

### Prerequisites

- Python 3.10+
- CUDA-capable GPU (CPU works but is slow)
- [Groq API key](https://console.groq.com) — free tier is sufficient

### 1. Install PyTorch

```bash
# CUDA 12.8 (recommended)
pip install torch==2.8.0+cu128 torchaudio==2.8.0+cu128 \
    --extra-index-url https://download.pytorch.org/whl/cu128

# CPU only (slow, for testing)
pip install torch torchaudio
```

### 2. Install server dependencies

```bash
pip install -r requirements.txt
```

### 3. Install Pipecat bot dependencies

```bash
pip install -r requirements-pipecat.txt
```

### 4. Configure environment

```bash
cp .env.example .env
# Edit .env — fill in GROQ_API_KEY and REF_AUDIO_PATH
```

`.env` contents:
```
GROQ_API_KEY=your_key_here
OMNIVOICE_URL=http://localhost:8000

# Required for consistent voice — see "Voice Cloning" section below
REF_AUDIO_PATH=/absolute/path/to/ref_audio.wav
REF_AUDIO_TEXT=Transcript of the reference audio.
```

### 5. Run

Open **three terminals**:

**Terminal 1 — OmniVoice TTS server:**
```bash
python server.py
# Loads model, warms up, listens on :8000
# Health check: curl http://localhost:8000/health
```

**Terminal 2 — Pipecat voice bot:**
```bash
python pipecat_bot.py
# Connects to OmniVoice, listens for browser on :8765
```

**Terminal 3 — Serve the browser client:**
```bash
python -m http.server 3000
```

Open `http://localhost:3000/client.html`, click **Start Talking**.

---

## Files

| File | Description |
|------|-------------|
| `server.py` | FastAPI TTS server — HTTP + WebSocket inference endpoints |
| `pipecat_bot.py` | Pipecat 1.3.0 pipeline bot — wires VAD → STT → LLM → TTS |
| `omnivoice_service.py` | Custom Pipecat `TTSService` wrapping the OmniVoice HTTP server |
| `raw_audio_serializer.py` | Pipecat `FrameSerializer` for raw int16 PCM over WebSocket |
| `client.html` | Browser mic client — WebSocket audio send/receive |
| `benchmark.py` | Concurrency benchmark — finds max safe `MAX_CONCURRENT_GPU_OPS` |
| `test_client.py` | CLI test client for HTTP and WebSocket TTS endpoints |
| `setup_lightning.sh` | One-shot setup script for Lightning.ai Studios |
| `requirements.txt` | TTS server Python dependencies |
| `requirements-pipecat.txt` | Pipecat bot Python dependencies |

---

## Benchmarking

```bash
# Run against local server
python benchmark.py --url http://localhost:8000 --max-workers 16

# Run against Lightning.ai
python benchmark.py --url https://your-studio.lightning.ai --max-workers 64
```

Output:
```
   N   Success   Errors      Mean       P50       P95       P99      Wall
----------------------------------------------------------------------
   1         1        0    1823ms    1823ms    1823ms    1823ms    1838ms
   2         2        0    2486ms    2486ms    2734ms    2734ms    2735ms
   4         4        0    4912ms    4912ms    5134ms    5134ms    5138ms
...
RECOMMENDATION: MAX_CONCURRENT_GPU_OPS = 2
```

After benchmarking, update `MAX_CONCURRENT_GPU_OPS` in `server.py` and restart.

---

## Voice Cloning

OmniVoice is zero-shot — **without a reference audio it samples a random voice on every generation**, causing the voice to change mid-conversation. Always set `REF_AUDIO_PATH`.

**Step 1 — generate a reference audio:**
```bash
python test_client.py \
  --text "Hello, my name is Aria. I am your voice assistant, always here to help." \
  --out ref_audio.wav
```

**Step 2 — set in `.env`:**
```
REF_AUDIO_PATH=/absolute/path/to/ref_audio.wav
REF_AUDIO_TEXT=Hello, my name is Aria. I am your voice assistant, always here to help.
```

**Via HTTP (one-off):**
```bash
curl -X POST http://localhost:8000/tts \
  -F "text=Hello, this is a cloned voice." \
  -F "ref_audio=@/path/to/voice.wav" \
  -F "ref_text=Transcript of the reference audio." \
  --output cloned.wav
```

Reference audio requirements: 3–10 seconds, clean speech, WAV format, no background noise.

---

## Deploying to Lightning.ai

```bash
# 1. Clone repo in Lightning.ai Studio terminal
git clone https://github.com/your-username/omnivoice-voice-bot.git
cd omnivoice-voice-bot

# 2. Run setup script (installs deps + pre-downloads model)
bash setup_lightning.sh

# 3. Set env vars
cp .env.example .env && nano .env

# 4. Start server
python server.py
```

For the Pipecat bot on Lightning.ai, set `OMNIVOICE_URL` to the public URL of your Studio.

---

## Configuration

### `server.py`

| Variable | Default | Description |
|----------|---------|-------------|
| `MAX_CONCURRENT_GPU_OPS` | `2` | Max parallel GPU inferences — tune with `benchmark.py` |
| `THREAD_WORKERS` | `8` | ThreadPoolExecutor size |
| `SAMPLE_RATE` | `24000` | OmniVoice native output sample rate |

### `pipecat_bot.py`

| Env var | Default | Description |
|---------|---------|-------------|
| `GROQ_API_KEY` | — | Required. Get free at console.groq.com |
| `OMNIVOICE_URL` | `http://localhost:8000` | OmniVoice server URL |
| `REF_AUDIO_PATH` | — | Strongly recommended. WAV file to lock voice. Without it, voice is random each response |
| `REF_AUDIO_TEXT` | — | Transcript of `REF_AUDIO_PATH` — improves voice cloning accuracy |

Audio pipeline runs at **16kHz** throughout (transport in/out, TTS output, browser playback). OmniVoice native 24kHz is resampled to 16kHz in `omnivoice_service.py`.

---

## Stack

| Component | Technology | Cost |
|-----------|------------|------|
| STT | faster-whisper `base.en` (local) | Free |
| LLM | Groq `llama-3.1-8b-instant` | Free tier |
| TTS | OmniVoice (local) | Free |
| Transport | Pipecat WebSocket | Free |
| GPU (prod) | Lightning.ai A100 | Pay-per-hour |
