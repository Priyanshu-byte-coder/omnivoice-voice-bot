"""
OmniVoice TTS Server — Ultra-low latency, high concurrency.

Architecture:
  - FastAPI + uvicorn (async)
  - Single model instance loaded once on GPU, shared across all requests
  - Semaphore-controlled GPU queue to prevent OOM under load
  - ThreadPoolExecutor offloads sync inference off the async event loop
  - HTTP endpoint: one-shot full-audio response
  - WebSocket endpoint: sentence-level streaming for lower time-to-first-audio

Tune MAX_CONCURRENT_GPU_OPS for your hardware:
  RTX 3050 6 GB  → 2
  L4 24 GB       → 8
  A10G 24 GB     → 10
  A100 80 GB     → 16–38  (run benchmark.py to find your sweet spot)
"""

import asyncio
import base64
import io
import os
import re
import tempfile
import time
import logging
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import Optional

import numpy as np
import soundfile as sf
import torch
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, UploadFile, File, Form
from fastapi.responses import StreamingResponse, JSONResponse

# ── Config ─────────────────────────────────────────────────────────────────────

MODEL_ID = "k2-fsa/OmniVoice"
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if torch.cuda.is_available() else torch.float32
SAMPLE_RATE = 24000

# Max simultaneous GPU inference ops — run benchmark.py to find your sweet spot
MAX_CONCURRENT_GPU_OPS = 2

# Worker threads for inference (each holds the GIL briefly; GPU runs async)
THREAD_WORKERS = 8

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("tts-server")

# ── Globals ────────────────────────────────────────────────────────────────────

model = None
gpu_semaphore: asyncio.Semaphore = None
executor: ThreadPoolExecutor = None


# ── Lifespan ───────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, gpu_semaphore, executor

    log.info(f"Loading OmniVoice on {DEVICE} ({DTYPE})...")
    t0 = time.perf_counter()

    from omnivoice import OmniVoice
    model = OmniVoice.from_pretrained(MODEL_ID, device_map=DEVICE, dtype=DTYPE)
    model.eval()

    log.info("Warming up model (JIT kernel compile)...")
    _warmup()

    log.info(f"Model ready in {time.perf_counter() - t0:.2f}s | {DEVICE} | {DTYPE}")

    gpu_semaphore = asyncio.Semaphore(MAX_CONCURRENT_GPU_OPS)
    executor = ThreadPoolExecutor(max_workers=THREAD_WORKERS)

    yield

    executor.shutdown(wait=True)
    log.info("Server shutdown complete.")


def _warmup():
    """Run a short inference pass to JIT-compile CUDA kernels and fill caches."""
    try:
        with torch.inference_mode():
            model.generate(text="Warm up.", ref_audio=None, ref_text=None)
    except Exception:
        pass  # non-fatal


app = FastAPI(title="OmniVoice TTS", lifespan=lifespan)


# ── Inference helpers ──────────────────────────────────────────────────────────

def _run_inference(text: str, ref_audio_path: Optional[str], ref_text: Optional[str]) -> np.ndarray:
    """Sync inference — runs inside ThreadPoolExecutor."""
    with torch.inference_mode():
        audio = model.generate(text=text, ref_audio=ref_audio_path, ref_text=ref_text)
    return np.array(audio[0]) if isinstance(audio, (list, tuple)) else np.array(audio)


async def _infer(
    text: str,
    ref_audio_path: Optional[str] = None,
    ref_text: Optional[str] = None,
) -> np.ndarray:
    """Async wrapper — acquires GPU semaphore, offloads to thread."""
    async with gpu_semaphore:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(executor, _run_inference, text, ref_audio_path, ref_text)


def _to_wav_bytes(audio: np.ndarray, sr: int = SAMPLE_RATE) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, audio, sr, format="WAV", subtype="PCM_16")
    buf.seek(0)
    return buf.read()


def _split_sentences(text: str) -> list[str]:
    """Split text into sentences for streaming."""
    parts = re.split(r'(?<=[.!?])\s+', text.strip())
    return [p.strip() for p in parts if p.strip()]


# ── HTTP Endpoints ─────────────────────────────────────────────────────────────

@app.post("/tts")
async def tts_oneshot(
    text: str = Form(...),
    ref_text: Optional[str] = Form(None),
    ref_audio: Optional[UploadFile] = File(None),
):
    """
    One-shot TTS — returns a complete WAV file.

    POST multipart/form-data:
      text       — text to synthesize (required)
      ref_audio  — WAV file to clone voice from (optional)
      ref_text   — transcript of ref_audio (optional, improves cloning)

    Response headers:
      X-Latency-Ms, X-RTF, X-Audio-Duration-S
    """
    t0 = time.perf_counter()

    ref_path = None
    if ref_audio:
        suffix = os.path.splitext(ref_audio.filename)[-1] or ".wav"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(await ref_audio.read())
            ref_path = tmp.name

    try:
        audio = await _infer(text, ref_path, ref_text)
        wav_bytes = _to_wav_bytes(audio)
        elapsed = time.perf_counter() - t0
        duration = len(audio) / SAMPLE_RATE
        rtf = elapsed / duration if duration > 0 else 0
        log.info(
            f"[oneshot] chars={len(text)} duration={duration:.2f}s "
            f"latency={elapsed*1000:.0f}ms RTF={rtf:.3f}"
        )
        return StreamingResponse(
            io.BytesIO(wav_bytes),
            media_type="audio/wav",
            headers={
                "X-Latency-Ms": str(int(elapsed * 1000)),
                "X-RTF": f"{rtf:.3f}",
                "X-Audio-Duration-S": f"{duration:.2f}",
            },
        )
    finally:
        if ref_path:
            os.unlink(ref_path)


@app.get("/health")
async def health():
    """Server health + GPU info."""
    info = {"status": "ok", "device": DEVICE, "dtype": str(DTYPE), "max_concurrent": MAX_CONCURRENT_GPU_OPS}
    if torch.cuda.is_available():
        info.update({
            "gpu": torch.cuda.get_device_name(0),
            "vram_used_gb": round(torch.cuda.memory_allocated() / 1e9, 2),
            "vram_total_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2),
        })
    return JSONResponse(info)


@app.get("/metrics")
async def metrics():
    """Live GPU concurrency slot usage."""
    free = gpu_semaphore._value if gpu_semaphore else 0
    return JSONResponse({
        "concurrency_slots_total": MAX_CONCURRENT_GPU_OPS,
        "concurrency_slots_free": free,
        "concurrency_slots_busy": MAX_CONCURRENT_GPU_OPS - free,
    })


# ── WebSocket Streaming Endpoint ───────────────────────────────────────────────

@app.websocket("/ws/tts")
async def tts_stream(websocket: WebSocket):
    """
    Streaming TTS — lower time-to-first-audio by synthesizing sentence by sentence.

    Protocol:
      Client → Server: JSON {"text": "...", "ref_text": "...", "ref_audio_b64": "..."}
      Server → Client: binary WAV chunks (one per sentence), then JSON {"done": true}
    """
    await websocket.accept()
    log.info(f"WS connected: {websocket.client}")

    try:
        while True:
            data = await websocket.receive_json()
            text = data.get("text", "").strip()
            ref_text = data.get("ref_text")
            ref_audio_b64 = data.get("ref_audio_b64")

            if not text:
                await websocket.send_json({"error": "empty text"})
                continue

            ref_path = None
            if ref_audio_b64:
                raw = base64.b64decode(ref_audio_b64)
                with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
                    tmp.write(raw)
                    ref_path = tmp.name

            t_start = time.perf_counter()
            sentences = _split_sentences(text)

            try:
                # Kick off all sentence inferences concurrently (semaphore throttles GPU)
                tasks = [asyncio.create_task(_infer(s, ref_path, ref_text)) for s in sentences]

                # Stream chunks as each sentence finishes, in order
                for i, task in enumerate(tasks):
                    audio = await task
                    await websocket.send_bytes(_to_wav_bytes(audio))
                    log.info(f"[ws] chunk {i+1}/{len(sentences)} at {(time.perf_counter()-t_start)*1000:.0f}ms")

                total_ms = int((time.perf_counter() - t_start) * 1000)
                await websocket.send_json({"done": True, "latency_ms": total_ms, "sentences": len(sentences)})

            finally:
                if ref_path:
                    os.unlink(ref_path)

    except WebSocketDisconnect:
        log.info(f"WS disconnected: {websocket.client}")
    except Exception as e:
        log.error(f"WS error: {e}", exc_info=True)
        try:
            await websocket.send_json({"error": str(e)})
        except Exception:
            pass


# ── Entry ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    loop = "uvloop" if sys.platform != "win32" else "asyncio"
    uvicorn.run(
        "server:app",
        host="0.0.0.0",
        port=8000,
        workers=1,   # single worker — model is loaded once per process
        loop=loop,
        log_level="info",
        access_log=True,
    )
