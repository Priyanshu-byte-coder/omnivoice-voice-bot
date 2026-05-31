"""
Custom Pipecat 1.3.0 TTS service wrapping the OmniVoice HTTP server.
"""

import io
from collections.abc import AsyncGenerator

import aiohttp
import numpy as np
import soundfile as sf
import soxr
from loguru import logger

from pipecat.frames.frames import (
    ErrorFrame,
    Frame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
)
from pipecat.services.tts_service import TTSService


class OmniVoiceTTSService(TTSService):
    def __init__(
        self,
        *,
        base_url: str = "http://localhost:8000",
        ref_audio_path: str | None = None,
        ref_text: str | None = None,
        **kwargs,
    ):
        super().__init__(sample_rate=16000, **kwargs)
        self._base_url = base_url.rstrip("/")
        self._ref_audio_path = ref_audio_path
        self._ref_text = ref_text

    def can_generate_metrics(self) -> bool:
        return True

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame | None, None]:
        logger.debug(f"OmniVoice TTS: {text!r}")

        await self.start_ttfb_metrics()
        yield TTSStartedFrame()

        try:
            data = aiohttp.FormData()
            data.add_field("text", text)

            if self._ref_audio_path:
                with open(self._ref_audio_path, "rb") as f:
                    data.add_field("ref_audio", f.read(), filename="ref.wav", content_type="audio/wav")
            if self._ref_text:
                data.add_field("ref_text", self._ref_text)

            async with aiohttp.ClientSession() as session:
                async with session.post(
                    f"{self._base_url}/tts",
                    data=data,
                    timeout=aiohttp.ClientTimeout(total=30),
                ) as resp:
                    if resp.status != 200:
                        err = await resp.text()
                        logger.error(f"OmniVoice {resp.status}: {err}")
                        yield ErrorFrame(f"OmniVoice HTTP {resp.status}")
                        return

                    await self.stop_ttfb_metrics()
                    raw = await resp.read()

            # Decode WAV → float32
            arr, sr = sf.read(io.BytesIO(raw), dtype="float32")

            # Mono
            if arr.ndim > 1:
                arr = arr.mean(axis=1)

            # Resample 24kHz → 16kHz (Pipecat standard)
            if sr != 16000:
                arr = soxr.resample(arr, sr, 16000)
                sr = 16000

            # Convert to int16 PCM
            pcm = (arr * 32767).clip(-32768, 32767).astype(np.int16).tobytes()

            # Yield 20ms chunks
            chunk_size = int(sr * 0.02) * 2  # 320 samples × 2 bytes
            for i in range(0, len(pcm), chunk_size):
                chunk = pcm[i: i + chunk_size]
                if chunk:
                    yield TTSAudioRawFrame(audio=chunk, sample_rate=sr, num_channels=1)

        except Exception as e:
            logger.error(f"OmniVoice TTS error: {e}")
            yield ErrorFrame(str(e))
        finally:
            await self.stop_processing_metrics()
            yield TTSStoppedFrame()
