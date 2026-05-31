"""
Pipecat 1.3.0 voice bot — free stack.

Pipeline:
  Browser mic → WebSocket → VAD → faster-whisper STT → Groq LLM → OmniVoice TTS → speaker

Free:
  - Groq: console.groq.com (free tier)
  - Everything else: local

Env vars (in .env):
  GROQ_API_KEY
  OMNIVOICE_URL  (default: http://localhost:8000)
"""

import asyncio
import os
import sys

from dotenv import load_dotenv
load_dotenv()

from loguru import logger
from raw_audio_serializer import RawAudioSerializer
from omnivoice_service import OmniVoiceTTSService

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.frames.frames import InterruptionFrame
from pipecat.observers.loggers.transcription_log_observer import TranscriptionLogObserver
from pipecat.processors.audio.vad_processor import VADProcessor
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.worker import PipelineWorker, PipelineParams
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMUserAggregator, LLMAssistantAggregator
from pipecat.services.groq.llm import GroqLLMService
from pipecat.services.whisper.stt import WhisperSTTService
from pipecat.transports.websocket.server import WebsocketServerParams, WebsocketServerTransport

logger.remove()
logger.add(sys.stderr, level="DEBUG")


async def main():
    groq_key       = os.environ.get("GROQ_API_KEY")
    omnivoice_url  = os.environ.get("OMNIVOICE_URL", "http://localhost:8000")
    ref_audio_path = os.environ.get("REF_AUDIO_PATH")
    ref_audio_text = os.environ.get("REF_AUDIO_TEXT")

    if not groq_key:
        raise ValueError("Set GROQ_API_KEY in .env — free at console.groq.com")
    if not ref_audio_path:
        logger.warning("REF_AUDIO_PATH not set — voice will be random each response. Set it in .env")

    # ── WebSocket Transport ──────────────────────────────────────────────────
    transport = WebsocketServerTransport(
        params=WebsocketServerParams(
            host="0.0.0.0",
            port=8765,
            audio_out_enabled=True,
            audio_out_sample_rate=16000,
            audio_in_enabled=True,
            audio_in_sample_rate=16000,
            audio_in_passthrough=True,
            add_wav_header=False,
            serializer=RawAudioSerializer(sample_rate=16000, num_channels=1),
        )
    )

    # ── STT: faster-whisper local ────────────────────────────────────────────
    stt = WhisperSTTService(
        model="base.en",
        device="cuda",
        compute_type="float16",
    )

    # ── LLM: Groq free tier ──────────────────────────────────────────────────
    llm = GroqLLMService(
        api_key=groq_key,
        settings=GroqLLMService.Settings(model="llama-3.1-8b-instant"),
    )

    # ── Context ──────────────────────────────────────────────────────────────
    context = LLMContext()
    context.add_message({
        "role": "system",
        "content": (
            "You are a friendly, concise voice assistant. "
            "Keep responses under 2 sentences — this is a real-time voice call."
        ),
    })

    user_aggregator      = LLMUserAggregator(context)
    assistant_aggregator = LLMAssistantAggregator(context)

    # ── TTS: OmniVoice ───────────────────────────────────────────────────────
    tts = OmniVoiceTTSService(
        base_url=omnivoice_url,
        ref_audio_path=ref_audio_path,
        ref_text=ref_audio_text,
    )

    # ── Pipeline ─────────────────────────────────────────────────────────────
    vad = VADProcessor(vad_analyzer=SileroVADAnalyzer())

    pipeline = Pipeline([
        transport.input(),
        vad,
        stt,
        user_aggregator,
        llm,
        tts,
        transport.output(),
        assistant_aggregator,
    ])

    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(
            allow_interruptions=True,
            enable_metrics=True,
        ),
        observers=[TranscriptionLogObserver()],
    )

    @transport.event_handler("on_client_connected")
    async def on_connected(transport, client):
        logger.info("Browser connected")
        # Flush any stale VAD/aggregator state from previous session
        await pipeline.push_frame(InterruptionFrame())

    @transport.event_handler("on_client_disconnected")
    async def on_disconnected(transport, client):
        logger.info("Browser disconnected")

    logger.info(f"Bot ready | OmniVoice: {omnivoice_url}")
    logger.info("Open client.html in browser to start talking")
    runner = PipelineRunner()
    await runner.run(worker)


if __name__ == "__main__":
    asyncio.run(main())
