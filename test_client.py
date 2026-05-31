"""
Quick test client — HTTP oneshot + WebSocket streaming
Usage:
    python test_client.py --url http://localhost:8000 --text "Hello world"
    python test_client.py --url http://localhost:8000 --text "Hello world" --ws
"""

import argparse
import asyncio
import base64
import json
import sys
import time
from pathlib import Path

import aiohttp
import soundfile as sf
import numpy as np


async def test_http(url: str, text: str, ref_audio: str | None, out: str):
    data = aiohttp.FormData()
    data.add_field("text", text)
    if ref_audio:
        with open(ref_audio, "rb") as f:
            data.add_field("ref_audio", f.read(), filename=Path(ref_audio).name, content_type="audio/wav")

    t0 = time.perf_counter()
    async with aiohttp.ClientSession() as session:
        async with session.post(f"{url}/tts", data=data) as resp:
            if resp.status != 200:
                print(f"ERROR {resp.status}: {await resp.text()}")
                return
            content = await resp.read()
            latency_ms = (time.perf_counter() - t0) * 1000
            print(f"HTTP response received in {latency_ms:.0f}ms")
            print(f"  Server latency: {resp.headers.get('X-Latency-Ms', '?')}ms")
            print(f"  RTF: {resp.headers.get('X-RTF', '?')}")
            print(f"  Audio duration: {resp.headers.get('X-Audio-Duration-S', '?')}s")
            print(f"  WAV size: {len(content)/1024:.1f} KB")

    with open(out, "wb") as f:
        f.write(content)
    print(f"Saved: {out}")


async def test_ws(url: str, text: str, ref_audio: str | None, out_prefix: str):
    ws_url = url.replace("http://", "ws://").replace("https://", "wss://") + "/ws/tts"

    ref_b64 = None
    if ref_audio:
        with open(ref_audio, "rb") as f:
            ref_b64 = base64.b64encode(f.read()).decode()

    payload = {"text": text}
    if ref_b64:
        payload["ref_audio_b64"] = ref_b64

    chunks = []
    t_start = time.perf_counter()
    first_chunk_time = None

    async with aiohttp.ClientSession() as session:
        async with session.ws_connect(ws_url) as ws:
            await ws.send_json(payload)
            chunk_idx = 0
            async for msg in ws:
                if msg.type == aiohttp.WSMsgType.BINARY:
                    elapsed = (time.perf_counter() - t_start) * 1000
                    if first_chunk_time is None:
                        first_chunk_time = elapsed
                        print(f"First audio chunk received at {elapsed:.0f}ms (Time-To-First-Audio)")
                    else:
                        print(f"Chunk {chunk_idx+1} received at {elapsed:.0f}ms")
                    chunks.append(msg.data)
                    chunk_idx += 1
                elif msg.type == aiohttp.WSMsgType.TEXT:
                    d = json.loads(msg.data)
                    if d.get("done"):
                        print(f"\nAll {d['sentences']} chunks received in {d['latency_ms']}ms")
                        break
                    elif d.get("error"):
                        print(f"Server error: {d['error']}")
                        break
                elif msg.type in (aiohttp.WSMsgType.ERROR, aiohttp.WSMsgType.CLOSED):
                    break

    # Merge all wav chunks into one file
    if chunks:
        import io
        audios = []
        for chunk in chunks:
            arr, sr = sf.read(io.BytesIO(chunk))
            audios.append(arr)
        combined = np.concatenate(audios)
        out = f"{out_prefix}_combined.wav"
        sf.write(out, combined, sr)
        print(f"Combined audio saved: {out}")


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--text", default="Hello, this is a test of the TTS server.")
    parser.add_argument("--ref-audio", default=None, help="Reference audio file for voice cloning")
    parser.add_argument("--out", default="output.wav")
    parser.add_argument("--ws", action="store_true", help="Use WebSocket streaming mode")
    args = parser.parse_args()

    if args.ws:
        await test_ws(args.url, args.text, args.ref_audio, "ws_output")
    else:
        await test_http(args.url, args.text, args.ref_audio, args.out)


if __name__ == "__main__":
    asyncio.run(main())
