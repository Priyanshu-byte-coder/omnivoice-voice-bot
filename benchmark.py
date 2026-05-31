"""
OmniVoice TTS Concurrency Benchmark
Finds the maximum concurrency the server can handle before latency degrades.

Usage:
    python benchmark.py --url http://localhost:8000 --max-workers 32
"""

import argparse
import asyncio
import time
import statistics
import json
from pathlib import Path

import aiohttp

TEST_TEXTS = [
    "Hello, this is a concurrency test of the TTS server.",
    "The quick brown fox jumps over the lazy dog.",
    "Artificial intelligence is transforming the world rapidly.",
    "This benchmark measures real-time factor and latency under load.",
    "Voice synthesis at scale requires careful resource management.",
]


async def single_request(session: aiohttp.ClientSession, url: str, text: str, worker_id: int) -> dict:
    t0 = time.perf_counter()
    data = aiohttp.FormData()
    data.add_field("text", text)

    try:
        async with session.post(f"{url}/tts", data=data) as resp:
            if resp.status != 200:
                body = await resp.text()
                return {"worker": worker_id, "error": f"HTTP {resp.status}: {body}", "latency_ms": None}
            content = await resp.read()
            latency_ms = (time.perf_counter() - t0) * 1000
            latency_header = resp.headers.get("X-Latency-Ms", "?")
            rtf = resp.headers.get("X-RTF", "?")
            return {
                "worker": worker_id,
                "latency_ms": latency_ms,
                "server_latency_ms": latency_header,
                "rtf": rtf,
                "bytes": len(content),
                "error": None,
            }
    except Exception as e:
        return {"worker": worker_id, "error": str(e), "latency_ms": None}


async def run_concurrency_level(url: str, n: int, timeout: int = 60) -> dict:
    """Fire n concurrent requests, return stats."""
    connector = aiohttp.TCPConnector(limit=n + 4)
    timeout_cfg = aiohttp.ClientTimeout(total=timeout)

    async with aiohttp.ClientSession(connector=connector, timeout=timeout_cfg) as session:
        t_wall = time.perf_counter()
        tasks = [
            asyncio.create_task(
                single_request(session, url, TEST_TEXTS[i % len(TEST_TEXTS)], i)
            )
            for i in range(n)
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        wall_ms = (time.perf_counter() - t_wall) * 1000

    latencies = [r["latency_ms"] for r in results if isinstance(r, dict) and r["latency_ms"] is not None]
    errors = [r for r in results if isinstance(r, dict) and r.get("error")]

    if not latencies:
        return {"n": n, "wall_ms": wall_ms, "success": 0, "errors": len(errors), "p50": None, "p95": None, "p99": None}

    latencies.sort()
    p = lambda pct: latencies[int(len(latencies) * pct / 100)]

    return {
        "n": n,
        "wall_ms": round(wall_ms, 1),
        "success": len(latencies),
        "errors": len(errors),
        "mean_ms": round(statistics.mean(latencies), 1),
        "p50_ms": round(p(50), 1),
        "p95_ms": round(p(95), 1),
        "p99_ms": round(p(99), 1),
        "min_ms": round(min(latencies), 1),
        "max_ms": round(max(latencies), 1),
    }


async def check_health(url: str) -> dict:
    async with aiohttp.ClientSession() as session:
        async with session.get(f"{url}/health") as resp:
            return await resp.json()


async def main(url: str, max_workers: int, step: int):
    print(f"\n{'='*60}")
    print(f"OmniVoice TTS Concurrency Benchmark")
    print(f"Target: {url}")
    print(f"{'='*60}\n")

    # Health check
    try:
        health = await check_health(url)
        print(f"Server health: {json.dumps(health, indent=2)}\n")
    except Exception as e:
        print(f"[WARN] Health check failed: {e}. Continuing anyway.\n")

    levels = list(range(1, max_workers + 1, step))
    if levels[-1] != max_workers:
        levels.append(max_workers)

    results = []
    print(f"{'N':>4}  {'Success':>8}  {'Errors':>7}  {'Mean':>8}  {'P50':>8}  {'P95':>8}  {'P99':>8}  {'Wall':>8}")
    print("-" * 70)

    for n in levels:
        r = await run_concurrency_level(url, n)
        results.append(r)
        if r["p50_ms"] is not None:
            print(
                f"{r['n']:>4}  {r['success']:>8}  {r['errors']:>7}  "
                f"{r['mean_ms']:>7.0f}ms  {r['p50_ms']:>7.0f}ms  "
                f"{r['p95_ms']:>7.0f}ms  {r['p99_ms']:>7.0f}ms  "
                f"{r['wall_ms']:>7.0f}ms"
            )
        else:
            print(f"{r['n']:>4}  {'FAILED':>8}  {r['errors']:>7}")

        # Brief pause between levels to let GPU cool
        await asyncio.sleep(1)

    # Find sweet spot: last level before p95 > 2x baseline p95
    if len(results) >= 2 and results[0]["p95_ms"]:
        baseline_p95 = results[0]["p95_ms"]
        sweet_spot = results[0]["n"]
        for r in results:
            if r["p95_ms"] and r["p95_ms"] < 2 * baseline_p95 and r["errors"] == 0:
                sweet_spot = r["n"]

        print(f"\n{'='*60}")
        print(f"RECOMMENDATION:")
        print(f"  MAX_CONCURRENT_GPU_OPS = {sweet_spot}")
        print(f"  (P95 latency stays within 2x of single-request baseline)")
        print(f"  Baseline P95: {baseline_p95:.0f}ms")
        print(f"{'='*60}\n")
    else:
        print("\nNot enough data for recommendation.\n")

    # Save results
    out = Path("benchmark_results.json")
    out.write_text(json.dumps(results, indent=2))
    print(f"Full results saved to {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8000", help="Server URL")
    parser.add_argument("--max-workers", type=int, default=32, help="Max concurrency to test")
    parser.add_argument("--step", type=int, default=2, help="Step size for concurrency levels")
    args = parser.parse_args()
    asyncio.run(main(args.url, args.max_workers, args.step))
