"""
Fixed-rate load test. Runs inside the cluster and calls the API Service.
"""
import asyncio
import os
import statistics
import time
from collections import Counter

import httpx

URL = os.getenv("URL", "http://docuscale/process")
RPS = float(os.getenv("RPS", "0.2"))                                    # requests per second we send
DURATION = int(os.getenv("DURATION", "300"))                            # seconds we keep sending
DOC = {"text": "Invoice 123. Total: EUR 50. Payment due in 14 days."}   # always the same document
results = []                                                            # (status, latency in seconds)


async def one(client):
    start = time.time()
    try:
        status = (await client.post(URL, json=DOC)).status_code
    except httpx.HTTPError as e:
        status = type(e).__name__               # e.g. ReadTimeout
    results.append((status, time.time() - start))


async def main():
    print(f"start={time.strftime('%H:%M:%S')} rps={RPS} duration={DURATION}s", flush=True)
    
    t0 = time.time()
    async with httpx.AsyncClient(timeout=90, limits=httpx.Limits(max_connections=1000)) as client:
        tasks = []
        
        while time.time() - t0 < DURATION:
            tasks.append(asyncio.create_task(one(client)))
            await asyncio.sleep(1 / RPS)
        
        await asyncio.gather(*tasks)
    
    total = time.time() - t0
    ok = sorted(lat for s, lat in results if s == 200)
    
    print(f"end={time.strftime('%H:%M:%S')}")
    print("status counts:", dict(Counter(s for s, _ in results)))
    print(f"successful req/s: {len(ok) / total:.3f}")
    print(f"error rate: {1 - len(ok) / len(results):.1%}")
    
    if len(ok) >= 2:
        print(f"p50 latency: {statistics.median(ok):.1f}s   p95 latency: {statistics.quantiles(ok, n=20)[18]:.1f}s")


asyncio.run(main())