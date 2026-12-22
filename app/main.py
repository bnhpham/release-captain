"""
Web API for this project
"""

import asyncio
import hashlib
import json
import os
import random
import time
from pathlib import Path
from typing import Literal

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, ValidationError

LLM_URL = os.getenv("LLM_URL", "http://127.0.0.1:8081")
MAX_IN_FLIGHT = int(os.getenv("MAX_IN_FLIGHT", "6"))   # max requests this Pod works on at once
DEADLINE = float(os.getenv("DEADLINE_SECONDS", "60"))  # total time per request, retries included
MAX_ATTEMPTS = 3
BACKOFF_BASE = 0.5                                      # seconds; tests set it to 0
in_flight = 0
PROMPT = (Path(__file__).parent / "prompts" / "process_v1.txt").read_text()
PROMPT_HASH = hashlib.sha256(PROMPT.encode()).hexdigest()[:12]

app = FastAPI(title="DocuScale")


class ProcessRequest(BaseModel):
    text: str = Field(min_length=1, max_length=4000)


class ProcessResult(BaseModel):
    category: Literal["invoice", "contract", "email", "report", "other"]
    summary: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/version")
def version():
    return {"app": os.getenv("APP_VERSION", "dev"), "prompt": "process_v1", "prompt_hash": PROMPT_HASH}


async def call_llm(body: dict) -> httpx.Response:
    """Ask the model. Retry only errors where the model surely did no work yet."""
    deadline = time.monotonic() + DEADLINE
    for attempt in range(MAX_ATTEMPTS):
        retry_after = None
        try:
            timeout = httpx.Timeout(deadline - time.monotonic(), connect=2)
            async with httpx.AsyncClient(timeout=timeout) as client:
                r = await client.post(f"{LLM_URL}/v1/chat/completions", json=body)
            if r.status_code != 503:               # 503 = model still loading -> retryable
                r.raise_for_status()
                return r
            retry_after = r.headers.get("Retry-After")
        except (httpx.ConnectError, httpx.ConnectTimeout):
            pass                                   # never reached the model -> safe to retry
        # A ReadTimeout is NOT caught here on purpose: the model may still be working.
        if retry_after and retry_after.isdigit():
            wait = float(retry_after)
        else:
            wait = random.uniform(0, BACKOFF_BASE * 2**attempt)   # exponential backoff + jitter
        if attempt == MAX_ATTEMPTS - 1 or time.monotonic() + wait >= deadline:
            break
        print(f"retry {attempt + 1} in {wait:.1f}s", flush=True)
        await asyncio.sleep(wait)
    raise HTTPException(503, "Model unavailable, try again later", headers={"Retry-After": "5"})


# Take text, add the instructions from the prompt file, ask the model, and check the answer has a category
# from an allowed list plus a summary.
@app.post("/process", response_model=ProcessResult)
async def process(req: ProcessRequest):
    global in_flight
    if in_flight >= MAX_IN_FLIGHT:                 # load shedding: say "no" fast
        raise HTTPException(429, "Too busy, try again later", headers={"Retry-After": "5"})
    in_flight += 1
    try:
        body = {
            "messages": [{"role": "system", "content": PROMPT}, {"role": "user", "content": req.text}],
            "temperature": 0.1,
            "max_tokens": 100,
            "response_format": {"type": "json_object"},
        }
        try:
            r = await call_llm(body)
        # If the model is too slow (not retried: it may still be working)
        except httpx.TimeoutException:
            raise HTTPException(504, "Model took too long")
        # If the model returned an error
        except httpx.HTTPError as e:
            raise HTTPException(503, f"Model server error: {e!r}")

        answer = r.json()["choices"][0]["message"]["content"]
        try:
            return ProcessResult(**json.loads(answer))
        # If model output is invalid
        except (json.JSONDecodeError, TypeError, ValidationError):
            raise HTTPException(502, f"Model returned invalid output: {answer}")
    finally:
        in_flight -= 1
