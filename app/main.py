"""
Web API for this project
"""

import asyncio
import contextvars
import hashlib
import json
import os
import random
import time
import uuid
from pathlib import Path
from typing import Literal

import httpx
from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
    )
from pydantic import BaseModel, Field, ValidationError

from app import rag

LLM_URL = os.getenv("LLM_URL", "http://127.0.0.1:8081")
MAX_IN_FLIGHT = int(os.getenv("MAX_IN_FLIGHT", "6"))   # max requests this Pod works on at once
DEADLINE = float(os.getenv("DEADLINE_SECONDS", "60"))  # total time per request, retries included
MAX_ATTEMPTS = 3
BACKOFF_BASE = 0.5                                      # seconds; tests set it to 0
in_flight = 0
PROMPT = (Path(__file__).parent / "prompts" / "process_v1.txt").read_text()
PROMPT_HASH = hashlib.sha256(PROMPT.encode()).hexdigest()[:12]

app = FastAPI(title="DocuScale")


# ===================================================
# Pydantic Schemas
# ===================================================

class ProcessRequest(BaseModel):
    text: str = Field(min_length=1, max_length=4000)


class ProcessResult(BaseModel):
    category: Literal["invoice", "contract", "email", "report", "other"]
    summary: str


# ===================================================
# Prometheus metrics
# ===================================================

REQUESTS = Counter("docuscale_requests_total", "API requests", ["route", "status_class"])
DURATION = Histogram("docuscale_request_duration_seconds", "API request duration", ["route"],
                     buckets=(0.5, 1, 2, 5, 10, 20, 30, 60))
INFERENCE = Histogram("docuscale_inference_duration_seconds", "Time waiting for the LLM",
                      buckets=(0.5, 1, 2, 5, 10, 20, 30, 60))
RETRIES = Counter("docuscale_llm_retries_total", "Retries towards the LLM")
IN_FLIGHT = Gauge("docuscale_in_flight_requests", "Requests being worked on now")
IN_FLIGHT.set_function(lambda: in_flight)          # reads the existing in_flight variable

ROUTES = {"/process", "/rag/ask", "/health", "/version"}       # fixed list = no cardinality explosion
ERROR_CATEGORY = {429: "shed", 502: "invalid_output", 503: "model_unavailable", 504: "timeout"}
ctx = contextvars.ContextVar("ctx")                # per-request notebook (holds the retry count)


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.middleware("http")
async def observe(request: Request, call_next):
    """Runs around EVERY request: measures it and writes one JSON log line."""
    if request.url.path == "/metrics":
        return await call_next(request)
    
    rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
    info = {"retries": 0}
    ctx.set(info)
    route = request.url.path if request.url.path in ROUTES else "other"
    start, status = time.monotonic(), 500
    
    try:
        response = await call_next(request)
        status = response.status_code
        response.headers["x-request-id"] = rid
        return response
    finally:
        took = time.monotonic() - start
        REQUESTS.labels(route, f"{status // 100}xx").inc()
        DURATION.labels(route).observe(took)
        
        if route in ("/process", "/rag/ask"):   # don't log health probes (noise)
            print(json.dumps({
                "request_id": rid,
                "status": status,
                "duration_s": round(took, 3),
                "retries": info["retries"],
                "error": ERROR_CATEGORY.get(status, "internal" if status >= 500 else None),
                "app_version": os.getenv("APP_VERSION", "dev"),
                "prompt_hash": PROMPT_HASH,
            }), flush=True)


# ===================================================
# HTTP requests
# ===================================================

@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/version")
def version():
    return {"app": os.getenv("APP_VERSION", "dev"),
            "prompt": "process_v1",
            "prompt_hash": PROMPT_HASH,
            "rag": rag.CONFIG}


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
        
        RETRIES.inc()
        ctx.get({"retries": 0})["retries"] += 1
        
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
            with INFERENCE.time():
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


# ===================================================
# RAG
# ===================================================

class RagRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    question_id: str = Field(min_length=1, max_length=64)


class Source(BaseModel):
    id: str
    title: str
    text: str
    score: float


class Hop(BaseModel):
    query: str
    retrieved: list[str]


class RagAnswer(BaseModel):
    answer: str
    sentence: str                                  # full-sentence version of the answer
    sources: list[Source]
    hops: list[Hop]
    stop_reason: str


async def ask_llm(system: str, user: str, as_json: bool) -> str:
    body = {"messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "temperature": 0,
            "max_tokens": rag.CONFIG["max_tokens"]}
    
    if as_json:
        body["response_format"] = {"type": "json_object"}
    
    try:
        with INFERENCE.time():
            r = await call_llm(body) # reuses retries and timeout implemented before
    except httpx.TimeoutException:
        raise HTTPException(504, "Model took too long")
    except httpx.HTTPError as e:
        raise HTTPException(503, f"Model server error: {e!r}")
    
    return r.json()["choices"][0]["message"]["content"].strip()


@app.post("/rag/ask", response_model=RagAnswer)
async def rag_ask(req: RagRequest):
    global in_flight
    
    if in_flight >= MAX_IN_FLIGHT:
        raise HTTPException(429, "Too busy, try again later", headers={"Retry-After": "5"})
    
    in_flight += 1

    try:
        return await rag.run(req.question, req.question_id, ask_llm)
    finally:
        in_flight -= 1