"""
Web API for this project
"""

import hashlib
import json
import os
from pathlib import Path
from typing import Literal

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, ValidationError

LLM_URL = os.getenv("LLM_URL", "http://127.0.0.1:8081")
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


# Take text, add the instructions from the prompt file, ask the model, and check the answer has a category
# from an allowed list plus a summary.
@app.post("/process", response_model=ProcessResult)
async def process(req: ProcessRequest):
    body = {
        "messages": [{"role": "system", "content": PROMPT}, {"role": "user", "content": req.text}],
        "temperature": 0.1,
        "max_tokens": 100,
        "response_format": {"type": "json_object"},
    }
    try:
        async with httpx.AsyncClient(timeout=60) as client:
            r = await client.post(f"{LLM_URL}/v1/chat/completions", json=body)
            r.raise_for_status()
    # If model is unreachable
    except httpx.HTTPError as e:
        raise HTTPException(503, f"Model server error: {e!r}")

    answer = r.json()["choices"][0]["message"]["content"]
    try:
        return ProcessResult(**json.loads(answer))
    # If model output is invalid
    except (json.JSONDecodeError, TypeError, ValidationError):
        raise HTTPException(502, f"Model returned invalid output: {answer}")
