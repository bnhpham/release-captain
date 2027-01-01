"""
Iterative multi-hop RAG: search -> think -> search again -> answer
"""
import asyncio
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

from fastapi import HTTPException


def load(name):
    return (Path(__file__).parent / "prompts" / f"{name}.txt").read_text(encoding="utf-8")


CONFIG = {
    "llm": os.getenv("LLM_MODEL", "unknown"),
    "embed_model": os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
    "collection": os.getenv("COLLECTION", "hotpot_minilm_v1"),
    "top_k": int(os.getenv("TOP_K", "2")),
    "max_hops": int(os.getenv("MAX_HOPS", "2")),
    "planner_prompt": os.getenv("PLANNER_PROMPT", "planner_v1"),
    "answer_prompt": os.getenv("ANSWER_PROMPT", "answer_v1"),
    "max_tokens": 200,                      # enough for the JSON answer (full sentence + short answer)
}
PLANNER, ANSWER = load(CONFIG["planner_prompt"]), load(CONFIG["answer_prompt"])
ANSWER_IS_JSON = '"sentence"' in ANSWER     # answer_v3 replies with JSON, v1 and v2 with plain text
CONFIG["prompt_hash"] = hashlib.sha256((PLANNER + ANSWER).encode()).hexdigest()[:12]


@lru_cache
def clients():                              # created on first use, so tests and /health need no Qdrant
    from fastembed import TextEmbedding
    from qdrant_client import QdrantClient
    
    url = os.getenv("QDRANT_URL", "http://127.0.0.1:6333")
    
    return TextEmbedding(CONFIG["embed_model"]), QdrantClient(url=url, timeout=10)


def retrieve(query, question_id, exclude):
    """Search this question's paragraphs, skipping the IDs in exclude (found in earlier hops)."""
    from qdrant_client.models import FieldCondition, Filter, MatchAny, MatchValue
    
    embedder, db = clients()
    vector = next(iter(embedder.embed([query]))).tolist()
    only_new = Filter(must=[FieldCondition(key="question_id", match=MatchValue(value=question_id))],
                      must_not=[FieldCondition(key="pid", match=MatchAny(any=exclude))] if exclude else None)
    
    hits = db.query_points(CONFIG["collection"],
                           query=vector,
                           query_filter=only_new,
                           limit=CONFIG["top_k"]).points
    
    return [{"id": h.payload["pid"],
             "title": h.payload["title"],
             "text": h.payload["text"],
             "score": h.score} for h in hits]


def parse_plan(raw):
    """Return the next query, or None for 'stop' (also when the LLM output is broken)."""
    try:
        plan = json.loads(raw)
        return None if plan.get("stop") else (str(plan.get("query") or "").strip() or None)
    except (json.JSONDecodeError, AttributeError):
        return None


def parse_answer(raw):
    """Return (short answer, full sentence). Plain-text prompts use the same text for both."""
    if not ANSWER_IS_JSON:
        answer = sentence = raw
    else:
        try:
            reply = json.loads(raw)
            answer, sentence = (str(reply.get(k) or "").strip() for k in ("answer", "sentence"))
        except (json.JSONDecodeError, AttributeError):
            raise HTTPException(502, f"Model returned invalid output: {raw}")
   
    if not answer or not sentence:
        raise HTTPException(502, "Model returned an empty answer")
    
    return answer, sentence


async def run(question, question_id, ask_llm):
    evidence, hops, query, asked, reason = [], [], question, {question.lower()}, "hop_limit"

    for hop in range(CONFIG["max_hops"]):
        
        seen = {e["id"] for e in evidence}
        
        try:
            hits = await asyncio.to_thread(retrieve, query, question_id, sorted(seen))
        except Exception as e: # noqa: BLE001 - convert unexpected retrieval errors to 503
            raise HTTPException(503, f"Retrieval failed: {e!r}")
        
        new = [h for h in hits if h["id"] not in seen]
        evidence += new
        
        hops.append({"query": query, "retrieved": [h["id"] for h in hits]})
        
        if not evidence:
            raise HTTPException(404, "No documents for this question_id")
        if not new:
            reason = "no_new_evidence"
            break
        if hop + 1 == CONFIG["max_hops"]:
            break
        
        text = "\n".join(f"{e['title']}: {e['text']}" for e in evidence)
        query = parse_plan(await ask_llm(PLANNER, f"Question: {question}\nEvidence:\n{text}", True))
        
        if query is None or query.lower() in asked:
            reason = "enough_evidence_or_invalid" if query is None else "repeated_query"
            break
        
        asked.add(query.lower())

    text = "\n".join(f"{e['title']}: {e['text']}" for e in evidence)
    raw = await ask_llm(ANSWER, f"Evidence:\n{text}\n\nQuestion: {question}", ANSWER_IS_JSON)
    answer, sentence = parse_answer(raw)
    
    return {"answer": answer,
            "sentence": sentence,
            "sources": evidence,
            "hops": hops,
            "stop_reason": reason}