"""
Tests the endpoint POST /rag/ask and the retrieval metrics.
The LLM and the search are replaced by fakes that return prepared replies.
So the tests are fast, always give the same result and need neither a model nor Qdrant.

Usage: python -m pytest -q tests/test_rag.py
"""
import pytest
from fastapi.testclient import TestClient

from app import main, rag
from eval.metrics import retrieval_scores

# Calls the API directly in Python, without starting a server
client = TestClient(main.app)
BODY = {"question": "Where was the director born?", "question_id": "q1"}


# Create a fake search result, e.g. doc(1) has the ID "q1:1"
def doc(i):
    return {"id": f"q1:{i}", "title": f"T{i}", "text": "text", "score": 0.5}


# Fixture: a test calls fake(searches, llm) with the replies it wants
# Each search or LLM call then gets the next reply from its list
@pytest.fixture
def fake(monkeypatch):
    def _fake(searches, llm):
        searches, llm = iter(searches), iter(llm)

        async def ask(*args):
            return next(llm)
        
        # Replace the real functions. monkeypatch restores them after each test
        monkeypatch.setattr(rag, "retrieve", lambda q, qid, exclude: next(searches))
        monkeypatch.setattr(main, "ask_llm", ask)
    
    return _fake


# The LLM asks for a second search. A paragraph found twice (doc 2) must be listed only once
def test_two_hops_and_no_duplicates(fake):
    
    # 1st LLM reply = the plan (search again for "Jane Doe"), 2nd LLM reply = the final answer
    fake([[doc(1), doc(2)], [doc(2), doc(3)]], ['{"stop": false, "query": "Jane Doe"}', "Paris"])
    r = client.post("/rag/ask", json=BODY).json()
    
    assert r["answer"] == "Paris" and r["stop_reason"] == "hop_limit"
    assert [s["id"] for s in r["sources"]] == ["q1:1", "q1:2", "q1:3"]
    assert r["hops"][1]["query"] == "Jane Doe"


# Only one search must run if the LLM says stop, returns broken output (no JSON or the wrong type),
# or repeats the original question (upper/lower case is ignored)
@pytest.mark.parametrize("plan", ['{"stop": true}', "garbage", "[]", '{"stop": false, "query": "WHERE was the director born?"}'])
def test_stops_after_one_hop(fake, plan):
    
    fake([[doc(1)]], [plan, "Paris"])
    assert len(client.post("/rag/ask", json=BODY).json()["hops"]) == 1


# Stop if the second search finds only paragraphs we already have
def test_stops_without_new_evidence(fake):
    fake([[doc(1)], [doc(1)]], ['{"stop": false, "query": "x"}', "Paris"])
    assert client.post("/rag/ask", json=BODY).json()["stop_reason"] == "no_new_evidence"


# The second search must be told which paragraphs were already found, so it can skip them
def test_second_hop_skips_seen_paragraphs(monkeypatch):
    excluded, llm = [], iter(['{"stop": false, "query": "Jane Doe"}', "Paris"])

    # This fake search writes down the exclude list of every call and always returns a new paragraph
    def search(query, question_id, exclude):
        excluded.append(exclude)
        return [doc(len(excluded))]

    async def ask(*args):
        return next(llm)

    monkeypatch.setattr(rag, "retrieve", search)
    monkeypatch.setattr(main, "ask_llm", ask)
    
    assert client.post("/rag/ask", json=BODY).status_code == 200
    # 1st search: nothing to skip. 2nd search: skip the paragraph from the 1st search
    assert excluded == [[], ["q1:1"]]


# With a plain-text prompt, the same text is used as short answer and as full sentence
def test_plain_answer_is_also_the_sentence(fake):
    
    fake([[doc(1)]], ['{"stop": true}', "Paris"])
    r = client.post("/rag/ask", json=BODY).json()
    
    assert r["answer"] == r["sentence"] == "Paris"


# With a JSON prompt (answer_v3), the LLM returns the short answer and the full sentence separately
def test_json_answer(fake, monkeypatch):

    monkeypatch.setattr(rag, "ANSWER_IS_JSON", True)
    fake([[doc(1)]], ['{"stop": true}', '{"sentence": "She was born in Paris.", "answer": "Paris"}'])
    r = client.post("/rag/ask", json=BODY).json()
    
    assert r["answer"] == "Paris" and r["sentence"] == "She was born in Paris."


# Broken LLM answers: cut off, wrong type, empty sentence, missing answer
# The API must return 502 (the model gave an invalid reply)
@pytest.mark.parametrize("raw", ['{"sentence": "She was bo', "[]", '{"sentence": "", "answer": "Paris"}', '{"sentence": "x"}'])
def test_invalid_json_answer(fake, monkeypatch, raw):
    
    monkeypatch.setattr(rag, "ANSWER_IS_JSON", True)
    fake([[doc(1)]], ['{"stop": true}', raw])
    
    assert client.post("/rag/ask", json=BODY).status_code == 502


# If the search crashes (e.g. Qdrant is down), the API must return 503 (service unavailable)
def test_retrieval_failure(monkeypatch):
    
    def broken(*args):
        raise ConnectionError("down")
    
    monkeypatch.setattr(rag, "retrieve", broken)
    assert client.post("/rag/ask", json=BODY).status_code == 503


def test_bad_requests(fake):
    # 422 = invalid request, here question_id is missing
    assert client.post("/rag/ask", json={"question": "x"}).status_code == 422

    # 404 = the search found no paragraphs for this question_id
    fake([[]], [])
    assert client.post("/rag/ask", json=BODY).status_code == 404


def test_metrics():
    # Perfect ranking: all needed paragraphs are at the top
    assert retrieval_scores(["a", "b"], ["a", "b"])["ndcg_at_2"] == 1
    
    # No needed paragraph was found
    assert retrieval_scores(["x"], ["a"])["mrr"] == 0
    
    # Duplicates are removed first, so "b" counts as rank 2
    assert retrieval_scores(["a", "a", "b"], ["a", "b"])["recall_at_2"] == 1