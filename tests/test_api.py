"""
Unit tests: the real model is replaced by a fake answer, so no 1 GB download is needed.
"""
import json

import httpx
import pytest
from fastapi.testclient import TestClient

#import app.main as main # ruff declares this as a style issue
from app import main

client = TestClient(main.app)


def fake_model(answer: str):
    """Make the app's HTTP calls return `answer` as if the LLM had said it."""
    def handler(request):
        return httpx.Response(200, json={"choices": [{"message": {"content": answer}}]})
    return httpx.MockTransport(handler)


@pytest.fixture
def use_model(monkeypatch):
    def _use(transport):
        real_client = httpx.AsyncClient
        monkeypatch.setattr(main.httpx, "AsyncClient", lambda **kw: real_client(transport=transport, **kw))
    return _use


# Test normal model answer
def test_good_answer(use_model):
    use_model(fake_model('{"category": "invoice", "summary": "Invoice over EUR 50."}'))
    r = client.post("/process", json={"text": "Invoice 123. Total: EUR 50."})
    assert r.status_code == 200
    assert r.json()["category"] == "invoice"


# Test an invalid model answer (does not match the output format)
def test_model_returns_garbage(use_model):
    use_model(fake_model("Sorry, I cannot do that."))
    assert client.post("/process", json={"text": "hello"}).status_code == 502


# Test what happens if model is unreachable
def test_model_unreachable(use_model, monkeypatch):
    monkeypatch.setattr(main, "BACKOFF_BASE", 0)
    def handler(request):
        raise httpx.ConnectError("down")
    use_model(httpx.MockTransport(handler))
    assert client.post("/process", json={"text": "hello"}).status_code == 503


# Test that empty input text is rejected
def test_empty_text_rejected():
    assert client.post("/process", json={"text": ""}).status_code == 422


# Connection errors are retried, then the request succeeds
def test_retries_connection_errors(use_model, monkeypatch):
    monkeypatch.setattr(main, "BACKOFF_BASE", 0)
    
    calls = []
    def handler(request):
        calls.append(1)
        if len(calls) < 3:
            raise httpx.ConnectError("down")
        
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"category": "email", "summary": "Hi."}'}}]})
    
    use_model(httpx.MockTransport(handler))
    
    assert client.post("/process", json={"text": "hello"}).status_code == 200
    assert len(calls) == 3


# A slow model is NOT retried (it would double the work)
def test_no_retry_on_read_timeout(use_model):
    
    calls = []
    def handler(request):
        calls.append(1)
        raise httpx.ReadTimeout("slow")
    use_model(httpx.MockTransport(handler))

    assert client.post("/process", json={"text": "hello"}).status_code == 504
    assert len(calls) == 1


# When full, the API answers 429 immediately
def test_sheds_load_when_full(monkeypatch):
    monkeypatch.setattr(main, "in_flight", main.MAX_IN_FLIGHT)
    r = client.post("/process", json={"text": "hello"})
    assert r.status_code == 429 and "retry-after" in r.headers


# Test model on eval dataset
def test_eval_dataset_is_valid():

    allowed = {"invoice", "contract", "email", "report", "other"}

    with open("eval/dataset.jsonl", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]

    assert 10 <= len(rows) <= 20
    assert all(r["category"] in allowed and r["fact"] for r in rows)


# Test Promtheus metrics endpoint
def test_metrics_endpoint():
    client.get("/health")
    r = client.get("/metrics")
    assert r.status_code == 200 and "docuscale_requests_total" in r.text
