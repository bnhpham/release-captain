"""Unit tests: the real model is replaced by a fake answer, so no 1 GB download is needed."""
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
def test_model_unreachable(use_model):
    def handler(request):
        raise httpx.ConnectError("down")
    use_model(httpx.MockTransport(handler))
    assert client.post("/process", json={"text": "hello"}).status_code == 503


# Test that empty input text is rejected
def test_empty_text_rejected():
    assert client.post("/process", json={"text": ""}).status_code == 422
