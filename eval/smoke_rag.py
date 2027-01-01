"""
Smoke test: a quick check after a deploy that the RAG endpoint works at all.
It asks one question and checks that the reply has an answer, evidence and a valid number of searches.
It does not check if the answer is correct (eval/run_rag.py measures the quality).
With --allow-old, a release from before RAG existed is skipped instead of failing.

Usage: python eval/smoke_rag.py <api-url> [--allow-old]
"""
import json, sys, urllib.request
from pathlib import Path

url = sys.argv[1]
# Ask the API for its RAG settings. Releases from before RAG do not have them
rag = json.load(urllib.request.urlopen(url + "/version", timeout=10)).get("rag")

if rag is None:
    # Rollback to a release from before RAG
    if "--allow-old" in sys.argv:
        # print() returns None, and sys.exit(None) means exit code 0 (success)
        sys.exit(print("Old release without RAG, skipped"))
    
    sys.exit("RAG config missing in /version")

# Take the first question of the release split
q = json.loads(Path("eval/hotpot/release.jsonl").read_text(encoding="utf-8").splitlines()[0])

# Send the question to the API. The long timeout is needed because the LLM runs on a CPU
req = urllib.request.Request(url + "/rag/ask",
                             json.dumps({"question": q["question"], "question_id": q["id"]}).encode(),
                             {"Content-Type": "application/json"})

out = json.load(urllib.request.urlopen(req, timeout=240))

# If a check fails, Python exits with code 1 and the pipeline knows that the test failed
assert out["answer"].strip(), "empty answer"
assert out["sources"] and all(s["id"] and s["text"] for s in out["sources"]), "no evidence"

# One hop = one search. There must be at least one, but not more than the configured maximum
assert 1 <= len(out["hops"]) <= rag["max_hops"], "too many hops"

print("RAG smoke test OK:", out["answer"])
