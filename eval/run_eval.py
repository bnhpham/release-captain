"""
Usage: python eval/run_eval.py <api-url> <release-tag>, e.g. http://localhost:8080 abc1234
"""
import json
import sys
import urllib.request
from pathlib import Path

# Pass/fail thresholds, decided BEFORE the first run (same numbers as RUBRIC.md).
# 0.90 means "at least 90 % of the documents must pass this check".
MIN_VALID, MIN_ACCURACY, MIN_FACTS = 0.90, 0.70, 0.60

# Read the two command-line arguments: where the API runs and which release we are testing.
url, tag = sys.argv[1], sys.argv[2]

# Load the test documents: one JSON object per line, empty lines are skipped.
cases = [json.loads(l) for l in Path("eval/dataset.jsonl").read_text().splitlines() if l.strip()]
rows = []

# Send every document to the real API, one at a time, so we never hit the 429 "too busy" limit.
for c in cases:
    # Build a POST request to /process with the document text as JSON body.
    req = urllib.request.Request(f"{url}/process", json.dumps({"text": c["text"]}).encode(),
                                 {"Content-Type": "application/json"})

    # Send it and read the answer (wait max. 120 s, the model can be slow).
    # A 200 answer means the API already checked the schema (category + summary) -> valid.
    # Any error (502 = bad model output, 503/504 = model problem, timeout) -> not valid.
    try:
        out, valid = json.load(urllib.request.urlopen(req, timeout=120)), True
    except Exception as e:
        out, valid = {"error": str(e)}, False

    # Grade this one document and remember the result:
    # - category_ok: did the model pick the expected category?
    # - fact_ok:     does the summary mention the key fact? (simple text search, case ignored)
    rows.append({"id": c["id"], "valid": valid, "expected": c["category"], "got": out,
                 "category_ok": out.get("category") == c["category"],
                 "fact_ok": c["fact"].lower() in out.get("summary", "").lower()})

# Turn the per-document results into shares between 0 and 1.
# True counts as 1 and False as 0, so sum() counts how many passed.
scores = {k: sum(r[k] for r in rows) / len(rows) for k in ("valid", "category_ok", "fact_ok")}

# The release passes only if ALL three scores reach their threshold.
passed = (scores["valid"] >= MIN_VALID and scores["category_ok"] >= MIN_ACCURACY
          and scores["fact_ok"] >= MIN_FACTS)

# Build the report. It also asks /version which app version and prompt hash really answered,
# so every result is linked to the exact release (model lineage).
report = {"release": tag, "version": json.load(urllib.request.urlopen(f"{url}/version")),
          "n": len(rows), "scores": scores, "passed": passed, "rows": rows}

# Save the report as evidence in results/eval-<tag>.json (folder is created if missing).
Path("results").mkdir(exist_ok=True)
Path(f"results/eval-{tag}.json").write_text(json.dumps(report, indent=2))

# Print a short summary for the GitHub Actions log.
print(json.dumps(scores), "PASS" if passed else "FAIL")

# Exit code 0 = pass, 1 = fail. release.sh sees the 1 and starts the rollback.
sys.exit(0 if passed else 1)
