"""
Measures the quality of the RAG system.
It sends all questions of a split to the running API and scores the found paragraphs and the answers.
Some scores are simple formulas, others come from a second LLM that acts as a judge (RAGAS).
The results are saved as JSON, CSV and plot in results/ and logged to MLflow.
With --gate, the script exits with code 1 if the scores are too low, so a pipeline can stop or roll back a release.

Usage: python eval/run_rag.py <api-url> <dev|release|val> <run-name> [--gate]
Needs the environment variables JUDGE_MODEL (name of the judge LLM) and JUDGE_KEY (we use Claude for now).
"""
import asyncio, csv, json, math, os, re, sys, urllib.request
from pathlib import Path

import matplotlib
matplotlib.use("Agg") # Draw plots without a screen (needed on servers)
import matplotlib.pyplot as plt
import mlflow
import nltk
from fastembed import TextEmbedding
from metrics import retrieval_scores
from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu
from nltk.translate.meteor_score import meteor_score
from anthropic import AsyncAnthropic
from ragas.embeddings.base import BaseRagasEmbedding
from ragas.llms import llm_factory
from ragas.metrics.collections import AnswerRelevancy, Faithfulness
from rouge_score.rouge_scorer import RougeScorer

# Same numbers as in RUBRIC.md
# Minimum average scores to pass the quality gate
GATE = {"recall_at_4": 0.60, "answer_relevancy": 0.50, "faithfulness": 0.50}
# The judge must also have scored at least 90 % of the questions
MIN_COVERAGE = 0.9
url, split, name = sys.argv[1:4]
JUDGE = os.environ["JUDGE_MODEL"]
# WordNet is a dictionary of synonyms, used by the METEOR score
nltk.download("wordnet", quiet=True)


# Send a request to the API and return the JSON reply (POST if there is a body, otherwise GET)
def call(path, body=None):
    req = urllib.request.Request(url + path, json.dumps(body).encode() if body else None,
                                 {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=240))


# Split a text into lowercase words without punctuation
def words(text):
    return re.findall(r"\w+", text.lower())


# Ignore missing scores. If there are no scores at all, the result is NaN ("not a number")
def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else math.nan


# Let RAGAS use our small embedding model
class LocalEmbedding(BaseRagasEmbedding):
    model = TextEmbedding("sentence-transformers/all-MiniLM-L6-v2")

    def embed_text(self, text, **kw):
        return next(iter(self.model.embed([text]))).tolist()

    async def aembed_text(self, text, **kw):
        return self.embed_text(text)


# 1. Ask the real API. A failed question stays in the list and scores 0.
# Load the questions with their correct answers and needed paragraphs
cases = [json.loads(x) for x in Path(f"eval/hotpot/{split}.jsonl").read_text(encoding="utf-8").splitlines()]

# ROUGE compares words: single words (1), word pairs (2), longest common word sequence (L)
# The stemmer treats e.g. "played" and "plays" as the same word
rouge = RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
rows = []
for c in cases:
    try:
        out = call("/rag/ask", {"question": c["question"], "question_id": c["id"]})
        error = None
    except Exception as e:
        out, error = {"answer": "", "sentence": "", "sources": [], "hops": []}, str(e)
    
    # Paragraphs found by the first search only
    first = out["hops"][0]["retrieved"] if out["hops"] else []
    row = {"id": c["id"],
           "question": c["question"],
           "reference": c["answer"],
           "answer": out["answer"],
           "sentence": out["sentence"],
           "error": error,
           "hops": out["hops"],
           "contexts": [f"{s['title']}: {s['text']}" for s in out["sources"]]}
    
    # Search scores for all hops together, and for the first hop only (hop1_...)
    # Comparing them shows if the second search helps
    row |= retrieval_scores([s["id"] for s in out["sources"]], c["gold"])
    row |= {f"hop1_{k}": v for k, v in retrieval_scores(first, c["gold"]).items()}
    
    # Compare the answer with the correct answer
    # METEOR is similar to ROUGE, but also accepts synonyms
    row |= {k: s.fmeasure for k, s in rouge.score(c["answer"], out["answer"]).items()}
    row["meteor"] = meteor_score([words(c["answer"])], words(out["answer"]))
    rows.append(row)
    
    print(c["id"], "|", c["answer"], "|", out["answer"], "|", error or "ok")


# 2. RAGAS: Another LLM judges the full-sentence answer (a bare "2006" can't be matched to a question).
# A failed judgment is None, never "good".
async def judge():
    # The judge is a Claude model (for now)
    api = AsyncAnthropic(api_key=os.environ["JUDGE_KEY"],
                         max_retries=6)
    llm = llm_factory(JUDGE,
                      provider="anthropic",
                      client=api,
                      max_tokens=8192,
                      output_config={"effort": "medium"})
    
    # Answer relevancy: Does the answer fit the question?
    # Faithfulness: Is the answer supported by the found paragraphs?
    relevancy = AnswerRelevancy(llm=llm, embeddings=LocalEmbedding())
    faith = Faithfulness(llm=llm)

    # Wait for one score. If it fails, print the error and return None, so one error does not stop the whole run
    async def safe(score):
        try:
            value = float((await score).value)
            return None if math.isnan(value) else value
        except Exception as e:
            print("Judge error:", repr(e)[:200])

    # Go through the questions one by one, but compute both scores of a question at the same time
    for r in rows:
        r["answer_relevancy"], r["faithfulness"] = await asyncio.gather(
            safe(relevancy.ascore(user_input=r["question"],
                                  response=r["sentence"])),
            safe(faith.ascore(user_input=r["question"],
                              response=r["sentence"],
                              retrieved_contexts=r["contexts"])))

asyncio.run(judge())


# 3. Averages
text_fields = ("id", "question", "reference", "answer", "sentence", "error", "hops", "contexts")

# Average every score column over all questions (the text columns are skipped)
scores = {k: mean([r[k] for r in rows]) for k in rows[0] if k not in text_fields}

# BLEU compares words and word pairs (50 % each) over all answers at once
# Smoothing avoids a score of 0 when the short answers share no word pair
scores["corpus_bleu2"] = corpus_bleu([[words(r["reference"])] for r in rows],
                                     [words(r["answer"]) for r in rows],
                                     weights=(0.5, 0.5),
                                     smoothing_function=SmoothingFunction().method1)

# Count how many questions the judge could score
for k in ("answer_relevancy", "faithfulness"):
    scores[f"{k}_valid"] = sum(r[k] is not None for r in rows)

# Passed = all minimum scores are reached AND the judge scored enough questions
# A NaN average also fails, because NaN >= x is always False
passed = all(scores[k] >= v for k, v in GATE.items()) and all(
    scores[f"{k}_valid"] >= MIN_COVERAGE * len(rows) for k in ("answer_relevancy", "faithfulness"))


# 4. Plot
keys = ["recall_at_4", "precision_at_4", "ndcg_at_4", "mrr"]
gen = ["answer_relevancy", "faithfulness", "rouge1", "rouge2", "rougeL", "meteor", "corpus_bleu2"]

# Left: search scores after the first hop and after all hops. Right: answer scores
fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4))
a.bar([i - 0.2 for i in range(4)], [scores[f"hop1_{k}"] for k in keys], 0.4, label="after hop 1")
a.bar([i + 0.2 for i in range(4)], [scores[k] for k in keys], 0.4, label="all hops")
a.set_xticks(range(4), keys)
a.legend()

b.bar(gen, [scores[k] for k in gen])
b.tick_params(axis="x", rotation=30)

for ax in (a, b):
    ax.set_ylim(0, 1)

fig.suptitle(f"{name} ({split}, n={len(rows)})")
fig.tight_layout()


# 5. Save everything and log it to MLflow
# Ask the API which version is running and find the manifest of its LLM (empty if there is none)
version = call("/version")
manifest = next((m for m in (json.loads(Path(f).read_text()) for f in ("model-manifest.json", "model-manifest-v2.json"))
                 if m["served_name"] == version["rag"]["llm"]), {})

Path("results").mkdir(exist_ok=True)
base = f"results/rag-{name}"
fig.savefig(base + ".png")

# CSV: one row per question
with open(base + ".csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

mlflow.set_experiment("hotpotqa-rag")

# MLflow: save settings, scores and files, so that runs can be compared later
with mlflow.start_run(run_name=name) as run:
    mlflow.log_params({**version["rag"],
                       "app": version["app"],
                       "split": split,
                       "judge": JUDGE,
                       "judge_effort": "medium",
                       "temperature": 0,
                       "ctx": 4096,
                       **{f"model_{k}": v for k, v in manifest.items()}})
    mlflow.log_metrics(scores)
    mlflow.set_tag("gate", "passed" if passed else "failed")
    
    # JSON: the full report with all details
    report = {"mlflow_run_id": run.info.run_id,
              "passed": passed,
              "thresholds": GATE,
              "scores": scores,
              "version": version,
              "question_ids": [c["id"] for c in cases],
              "rows": rows}
    
    Path(base + ".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    for ext in (".png", ".csv", ".json"):
        mlflow.log_artifact(base + ext)

print(json.dumps(scores, indent=2), "\nMLflow run:", run.info.run_id, "PASS" if passed else "FAIL")

# Exit code 1 tells the pipeline that the quality gate failed
if "--gate" in sys.argv:
    sys.exit(0 if passed else 1)