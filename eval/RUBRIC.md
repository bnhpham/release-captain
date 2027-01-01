# Summary factuality rubric (scored by hand)
2 = correct and only contains facts from the document

1 = mostly correct, missing the key fact OR slightly vague

0 = invents facts (hallucination) or is wrong

## Pass/fail criteria (decided BEFORE the first run)
- valid output schema  >= 90 %
- category accuracy    >= 70 %
- key fact in summary  >= 60 %

## Limitation
15 synthetic documents are far too few to prove real-world accuracy.
This only catches obviously broken releases.

# RAG quality gate (scored by eval/run_rag.py)
Same numbers as `GATE` and `MIN_COVERAGE` in `eval/run_rag.py`. Change both files together.

## Pass/fail criteria (averages over the 10 questions in eval/hotpot/release.jsonl)
- Recall@4                  >= 0.60  (share of the needed paragraphs that were found)
- RAGAS Answer Relevancy    >= 0.50  (Does the full-sentence answer fit the question?)
- RAGAS Faithfulness        >= 0.50  (Is the answer supported by the retrieved text?)
- valid RAGAS scores        >= 90 %  (for each of the two RAGAS metrics)

The thresholds are provisional. Run `baseline2` (planner_v2, answer_v3) scored 0.95 / 0.77 / 0.82.
After 2-3 such runs, set each threshold about 0.10 below the lowest result.

All other metrics (Precision, nDCG, MRR, ROUGE, METEOR, BLEU) are only reported and never block a release.

## Limitation
10 questions are a tiny sample, so small differences mean nothing.
The gate does not check whether an answer is correct: a wrong answer can still be relevant and faithful.
