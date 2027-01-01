"""
Measures how well the search found the paragraphs that are needed to answer a question.
All scores are between 0 (bad) and 1 (perfect).

Usage: not run directly, imported by eval/run_rag.py and tests/test_rag.py
"""
from math import log2


# ranked = found paragraph IDs (in the order they were found), gold = IDs of the needed paragraphs
# ks = cut-offs, e.g. k=2 looks only at the first 2 results
def retrieval_scores(ranked, gold, ks=(1, 2, 4)):
    # Remove duplicates, keep order
    ranked, gold = list(dict.fromkeys(ranked)), set(gold)
    
    # 1 = this result is a needed paragraph, 0 = it is not
    rel = [int(r in gold) for r in ranked]
    
    # MRR (mean  reciprocal rank): 1 / position of the first needed paragraph, e.g. 0.5 if it is in 2nd place
    # 0 if none was found. run_rag.py averages it over all questions
    out = {"mrr": next((1 / (i + 1) for i, r in enumerate(rel) if r), 0.0)}
    
    for k in ks:
        # DCG: every needed paragraph gives points, but fewer the further down it is
        # i starts at 0, so i + 2 makes the first place count fully: 1 / log2(2) = 1
        dcg = sum(r / log2(i + 2) for i, r in enumerate(rel[:k]))
        # The DCG of a perfect ranking, where all needed paragraphs come first
        best = sum(1 / log2(i + 2) for i in range(min(k, len(gold))))
        
        # Recall: share of the needed paragraphs that were found
        # Precision: share of the k results that were needed
        # nDCG: our ranking compared to the perfect one
        out[f"recall_at_{k}"] = sum(rel[:k]) / len(gold)
        out[f"precision_at_{k}"] = sum(rel[:k]) / k
        out[f"ndcg_at_{k}"] = dcg / best
    
    return out