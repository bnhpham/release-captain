"""
Downloads a small, fixed part of HotpotQA (a dataset with questions that need facts from more than one paragraph).
The questions and their correct answers go to eval/hotpot/<split>.jsonl, the paragraphs go to rag/corpus.jsonl.
They are kept in separate files so that the app, which only uses the paragraphs, never sees the answers.

Usage: python rag/prepare_data.py
"""
import json
from pathlib import Path
from datasets import load_dataset

REV = "1908d6afbbead072334abe2965f91bd2709910ab"   # pinned dataset version
# Our split name: (HotpotQA split, questions to skip, questions to take)
# "release" skips the 10 "dev" questions, so the two never overlap
SPLITS = {"dev": ("train", 0, 10), "release": ("train", 10, 10), "val": ("validation", 0, 20)} # 400 paragraphs with that split

Path("eval/hotpot").mkdir(parents=True, exist_ok=True)
corpus = []
for name, (split, skip, n) in SPLITS.items():
    
    # Streaming reads only the questions we need instead of downloading the whole dataset
    data = load_dataset("hotpotqa/hotpot_qa", "distractor", split=split, revision=REV, streaming=True)
    labels = []
    
    for q in data.skip(skip).take(n):
        # Gold = the paragraphs that are needed to answer the question (HotpotQA lists their titles)
        gold_titles, gold = set(q["supporting_facts"]["title"]), []
        
        # Every question comes with its own small set of paragraphs (some are needed, the rest are distractors)
        for i, (title, sents) in enumerate(zip(q["context"]["title"], q["context"]["sentences"])):
            
            pid = f"{q['id']}:{i}" # stable paragraph ID
            corpus.append({"pid": pid,
                           "question_id": q["id"],
                           "title": title,
                           "sentences": sents,
                           "text": "".join(sents)})
            
            # Remember which paragraph IDs the search should find later
            if title in gold_titles:
                gold.append(pid)
        
        labels.append({"id": q["id"], "question": q["question"], "answer": q["answer"], "gold": gold})
    
    # JSONL format: one JSON object per line
    Path(f"eval/hotpot/{name}.jsonl").write_text("\n".join(map(json.dumps, labels)), encoding="utf-8")

# One corpus file with the paragraphs of all splits
Path("rag/corpus.jsonl").write_text("\n".join(map(json.dumps, corpus)), encoding="utf-8")
print(len(corpus), "paragraphs")