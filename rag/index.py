"""
Turns the paragraphs from rag/corpus.jsonl into vectors and stores them in Qdrant (a vector database).
The app later searches these vectors to find the paragraphs that fit a question.

Usage: python rag/index.py [--check]
With --check, nothing is written: the script only verifies that the stored data is complete.
"""
import json, os, sys, uuid
from pathlib import Path
from fastembed import TextEmbedding
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

# Settings come from environment variables. The defaults are for running locally.
# A collection in Qdrant is like a table in a normal database.
NAME = os.getenv("COLLECTION", "hotpot_minilm_v1")
MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
db = QdrantClient(url=os.getenv("QDRANT_URL", "http://localhost:6333"), timeout=30)

# Load all paragraphs (one JSON object per line)
docs = [json.loads(x) for x in Path("rag/corpus.jsonl").read_text(encoding="utf-8").splitlines()]

# used by the pipeline before a deploy
if "--check" in sys.argv:
    # Read one stored paragraph to see which embedding model was used
    points = db.scroll(NAME, limit=1)[0]
    
    # Good = the collection has data, was built with the expected model and holds every paragraph
    ok = points and points[0].payload["embed_model"] == MODEL and db.count(NAME).count == len(docs)
    
    # Exit code 0 = good. A text message makes Python exit with code 1, which stops the pipeline
    sys.exit(0 if ok else f"Collection {NAME} is missing data or uses another embedding model")

# Never overwrite a collection, because a running release may still use it
if db.collection_exists(NAME):
    sys.exit(f"{NAME} already exists. Use a new name (v2) instead of overwriting it.")

# Vector database:
# The embedding model turns each text into vector of 384 numbers
# Cosine distance compares the direction of two vectors: similar texts point in a similar direction
db.create_collection(NAME, vectors_config=VectorParams(size=384, distance=Distance.COSINE))

# Embed title and text together, because the title often names the person or thing the text is about
vectors = TextEmbedding(MODEL).embed([f"{d['title']}: {d['text']}" for d in docs])

# Store each vector together with its paragraph (payload) in the vector database, so a search returns the text directly
# uuid5 always creates the same ID for the same paragraph
db.upsert(NAME, [PointStruct(id=str(uuid.uuid5(uuid.NAMESPACE_URL, d["pid"])),
                             vector=v.tolist(),
                             payload={**d, "embed_model": MODEL}) for d, v in zip(docs, vectors)])

print("Indexed", len(docs))