"""Step 4: exact brute-force search vs ChromaDB's approximate (HNSW) search.

Compares the question against every char-split vector and lists the true top 10
next to what Chroma's index returns.
Run inside the llm-rag container, from /app, after the char-split embed and load:
    python experiments/step4_exact_vs_hnsw.py
"""
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import chromadb
import numpy as np
import pandas as pd

from cli import generate_query_embedding

QUESTION = "How is tolminc cheese made?"

df = pd.concat([pd.read_json(f, lines=True) for f in glob.glob("outputs/embeddings-char-split-*.jsonl")])
E = np.array(df["embedding"].tolist())
q = np.array(generate_query_embedding(QUESTION))
dist = 1 - (E @ q) / (np.linalg.norm(E, axis=1) * np.linalg.norm(q))

print(f"EXACT brute-force top 10 over {len(E)} vectors:")
for i in np.argsort(dist)[:10]:
    print(f"  {dist[i]:.3f}  {df.iloc[i]['book'][:28]:28}  {df.iloc[i]['chunk'][:50]!r}")

col = chromadb.HttpClient(host="llm-rag-chromadb", port=8000).get_collection("char-split-collection")
r = col.query(query_embeddings=[q.tolist()], n_results=10)
print("\nCHROMA (HNSW, approximate) top 10:")
for d, m, doc in zip(r["distances"][0], r["metadatas"][0], r["documents"][0]):
    print(f"  {d:.3f}  {m['book'][:28]:28}  {doc[:50]!r}")
