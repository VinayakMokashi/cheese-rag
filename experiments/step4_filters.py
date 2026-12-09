"""Step 4: the same question with no filter, a metadata filter and keyword filters.

Run inside the llm-rag container, from /app:
    python experiments/step4_filters.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import chromadb

from cli import generate_query_embedding

col = chromadb.HttpClient(host="llm-rag-chromadb", port=8000).get_collection("char-split-collection")
q = generate_query_embedding("How is tolminc cheese made?")

tests = {
    "1. vector only":                        {},
    "2. + metadata filter (book)":           {"where": {"book": "The Complete Book of Cheese"}},
    "3. + keyword filter ('Tolminc')":       {"where_document": {"$contains": "Tolminc"}},
    "4. tutorial: book + keyword 'Italian'": {"where": {"book": "The Complete Book of Cheese"},
                                              "where_document": {"$contains": "Italian"}},
}
for name, filters in tests.items():
    r = col.query(query_embeddings=[q], n_results=5, **filters)
    print(f"\n=== {name}")
    for d, m, doc in zip(r["distances"][0], r["metadatas"][0], r["documents"][0]):
        print(f"  {d:.3f}  {m['book'][:28]:28}  {doc[:60]!r}")
