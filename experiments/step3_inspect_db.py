"""Step 3: look inside ChromaDB after `python cli.py --load ...`.

Shows each collection's size and index space, plus one stored item per book:
its id, metadata, text and embedding.
Run inside the llm-rag container, from /app:
    python experiments/step3_inspect_db.py
"""
import chromadb

client = chromadb.HttpClient(host="llm-rag-chromadb", port=8000)
for c in client.list_collections():
    print(f"{c.name:28} {c.count():>6} items   {c.metadata}")

col = client.get_collection("char-split-collection")
# The second book has no author/year: cli.py cuts its name at the first ".",
# so it never matches its entry in book_mappings.
for book in ["Tolminc Cheese", "Womans Institute Library of Cookery"]:
    r = col.get(where={"book": book}, limit=1, include=["documents", "metadatas", "embeddings"])
    print("\nid:       ", r["ids"][0])
    print("metadata: ", r["metadatas"][0])
    print("document: ", r["documents"][0][:70].replace("\n", " "), "...")
    print("embedding:", len(r["embeddings"][0]), "numbers, starting",
          [round(float(x), 3) for x in r["embeddings"][0][:4]])
