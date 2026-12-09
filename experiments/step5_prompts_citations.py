"""Step 5: the same question and the same 10 chunks, asked three ways.

A. as cli.py's chat() does it: query + chunks, no system prompt
B. + the SYSTEM_INSTRUCTION that cli.py defines but never passes
C. + chunks numbered and labelled with their book, plus citation rules

Run inside the llm-rag container, from /app:
    python experiments/step5_prompts_citations.py [char-split|recursive-split|semantic-split]
"""
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
logging.disable(logging.WARNING)  # hides the harmless "thought_signature" notices

import chromadb
from google.genai import types

from cli import GENERATIVE_MODEL, SYSTEM_INSTRUCTION, generate_query_embedding, llm_client

method = sys.argv[1] if len(sys.argv) > 1 else "recursive-split"
col = chromadb.HttpClient(host="llm-rag-chromadb", port=8000).get_collection(f"{method}-collection")

query = "How is tolminc cheese made?"
r = col.query(query_embeddings=[generate_query_embedding(query)], n_results=10)
chunks, books = r["documents"][0], [m["book"] for m in r["metadatas"][0]]

plain = query + "\n" + "\n".join(chunks)
numbered = f"Question: {query}\n\nChunks:\n" + "\n\n".join(
    f"[{i+1}] (from: {b})\n{c}" for i, (c, b) in enumerate(zip(chunks, books)))
cite_rules = SYSTEM_INSTRUCTION + """
Citation rules: after every claim, cite the chunk number like [3].
Only say a chunk describes a cheese if that chunk itself names that cheese.
If no chunk names the cheese AND describes how it is made, say exactly that."""

for label, prompt, system in [
    ("A. as cli.py does it: query + chunks", plain, None),
    ("B. + cli.py's unused SYSTEM_INSTRUCTION", plain, SYSTEM_INSTRUCTION),
    ("C. + numbered chunks with book names + citation rules", numbered, cite_rules),
]:
    config = types.GenerateContentConfig(system_instruction=system) if system else None
    print(f"\n===== {label} =====")
    print(llm_client.models.generate_content(model=GENERATIVE_MODEL, contents=prompt, config=config).text)
