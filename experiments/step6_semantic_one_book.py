"""Step 6: watch the semantic splitter decide where to cut one book.

Uses the tutorial's own SemanticChunker and embedding function, so it costs only
a few embedding calls (unlike the full 22-minute semantic-split run).
Run inside the llm-rag container, from /app:
    python experiments/step6_semantic_one_book.py ["Book name"]
"""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from cli import generate_text_embeddings
from semantic_splitter import SemanticChunker

book = sys.argv[1] if len(sys.argv) > 1 else "Tolminc Cheese"
text = open(f"input-datasets/books/{book}.txt").read()

splitter = SemanticChunker(embedding_function=generate_text_embeddings)
sentences = re.split(splitter.sentence_split_regex, text)
distances, _ = splitter._calculate_sentence_distances(sentences)
threshold = np.percentile(distances, splitter.breakpoint_threshold_amount)

print(f"{len(sentences)} sentences, {len(distances)} gaps between neighbours")
print(f"distance: min {min(distances):.3f}  median {np.median(distances):.3f}  max {max(distances):.3f}")
print(f"95th-percentile threshold = {threshold:.3f}  ->  split at every gap above it:\n")
for i, d in enumerate(distances):
    if d > threshold:
        print(f"  {d:.3f}  ...{sentences[i][-45:]!r}  ||  {sentences[i+1][:45]!r}")
