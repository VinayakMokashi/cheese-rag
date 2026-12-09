"""Step 2: what an embedding captures, shown with cosine similarity.

Uses the tutorial's own generate_text_embeddings (gemini-embedding-001, 256 dims).
Run inside the llm-rag container, from /app:
    python experiments/step2_similarity.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from cli import generate_text_embeddings

SETS = [
    # Meaning beats keywords: the winner shares no words with the question.
    ["How is cheese made?",
     "What are the steps for turning milk into curds and aging them?",
     "I told a cheesy joke at dinner",
     "The train to Boston leaves at 9 am"],
    # But a rare shared name pulls vectors together, even without useful content.
    ["How is Tolminc cheese made?",
     "The steps for producing a hard Alpine cheese from cow's milk",
     "Tolminc is a fun word to say"],
]

for texts in SETS:
    vectors = np.array(generate_text_embeddings(texts, 256))
    unit = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    print(f"\nQ: {texts[0]}   (vector shape {vectors.shape})")
    for text, score in zip(texts[1:], unit[1:] @ unit[0]):
        print(f"  {score:.3f}  {text}")
