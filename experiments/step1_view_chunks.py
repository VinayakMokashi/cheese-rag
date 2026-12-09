"""Step 1: compare the first chunks that char-split and recursive-split make.

Run inside the llm-rag container, from /app, after `python cli.py --chunk ...`:
    python experiments/step1_view_chunks.py ["Book name"] [number_of_chunks]
"""
import sys

import pandas as pd

book = sys.argv[1] if len(sys.argv) > 1 else "Tolminc Cheese"
n = int(sys.argv[2]) if len(sys.argv) > 2 else 3

for method in ["char-split", "recursive-split"]:
    df = pd.read_json(f"outputs/chunks-{method}-{book}.jsonl", lines=True)
    print(f"===== {method}: {len(df)} chunks =====")
    for i, chunk in enumerate(df.chunk[:n]):
        print(f"--- chunk {i} ({len(chunk)} chars) ---")
        print(chunk)
