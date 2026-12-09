"""Step 6: chunk sizes for all three methods, and whether cheese names stay
with their recipes.

Run inside the llm-rag container, from /app, after chunking with all three methods:
    python experiments/step6_chunk_sizes.py
"""
import glob
import json
import statistics

for method in ["char-split", "recursive-split", "semantic-split"]:
    sizes = [len(json.loads(line)["chunk"])
             for f in glob.glob(f"outputs/chunks-{method}-*.jsonl") for line in open(f)]
    print(f"{method:16} chunks={len(sizes):6,}  median={statistics.median(sizes):5.0f}  "
          f"biggest={max(sizes):7,}  over 8,000 chars={sum(s > 8000 for s in sizes)}")

# In recursive-split these recipes land in chunks without their cheese's name;
# the LLM then labelled them "Tolminc" (see step5_prompts_citations.py).
book = [json.loads(line)["chunk"]
        for line in open("outputs/chunks-semantic-split-The Complete Book of Cheese.jsonl")]
for recipe, name in [("rennet in four hours", "Barberey"),
                     ("cooking sour clabbered curd", "Pennsylvania pot")]:
    chunk = next(c for c in book if recipe in c)
    print(f"semantic chunk with '{recipe}' also contains '{name}': {name in chunk}  ({len(chunk):,} chars)")
