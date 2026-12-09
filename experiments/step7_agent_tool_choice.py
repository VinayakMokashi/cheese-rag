"""Step 7: which retrieval tool does the agent pick for different questions?

Runs only the agent's first (decision) call from cli.py's agent(), with the same
tools, temperature=0 and mode="any".
Run inside the llm-rag container, from /app:
    python experiments/step7_agent_tool_choice.py
"""
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
logging.disable(logging.WARNING)

from google.genai import types

import agent_tools
from cli import GENERATIVE_MODEL, llm_client

QUESTIONS = [
    "Describe where cheese making is important in Pavlos's book?",
    "What does Bob Brown say about Italian cheeses?",
    "How do you make cottage cheese at home?",
    "Compare what T. D. Curtis and George E. Newell say about salting cheese",
    "What does the Woman's Institute cookery book say about butter?",
]

for q in QUESTIONS:
    r = llm_client.models.generate_content(
        model=GENERATIVE_MODEL,
        contents=q,
        config=types.GenerateContentConfig(
            temperature=0,
            tools=[agent_tools.cheese_expert_tool],
            tool_config=types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(mode="any")),
        ),
    )
    print(f"\nQ: {q}")
    for part in r.candidates[0].content.parts:
        if part.function_call:
            print(f"   -> {part.function_call.name}({dict(part.function_call.args)})")
