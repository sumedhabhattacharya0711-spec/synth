"""
config.py — LLM clients, Semantic Scholar settings and the shared JSON-repair helper.

Secrets are plain environment variables, loaded from the repo-root .env by
synth/__init__.py. GROQ_API_KEY is read automatically by ChatGroq();
S2_API_KEY is optional — without it, Semantic Scholar calls fall back to the
lower unauthenticated rate limit.
"""

import os
import re

from json_repair import repair_json
from langchain_groq import ChatGroq

# --- Semantic Scholar ---
S2_API_KEY = os.environ.get("S2_API_KEY")
S2_FIELDS = "title,abstract,year,externalIds,url,referenceCount,citationCount"

# --- LLM Setup ---
# Groq retired llama-3.1-8b-instant and llama-3.3-70b-versatile; these are the
# closest free-tier replacements (both are reasoning models, 131K context).
fast = ChatGroq(model="openai/gpt-oss-20b", temperature=0)
big  = ChatGroq(model="openai/gpt-oss-120b", temperature=0)

# --- Utility ---
def safe_parse_json(text):
    text = re.sub(r"```json\s*", "", text)
    text = re.sub(r"```\s*", "", text)
    m = re.search(r"\{.*", text, re.DOTALL)
    if not m:
        return None
    return repair_json(m.group(), return_objects=True)

print("imports + LLMs ready ✓ (local models)")
