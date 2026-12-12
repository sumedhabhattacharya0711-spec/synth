"""synth — agentic RAG pipeline for research synthesis."""

# Load the repo-root .env before any submodule reads DATA_DIR, GROQ_API_KEY
# or S2_API_KEY. Existing environment variables take precedence.
from dotenv import load_dotenv

load_dotenv()
