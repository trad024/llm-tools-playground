from pathlib import Path
import os
from dotenv import load_dotenv

# .env lives at the stage4 root.
ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY is missing from .env")

# Explicitly pinned model IDs.
MODELS = [
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b",
    "qwen/qwen3.8-27b",
]

# Shared experiment settings: same prompt for every model = fair comparison.
PROMPT = """Explain what an AI agent is.
Give a simple definition, explain its main components,
and provide one practical example."""
MAX_COMPLETION_TOKENS = 300

# Retry configuration.
MAX_RETRIES = 3
BASE_DELAY = 2
