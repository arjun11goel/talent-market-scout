# All settings in one place, so they are easy to explain and change.

import os
from dotenv import load_dotenv

load_dotenv()

# ---------- LLM models (all free tier) ----------
# Main model: understands the request, plans the search, calls the tool, writes the brief
MAIN_MODEL = os.getenv("GROQ_MAIN_MODEL", "llama-3.3-70b-versatile")

# Batch model: smaller and cheaper, only extracts skills from postings (runs many times)
BATCH_MODEL = os.getenv("GROQ_BATCH_MODEL", "llama-3.1-8b-instant")

# Fallback model: used when Groq fails or returns malformed output
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

# ---------- Agent rules ----------
MAX_CLARIFY_ROUNDS = 2      # ask the user at most 2 times, then continue with assumptions
MIN_POSTINGS = 25           # "enough postings?" threshold
MAX_FETCH_RETRIES = 2       # broaden + fetch again at most 2 times (so max 3 fetches)
DEFAULT_TARGET = 100        # default number of postings we try to collect
MAX_TARGET = 300            # hard cap (keeps us inside free API limits)
BATCH_SIZE = 25             # postings per LLM batch (keeps each call small for Groq free TPM)
MAX_TOOL_CALLS = 5          # max search_jobs calls per fetch step
MAX_CONCURRENCY = 3         # how many batches run in parallel (protects free rate limits)

# ---------- Confidence tag thresholds (number of postings behind an insight) ----------
HIGH_CONFIDENCE_MIN = 30
MEDIUM_CONFIDENCE_MIN = 10

# ---------- Countries supported by Adzuna, with their local currency ----------
COUNTRY_CURRENCY = {
    "gb": "GBP", "us": "USD", "at": "EUR", "au": "AUD", "be": "EUR",
    "br": "BRL", "ca": "CAD", "ch": "CHF", "de": "EUR", "es": "EUR",
    "fr": "EUR", "in": "INR", "it": "EUR", "mx": "MXN", "nl": "EUR",
    "nz": "NZD", "pl": "PLN", "sg": "SGD", "za": "ZAR",
}

OUTPUT_DIR = os.getenv("OUTPUT_DIR", "outputs")
