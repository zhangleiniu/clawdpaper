"""
02_extract.py
-------------
For each Markdown file in ./markdowns/, call Gemini via Vertex AI to extract
structured information and save a card to ./cards/.

Auth: uses Google Application Default Credentials (ADC).
Make sure you have run:
    gcloud auth application-default login

Usage:
    python 02_extract.py

Resume-safe: already-processed files are skipped automatically.
"""

import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
import vertexai
from vertexai.generative_models import GenerativeModel

load_dotenv()

# ── Config ────────────────────────────────────────────────────────────────────

PROJECT_ID  = os.getenv("GCP_PROJECT_ID")
LOCATION    = os.getenv("GCP_LOCATION", "us-central1")
MODEL_NAME  = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

MARKDOWNS   = Path("./markdowns")
CARDS       = Path("./cards")
PROMPT_FILE = Path("./prompts/extract.txt")

RATE_LIMIT_DELAY = 2  # seconds between requests

# ── Setup ─────────────────────────────────────────────────────────────────────

if not PROJECT_ID:
    sys.exit("Error: GCP_PROJECT_ID not found. Check your .env file.")

vertexai.init(project=PROJECT_ID, location=LOCATION)
model = GenerativeModel(MODEL_NAME)

CARDS.mkdir(exist_ok=True)

if not PROMPT_FILE.exists():
    sys.exit(f"Error: prompt file not found at {PROMPT_FILE}")

prompt_prefix = PROMPT_FILE.read_text(encoding="utf-8")

# ── Helpers ───────────────────────────────────────────────────────────────────

def extract(markdown_text: str) -> str:
    full_prompt = prompt_prefix + "\n\n" + markdown_text
    response = model.generate_content(full_prompt)
    return response.text


def process_file(md_path: Path, index: int, total: int) -> None:
    card_path = CARDS / md_path.name
    if card_path.exists():
        print(f"[{index}/{total}] SKIP  {md_path.name}  (already done)")
        return

    print(f"[{index}/{total}] Processing  {md_path.name} ...", end="", flush=True)
    text = md_path.read_text(encoding="utf-8")

    try:
        card = extract(text)
        card_path.write_text(card, encoding="utf-8")
        print("  ✓")
    except Exception as e:
        print(f"  ✗  ERROR: {e}")
        card_path.with_suffix(".error.txt").write_text(str(e), encoding="utf-8")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    md_files = sorted(MARKDOWNS.rglob("*.md"))
    if not md_files:
        sys.exit(f"No markdown files found in {MARKDOWNS}. Run 01_convert.sh first.")

    total = len(md_files)
    print(f"Project : {PROJECT_ID}")
    print(f"Model   : {MODEL_NAME}")
    print(f"Papers  : {total}\n")

    for i, md_path in enumerate(md_files, start=1):
        process_file(md_path, i, total)
        if i < total:
            time.sleep(RATE_LIMIT_DELAY)

    errors = list(CARDS.glob("*.error.txt"))
    print(f"\nDone. {total - len(errors)}/{total} succeeded.")
    if errors:
        print(f"Failed ({len(errors)}):")
        for e in errors:
            print(f"  - {e.stem}")


if __name__ == "__main__":
    main()
