"""
02_extract.py
-------------
For each Markdown file in topics/<topic>/markdowns/, call Gemini via Vertex AI
to extract structured information and save a card to topics/<topic>/cards/.

Features:
- Strips triple-backtick code fences from Gemini output automatically
- Resume-safe: already-processed files are skipped
- Failed files are saved as .error.txt

Auth: uses Google Application Default Credentials (ADC).
Run once: gcloud auth application-default login

Usage:
    python 02_extract.py --topic <name>
"""

import argparse
import os
import re
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
import vertexai
from vertexai.generative_models import GenerativeModel

load_dotenv()

# ── Args ──────────────────────────────────────────────────────────────────────

parser = argparse.ArgumentParser()
parser.add_argument("--topic", required=True,
                    help="Topic name under topics/ to process (e.g. vul)")
args = parser.parse_args()

# ── Config ────────────────────────────────────────────────────────────────────

PROJECT_ID = os.getenv("GCP_PROJECT_ID")
LOCATION   = os.getenv("GCP_LOCATION", "us-central1")
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

BASE        = Path(f"./topics/{args.topic}")
MARKDOWNS   = BASE / "markdowns"
CARDS       = BASE / "cards"
PROMPT_FILE = BASE / "prompts" / "extract.txt"

RATE_LIMIT_DELAY = 2  # seconds between requests

# ── Setup ─────────────────────────────────────────────────────────────────────

if not PROJECT_ID:
    sys.exit("Error: GCP_PROJECT_ID not found. Check your .env file.")

if not BASE.exists():
    sys.exit(f"Error: topic directory not found: {BASE}")

vertexai.init(project=PROJECT_ID, location=LOCATION)
model = GenerativeModel(MODEL_NAME)

CARDS.mkdir(parents=True, exist_ok=True)

if not PROMPT_FILE.exists():
    sys.exit(f"Error: prompt file not found at {PROMPT_FILE}")

prompt_prefix = PROMPT_FILE.read_text(encoding="utf-8")

# ── Helpers ───────────────────────────────────────────────────────────────────

def strip_code_fence(text: str) -> str:
    """Remove outer ```markdown ... ``` or ``` ... ``` wrapper if present."""
    pattern = r"^\s*```[a-zA-Z]*\n(.*?)\n```\s*$"
    match = re.match(pattern, text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return text.strip()


def extract(markdown_text: str) -> str:
    full_prompt = prompt_prefix + "\n\n" + markdown_text
    response = model.generate_content(full_prompt)
    return strip_code_fence(response.text)


def process_file(md_path: Path, index: int, total: int) -> None:
    # Marker outputs each paper into a subdirectory; find the .md inside it
    if md_path.is_dir():
        md_files = list(md_path.glob("*.md"))
        if not md_files:
            print(f"[{index}/{total}] SKIP  {md_path.name}  (no .md found in dir)")
            return
        md_path = md_files[0]

    card_path = CARDS / (md_path.parent.name + ".md")
    if card_path.exists():
        print(f"[{index}/{total}] SKIP  {card_path.name}  (already done)")
        return

    print(f"[{index}/{total}] Processing  {md_path.parent.name} ...", end="", flush=True)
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
    subdirs = sorted([p for p in MARKDOWNS.iterdir() if p.is_dir()])

    if not subdirs:
        sys.exit(f"No subdirectories found in {MARKDOWNS}. Run 01_convert.sh first.")

    total = len(subdirs)
    print(f"Topic   : {args.topic}")
    print(f"Project : {PROJECT_ID}")
    print(f"Model   : {MODEL_NAME}")
    print(f"Papers  : {total}\n")

    for i, subdir in enumerate(subdirs, start=1):
        process_file(subdir, i, total)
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
