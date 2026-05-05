"""
03_merge.py
-----------
Merge all card files in ./cards/ into a single Markdown file
ready to feed into Claude for survey writing.

Usage:
    python 03_merge.py
    python 03_merge.py --output my_merged.md   # custom output path
"""

import argparse
from pathlib import Path

CARDS  = Path("./cards")
OUTPUT = Path("./all_cards.md")


def main(output_path: Path) -> None:
    card_files = sorted(CARDS.glob("*.md"))

    if not card_files:
        print(f"No card files found in {CARDS}.")
        return

    print(f"Merging {len(card_files)} cards → {output_path}")

    sections = []
    for card_file in card_files:
        content = card_file.read_text(encoding="utf-8").strip()
        sections.append(content)

    merged = "\n\n---\n\n".join(sections)
    header = (
        f"# Literature Cards — GNN-based Vulnerability Detection\n\n"
        f"Total papers: {len(card_files)}\n\n"
        f"---\n\n"
    )
    output_path.write_text(header + merged, encoding="utf-8")
    print("Done.")

    # Print token estimate (rough: 1 token ≈ 4 chars)
    char_count = len(header + merged)
    token_est  = char_count // 4
    print(f"Estimated tokens: ~{token_est:,}  ({char_count:,} chars)")
    if token_est > 180_000:
        print("⚠  Large file — consider splitting into batches for Claude.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    main(args.output)
