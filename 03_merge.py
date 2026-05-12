"""
03_merge.py
-----------
Merge all card files in topics/<topic>/cards/ into a single Markdown file.
Metadata (title, year, venue, bib_key) is injected from topics/<topic>/papers.csv.

The bib_key field maps directly to your .bib file entries, allowing Claude
to write LaTeX-ready citations like \\cite{li2022vulcnn}.

Usage:
    python 03_merge.py --topic <name>
    python 03_merge.py --topic <name> --output /path/to/output.md
"""

import argparse
import csv
from pathlib import Path


def load_metadata(csv_path: Path) -> dict:
    """Load papers.csv into a dict keyed by filename stem (without extension)."""
    if not csv_path.exists():
        return {}
    metadata = {}
    with open(csv_path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = Path(row["filename"]).stem
            metadata[key] = row
    return metadata


def build_card(card_file: Path, meta: dict) -> str:
    content = card_file.read_text(encoding="utf-8").strip()
    key = card_file.stem

    if key in meta:
        m = meta[key]
        bib_key = m.get("bib_key", "").strip()
        cite_str = f"\\cite{{{bib_key}}}" if bib_key else "N/A"
        header = (
            f"> **File**: {m['filename']}  \n"
            f"> **Year**: {m['year']}  \n"
            f"> **Venue**: {m['venue']}  \n"
            f"> **Title**: {m['title']}  \n"
            f"> **Cite as**: `{cite_str}`\n\n"
        )
        return header + content
    else:
        return f"> **File**: {card_file.name}  *(not in papers.csv — add to get bib_key)*\n\n" + content


def main(cards_dir: Path, csv_path: Path, output_path: Path) -> None:
    card_files = sorted(cards_dir.glob("*.md"))
    if not card_files:
        print(f"No card files found in {cards_dir}.")
        return

    metadata = load_metadata(csv_path)
    if metadata:
        print(f"Loaded metadata for {len(metadata)} papers from {csv_path}")
        missing = [f.stem for f in card_files if f.stem not in metadata]
        if missing:
            print(f"Warning: {len(missing)} card(s) not in papers.csv:")
            for m in missing:
                print(f"  - {m}")
    else:
        print(f"Warning: {csv_path} not found or empty — metadata will not be injected.")

    print(f"Merging {len(card_files)} cards → {output_path}")

    sections = [build_card(f, metadata) for f in card_files]
    merged = "\n\n---\n\n".join(sections)
    header = (
        f"# Literature Cards\n\n"
        f"Total papers: {len(card_files)}\n\n"
        f"When writing LaTeX, use the `Cite as` key shown in each card header "
        f"for \\cite{{}} references.\n\n"
        f"---\n\n"
    )
    output_path.write_text(header + merged, encoding="utf-8")
    print("Done.")

    char_count = len(header + merged)
    token_est  = char_count // 4
    print(f"Estimated tokens: ~{token_est:,}  ({char_count:,} chars)")
    if token_est > 150_000:
        print("⚠  Large file — consider splitting into batches for Claude.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--topic", required=True,
                        help="Topic name under topics/ to process (e.g. vul)")
    parser.add_argument("--output", type=Path, default=None,
                        help="Override output file path")
    args = parser.parse_args()

    base   = Path(f"./topics/{args.topic}")
    cards  = base / "cards"
    csv_p  = base / "papers.csv"
    output = args.output or base / "all_cards.md"

    main(cards, csv_p, output)
