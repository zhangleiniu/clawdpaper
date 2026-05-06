# Clawdpaper

A pipeline for processing academic PDFs into structured literature cards,
ready for survey writing with an LLM.

```
pdfs/                  your PDF collection
papers.csv             manually maintained metadata (title, year, venue, bib_key)
    ↓  01_convert.sh   Marker:  PDF → Markdown
    ↓  02_extract.py   Gemini via Vertex AI:  Markdown → card
    ↓  03_merge.py     cards + papers.csv → all_cards.md
                         (injects year, venue, bib_key into each card header)
LLM (e.g. Claude)      all_cards.md → survey draft
                         (uses bib_key for LaTeX \cite{} references)
```

> **papers.csv is a required input.** It maps each PDF to its title, year,
> venue, and LaTeX bib key. Fill it before running `03_merge.py`.
> This ensures metadata is accurate and citations are ready for LaTeX.

> **Topic-agnostic.** The extraction prompt in `prompts/extract.txt` defines
> what to pull from each paper. Swap it out for any domain.
> See `prompts/examples/` for a worked example on GNN-based vulnerability detection.

---

## Requirements

- Python 3.10+
- A GPU machine (optional but recommended for Marker)
- A Google Cloud project with Vertex AI enabled
- `gcloud` CLI installed and authenticated

---

## Setup (one-time)

### 1. Clone the repo

```bash
git clone https://github.com/your_username/clawdpaper.git
cd clawdpaper
```

### 2. Create and activate a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

> **Ubuntu:** if you get an `ensurepip` error, first run:
> `sudo apt install python3.12-venv`

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Authenticate with Google Cloud

```bash
gcloud auth application-default login
```

This sets up Application Default Credentials used by `02_extract.py`.

### 5. Configure environment variables

```bash
cp .env.example .env
```

Edit `.env` and fill in your GCP project details. This file is gitignored.

---

## Full Workflow

### Step 1 — Place your PDFs

Copy all paper PDFs into the `pdfs/` directory.

### Step 2 — Fill in papers.csv

Open `papers.csv` and add one row per paper:

```csv
filename,title,year,venue,bib_key
li2022vulcnn.pdf,VulCNN: An Image-inspired...,2022,IEEE S&P,li2022vulcnn
```

- **filename**: must match the exact PDF filename in `pdfs/`
- **bib_key**: must match the key in your `.bib` file — this is what Claude
  will use for `\cite{}` references in the survey draft

### Step 3 — Convert PDFs to Markdown

```bash
source .venv/bin/activate
bash 01_convert.sh
```

Output: one subdirectory per paper in `./markdowns/`.

### Step 4 — Extract structured cards

```bash
python 02_extract.py
```

- One `.md` card per paper saved to `./cards/`
- Resume-safe: already-processed papers are skipped on re-run
- Code fences in Gemini output are stripped automatically
- Failed papers are saved as `.error.txt`

### Step 5 — Merge cards

```bash
python 03_merge.py
```

Output: `./all_cards.md`

The script injects metadata (year, venue, bib_key) from `papers.csv` into
each card header, and prints a token count estimate. If the file exceeds
~150k tokens, split into batches before uploading to Claude.

### Step 6 — Write the survey with Claude

1. Upload `all_cards.md` to [claude.ai](https://claude.ai)
2. Follow the prompts in `prompts/claude_survey_prompts.md` in order
3. Claude will write each section using `\cite{bib_key}` references that map
   directly to your `.bib` file

---

## Customizing for a New Topic

1. Copy the relevant example prompt to the active location:
   ```bash
   cp prompts/examples/extract_gnn_vuln.txt prompts/extract.txt
   cp prompts/examples/claude_prompts_gnn_vuln.md prompts/claude_survey_prompts.md
   ```
   Or edit `prompts/extract.txt` and `prompts/claude_survey_prompts.md` directly.

2. Clear old cards and re-extract:
   ```bash
   rm cards/*.md
   python 02_extract.py
   ```

---

## File Structure

```
clawdpaper/
├── .env                        ← your config and secrets (gitignored)
├── .env.example                ← template
├── .gitignore
├── requirements.txt
├── papers.csv                  ← paper metadata: title, year, venue, bib_key
├── 01_convert.sh               ← PDF → Markdown (Marker)
├── 02_extract.py               ← Markdown → structured card (Gemini/Vertex AI)
├── 03_merge.py                 ← merge cards + inject metadata → all_cards.md
├── prompts/
│   ├── extract.txt             ← active extraction prompt (customise per topic)
│   ├── claude_survey_prompts.md← active Claude writing prompts
│   └── examples/
│       ├── extract_gnn_vuln.txt
│       └── claude_prompts_gnn_vuln.md
├── pdfs/                       ← input PDFs (gitignored)
├── markdowns/                  ← Marker output (gitignored)
├── cards/                      ← extracted cards (gitignored)
└── all_cards.md                ← final merged file for Claude (gitignored)
```

---

## Advanced: Multi-GPU Conversion

By default, Marker auto-detects and uses available GPUs. For faster conversion
across multiple GPUs, run one Marker process per GPU using the `--num_chunks`
flag:

```bash
# Split work across 2 GPUs in parallel
CUDA_VISIBLE_DEVICES=0 marker ./pdfs --output_dir ./markdowns \
  --num_chunks 2 --chunk_idx 0 --workers 8 \
  --skip_existing --disable_image_extraction --disable_ocr --disable_ocr_math &

CUDA_VISIBLE_DEVICES=1 marker ./pdfs --output_dir ./markdowns \
  --num_chunks 2 --chunk_idx 1 --workers 8 \
  --skip_existing --disable_image_extraction --disable_ocr --disable_ocr_math &

wait
```

Adjust `--workers` per process based on available GPU memory.

---

## License

MIT
