# Clawdpaper

A pipeline for processing academic PDFs into structured literature cards,
ready for survey writing with an LLM.

```
Local machine (PDFs)
    ↓  00_sync.sh           rsync to remote
Remote GPU machine
    ↓  01_convert.sh        Marker:  PDF → Markdown
    ↓  02_extract.py        Gemini via Vertex AI:  Markdown → structured card
    ↓  03_merge.py          merge all cards → all_cards.md
LLM (e.g. Claude)           all_cards.md → survey draft
```

> Clawdpaper is topic-agnostic. The extraction prompt in `prompts/extract.txt`
> defines what information to pull from each paper — swap it out for any domain.

---

## Requirements

- Python 3.10+
- A remote machine with a GPU (optional but recommended for Marker)
- A Google Cloud project with Vertex AI enabled
- `gcloud` CLI installed and authenticated

---

## Setup

### 1. Clone the repo

On your remote machine:
```bash
git clone https://github.com/your_username/clawdpaper.git
cd clawdpaper
```

### 2. Create and activate a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

> On Ubuntu, if you get an `ensurepip` error, first run:
> `sudo apt install python3.12-venv`

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Authenticate with Google Cloud

```bash
gcloud auth application-default login
```

This sets up Application Default Credentials (ADC) which the script uses automatically.
You only need to do this once per machine.

### 5. Configure environment variables

```bash
cp .env.example .env
```

Open `.env` and fill in your values — GCP project, model, and (if syncing from a local
machine) remote host details. The file is gitignored and will never be committed.

---

## Usage

### Step 0 — Sync PDFs to remote machine *(optional)*

If your PDFs are on a local machine, run the following **on your local machine**:

```bash
bash 00_sync.sh
```

`REMOTE_HOST` and `REMOTE_PATH` are read from `.env` — no need to edit the script.

If you are working directly on the remote machine, skip this step and place PDFs in
`./pdfs/` directly.

### Step 1 — Convert PDFs to Markdown

```bash
source .venv/bin/activate
bash 01_convert.sh
```

Output: `./markdowns/`

### Step 2 — Extract structured info

```bash
python 02_extract.py
```

- One `.md` card is produced per paper in `./cards/`
- Resume-safe: already-processed files are skipped on re-run
- Failed files are saved as `.error.txt`

### Step 3 — Merge all cards

```bash
python 03_merge.py
```

Output: `./all_cards.md` — ready to upload to your LLM of choice.

---

## Customizing for a new survey topic

1. Edit `prompts/extract.txt` with a new extraction schema
2. Clear old cards: `rm cards/*.md`
3. Re-run from Step 2

---

## File Structure

```
clawdpaper/
├── .env                  ← your config and secrets (gitignored)
├── .env.example          ← template
├── .gitignore
├── requirements.txt
├── 00_sync.sh            ← optional: sync PDFs from local to remote
├── 01_convert.sh         ← PDF → Markdown (Marker)
├── 02_extract.py         ← Markdown → structured card (Gemini via Vertex AI)
├── 03_merge.py           ← merge all cards
├── prompts/
│   └── extract.txt       ← extraction prompt (customise per topic)
├── pdfs/                 ← input PDFs (gitignored)
├── markdowns/            ← Marker output (gitignored)
└── cards/                ← Gemini output (gitignored)
```

---

## License

MIT
