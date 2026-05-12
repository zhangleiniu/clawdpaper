#!/bin/bash
# Convert PDFs to Markdown using Marker.
#
# Setup (one-time):
#   pip install marker-pdf
#
# Configuration:
#   MARKER_WORKERS in .env (default: 4)
#
# Usage:
#   bash 01_convert.sh --topic <name>
#   bash 01_convert.sh --topic <name> --pdfs-dir /path/to/external/pdfs

set -e

# Load .env if present
if [ -f .env ]; then
  export $(grep -v '^#' .env | grep -v '^$' | xargs)
fi

TOPIC=""
PDFS_DIR_OVERRIDE=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --topic)     TOPIC="$2";             shift 2 ;;
    --pdfs-dir)  PDFS_DIR_OVERRIDE="$2"; shift 2 ;;
    *) echo "Unknown argument: $1"; exit 1 ;;
  esac
done

if [ -z "$TOPIC" ]; then
  echo "Error: --topic <name> is required."
  echo "Usage: bash 01_convert.sh --topic <name> [--pdfs-dir /path/to/pdfs]"
  exit 1
fi

BASE="./topics/$TOPIC"
INPUT_DIR="${PDFS_DIR_OVERRIDE:-$BASE/pdfs}"
OUTPUT_DIR="$BASE/markdowns"
WORKERS="${MARKER_WORKERS:-4}"

mkdir -p "$OUTPUT_DIR"

echo "Topic:   $TOPIC"
echo "Input:   $INPUT_DIR"
echo "Output:  $OUTPUT_DIR"
echo "Workers: $WORKERS"
echo ""

marker "$INPUT_DIR" \
  --output_dir "$OUTPUT_DIR" \
  --workers "$WORKERS" \
  --skip_existing \
  --disable_image_extraction \
  --disable_ocr \
  --disable_ocr_math

echo ""
echo "Done. Markdown files saved to $OUTPUT_DIR"
