#!/bin/bash
# Convert all PDFs in ./pdfs/ to Markdown using Marker.
#
# Setup (one-time):
#   pip install marker-pdf
#
# Configuration:
#   MARKER_WORKERS in .env (default: 4)
#
# Usage:
#   bash 01_convert.sh

set -e

# Load .env if present
if [ -f .env ]; then
  export $(grep -v '^#' .env | grep -v '^$' | xargs)
fi

INPUT_DIR="./pdfs"
OUTPUT_DIR="./markdowns"
WORKERS="${MARKER_WORKERS:-4}"

mkdir -p "$OUTPUT_DIR"

echo "Starting Marker conversion..."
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
