#!/bin/bash
# Batch convert all PDFs to Markdown using Marker
# Run on Ubuntu GPU machine
#
# Setup (one-time):
#   pip install marker-pdf
#
# Usage:
#   bash 01_convert.sh

set -e

INPUT_DIR="./pdfs"
OUTPUT_DIR="./markdowns"

mkdir -p "$OUTPUT_DIR"

echo "Starting Marker conversion..."
echo "Input:  $INPUT_DIR"
echo "Output: $OUTPUT_DIR"
echo ""

# Marker batch mode — uses GPU automatically if available
marker "$INPUT_DIR" "$OUTPUT_DIR" \
  --workers 4 \
  --max_files 200

echo ""
echo "Done. Markdown files saved to $OUTPUT_DIR"
