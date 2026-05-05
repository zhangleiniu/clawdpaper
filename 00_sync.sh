#!/bin/bash
# Sync PDFs from local machine to remote.
# Run this on your LOCAL machine (not on the remote).
#
# Configure REMOTE_HOST and REMOTE_PATH in your .env file.
#
# Usage:
#   bash 00_sync.sh

set -e

# Load .env
if [ ! -f .env ]; then
  echo "Error: .env file not found. Copy .env.example to .env and fill in your values."
  exit 1
fi
export $(grep -v '^#' .env | grep -v '^$' | xargs)

# Validate
if [ -z "$REMOTE_HOST" ] || [ -z "$REMOTE_PATH" ]; then
  echo "Error: REMOTE_HOST and REMOTE_PATH must be set in .env"
  exit 1
fi

echo "Syncing pdfs/ → ${REMOTE_HOST}:${REMOTE_PATH}"

rsync -avz --progress \
  ./pdfs/ \
  "${REMOTE_HOST}:${REMOTE_PATH}/"

echo "Sync complete."
