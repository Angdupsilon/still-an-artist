#!/bin/sh
# Copy the code (not data or results) to a Spark: SPARK_DIR=folder/on/it scripts/sync.sh spark1
set -e
cd "$(dirname "$0")/.."
rsync -a --delete --exclude .venv --exclude data --exclude runs --exclude .git \
  --exclude '*.egg-info' --exclude __pycache__ --exclude .pytest_cache \
  ./ "${1}:${SPARK_DIR:?set it to your folder on the Spark}/code/"
