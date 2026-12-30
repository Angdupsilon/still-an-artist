#!/bin/sh
# Run a guarded command on a shared machine. Whenever it steps aside because memory is short
# (exit code 75), wait and start it again; it picks up where it stopped.
#   scripts/patiently.sh python scripts/train_world.py ...
while true; do
  "$@"
  code=$?
  [ "$code" -eq 75 ] || exit "$code"
  sleep 45
done
