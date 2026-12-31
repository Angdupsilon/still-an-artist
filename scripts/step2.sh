#!/bin/sh
# Step 2 from start to finish, on a shared machine. Run from the code folder; PYTHON, DATA and
# RUNS can point elsewhere. Finished parts are skipped, so it is safe to run again.
set -e
PYTHON=${PYTHON:-python}; DATA=${DATA:-data}; RUNS=${RUNS:-runs}
export MUJOCO_GL=egl HF_HUB_DISABLE_PROGRESS_BARS=1

if [ ! -f "$DATA/healthy_more/meta.json" ]; then
  scripts/patiently.sh "$PYTHON" scripts/collect.py --out "$DATA/healthy_more" \
    --episodes 3000 --steps 100 --seed 1 --latents-only
fi
# Only for the reader: the pen stays near the sheet, where the drawing happens.
if [ ! -f "$DATA/healthy_sheet/meta.json" ]; then
  scripts/patiently.sh "$PYTHON" scripts/collect.py --out "$DATA/healthy_sheet" \
    --episodes 3000 --steps 100 --seed 2 --near-sheet --latents-only
fi
if [ ! -f "$RUNS/reader.pt" ]; then
  scripts/patiently.sh "$PYTHON" scripts/train_reader.py --data "$DATA/healthy" \
    --more "$DATA/healthy_more" "$DATA/healthy_sheet" --out "$RUNS/reader" --sizes 0 --seeds 1 \
    --steps 100000 --hidden 1024 --no-linear
  cp "$RUNS"/reader/reader_g4_n*_s0.pt "$RUNS/reader.pt"
fi
scripts/patiently.sh "$PYTHON" scripts/train_world.py --data "$DATA/healthy" \
  --more "$DATA/healthy_more" --reader "$RUNS/reader.pt" --out "$RUNS/step2" \
  --predict change next --unroll 10 --batch 128 --steps 10000 "$@"
