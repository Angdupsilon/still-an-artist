#!/bin/sh
# Step 3 from start to finish, on a shared machine: teach three actors in dreams, then let each
# draw the test pictures in the simulator. Run from the code folder, after step2.sh. Finished
# parts are skipped, so it is safe to run again.
set -e
PYTHON=${PYTHON:-python}; DATA=${DATA:-data}; RUNS=${RUNS:-runs}
export MUJOCO_GL=egl HF_HUB_DISABLE_PROGRESS_BARS=1
WORLD="$RUNS/step2/change_past2_unroll10_s0.pt"

for seed in 0 1 2; do
  scripts/patiently.sh "$PYTHON" scripts/train_actor.py --data "$DATA/healthy" \
    --more "$DATA/healthy_more" --reader "$RUNS/reader.pt" --world "$WORLD" --out "$RUNS/step3" \
    --seed $seed --steps 2000 --trust 0.5
done
"$PYTHON" scripts/draw.py examples/*.png --reader "$RUNS/reader.pt" --world "$WORLD" --trust 0.5 \
  --actor "$RUNS"/step3/s?.pt --answer-key --out "$RUNS/step3/pictures"
