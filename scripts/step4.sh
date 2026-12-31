#!/bin/sh
# Step 4 from start to finish, on a shared machine: jam the elbow, let the arm move for 64
# seconds, update the world model on that, dream again, and draw the test pictures. The control
# does the same without the update. Then map how much a jam hurts, by joint and angle. Run from the
# code folder, after step3.sh. Finished training is skipped, so it is safe to run again.
#   scripts/step4.sh 1.68 0.74
set -e
PYTHON=${PYTHON:-python}; DATA=${DATA:-data}; RUNS=${RUNS:-runs}
export MUJOCO_GL=egl HF_HUB_DISABLE_PROGRESS_BARS=1
OLD="$RUNS/step2/change_past2_unroll10_s0.pt"; READER="$RUNS/reader.pt"; S3="$RUNS/step3"

for jam in "${@:-1.68}"; do
  D="$DATA/jam$jam"; T="$RUNS/step4/jam$jam"
  # Three separate minutes, one for each actor from step 3, and other movement to score on.
  [ -f "$D/minutes/meta.json" ] || scripts/patiently.sh "$PYTHON" scripts/collect.py \
    --out "$D/minutes" --jam $jam --from-home --episodes 3 --steps 640 --seed 21 --latents-only
  [ -f "$D/test/meta.json" ] || scripts/patiently.sh "$PYTHON" scripts/collect.py \
    --out "$D/test" --jam $jam --episodes 60 --steps 100 --seed 22 --latents-only

  for i in 0 1 2; do
    echo "== jam $jam, repeat $i"
    scripts/patiently.sh "$PYTHON" scripts/adapt_world.py --world "$OLD" --reader "$READER" \
      --minutes "$D/minutes" --only $i --test "$D/test" --out "$T/world$i.pt"
    for who in new old; do
      WORLD="$OLD"; [ $who = new ] && WORLD="$T/world$i.pt"
      echo "-- dreaming with the $who world model"
      scripts/patiently.sh "$PYTHON" scripts/train_actor.py --data "$D/minutes" --only $i \
        --reader "$READER" --world "$WORLD" --begin "$S3/s$i.pt" --seed $i --jam $jam \
        --steps 600 --check-every 200 --trust 0.5 --out "$T" --name $who$i
    done
  done

  draw() { "$PYTHON" scripts/draw.py examples/*.png --jam $jam --reader "$READER" --trust 0.5 "$@"; }
  echo "== jam $jam, drawing"
  draw --world "$OLD" --actor "$S3"/s?.pt --answer-key --out "$T/pictures/jammed"
  draw --world "$T"/world?.pt --actor "$S3"/s?.pt --out "$T/pictures/update_only"
  draw --world "$T"/world?.pt --actor "$T"/new?.pt --out "$T/pictures/new"
  draw --world "$OLD" --actor "$T"/old?.pt --out "$T/pictures/old"
done

echo "== how much a jam hurts, by joint and angle"
"$PYTHON" scripts/scan_jams.py --reader "$READER" --world "$OLD" --actor "$S3"/s?.pt --out "$RUNS/step4/scan"
for at in Pitch_-1.4 Wrist_Pitch_1.4 Wrist_Roll_-1.2; do
  "$PYTHON" scripts/draw.py examples/*.png --joint "${at%_*}" --jam="${at##*_}" --reader "$READER" \
    --trust 0.5 --world "$OLD" --actor "$S3"/s?.pt --answer-key --out "$RUNS/step4/joints/$at"
done
