#!/bin/sh
# Step 5: everything the videos need that is not a drawing from steps 3 and 4. Records real dreams
# before and after the practice, and draws 2026 and 2027 healthy, stuck, relearned and with the
# control. Run from the code folder, after step4.sh Pitch:-1.4. Then make the videos with film.py.
set -e
PYTHON=${PYTHON:-python}; DATA=${DATA:-data}; RUNS=${RUNS:-runs}; FILM=${FILM:-$RUNS/film}
export MUJOCO_GL=egl HF_HUB_DISABLE_PROGRESS_BARS=1
OLD="$RUNS/step2/change_past2_unroll10_s0.pt"; READER="$RUNS/reader.pt"; S3="$RUNS/step3"
T="$RUNS/step4/jamPitch-1.4"

"$PYTHON" scripts/record_dreams.py --data "$DATA/jamPitch-1.4/minutes" --only 2 --reader "$READER" \
  --world "$T/world2.pt" --actor "$S3/s2.pt" "$T/new2.pt" --out "$FILM/dreams.npz"
draw() { "$PYTHON" scripts/draw.py examples/2026.png examples/2027.png --reader "$READER" --trust 0.5 "$@"; }
draw --world "$OLD" --actor "$S3"/s?.pt --out "$FILM/years/healthy"
draw --joint Pitch --jam=-1.4 --world "$OLD" --actor "$S3"/s?.pt --answer-key --out "$FILM/years/jammed"
draw --joint Pitch --jam=-1.4 --world "$T"/world?.pt --actor "$T"/new?.pt --out "$FILM/years/new"
draw --joint Pitch --jam=-1.4 --world "$OLD" --actor "$T"/old?.pt --out "$FILM/years/old"
