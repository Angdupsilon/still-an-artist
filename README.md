# Still an Artist

A simulated SO-100 arm that draws any picture you show it. Then its elbow jams and the
drawing falls apart. It moves for about a minute, practises in its dreams, and draws again.

The question behind it: can a robot relearn only its own body while everything else stays
the same?

Everything here is in simulation. The lines come from ordinary image processing; only the
movement is learned.

## Status

| Step | Passes if | Result |
| --- | --- | --- |
| 1. See | the reader finds the pen to about 1 cm from 4 × 4 patches | **Passed: 0.71 cm** |
| 2. Predict | the world model beats copying the current latent over 10 steps | not started |
| 3. Dream | the arm draws a picture it never trained on | not started |
| 4. Jam | drawings recover after a minute of movement and new dreams | not started |

## How it works

- **Artist** (`artist.py`, rules only): groups a picture's colours, traces the borders,
  orders the strokes, and outputs dots 2.5 mm apart, each with the pen on or off.
- **Arm** (`sim.py`): the SO-100 in MuJoCo, one front camera set slightly to one side,
  10 commands per second. An action is a small change to the last joint command.
- **Random movement** (`babble.py`): the only source of data about the body.
- **Frozen ViT** (`encoder.py`): DINOv2-small. Its 256 patches are averaged down to 4 × 4.
- **Reader** (`reader.py`): a small network that turns those 16 patches into the pen's 3D
  position. The pen is the tip of the fixed jaw, which stays put when the gripper opens.

![Four test pictures and the strokes the artist plans for them](results/artist.png)

## Step 1: can it see its own hand?

The arm moved randomly for 400 episodes of 10 seconds. The last 60 episodes were held out
for testing. The camera image never contains the hand marker from the original model.

Average distance between the reader's guess and the true pen position:

| Training images | Linear, 4 × 4 | Reader, 4 × 4 | Reader, 8 × 8 |
| ---: | ---: | ---: | ---: |
| 300 | 2.38 cm | 2.27 cm | |
| 1,000 | 1.76 cm | 1.49 cm | |
| 3,000 | 1.36 cm | 1.08 cm | 1.01 cm |
| 10,000 | 1.15 cm | 0.83 cm | |
| 30,300 | 1.02 cm | **0.71 cm** | 0.64 cm |

Always guessing the average position is off by 14 cm. Reader numbers are averages of three
training runs, which differ by about 0.01 to 0.1 cm. Full numbers: `results/step1.json`.

- A few hundred images are not enough. It takes about 3,000 to reach 1 cm.
- 8 × 8 patches are 10% better for four times the tokens, so the project stays at 4 × 4.
- One guess in 20 is off by more than 1.6 cm. Close to the table (pen under 12 cm) it is one
  in 6, and with the gripper pointing straight down one in 5. Drawings should sit above 12 cm.
- At the elbow angles considered for the jam, the error is 0.67 cm (1.68 rad) and 0.80 cm
  (0.74 rad). Those frames come from a healthy arm passing through, not from a jammed one.
- The joint-angle prototype's reader was off by 0.4 cm and its arm by 0.6 cm. Expect the
  camera version to draw somewhat less accurately.

![Held-out frames: green ring is the true pen position, red cross is the guess](results/step1_overlay.jpg)

## Run it

```bash
uv venv -p 3.12 && uv pip install -e . pytest
.venv/bin/python -m pytest

# What the artist would draw
.venv/bin/python scripts/draw_preview.py examples/*.png

# Step 1, small enough for a laptop
.venv/bin/python scripts/collect.py --out data/smoke --episodes 40 --steps 50
.venv/bin/python scripts/train_reader.py --data data/smoke --out runs/smoke --sizes 0 --seeds 1
```

The full run used `--episodes 400 --steps 100` and took about 6 minutes on a DGX Spark. Set
`MUJOCO_GL=egl` there. `scripts/sync.sh <host>` copies the code over. The training
scripts cap their GPU memory and quit if the machine runs low, because the Sparks are shared.

## Credits

The SO-100 model in `assets/so100` is derived from The Robot Studio's SO-ARM100 and was copied
from ETH Zurich's Robot Learning homework 4. Its Apache 2.0 licence is in that folder.
