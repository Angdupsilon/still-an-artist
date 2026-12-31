"""How much does a jam hurt the arm before it relearns anything, at each elbow angle?

    python scripts/scan_jams.py --reader runs/reader.pt \\
        --world runs/step2/change_past2_unroll10_s0.pt --actor runs/step3/s?.pt --out runs/step4

Uses the practice shapes, so the test pictures stay out of any choice made from it.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from train_actor import shapes

from still_an_artist.actor import load_actor
from still_an_artist.encoder import Encoder, pick_device
from still_an_artist.guard import Guard
from still_an_artist.reader import load_reader
from still_an_artist.sim import Arm
from still_an_artist.studio import AnswerKey, Robot, perform, score
from still_an_artist.world_model import load_world_model

ANGLES = [None, 0.5, 0.74, 0.9, 1.1, 1.3, 1.5, 1.68, 1.9, 2.1, 2.3]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--reader", type=Path, required=True)
    p.add_argument("--world", type=Path, required=True)
    p.add_argument("--actor", type=Path, nargs="+", required=True)
    p.add_argument("--trust", type=float, default=0.5)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    Guard(cap_gb=2, min_free_gb=6, start_gb=10)
    device, sheet, out = pick_device(), shapes(), {}
    encoder = Encoder(device=device)
    reader, world = load_reader(args.reader, device)[0], load_world_model(args.world, device)[0]
    for jam in ANGLES:
        arms = [Arm(jam=jam) for _ in sheet]
        robots = dict(answer_key=AnswerKey(arms))
        for path in args.actor:
            robots[path.stem] = Robot(encoder, world, reader, load_actor(path, device)[0], args.trust)
        row = out[str(jam)] = {
            who: [score(r) for r in perform(arms, list(sheet.values()), robot)]
            for who, robot in robots.items()}
        print(jam, {who: round(np.mean([s["off"] for s in found]), 2) for who, found in row.items()},
              flush=True)
        for arm in arms:
            arm.close()
    (args.out / "scan.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main()
