"""How much does a jam hurt the arm before it relearns anything, by joint and angle?

    python scripts/scan_jams.py --reader runs/reader.pt \\
        --world runs/step2/change_past2_unroll10_s0.pt --actor runs/step3/s?.pt \\
        --joint Pitch Wrist_Pitch --out runs/step4/scan

Uses the practice shapes, so the test pictures stay out of any choice made from it. Saves each
joint's scores, and what every actor drew.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from train_actor import shapes

from still_an_artist.actor import load_actor
from still_an_artist.encoder import Encoder, pick_device
from still_an_artist.guard import Guard
from still_an_artist.reader import load_reader
from still_an_artist.sim import Arm
from still_an_artist.studio import AnswerKey, Robot, perform, picture, score
from still_an_artist.world_model import load_world_model

# Where the whole sheet can still be reached, or nearly. With the base (Rotation) locked it never
# can: a controller told everything misses by 3 to 10 cm, so there is nothing to relearn.
ANGLES = dict(
    Elbow=[None, 0.5, 0.74, 0.9, 1.1, 1.3, 1.5, 1.68, 1.9, 2.1, 2.3],
    Pitch=[-2.2, -2.1, -2.0, -1.9, -1.8, -1.7, -1.6, -1.5, -1.4],
    Wrist_Pitch=[-0.5, -0.3, 0.0, 0.3, 0.6, 0.9, 1.2, 1.4],
    Wrist_Roll=[-1.2, -0.6, 0.6, 1.2],
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--reader", type=Path, required=True)
    p.add_argument("--world", type=Path, required=True)
    p.add_argument("--actor", type=Path, nargs="+", required=True)
    p.add_argument("--joint", nargs="+", default=list(ANGLES), choices=list(ANGLES))
    p.add_argument("--trust", type=float, default=0.5)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    guard = Guard(cap_gb=2, min_free_gb=6, start_gb=10)
    device, sheet = pick_device(), shapes()
    encoder = Encoder(device=device)
    reader, world = load_reader(args.reader, device)[0], load_world_model(args.world, device)[0]
    actors = {path.stem: load_actor(path, device)[0] for path in args.actor}
    args.out.mkdir(parents=True, exist_ok=True)
    for joint in args.joint:
        out = {}
        for jam in ANGLES[joint]:
            guard.check()
            arms = [Arm(jam=jam, joint=joint) for _ in sheet]
            row = out[str(jam)] = {}
            for who in ("answer_key", *actors):
                robot = (AnswerKey(arms) if who == "answer_key"
                         else Robot(encoder, world, reader, actors[who], args.trust))
                records = perform(arms, list(sheet.values()), robot)
                row[who] = [score(r) for r in records]
                drawn = np.hstack([picture(r, pixels=240) for r in records])
                Image.fromarray(drawn).save(args.out / f"{joint}_{jam}_{who}.png")
            show = lambda k: " ".join(f"{np.mean([s[k] for s in row[a]]):.2f}" for a in actors)
            key = np.mean([s["off"] for s in row["answer_key"]])
            print(f"{joint} {jam}: off {show('off')}, line {show('line')}, reader {show('reader')}, "
                  f"told everything {key:.2f}", flush=True)
            for arm in arms:
                arm.close()
        (args.out / f"{joint}.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main()
