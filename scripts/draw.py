"""Let the trained arm draw pictures in the simulator, from camera frames alone.

    python scripts/draw.py examples/*.png --reader runs/reader.pt \\
        --world runs/step2/change_past2_unroll10_s0.pt --actor runs/step3/s0.pt --out runs/drawings

Saves one image per picture (wanted | drawn) and the scores. --shapes draws the practice
shapes instead, for tuning without touching the test pictures.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from still_an_artist.actor import load_actor
from still_an_artist.artist import draw
from still_an_artist.encoder import Encoder, pick_device
from still_an_artist.guard import Guard
from still_an_artist.reader import load_reader
from still_an_artist.sim import ARM_JOINTS, Arm
from still_an_artist.studio import AnswerKey, Robot, Told, perform, picture, score
from still_an_artist.world_model import load_world_model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("pictures", type=Path, nargs="*")
    p.add_argument("--shapes", action="store_true")
    p.add_argument("--reader", type=Path)
    p.add_argument("--world", type=Path, nargs="*", help="one for all actors, or one for each")
    p.add_argument("--actor", type=Path, nargs="*", default=[])
    p.add_argument("--trust", type=float, nargs="*", default=[1.0],
                   help="weight of a new frame against the one the world model expected")
    p.add_argument("--jam", type=float, help="lock a joint at this angle (rad)")
    p.add_argument("--joint", default="Elbow", choices=ARM_JOINTS, help="which joint --jam locks")
    p.add_argument("--answer-key", action="store_true",
                   help="also draw with a controller that is told the joint angles")
    p.add_argument("--told", action="store_true",
                   help="tell the actors the pen's true position instead of the reader's guess")
    p.add_argument("--out", type=Path, default=Path("runs/drawings"))
    args = p.parse_args()

    if args.shapes:
        from train_actor import shapes
        drawings = shapes()
    else:
        drawings = {path.stem: draw(path) for path in args.pictures}
    arms, robots = [Arm(jam=args.jam, joint=args.joint) for _ in drawings], {}
    if args.answer_key:
        robots["answer_key"] = lambda: AnswerKey(arms)
    if args.actor:
        Guard(cap_gb=2, min_free_gb=6, start_gb=10)
        device = pick_device()
        encoder = Encoder(device=device)
        reader = load_reader(args.reader, device)[0]
        worlds = [load_world_model(w, device)[0] for w in args.world]
        if len(worlds) == 1:
            worlds *= len(args.actor)
        for path, world in zip(args.actor, worlds, strict=True):
            for trust in args.trust:
                name = path.stem + (f"_trust{trust:g}" if len(args.trust) > 1 else "")
                kind = (lambda *parts: Told(arms, *parts)) if args.told else Robot
                robots[name] = lambda path=path, world=world, trust=trust, kind=kind: kind(
                    encoder, world, reader, load_actor(path, device)[0], trust)

    args.out.mkdir(parents=True, exist_ok=True)
    results = {}
    for who, make in robots.items():
        records = perform(arms, list(drawings.values()), make())
        results[who] = {k: score(r) for k, r in zip(drawings, records)}
        for k, r in zip(drawings, records):
            Image.fromarray(np.hstack([picture(r, True), picture(r)])).save(args.out / f"{who}_{k}.png")
            np.savez_compressed(args.out / f"{who}_{k}.npz", dots=r["plan"].dots, down=r["plan"].score,
                                **{n: r[n] for n in ("pen", "ink", "seen", "command", "qpos")})
        print(who)
        for k, s in results[who].items():
            print(f"  {k:8s}" + "  ".join(f"{n} {v:.2f}" for n, v in s.items()))
    (args.out / "scores.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
