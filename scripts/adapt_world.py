"""Step 4 (jam): update the world model on one minute of movement with the jammed arm.

    python scripts/adapt_world.py --world runs/step2/change_past2_unroll10_s0.pt \\
        --reader runs/reader.pt --minutes data/jam1.68/minutes --only 0 \\
        --test data/jam1.68/test --out runs/step4/jam1.68/world0.pt

It carries on from the healthy weights with the same loss as before: the error of whole dreams.
Nothing else is learned, and the scale of the latents stays as it was, so the reader and the
actor still understand them. --test is separate movement of the jammed arm, used only to score.
"""

import argparse
import json
import sys
from pathlib import Path

import torch
from train_world import HORIZON, Windows, score

from still_an_artist.data import Episodes
from still_an_artist.encoder import pick_device
from still_an_artist.guard import Guard, LowMemory
from still_an_artist.reader import load_reader
from still_an_artist.world_model import load_world_model


def adapt(model, windows, steps, batch, lr, guard=None, check=None, every=0):
    """Fine-tune in place."""
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0)
    ramp = lambda s: min(1, (s + 1) / 50) * (1 - 0.95 * s / steps)
    schedule = torch.optim.lr_scheduler.LambdaLR(opt, ramp)
    amp = dict(device_type="cuda", dtype=torch.bfloat16, enabled=windows.data.device == "cuda")
    starts = windows.starts()
    for step in range(1, steps + 1):
        if guard:
            guard.check()
        model.train()
        frames, actions, _ = windows.cut(starts[torch.randint(len(starts), (batch,))])
        z = model.normalize(frames)
        with torch.autocast(**amp):
            dream = model.dream(z[:, :model.past], actions)
            loss = (dream.float() - z[:, model.past:]).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        schedule.step()
        if every and step % every == 0:
            check(step, float(loss))
    return model.eval()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--world", type=Path, required=True)
    p.add_argument("--reader", type=Path, required=True)
    p.add_argument("--minutes", type=Path, required=True)
    p.add_argument("--only", type=int, default=0, help="which minute")
    p.add_argument("--test", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--check-every", type=int, default=0, help="score on --test as it goes")
    p.add_argument("--cap-gb", type=float, default=4, help="most GPU memory we may use")
    p.add_argument("--min-free-gb", type=float, default=6)
    args = p.parse_args()
    if args.out.exists():
        print("already trained")
        return

    guard, device = Guard(args.cap_gb, args.min_free_gb), pick_device()
    torch.manual_seed(args.only)
    reader, saved = load_reader(args.reader, device)
    world, old = load_world_model(args.world, device)
    minute, test = (Episodes(f, saved["grid"], device) for f in (args.minutes, args.test))
    windows = Windows(minute, [args.only], world.past, HORIZON)
    exam = Windows(test, range(len(test)), world.past, HORIZON)

    def report(name):
        world.eval()
        found = score(world, reader, exam)
        line = lambda k: f"{k['mse'][0]:.3f} -> {k['mse'][-1]:.3f}, pen {k['pen_cm'][0]:.2f} -> {k['pen_cm'][-1]:.2f} cm"
        print(f"  {name}: latent {line(found['all']['model'])}", flush=True)
        return found

    print(f"{args.minutes} minute {args.only}: {minute.steps - 1} commands, {len(windows.starts())} "
          f"windows; scored on {len(exam.starts(5))} other dreams", flush=True)
    results = dict(before=report("before"))
    history = []
    check = lambda step, loss: history.append((step, loss, report(f"step {step}, loss {loss:.3f}")["all"]["model"]))
    adapt(world, windows, args.steps, args.batch, args.lr, guard, check, args.check_every)
    results["after"] = report("after")

    details = dict(minutes=str(args.minutes), only=args.only, begin=str(args.world),
                   steps=args.steps, lr=args.lr, batch=args.batch, predict=old["predict"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(dict(**details, **results, history=history)))
    torch.save(dict(config=world.config, state=world.state_dict(), **details), args.out)


if __name__ == "__main__":
    try:
        main()
    except LowMemory as reason:
        print(f"stopped: {reason}. It will start again.", flush=True)
        sys.exit(75)
