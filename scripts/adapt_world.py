"""Step 4 (jam): update the world model on one minute of movement with the jammed arm.

    python scripts/adapt_world.py --world runs/step2/change_past2_unroll10_s0.pt \\
        --reader runs/reader.pt --minutes data/jam1.68/minutes --only 0 \\
        --test data/jam1.68/test --out runs/step4/jam1.68/world0.pt

It carries on from the healthy weights with the same loss as before: the error of whole dreams.
Only the 2,688 weights that read actions change. What the arm looks like is still true after a
jam; what a command does to it is not. (--learn all frees every weight, and overfits a minute.) --test is separate movement of the jammed arm, used only to score.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import torch
from train_world import HORIZON, Windows, score

from still_an_artist.data import Episodes
from still_an_artist.encoder import pick_device
from still_an_artist.guard import Guard, LowMemory
from still_an_artist.reader import load_reader
from still_an_artist.sim import in_workspace
from still_an_artist.world_model import load_world_model


class Inside(Windows):
    """Only stretches where the hand stays in the space the reader was trained on."""

    def starts(self, stride=1):
        starts = super().starts(stride)
        return starts[in_workspace(self.cut_pen(starts).cpu().numpy()).all(1)]

    def cut_pen(self, starts):
        e, t = starts[:, :1], starts[:, 1:] + torch.arange(self.horizon + 1)
        return self.data.state["pen"][e.to(self.data.device), t.to(self.data.device)]


def adapt(model, windows, steps, batch, lr, guard=None, check=None, every=0, resume_at=None,
          learn="actions"):
    """Fine-tune in place: only how it reads actions, or all of it."""
    model.requires_grad_(learn == "all")
    model.embed_action.requires_grad_(True)
    weights = [w for w in model.parameters() if w.requires_grad]
    opt = torch.optim.AdamW(weights, lr=lr, weight_decay=0)
    ramp = lambda s: min(1, (s + 1) / 50) * (1 - 0.95 * s / steps)
    schedule = torch.optim.lr_scheduler.LambdaLR(opt, ramp)
    amp = dict(device_type="cuda", dtype=torch.bfloat16, enabled=windows.data.device == "cuda")
    starts, first = windows.starts(), 1
    keep = dict(model=model, opt=opt, schedule=schedule)
    if resume_at and resume_at.exists():
        old = torch.load(resume_at, map_location=windows.data.device, weights_only=True)
        for k, part in keep.items():
            part.load_state_dict(old[k])
        first = old["step"] + 1
        print(f"  picking up after step {old['step']}", flush=True)
    for step in range(first, steps + 1):
        try:
            if guard:
                guard.check()
        except LowMemory:
            torch.save({k: v.state_dict() for k, v in keep.items()} | dict(step=step - 1), resume_at)
            raise
        model.train()
        frames, actions, _ = windows.cut(starts[torch.randint(len(starts), (batch,))])
        z = model.normalize(frames)
        with torch.autocast(**amp):
            dream = model.dream(z[:, :model.past], actions)
            loss = (dream.float() - z[:, model.past:]).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(weights, 1.0)
        opt.step()
        schedule.step()
        if every and step % every == 0:
            check(step, loss.item())
    return model.eval()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--world", type=Path, required=True)
    p.add_argument("--reader", type=Path, required=True)
    p.add_argument("--minutes", type=Path, required=True)
    p.add_argument("--only", type=int, default=0, help="which minute")
    p.add_argument("--test", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--learn", choices=["actions", "all"], default="actions",
                   help="update only the weights that read actions, or every weight")
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-3)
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
    exam = Inside(test, range(len(test)), world.past, HORIZON)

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
    args.out.parent.mkdir(parents=True, exist_ok=True)
    resume_at = args.out.with_suffix(".resume")
    adapt(world, windows, args.steps, args.batch, args.lr, guard, check, args.check_every, resume_at,
          args.learn)
    results["after"] = report("after")

    details = dict(minutes=os.path.relpath(args.minutes), only=args.only, begin=os.path.relpath(args.world),
                   steps=args.steps, lr=args.lr, learn=args.learn, batch=args.batch, predict=old["predict"])
    args.out.with_suffix(".json").write_text(json.dumps(dict(**details, **results, history=history)))
    torch.save(dict(config=world.config, state=world.state_dict(), **details), args.out)
    resume_at.unlink(missing_ok=True)


if __name__ == "__main__":
    try:
        main()
    except LowMemory as reason:
        print(f"stopped: {reason}. It will continue when run again.", flush=True)
        sys.exit(75)
