"""Step 2 (predict): does the world model beat copying the current latent over 10 steps?

    python scripts/train_world.py --data data/healthy --reader runs/step1/reader.pt --out runs/step2

Trains each version ("change" and "next") on the same data, then lets it dream 10 steps on
held-out episodes, feeding its own predictions back in. Scores are:

    mse     latent error; 1 is no better than always guessing the average latent
    pen_cm  distance between the true pen and where the frozen reader finds it in the dream
"""

import argparse
import copy
import json
import time
from pathlib import Path

import torch

from still_an_artist.data import load, split
from still_an_artist.encoder import pick_device
from still_an_artist.reader import load_reader
from still_an_artist.world_model import WorldModel

HORIZON = 10
SLOW_CM = 0.4  # per step; windows slower than this look like drawing


class Windows:
    """Short stretches cut from whole episodes."""

    def __init__(self, latents, state, part, past, horizon):
        self.z, self.past, self.horizon = latents[part], past, horizon
        self.action, self.pen = state["action"][part], state["pen"][part]

    def starts(self, stride=1):
        """Every (episode, newest real frame) that leaves room for the past and the future."""
        episodes, frames = self.z.shape[:2]
        t = torch.arange(self.past - 1, frames - self.horizon, stride)
        return torch.cartesian_prod(torch.arange(episodes), t).to(self.z.device)

    def cut(self, starts):
        e, t = starts[:, :1], starts[:, 1:]
        at = lambda a, b: t + torch.arange(a, b, device=t.device)
        frames = self.z[e, at(1 - self.past, self.horizon + 1)]
        actions = self.action[e, at(1 - self.past, self.horizon)]
        return frames, actions, self.pen[e, at(0, self.horizon + 1)]


@torch.no_grad()
def score(model, reader, windows, stride=5, batch=512):
    """Average error at each of the dream's steps, for the model and the simple baselines."""
    model.eval()
    past, sums, slow, count = model.past, {}, {}, [0, 0]
    generator = torch.Generator().manual_seed(0)
    for starts in windows.starts(stride).split(batch):
        frames, actions, pen = windows.cut(starts)
        z = model.normalize(frames)
        now, future = z[:, past - 1:past], z[:, past:]
        shuffled = actions[torch.randperm(len(actions), generator=generator)]
        dreams = dict(
            model=model.dream(z[:, :past], actions),
            copy=now.expand_as(future),
            average=torch.zeros_like(future),
            wrong_actions=model.dream(z[:, :past], shuffled),
            real=future,  # the reader's own error on real frames: the best pen_cm possible
        )
        is_slow = (pen.diff(dim=1).norm(dim=-1).mean(1) * 100) < SLOW_CM
        for name, dream in dreams.items():
            mse = (dream - future).square().mean((2, 3))
            cm = (reader(model.restore(dream)) - pen[:, 1:]).norm(dim=-1) * 100
            both = torch.stack([mse, cm])  # (2, B, H)
            sums[name] = sums.get(name, 0) + both.sum(1)
            slow[name] = slow.get(name, 0) + both[:, is_slow].sum(1)
        count[0] += len(starts)
        count[1] += int(is_slow.sum())
    unpack = lambda total, n: {
        k: dict(mse=(v[0] / n).tolist(), pen_cm=(v[1] / n).tolist()) for k, v in total.items()
    }
    return dict(all=unpack(sums, count[0]), slow=unpack(slow, max(1, count[1])), windows=count)


def train(model, reader, windows, val, args, log):
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, args.lr, total_steps=args.steps, pct_start=0.05
    )
    amp = dict(device_type="cuda", dtype=torch.bfloat16, enabled=windows.z.is_cuda)
    starts, best, best_state, running = windows.starts(), float("inf"), None, []
    began = time.time()
    for step in range(1, args.steps + 1):
        model.train()
        pick = torch.randint(len(starts), (args.batch,), device=starts.device)
        frames, actions, _ = windows.cut(starts[pick])
        z = model.normalize(frames)
        with torch.autocast(**amp):
            dream = model.dream(z[:, :model.past], actions)
            loss = (dream.float() - z[:, model.past:]).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        schedule.step()
        running.append(loss.detach())
        if step % args.check_every == 0 or step == args.steps:
            mse = score(model, reader, val, stride=10)["all"]["model"]["mse"]
            mean = sum(mse) / len(mse)
            log(f"  step {step:6d}  train {torch.stack(running).mean():.4f}  val 1-step "
                f"{mse[0]:.4f}  val 10-step {mse[-1]:.4f}  {time.time() - began:.0f} s")
            running = []
            if mean < best:
                best, best_state = mean, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model.eval()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--more", type=Path, nargs="*", default=[],
                   help="extra folders used only for training")
    p.add_argument("--reader", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--predict", nargs="+", default=["change", "next"], choices=["change", "next"])
    p.add_argument("--past", type=int, default=2)
    p.add_argument("--unroll", type=int, default=1, help="dream steps inside the training loss")
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--check-every", type=int, default=1000)
    p.add_argument("--gpu-fraction", type=float, default=0.08)
    args = p.parse_args()

    device = pick_device()
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(args.gpu_fraction)
    args.out.mkdir(parents=True, exist_ok=True)
    log = lambda *a: print(*a, flush=True)

    reader, saved = load_reader(args.reader, device)
    latents, state = load(args.data, saved["grid"], device)
    parts = split(len(latents))
    windows = Windows(latents, state, parts["train"], args.past, args.unroll)
    val, test = (Windows(latents, state, parts[k], args.past, HORIZON) for k in ("val", "test"))
    for folder in args.more:
        z, extra = load(folder, saved["grid"], device)
        windows.z = torch.cat([windows.z, z])
        windows.action = torch.cat([windows.action, extra["action"]])
        windows.pen = torch.cat([windows.pen, extra["pen"]])
    log(f"{len(windows.starts())} training windows, {len(test.starts(5))} test dreams on {device}")

    for seed in args.seeds:
        for predict in args.predict:
            torch.manual_seed(seed)  # both versions see the same weights and batches
            tokens, dim = latents.shape[2:]
            model = WorldModel(predict, tokens=tokens, dim=dim, past=args.past).to(device)
            model.set_scale(windows.z, windows.action)
            log(f"{predict}, seed {seed}, {sum(q.numel() for q in model.parameters()):,} weights")
            train(model, reader, windows, val, args, log)
            result = score(model, reader, test)
            for name, r in result["all"].items():
                log(f"  {name:14s} mse {r['mse'][0]:.3f} -> {r['mse'][-1]:.3f}   "
                    f"pen {r['pen_cm'][0]:.2f} -> {r['pen_cm'][-1]:.2f} cm")
            name = f"{predict}_past{args.past}_unroll{args.unroll}_s{seed}"
            details = dict(predict=predict, seed=seed, past=args.past, unroll=args.unroll,
                           steps=args.steps)
            (args.out / f"{name}.json").write_text(json.dumps(dict(**details, test=result)))
            torch.save(dict(config=model.config, state=model.state_dict(), **details),
                       args.out / f"{name}.pt")


if __name__ == "__main__":
    main()
