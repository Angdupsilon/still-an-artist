"""Step 3 (dream): teach the actor and critic inside the world model.

    python scripts/train_actor.py --data data/healthy --more data/healthy_more \\
        --reader runs/reader.pt --world runs/step2/change_past2_unroll10_s0.pt --out runs/step3

Step 4 (jam) adds --begin, to carry on from a trained actor and critic, --only, to use a single
episode of --data, and --jam, to lock the elbow in the progress drawings.

Dreams start from real frames of random movement and follow random lines. No picture is used.
At every check the arm also draws three simple shapes in the simulator, only to show progress:
nothing is learned from them, and the last weights are kept, not the ones that drew best.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from still_an_artist.actor import AHEAD, Actor, Critic
from still_an_artist.artist import SPACING, _join
from still_an_artist.data import Episodes, split
from still_an_artist.dream import Dreamer, Rules, random_lines
from still_an_artist.encoder import Encoder, load_latents, pick_device
from still_an_artist.guard import Guard, LowMemory
from still_an_artist.reader import load_reader
from still_an_artist.sim import Arm
from still_an_artist.studio import SHEET, Robot, perform, score
from still_an_artist.world_model import load_world_model


def shapes():
    """The practice sheet: a square with a circle in it, a star and a spiral."""
    ink = np.zeros(3, np.uint8)
    turn = np.linspace(0, 2 * np.pi, 200)[:, None]
    ring = lambda t: np.hstack([np.cos(t), np.sin(t)])
    square = 0.075 * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1.0]])
    star = 0.08 * ring(np.pi / 2 + np.arange(6)[:, None] * 0.8 * np.pi)
    spiral = np.linspace(0.005, 0.075, 200)[:, None] * ring(3 * turn)
    return dict(square=_join([(square, ink), (0.045 * ring(turn), ink)], SPACING),
                star=_join([(star, ink)], SPACING), spiral=_join([(spiral, ink)], SPACING))


class Starts:
    """Moments of random movement to begin a dream from."""

    def __init__(self, data, episodes, past, horizon):
        self.data, self.past, self.horizon = data, past, horizon
        pen = data.state["pen"][list(episodes)].cpu()
        e, t = torch.meshgrid(torch.as_tensor(list(episodes)), torch.arange(data.steps), indexing="ij")
        ready = t >= past - 1
        near = ((pen - torch.tensor(SHEET)).abs() < torch.tensor([0.06, 0.11, 0.11])).all(-1)
        pairs = torch.stack([e, t], -1)
        self.all, self.near = pairs[ready], pairs[ready & near]

    def draw(self, count, generator=None):
        """Half from anywhere, half from around the sheet."""
        pick = lambda x, n: x[torch.randint(len(x), (n,), generator=generator)]
        e, t = torch.cat([pick(self.all, count - count // 2), pick(self.near, count // 2)]).T
        latents = self.data.latents(e[:, None], t[:, None] + torch.arange(1 - self.past, 1))
        e, t = e.to(latents.device), t.to(latents.device)
        return latents, self.data.state["action"][e, t - 1], self.data.state["command"][e, t]


class Both:
    """Half the dreams from one set of moments, half from another."""

    def __init__(self, one, other):
        self.one, self.other = one, other

    def draw(self, count, generator=None):
        parts = zip(self.one.draw(count - count // 2, generator), self.other.draw(count // 2, generator))
        return tuple(torch.cat(p) for p in parts)


def jaw_goals(jaw, count):
    """Mostly stay open or closed, sometimes switch."""
    flips = torch.rand(len(jaw), count, device=jaw.device) < 0.04
    return ((jaw > 0.5)[:, None] ^ (flips.cumsum(1) % 2 == 1)).float()


@torch.no_grad()
def check_dreams(dreamer, actor, starts, batches=4, size=256):
    """Distance from the dot at each step of dreams from held-out episodes, against an arm that
    holds still."""
    still = lambda z, pens, dots, last: torch.zeros(len(z), 5, device=z.device)
    generator, totals = torch.Generator().manual_seed(0), [0, 0]
    with torch.random.fork_rng(devices=[0] if torch.cuda.is_available() else []):
        torch.manual_seed(0)
        for _ in range(batches):
            latents, last, command = starts.draw(size, generator)
            z = dreamer.world.normalize(latents)
            dots = random_lines(dreamer.read(z[:, -1]), dreamer.rules.horizon + AHEAD)
            jaw = jaw_goals(command[:, 5], dreamer.rules.horizon)
            for i, who in enumerate((actor, still)):
                totals[i] += dreamer.dream(who, z, last, command, dots, jaw)[2].mean(0) / batches
    return [t.tolist() for t in totals]


def train(args, guard, log):
    device = pick_device()
    reader, saved = load_reader(args.reader, device)
    world, _ = load_world_model(args.world, device)
    world.requires_grad_(False)
    data = Episodes([args.data, *args.more], saved["grid"], device)
    count = len(load_latents(args.data, saved["grid"]))
    parts = {k: list(range(count)[s]) for k, s in split(count).items()}
    if args.only is not None:
        parts = dict(train=[args.only], val=[args.only])
    rules = Rules(horizon=args.horizon, sudden=args.sudden, stretch=args.stretch)
    starts = Starts(data, parts["train"] + list(range(count, len(data))), world.past, args.horizon)
    val = Starts(data, parts["val"], world.past, args.horizon)
    dreamer = Dreamer(world, reader, rules)
    log(f"{len(starts.all):,} starting moments, {len(starts.near):,} of them near the sheet")
    if args.memories:
        past = Episodes(args.memories, saved["grid"], device)
        starts = Both(starts, Starts(past, range(len(past)), world.past, args.horizon))
        log(f"and {len(starts.other.all):,} from memory")

    torch.manual_seed(args.seed)
    size = dict(tokens=data.tokens, dim=data.dim, past=world.past)
    actor, critic, slow = (Net(**size).to(device) for Net in (Actor, Critic, Critic))
    if args.begin:
        old = torch.load(args.begin, map_location=device, weights_only=True)
        actor.load_state_dict(old["state"]), critic.load_state_dict(old["critic"])
    slow.load_state_dict(critic.state_dict())
    slow.requires_grad_(False)
    nets = dict(actor=actor, critic=critic, slow=slow)
    opts = {k: torch.optim.AdamW(nets[k].parameters(), lr=args.lr, weight_decay=0.01)
            for k in ("actor", "critic")}
    ramp = lambda s: min(1, (s + 1) / 200) * (1 - 0.9 * s / args.steps)
    plans = {k: torch.optim.lr_scheduler.LambdaLR(o, ramp) for k, o in opts.items()}
    keep = {**nets, **{f"opt_{k}": o for k, o in opts.items()},
            **{f"plan_{k}": p for k, p in plans.items()}}

    name = args.name or f"s{args.seed}"
    resume_at, history, first = args.out / f"{name}.resume", [], 1
    if resume_at.exists():
        old = torch.load(resume_at, map_location=device, weights_only=True)
        for k, part in keep.items():
            part.load_state_dict(old[k])
        first, history = old["step"] + 1, old["history"]
        log(f"  picking up after step {old['step']}")

    def save(step):
        torch.save({k: v.state_dict() for k, v in keep.items()} | dict(step=step, history=history),
                   resume_at)

    encoder, arms, sheet = Encoder(device=device), None, shapes()

    def check(step):
        nonlocal arms
        dream, still = check_dreams(dreamer, actor, val)
        arms = arms or [Arm(jam=args.jam) for _ in sheet]
        records = perform(arms, list(sheet.values()), Robot(encoder, world, reader, actor, args.trust))
        drawn = {k: score(r) for k, r in zip(sheet, records)}
        history.append(dict(step=step, dream=dream, still=still, drawn=drawn))
        mean = lambda k: np.mean([d[k] for d in drawn.values()])
        roll = np.mean([np.abs(r["command"][:, 4]).max() for r in records])
        log(f"  step {step:5d}  dream {dream[0]:.2f} -> {dream[-1]:.2f} cm (still {still[-1]:.2f})  "
            f"drawn: off {mean('off'):.2f}, line {mean('line'):.2f}, missed {mean('missed'):.2f} cm, "
            f"shake {mean('shake_deg'):.2f} deg, roll {roll:.2f} rad  {time.time() - began:.0f} s")

    began = time.time()
    amp = dict(device_type="cuda", dtype=torch.bfloat16, enabled=device == "cuda")
    if first == 1:
        check(0)
    for step in range(first, args.steps + 1):
        try:
            guard.check()
        except LowMemory:
            save(step - 1)
            raise
        latents, last, command = starts.draw(args.batch)
        z = world.normalize(latents)
        with torch.no_grad():
            dots = random_lines(dreamer.read(z[:, -1]), args.horizon + AHEAD)
        with torch.autocast(**amp):
            seen, rewards, _ = dreamer.dream(actor, z, last, command, dots,
                                             jaw_goals(command[:, 5], args.horizon))
            values = torch.stack([slow(*s) for s in seen[1:]], 1).float()
        worth = dreamer.returns(rewards, values)
        opts["actor"].zero_grad(set_to_none=True)
        (-worth.mean()).backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
        opts["actor"].step()

        with torch.autocast(**amp):
            guess = torch.stack([critic(*(x.detach() for x in s)) for s in seen[:-1]], 1).float()
        opts["critic"].zero_grad(set_to_none=True)
        (guess - worth.detach()).square().mean().backward()
        torch.nn.utils.clip_grad_norm_(critic.parameters(), 10.0)
        opts["critic"].step()
        for p in plans.values():
            p.step()
        with torch.no_grad():
            for a, b in zip(slow.parameters(), critic.parameters()):
                a.lerp_(b, 0.02)
        if step % args.check_every == 0 or step == args.steps:
            check(step)
            save(step)

    details = dict(seed=args.seed, steps=args.steps, world=str(args.world), reader=str(args.reader),
                   rules=vars(rules), trust=args.trust, jam=args.jam,
                   begin=args.begin and str(args.begin), only=args.only, data=str(args.data),
                   memories=[str(m) for m in args.memories or []])
    (args.out / f"{name}.json").write_text(json.dumps(dict(**details, history=history), indent=1))
    torch.save(dict(config=actor.config, state=actor.state_dict(), critic=critic.state_dict(),
                    **details), args.out / f"{name}.pt")
    resume_at.unlink()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--more", type=Path, nargs="*", default=[])
    p.add_argument("--reader", type=Path, required=True)
    p.add_argument("--world", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--begin", type=Path, help="carry on from this trained actor and critic")
    p.add_argument("--only", type=int, help="use just this episode of --data")
    p.add_argument("--memories", type=Path, nargs="*",
                   help="earlier movement, from before the jam, to begin half of the dreams from")
    p.add_argument("--jam", type=float, help="lock the elbow at this angle in progress drawings")
    p.add_argument("--name", help="file name for this run; the seed if left out")
    p.add_argument("--horizon", type=int, default=Rules.horizon, help="steps per dream")
    p.add_argument("--sudden", type=float, default=Rules.sudden, help="penalty for sudden moves")
    p.add_argument("--stretch", type=float, default=Rules.stretch,
                   help="penalty for nearing the edge of the practised poses")
    p.add_argument("--trust", type=float, default=1.0,
                   help="weight of a new frame against the expected one, in the drawing checks")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--check-every", type=int, default=500)
    p.add_argument("--cap-gb", type=float, default=4, help="most GPU memory we may use")
    p.add_argument("--min-free-gb", type=float, default=6,
                   help="save and quit if the whole machine has less than this left")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / f"{args.name or f's{args.seed}'}.pt").exists():
        print("already trained")
        return
    try:
        train(args, Guard(args.cap_gb, args.min_free_gb), lambda *a: print(*a, flush=True))
    except LowMemory as reason:
        print(f"stopped: {reason}. It will continue when run again.", flush=True)
        sys.exit(75)


if __name__ == "__main__":
    main()
