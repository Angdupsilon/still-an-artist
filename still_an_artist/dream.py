"""Practice without the arm: the actor follows random lines inside the world model's dreams.

It never sees a picture, or the simulator, while it learns.
"""

from dataclasses import dataclass

import torch

from .actor import AHEAD, apply
from .babble import HIGH, LOW
from .sim import WORKSPACE


@dataclass
class Rules:
    horizon: int = 10
    sudden: float = 0.5  # penalty for changing the action between steps
    stretch: float = 0.5  # penalty for nearing the edge of the poses it has practised
    discount: float = 0.95
    trace: float = 0.95  # how far the dream's own rewards are trusted over the critic


def random_lines(pen, count):
    """(B, count, 3) dots, 0 to 5 mm apart, starting near each pen: curves and corners, half of
    them flat like a drawing and half in any direction, as when travelling to one."""
    b, device = len(pen), pen.device
    uniform = lambda *s: torch.rand(*s, device=device)
    normal = lambda *s: torch.randn(*s, device=device)

    speed, kind = torch.full((b, 1), 0.0025, device=device), uniform(b, 1)
    speed = torch.where(kind < 0.15, 0.0, speed)  # waiting on a dot
    speed = torch.where(kind > 0.7, 0.005 * uniform(b, 1), speed)

    corners = (uniform(b, count) < 0.06) * uniform(b, count) * 2 * torch.pi
    bend = 0.2 * normal(b, 1)
    heading = 2 * torch.pi * uniform(b, 1) + (bend + corners).cumsum(1)
    # Two directions that span the line's plane: across and up, or anything.
    flat = torch.eye(3, device=device)[1:].expand(b, 2, 3)
    tilted = torch.linalg.qr(normal(b, 3, 2)).Q.transpose(1, 2)
    plane = torch.where(uniform(b, 1, 1) < 0.5, flat, tilted)
    step = torch.stack([heading.cos(), heading.sin()], -1) @ plane * speed[..., None]

    away = torch.nn.functional.normalize(normal(b, 3), dim=1)
    away = away * (0.007 * -torch.log(uniform(b, 1).clamp_min(1e-3))).clamp(max=0.04)
    low, high = (pen.new_tensor(x) for x in WORKSPACE)
    return ((pen + away)[:, None] + step.cumsum(1)).clamp(low, high)


class Dreamer:
    """Runs the actor inside the world model. Everything stays differentiable, so the actor
    learns from how each action changed the dream, not from trial and error."""

    def __init__(self, world, reader, rules=Rules()):
        self.world, self.reader, self.rules = world, reader, rules

    def read(self, z):
        return self.reader(self.world.restore(z.float()))

    def dream(self, actor, z, last, command, dots, jaw_goal):
        """z: (B, past, ...) real latents to start from; last: the action between them; dots:
        (B, H + AHEAD, 3), the first being where to be after one step; jaw_goal: (B, H).
        Returns what was seen at each of the H + 1 moments, the H rewards, and the H
        distances from the dot (cm)."""
        pens, seen, rewards, gaps = self.read(z), [], [], []
        middle, reach = (command.new_tensor(x) for x in ((LOW + HIGH) / 2, (HIGH - LOW) / 2))
        for h in range(self.rules.horizon):
            now = (z, pens, dots[:, h : h + AHEAD], last)
            seen.append(now)
            command, action = apply(command, actor(*now).float(), jaw_goal[:, h])
            nxt = self.world(z, torch.stack([last, action], 1)).float()
            z = torch.cat([z[:, 1:], nxt[:, None]], 1)
            pens = torch.cat([pens[:, 1:], self.read(nxt)[:, None]], 1)
            gap = ((pens[:, -1] - dots[:, h]) * 100).square().sum(1)
            jerk = ((action - last)[:, :5] / 0.02).square().mean(1)
            edge = ((command - middle) / reach)[:, :5].square().mean(1)
            rewards.append(-(gap + 0.01).sqrt() - self.rules.sudden * jerk
                           - self.rules.stretch * edge)
            gaps.append(gap.detach().sqrt())
            last = action
        h = self.rules.horizon
        seen.append((z, pens, dots[:, h : h + AHEAD], last))
        return seen, torch.stack(rewards, 1), torch.stack(gaps, 1)

    def returns(self, rewards, values):
        """What each moment was worth: the dream's rewards, then the critic's guess for the
        time after it. values: (B, H), the critic's guesses at moments 1 to H."""
        r, out, total = self.rules, [], values[:, -1]
        for h in reversed(range(rewards.shape[1])):
            later = (1 - r.trace) * values[:, h] + r.trace * total
            total = rewards[:, h] + r.discount * later
            out.append(total)
        return torch.stack(out[::-1], 1)
