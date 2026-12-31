"""The actor moves the arm and the critic predicts how well it will go.

Both see what the robot can see: its last two camera latents, where the frozen reader finds the
pen in them, its own last action, and the next few dots. Never the measured joint angles.
"""

import torch
from torch import nn

from .babble import HIGH, LOW

MAX_DELTA = 0.06  # rad per 0.1 s command, for the five arm joints
JAW_SPEED = 0.15  # rad per command; the jaw is moved by a rule, not by the actor
AHEAD = 3  # how many of the coming dots it sees


class Eyes(nn.Module):
    """Everything above, as one flat list of numbers."""

    def __init__(self, tokens=16, dim=384, past=2, squeeze=32):
        super().__init__()
        self.squeeze = nn.Linear(dim, squeeze)
        self.size = past * tokens * squeeze + past * 3 + AHEAD * 3 + 6

    def forward(self, z, pens, dots, last):
        """z: (B, past, tokens, dim) normalised latents; pens: (B, past, 3) read from them (m);
        dots: (B, AHEAD, 3) (m); last: (B, 6) the action before this one."""
        # A drawing error is a few millimetres in a workspace of 40 cm. In centimetres from
        # the pen it is big enough for the network to notice.
        gap = (dots - pens[:, -1:]) * 100
        place = (pens - pens.new_tensor([0.27, 0.0, 0.23])) * 10
        return torch.cat([self.squeeze(z).flatten(1), place.flatten(1),
                          gap.clamp(-10, 10).flatten(1), last / MAX_DELTA], dim=1)


def _mlp(size, hidden, out):
    layers = []
    for a, b in ((size, hidden), (hidden, hidden), (hidden, hidden)):
        layers += [nn.Linear(a, b), nn.LayerNorm(b), nn.SiLU()]
    last = nn.Linear(hidden, out)
    nn.init.normal_(last.weight, std=1e-3)
    nn.init.zeros_(last.bias)
    return nn.Sequential(*layers, last)


class Actor(nn.Module):
    def __init__(self, hidden=512, **eyes):
        super().__init__()
        self.config = dict(hidden=hidden, **eyes)
        self.eyes = Eyes(**eyes)
        self.net = _mlp(self.eyes.size, hidden, 5)

    def forward(self, *seen):
        """A small change to the last command of each arm joint (rad)."""
        return MAX_DELTA * torch.tanh(self.net(self.eyes(*seen)))


class Critic(nn.Module):
    def __init__(self, hidden=512, **eyes):
        super().__init__()
        self.eyes = Eyes(**eyes)
        self.net = _mlp(self.eyes.size, hidden, 1)

    def forward(self, *seen):
        return self.net(self.eyes(*seen))[:, 0]


def apply(command, delta, jaw_goal):
    """Add the jaw's own move and keep the command in the range random movement covered.
    Returns the new command and the action that was really taken. Dreams and the real arm
    both go through here."""
    low, high = (command.new_tensor(x) for x in (LOW, HIGH))
    jaw = (jaw_goal - command[:, 5]).clamp(-JAW_SPEED, JAW_SPEED)
    new = torch.cat([command[:, :5] + delta, (command[:, 5] + jaw)[:, None]], dim=1)
    # An arm that starts outside the range may come back in, but not go further out.
    new = torch.minimum(new, torch.maximum(high, command))
    new = torch.maximum(new, torch.minimum(low, command))
    return new, new - command


def load_actor(path, device="cpu"):
    saved = torch.load(path, map_location=device, weights_only=True)
    actor = Actor(**saved["config"]).to(device)
    actor.load_state_dict(saved["state"])
    return actor.eval().requires_grad_(False), saved
