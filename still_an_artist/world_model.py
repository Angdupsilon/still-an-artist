"""The world model: past latents and actions in, next latent out. It never sees pixels.

One switch, `predict`, sets what the network's output means:

    "change"  next = current + network(past, actions)
    "next"    next = network(past, actions)

Both are trained with the same MSE against the real next latent. In the "change" version
the current latent cancels out of that loss, which leaves MSE on the change.
"""

import torch
from torch import nn


class WorldModel(nn.Module):
    def __init__(self, predict="change", tokens=16, dim=384, actions=6, past=2,
                 width=384, layers=4, heads=6, dropout=0.1):
        super().__init__()
        if predict not in ("change", "next"):
            raise ValueError(f"predict must be 'change' or 'next', not {predict!r}")
        self.config = dict(predict=predict, tokens=tokens, dim=dim, actions=actions, past=past,
                           width=width, layers=layers, heads=heads, dropout=dropout)
        self.predict, self.past, self.tokens = predict, past, tokens
        self.register_buffer("mean", torch.zeros(tokens, dim))
        self.register_buffer("scale", torch.ones(()))
        self.register_buffer("action_scale", torch.ones(actions))

        self.embed = nn.Linear(dim, width)
        self.embed_action = nn.Linear(actions, width)
        self.where = nn.Parameter(torch.randn(1, 1, tokens, width) * 0.02)
        self.when = nn.Parameter(torch.randn(1, past, 1, width) * 0.02)
        layer = nn.TransformerEncoderLayer(width, heads, 4 * width, dropout, "gelu",
                                           batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, dim))
        # Both versions start by outputting zero: "nothing changes" or "the average frame".
        nn.init.zeros_(self.head[1].weight)
        nn.init.zeros_(self.head[1].bias)

    def set_scale(self, latents, actions):
        """One scale for the whole latent, so an MSE of 1 means "no better than the average"."""
        flat = latents.flatten(0, -3)
        flat = flat[::max(1, len(flat) // 20000)].float()  # plenty for a mean, and light
        self.mean.copy_(flat.mean(0))
        self.scale.copy_((flat - self.mean).square().mean().sqrt())
        self.action_scale.copy_(actions.flatten(0, -2).std(0))

    def normalize(self, latent):
        return (latent.float() - self.mean) / self.scale

    def restore(self, z):
        return z * self.scale + self.mean

    def forward(self, z, actions):
        """z: (B, past, tokens, dim) normalised; actions: (B, past, 6), the last one being
        the action about to be taken. Returns the next normalised latent."""
        x = self.embed(z) + self.where + self.when
        a = self.embed_action(actions / self.action_scale)[:, :, None] + self.when
        x = self.body(torch.cat([x, a], dim=2).flatten(1, 2))
        # Read the answer off the newest frame's tokens, which precede its action token.
        out = self.head(x[:, -self.tokens - 1:-1])
        return z[:, -1] + out if self.predict == "change" else out

    def dream(self, z, actions):
        """Feed predictions back in. z: (B, past, ...) real frames; actions: (B, past - 1 + H, 6),
        starting with the ones already taken between those frames. Returns (B, H, ...)."""
        out = []
        for h in range(actions.shape[1] - self.past + 1):
            nxt = self(z, actions[:, h:h + self.past])
            out.append(nxt)
            z = torch.cat([z[:, 1:], nxt[:, None]], dim=1)
        return torch.stack(out, dim=1)


def load_world_model(path, device="cpu"):
    saved = torch.load(path, map_location=device, weights_only=True)
    model = WorldModel(**saved["config"]).to(device)
    model.load_state_dict(saved["state"])
    return model.eval(), saved
