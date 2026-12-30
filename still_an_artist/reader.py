"""The reader: a small network that finds the pen in a shrunken DINOv2 frame.

It is trained once, on the healthy arm, and never changes afterwards. The dream reward
is read through it, so whatever error it has is a floor on how well the arm can draw.
"""

import copy

import torch
from torch import nn


class Reader(nn.Module):
    def __init__(self, dim_in: int, hidden: int = 512, dropout: float = 0.1):
        super().__init__()
        self.config = dict(dim_in=dim_in, hidden=hidden, dropout=dropout)
        self.register_buffer("x_mean", torch.zeros(dim_in))
        self.register_buffer("x_std", torch.ones(dim_in))
        self.register_buffer("y_mean", torch.zeros(3))
        self.register_buffer("y_std", torch.ones(3))
        self.net = nn.Sequential(
            nn.Linear(dim_in, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, 3),
        )

    def forward(self, latent):
        """(..., tokens, dim) latent -> (..., 3) pen position in metres."""
        x = (latent.flatten(-2).float() - self.x_mean) / self.x_std
        return self.net(x) * self.y_std + self.y_mean

    def set_scale(self, latent, pen):
        x = latent.flatten(-2).float()
        self.x_mean.copy_(x.mean(0))
        # One scale for all features: a feature that barely moves should stay quiet.
        self.x_std.fill_(x.std(0).square().mean().sqrt())
        self.y_mean.copy_(pen.mean(0))
        self.y_std.copy_(pen.std(0))


def error_cm(reader, latent, pen, batch=4096):
    reader.eval()
    with torch.no_grad():
        pred = torch.cat([reader(x) for x in latent.split(batch)])
    return (pred - pen) * 100


def fit(latent, pen, rows, val, steps=6000, batch=256, lr=1e-3, weight_decay=0.05, seed=0, **kw):
    """Train on the given rows of (latent, pen), keeping the weights that do best on `val`."""
    torch.manual_seed(seed)
    reader = Reader(latent[0].numel(), **kw).to(latent.device)
    some = rows[::max(1, len(rows) // 20000)]
    reader.set_scale(latent[some], pen[some])
    opt = torch.optim.AdamW(reader.parameters(), lr=lr, weight_decay=weight_decay)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.05)
    best, best_state = float("inf"), None
    for step in range(1, steps + 1):
        reader.train()
        i = rows[torch.randint(len(rows), (min(batch, len(rows)),), device=rows.device)]
        loss = ((reader(latent[i]) - pen[i]) / reader.y_std).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        schedule.step()
        if step % 200 == 0:
            err = error_cm(reader, *val).norm(dim=-1).mean().item()
            if err < best:
                best, best_state = err, copy.deepcopy(reader.state_dict())
    reader.load_state_dict(best_state)
    return reader.eval()


def fit_ridge(train, val):
    """Linear baseline: how much of the job is DINOv2 doing by itself?"""
    home = train[0].device
    device = "cpu" if home.type == "mps" else home  # MPS has no float64
    double = lambda t: t.to(device).double()
    x, y = double(train[0].flatten(-2)), double(train[1])
    xv, yv = double(val[0].flatten(-2)), double(val[1])
    mx, my = x.mean(0), y.mean(0)
    x, xv = x - mx, xv - mx
    gram = x @ x.T if len(x) < x.shape[1] else x.T @ x
    eye = torch.eye(len(gram), dtype=gram.dtype, device=gram.device)
    scale, best = gram.diagonal().mean(), (float("inf"), None)
    for lam in (1e-4, 1e-3, 1e-2, 1e-1, 1.0):
        if len(x) < x.shape[1]:
            w = x.T @ torch.linalg.solve(gram + lam * scale * eye, y - my)
        else:
            w = torch.linalg.solve(gram + lam * scale * eye, x.T @ (y - my))
        err = (xv @ w + my - yv).norm(dim=-1).mean().item()
        if err < best[0]:
            best = (err, w)
    w = best[1]
    return lambda latent: ((double(latent.flatten(-2)) - mx) @ w + my).float().to(home)


def load_reader(path, device="cpu"):
    """A frozen reader and the details it was saved with."""
    saved = torch.load(path, map_location=device, weights_only=True)
    reader = Reader(**saved["config"]).to(device)
    reader.load_state_dict(saved["state"])
    return reader.eval().requires_grad_(False), saved
