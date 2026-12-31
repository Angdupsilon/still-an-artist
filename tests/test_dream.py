import numpy as np
import torch

from still_an_artist.actor import AHEAD, MAX_DELTA, Actor, Critic, apply
from still_an_artist.artist import SPACING, _join
from still_an_artist.babble import HIGH, LOW
from still_an_artist.dream import Dreamer, Rules, random_lines
from still_an_artist.sim import WORKSPACE, Arm
from still_an_artist.studio import SHEET, AnswerKey, Plan, perform, plan, score

PLACE = torch.tensor([0.30, 0.0, 0.23])


class ToyWorld:
    """The latent is the pen position, moved straight by the first three joints."""

    past = 2

    def restore(self, z):
        return z

    def __call__(self, z, actions):
        return z[:, -1] + torch.nn.functional.pad(actions[:, -1, None, :3], (0, 1))


def toy(batch, rules=Rules()):
    read = lambda z: z[..., 0, :3]
    z = torch.cat([PLACE + 0.02 * torch.randn(batch, 3), torch.zeros(batch, 1)], 1)
    return Dreamer(ToyWorld(), read, rules), z[:, None, None].repeat(1, 2, 1, 1)


def test_random_lines_start_near_and_stay_close_together():
    torch.manual_seed(0)
    pen = PLACE.expand(500, 3)
    dots = random_lines(pen, 13)
    assert dots.shape == (500, 13, 3)
    assert (dots[:, 0] - pen).norm(dim=1).max() < 0.046
    assert dots.diff(dim=1).norm(dim=2).max() <= 0.005 + 1e-6
    assert (dots >= torch.tensor(WORKSPACE[0]) - 1e-6).all()


def test_commands_stay_in_the_practised_range():
    low, high = torch.tensor(LOW).float(), torch.tensor(HIGH).float()
    command = torch.stack([high, low, high + 0.1])
    new, taken = apply(command, torch.full((3, 5), 0.05), torch.tensor([1.0, 0.0, 0.0]))
    assert torch.allclose(new[0], high) and torch.allclose(taken, new - command)
    assert torch.allclose(new[1, :5], low[:5] + 0.05)
    assert torch.allclose(new[2, :5], high[:5] + 0.1)  # outside: allowed back in, not further out
    assert torch.allclose(taken[2, 5], torch.tensor(-0.15))


def test_returns_add_up_by_hand():
    dreamer = Dreamer(None, None, Rules(horizon=2, discount=0.5, trace=1.0))
    out = dreamer.returns(torch.tensor([[1.0, 2.0]]), torch.tensor([[9.0, 4.0]]))
    assert torch.allclose(out, torch.tensor([[1 + 0.5 * (2 + 0.5 * 4), 2 + 0.5 * 4]]))


def test_actor_learns_to_follow_dots_in_a_toy_world():
    torch.manual_seed(0)
    size = dict(tokens=1, dim=4, past=2)
    actor, critic = Actor(64, **size), Critic(64, **size)
    opt = torch.optim.Adam(actor.parameters(), 3e-3)
    gaps = []
    for _ in range(200):
        dreamer, z = toy(64)
        dots = random_lines(z[:, -1, 0, :3], dreamer.rules.horizon + AHEAD)
        command = torch.tensor((LOW + HIGH) / 2).float().expand(64, 6)
        seen, rewards, gap = dreamer.dream(actor, z, torch.zeros(64, 6), command, dots,
                                           torch.zeros(64, dreamer.rules.horizon))
        values = torch.zeros_like(rewards)
        opt.zero_grad()
        (-dreamer.returns(rewards, values).mean()).backward()
        opt.step()
        gaps.append(gap[:, -1].mean().item())
    assert len(seen) == dreamer.rules.horizon + 1 and critic(*seen[0]).shape == (64,)
    assert actor(*seen[0]).abs().max() <= MAX_DELTA
    assert np.mean(gaps[-10:]) < 0.35 * gaps[0]


def line():
    return _join([(np.array([[-0.04, 0.0], [0.04, 0.0]]), np.zeros(3, np.uint8)),
                  (np.array([[0.04, 0.03], [-0.04, 0.03]]), np.zeros(3, np.uint8))], SPACING)


def test_plan_waits_for_the_jaw():
    start = SHEET + [0, -0.04, 0.05]
    p = plan(line(), start)
    assert isinstance(p, Plan) and len(p.dots) == len(p.pen) == len(p.score)
    assert np.linalg.norm(np.diff(p.dots, axis=0), axis=1).max() < 1.5 * SPACING
    switches = np.flatnonzero(np.diff(p.pen.astype(int)))
    assert len(switches) == 3  # down, up, down
    for i in switches:
        assert np.allclose(p.dots[i + 1 : i + 8], p.dots[i]) and not p.score[i + 1 : i + 8].any()


def test_the_answer_key_draws_a_line_on_the_sheet():
    arms = [Arm()]
    record = perform(arms, [line()], AnswerKey(arms))[0]
    s = score(record)
    assert s["off"] < 0.1 and s["line"] < 0.1 and s["missed"] < 0.1
    # No ink on the pen-up move between the two lines.
    ink = record["pen"][record["ink"]]
    assert ((ink[:, 2] > SHEET[2] + 0.005) & (ink[:, 2] < SHEET[2] + 0.025)).sum() == 0


def test_blending_removes_jitter_without_lagging():
    from still_an_artist.studio import blend

    torch.manual_seed(0)
    world, action = ToyWorld(), torch.full((1, 2, 6), 0.01)
    true = torch.cumsum(torch.full((200, 1, 4), 0.01) * torch.tensor([1.0, 1, 1, 0]), 0)
    seen = true + 0.05 * torch.randn_like(true)
    errors = {}
    for trust in (1.0, 0.2):
        z, off = seen[None, :2], []
        for t in range(2, 200):
            z = blend(world, z, action, seen[None, t], trust)
            off.append((z[0, -1] - true[t]).norm())
        errors[trust] = torch.stack(off[20:]).mean()
    assert errors[0.2] < 0.45 * errors[1.0]
