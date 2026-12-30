import pytest
import torch

from still_an_artist.data import split
from still_an_artist.world_model import WorldModel

SMALL = dict(tokens=4, dim=8, width=16, layers=1, heads=2, dropout=0.0)


def batch(n=5, frames=2):
    torch.manual_seed(0)
    return torch.randn(n, frames, 4, 8), torch.randn(n, frames, 6)


def test_untrained_change_model_copies_and_next_model_guesses_the_average():
    z, a = batch()
    assert torch.equal(WorldModel("change", **SMALL)(z, a), z[:, -1])
    assert torch.equal(WorldModel("next", **SMALL)(z, a), torch.zeros(5, 4, 8))


def test_mse_on_next_equals_mse_on_change():
    z, a = batch()
    target = torch.randn(5, 4, 8)
    model = WorldModel("change", **SMALL)
    torch.nn.init.normal_(model.head[1].weight)
    pred = model(z, a)
    raw = pred - z[:, -1]
    on_next = (pred - target).square().mean()
    on_change = (raw - (target - z[:, -1])).square().mean()
    assert torch.allclose(on_next, on_change, atol=1e-6)


@pytest.mark.parametrize("predict", ["change", "next"])
def test_dream_matches_stepping_by_hand(predict):
    model = WorldModel(predict, **SMALL).eval()
    torch.nn.init.normal_(model.head[1].weight)
    z, _ = batch()
    actions = torch.randn(5, 4, 6)  # one already taken, then three to dream
    dreamed = model.dream(z, actions)
    assert dreamed.shape == (5, 3, 4, 8)
    one = model(z, actions[:, 0:2])
    two = model(torch.stack([z[:, 1], one], 1), actions[:, 1:3])
    assert torch.allclose(dreamed[:, 0], one) and torch.allclose(dreamed[:, 1], two)


def test_every_input_matters():
    model = WorldModel("next", **SMALL).eval()
    torch.nn.init.normal_(model.head[1].weight)
    z, a = batch()
    base = model(z, a)
    for changed in ((z.roll(1, 0) * torch.tensor([1.0, 0]).view(1, 2, 1, 1)
                     + z * torch.tensor([0, 1.0]).view(1, 2, 1, 1), a),
                    (z, torch.cat([a[:, :1], a[:, 1:] + 1], 1)),
                    (z, torch.cat([a[:, :1] + 1, a[:, 1:]], 1))):
        assert not torch.allclose(model(*changed), base)


def test_split_covers_every_episode_once():
    parts = split(400)
    seen = [i for s in parts.values() for i in range(400)[s]]
    assert seen == list(range(400))
    assert [len(range(400)[s]) for s in parts.values()] == [300, 40, 60]
