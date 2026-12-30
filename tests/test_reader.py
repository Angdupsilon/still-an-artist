import torch

from still_an_artist.reader import error_cm, fit


def test_reader_learns_and_only_uses_the_rows_it_is_given():
    torch.manual_seed(0)
    latent = torch.randn(600, 4, 8).half()
    pen = latent.float().flatten(1)[:, :3] * 0.1
    pen[400:500] = 99.0  # rows it must never touch
    rows, val = torch.arange(400), (latent[500:], pen[500:])
    reader = fit(latent, pen, rows, val, steps=400, hidden=64)
    err = error_cm(reader, *val).norm(dim=-1).mean()
    assert err < 0.5 * (pen[500:] * 100).norm(dim=-1).mean()
    assert reader.y_mean.abs().max() < 1
