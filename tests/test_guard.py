import pytest

from still_an_artist import guard


def test_reads_available_memory(tmp_path):
    f = tmp_path / "meminfo"
    f.write_text("MemTotal: 127000000 kB\nMemAvailable: 12582912 kB\n")
    assert guard.free_gb(f) == 12
    assert guard.free_gb(tmp_path / "missing") is None


def test_refuses_to_start_and_quits_when_memory_is_short(monkeypatch):
    free = [20.0]
    monkeypatch.setattr(guard, "free_gb", lambda: free[0])
    g = guard.Guard(cap_gb=4, min_free_gb=6)
    g.check()
    free[0] = 5.9
    with pytest.raises(guard.LowMemory):
        g.check()
    free[0] = 9.0  # enough to keep running, not enough to start
    g.check()
    with pytest.raises(guard.LowMemory):
        guard.Guard(cap_gb=4, min_free_gb=6)
