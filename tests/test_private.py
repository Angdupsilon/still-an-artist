import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_nothing_tracked_names_a_home_folder_or_an_email():
    """The repo is public. Full paths and addresses have slipped into saved results before."""
    private = re.compile(rb"/(home|Users)/\w|[\w.]+@(gmail|outlook|icloud)")
    files = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True).stdout
    names = [n for n in files.decode().split("\0") if n and (ROOT / n).is_file()]
    assert names
    assert [n for n in names if private.search((ROOT / n).read_bytes())] == []
