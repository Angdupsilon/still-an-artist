import sys
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import reply  # noqa: E402


def test_names_from_strangers_are_safe_in_a_command():
    assert reply.plain_name("My Cat (1)") == "my-cat-1"
    assert reply.plain_name("$(rm -rf ~); `x` ../../a") == "rm-rf-x-a"
    assert reply.plain_name("猫") == "picture"
    assert len(reply.plain_name("a" * 500)) == 40


def test_a_file_becomes_a_picture_of_sensible_size(tmp_path):
    path = tmp_path / "Big Photo.jpg"
    Image.new("RGB", (3000, 1500), "red").save(path)
    name, picture = reply.load(str(path))
    assert name == "big-photo" and picture.size == (1024, 512)


def test_other_things_are_turned_away(tmp_path):
    text = tmp_path / "notes.txt"
    text.write_text("hello")
    for what in (str(text), "missing.png"):
        with pytest.raises(SystemExit):
            reply.load(what)


@pytest.mark.skipif(not Path(reply.EMOJI).exists(), reason="needs Apple's emoji")
def test_an_emoji_becomes_a_picture():
    name, picture = reply.load("\N{CAT FACE}")
    assert name == "cat-face" and min(picture.size) > 100
