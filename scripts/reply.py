"""A picture goes in, a short clip of the stuck arm drawing it comes out. Nothing is posted.

    ./reply cat.png            draw it, and save videos/replies/cat.mp4
    ./reply 🐱                  the same for an emoji
    ./reply cat.png --plan     only show the lines it would draw, in a second or two

The arm draws on the Spark, because the models run there. `.spark` in the repo's folder says where
(host, then folder, separated by a space). The clip is made here. The arm has the jammed shoulder and the
middle one of the three relearned brains, as in the videos.
"""

import argparse
import re
import subprocess
import unicodedata
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

from still_an_artist.artist import draw, preview

ROOT = Path(__file__).resolve().parent.parent
CLIPS = ROOT / "videos/replies"
EMOJI = "/System/Library/Fonts/Apple Color Emoji.ttc"
# Busier than this gets a warning. A robot face has 16 strokes and takes 86 s, which still draws well; a party
# popper (34, 102 s), a Christmas tree (37, 86 s) and a photo of a parrot (19, 101 s) do not.
MANY, LONG = 20, 95
SECONDS = 11  # how long the drawing takes in the clip


def plain_name(text):
    """A name that is safe in a file name and in a command on another machine."""
    ascii_only = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", "-", ascii_only).strip("-")[:40] or "picture"


def emoji(text):
    """An emoji as a picture, or None if this isn't one."""
    page = Image.new("RGBA", (480, 480), (0, 0, 0, 0))
    ImageDraw.Draw(page).text((240, 240), text, font=ImageFont.truetype(EMOJI, 160), embedded_color=True, anchor="mm")
    box = page.getchannel("A").point(lambda a: 255 * (a > 40)).getbbox()
    return ImageOps.expand(page.crop(box), 6) if box else None


def load(what):
    """(name, picture) from a file or an emoji."""
    path = Path(what).expanduser()
    if path.is_file():
        try:
            picture = Image.open(path)
            picture = ImageOps.exif_transpose(picture).convert("RGBA")
        except OSError as error:
            raise SystemExit(f"{path.name} doesn't open as a picture ({error}). Save it as a PNG or JPEG first.")
        picture.thumbnail((1024, 1024), Image.LANCZOS)
        return plain_name(path.stem), picture
    if len(what) <= 12 and not what.isascii():
        picture = emoji(what)
        if picture:
            return plain_name(unicodedata.name(what[0], "emoji")), picture
    raise SystemExit(f"{what} is neither a file nor an emoji")


def draw_on_spark(name, picture, work, where):
    """Let the arm draw it there, and bring the recording back."""
    try:
        host, folder = where.read_text().split()
    except (FileNotFoundError, ValueError):
        raise SystemExit(f"put the Spark's name and your folder on it in {where}, such as: spark2 my/folder")
    there = f"runs/replies/{name}"
    remote = f"""set -e; cd {folder}/code; . scripts/spark_env.sh; export PYTHONPATH=.:scripts
        T=$RUNS/sharper/step4/jamPitch-1.4
        nice "$PYTHON" scripts/draw.py ../{there}/{name}.png --reader $RUNS/sharper/reader.pt --trust 0.5 \\
            --joint Pitch --jam=-1.4 --world $T/world2.pt --actor $T/new2.pt --out ../{there}"""
    ssh = ["ssh", "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=15", host]
    for command in (
        [*ssh, f"mkdir -p {folder}/{there}"],
        ["rsync", "-a", str(picture), f"{host}:{folder}/{there}/{name}.png"],
        [*ssh, remote],
        ["rsync", "-a", f"{host}:{folder}/{there}/", f"{work}/"],
    ):
        if subprocess.run(command).returncode:
            raise SystemExit("The Spark didn't finish it: see the message above. Running the same command again is safe.")
    return work / f"new2_{name}.npz"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("picture", help="a file, or an emoji")
    p.add_argument("--plan", action="store_true", help="only show the lines it would draw")
    p.add_argument("--name", help="what to call the clip")
    p.add_argument("--title", default="Shoulder stuck. Still drawing.")
    args = p.parse_args()

    name, picture = load(args.picture)
    name = plain_name(args.name) if args.name else name
    work = ROOT / "runs/replies" / name
    work.mkdir(parents=True, exist_ok=True)
    path = work / f"{name}.png"
    picture.save(path)

    try:
        lines = draw(picture)
    except ValueError as error:
        raise SystemExit(f"Can't draw this one: {error}")
    Image.fromarray(preview(lines, 720)).save(work / "plan.png")
    print(f"{name}: {lines.strokes} strokes, {len(lines) / 10:.0f} s of drawing. The lines: {work / 'plan.png'}")
    if lines.strokes > MANY or len(lines) / 10 > LONG:
        print("This is a busy picture, so expect a scribble.")
    if args.plan:
        return

    take = draw_on_spark(name, path, work, ROOT / ".spark")
    import film  # needs MuJoCo's renderer, so only once there is something to film

    stage, take = film.Stage(), film.Take(take, path)
    speed = max(1, round(len(take) / 10 / SECONDS))
    below = "It moved for a minute, then practiced in its dreams."
    film.save([film.drawing(stage, take, path, args.title, below, speed, hold=0.8, jammed=True),
               film.side_by_side(take, path, args.title, below)], CLIPS / f"{name}.mp4")


if __name__ == "__main__":
    main()
