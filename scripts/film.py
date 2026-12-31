"""Turn saved drawings into a video. Nothing is re-simulated: the arm is posed at the joint angles
that were recorded while it drew from its own camera, and the ink is where its pen really was.

    python scripts/film.py story runs/sharper runs/film --out videos/broken_shoulder.mp4
    python scripts/film.py years runs/sharper runs/film --out videos/2027.mp4
    python scripts/film.py story runs/sharper runs/film --still 12.5 --out frame.png
    python scripts/film.py years runs/sharper runs/film --strip --out videos/new_year_2027.png

Needs ffmpeg, and runs/film from draw.py and record_dreams.py.
"""

import argparse
import json
import subprocess
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from still_an_artist.artist import draw
from still_an_artist.sim import ARM_JOINTS, HOME, Arm, Camera
from still_an_artist.studio import SHEET, plan

SIZE, FPS = 1080, 30
REPEAT = 2  # the middle one of the three repeats, by how well it recovered
WHITE, GREY, RED, BLUE = (245, 245, 242), (165, 170, 180), (255, 92, 80), (112, 170, 255)
BACK = (0.075, 0.085, 0.11)
GLOW = 0.62  # the room lights add the rest
EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
FONT = "/System/Library/Fonts/Avenir Next.ttc"
BOOK = "/System/Library/Fonts/Supplemental/Iowan Old Style.ttc"  # for the story

NEAR = Camera(pos=(0.93, -0.22, 0.33), look_at=(0.24, 0.035, 0.200), fovy=39)
WIDE = Camera(pos=(1.05, -0.38, 0.42), look_at=(0.20, 0.02, 0.215), fovy=42)
TALE = Camera(pos=(0.96, -0.24, 0.31), look_at=(0.24, 0.015, 0.150), fovy=39)
CLOSE = Camera(pos=(0.90, -0.20, 0.32), look_at=(0.25, 0.015, 0.165), fovy=37)
ROAM = Camera(pos=(1.05, -0.38, 0.42), look_at=(0.20, 0.02, 0.135), fovy=42)
NIGHT = Camera(pos=(0.95, -0.30, 0.36), look_at=(0.24, 0.0, 0.085), fovy=37)
DREAM = Camera(pos=(0.95, -0.30, 0.36), look_at=(0.24, 0.0, 0.145), fovy=37)


def font(size, weight="Bold", family=FONT):
    for i in range(12):
        f = ImageFont.truetype(family, size, index=i)
        if f.getname()[1] == weight:
            return f
    raise ValueError(weight)


def bright(rgb):
    """The picture's colour, light enough to glow on a dark background."""
    rgb = np.asarray(rgb, float) / 255
    return np.clip(rgb / max(rgb.max(), 1e-6) * 0.98 + 0.04, 0, 1)


class Stage:
    """The arm in a dark room, with lines hanging in the air."""

    def __init__(self):
        self.arm = Arm()
        model = self.arm.model
        model.vis.global_.offwidth = model.vis.global_.offheight = SIZE
        model.tex_data[:] = (model.tex_data * 0 + np.resize(np.round(np.array(BACK) * 255), model.tex_data.shape)
                             if model.ntex == 1 else model.tex_data)
        model.mat("table").rgba[:3] = 0.10, 0.11, 0.14
        self.cam = model.camera("front").id
        self.gl = mujoco.Renderer(model, SIZE, SIZE, max_geom=20000)
        self.eye = Arm()  # draws what the robot sees, with nothing added

    def look(self, camera):
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, np.column_stack(camera.frame()).ravel())
        m = self.arm.model
        m.cam_pos[self.cam], m.cam_quat[self.cam], m.cam_fovy[self.cam] = camera.pos, quat, camera.fovy
        mujoco.mj_camlight(m, self.arm.data)  # move it now, not at the next pose

    def pose(self, qpos):
        for arm in (self.arm, self.eye):
            arm.data.qpos[:] = qpos
            mujoco.mj_forward(arm.model, arm.data)

    def line(self, a, b, rgb, alpha=1.0, width=0.0013):
        scene = self.gl.scene
        g = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).ravel(),
                            np.array([*(GLOW * np.asarray(rgb)), alpha], np.float32))
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, width, np.float64(a), np.float64(b))
        g.emission, g.specular, g.category = 1.0, 0.0, mujoco.mjtCatBit.mjCAT_DECOR  # no shadow
        scene.ngeom += 1

    def ball(self, at, radius, rgb, alpha):
        scene = self.gl.scene
        g = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.full(3, radius), np.float64(at), np.eye(3).ravel(),
                            np.array([*(GLOW * np.asarray(rgb)), alpha], np.float32))
        g.emission, g.specular, g.category = 1.0, 0.0, mujoco.mjtCatBit.mjCAT_DECOR  # no shadow
        scene.ngeom += 1

    def shoot(self, camera, extras):
        self.look(camera)
        opt = mujoco.MjvOption()
        opt.sitegroup[:] = 0
        opt.geomgroup[3] = 0
        self.gl.update_scene(self.arm.data, camera="front", scene_option=opt)
        extras()
        return Image.fromarray(self.gl.render())

    def shoulder(self):
        return self.arm.data.xanchor[self.arm.model.joint(ARM_JOINTS[1]).id].copy()


class Take:
    """One saved drawing."""

    def __init__(self, path, picture):
        d = np.load(path)
        self.qpos, self.pen, self.ink = d["qpos"], d["pen"], d["ink"]
        self.dots, self.down = d["dots"], d["down"]
        start = Arm(jam=None)
        # The path is planned from where the reader first saw the pen, so only the colours are
        # taken from a new plan; the dots are the saved ones.
        colors = plan(draw(picture), start.pen).rgb
        n = len(self.dots)
        self.rgb = np.array([bright(c) for c in (colors[-n:] if len(colors) >= n else
                                                 np.vstack([np.repeat(colors[:1], n - len(colors), 0), colors]))])
        self.off = float(np.linalg.norm(self.pen - self.dots, axis=1)[self.down].mean() * 100)

    def __len__(self):
        return len(self.dots)

    def at(self, t):
        """Joint angles t commands into the drawing, between recorded moments if need be."""
        t = np.clip(t, 0, len(self) - 1)
        i, f = int(t), t - int(t)
        return self.qpos[i] * (1 - f) + self.qpos[min(i + 1, len(self) - 1)] * f

    def wanted(self, stage, alpha=0.30):
        for i in np.flatnonzero(self.down[1:] & self.down[:-1]):
            stage.line(self.dots[i], self.dots[i + 1], (0.75, 0.78, 0.85), alpha, 0.0008)

    def drawn(self, stage, t):
        last = min(int(t), len(self) - 1)
        for i in np.flatnonzero(self.ink[1 : last + 1] & self.ink[:last]):
            stage.line(self.pen[i], self.pen[i + 1], self.rgb[i + 1])
        if t < len(self) and self.ink[last]:
            stage.ball(self.pen[last], 0.004, self.rgb[last], 0.9)


def ease(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def between(a, b, x):
    mix = lambda p, q: tuple(np.array(p) * (1 - x) + np.array(q) * x)
    return Camera(pos=mix(a.pos, b.pos), look_at=mix(a.look_at, b.look_at), fovy=a.fovy * (1 - x) + b.fovy * x)


def shade(image):
    """Darken the top, so that the captions stay readable."""
    fade = np.ones((SIZE, 1, 1))
    fade[:230, 0, 0] = np.linspace(0.35, 1, 230)
    return Image.fromarray((np.asarray(image) * fade).astype(np.uint8))


def caption(image, title, below="", foot="", color=WHITE):
    d = ImageDraw.Draw(image)
    d.text((56, 44), title, font=font(58), fill=color)
    if below:
        d.text((58, 122), below, font=font(33, "Medium"), fill=GREY)
    d.text((58, SIZE - 58), "Simulation" + (f"  ·  {foot}" if foot else ""), font=font(26, "Medium"), fill=GREY)
    return image


def inset(image, small, label, above=False, side=212):
    small = small.convert("RGB")
    if small.width != small.height:
        small = ImageOps.pad(small, (side, side), Image.LANCZOS, color="white")
    small = small.resize((side, side), Image.LANCZOS)
    x, y = SIZE - side - 48, SIZE - side - 58 - above * (side + 62)
    d = ImageDraw.Draw(image)
    d.rectangle([x - 3, y - 3, x + side + 2, y + side + 2], fill=(70, 76, 90))
    image.paste(small, (x, y))
    d.text((x, y - 40), label, font=font(25, "Medium"), fill=GREY)
    return image


def on_white(path):
    picture = Image.open(path).convert("RGBA")
    page = Image.new("RGBA", picture.size, "white")
    page.alpha_composite(picture)
    return page


# Shots. Each returns (seconds, frame(t)), so that any moment can be looked at on its own.


def drawing(stage, take, picture, title, below, speed, hold=1.0, color=WHITE, jammed=False, camera=NEAR, lead=0.0):
    seconds = lead + len(take) / 10 / speed + hold

    def frame(t):
        step = max(0, t - lead) * 10 * speed
        stage.pose(take.at(step))

        def extras():
            take.wanted(stage)
            take.drawn(stage, step)
            if jammed:
                stage.ball(stage.shoulder(), 0.036, (1.0, 0.25, 0.2), 0.45)

        image = caption(shade(stage.shoot(camera, extras)), title, below, f"{speed}× speed", color)
        inset(image, on_white(picture), "The picture", above=True)
        return inset(image, Image.fromarray(stage.eye.render()), "What it sees")

    return seconds, frame


def jam(stage, take, title, below, seconds=2.2):
    def frame(t):
        stage.pose(take.at(0))
        pulse = 0.35 + 0.3 * np.sin(2 * np.pi * 1.6 * t) ** 2
        extras = lambda: stage.ball(stage.shoulder(), 0.034 + 0.012 * pulse, (1.0, 0.25, 0.2), pulse)
        view = between(NEAR, WIDE, 0.6 * ease(t / 0.8))
        return caption(shade(stage.shoot(view, extras)), title, below, color=RED)

    return seconds, frame


def moving(stage, dreams, title, below, seconds=4.0):
    qpos, pen = dreams["qpos"], dreams["pen"]
    speed = round(len(qpos) / 10 / seconds)

    def frame(t):
        step = min(int(t * speed * 10), len(qpos) - 1)
        stage.pose(qpos[step])

        def extras():
            for i in range(max(0, step - 90), step):
                stage.line(pen[i], pen[i + 1], (0.45, 0.66, 1.0), 0.75 * (1 - (step - i) / 90), 0.001)
            stage.ball(stage.shoulder(), 0.036, (1.0, 0.25, 0.2), 0.45)

        image = caption(shade(stage.shoot(WIDE, extras)), title, below, f"{speed}× speed")
        return inset(image, Image.fromarray(stage.eye.render()), "What it sees")

    return seconds, frame


def miss(dreams, which):
    """How far the imagined pen ends from the line, over all the dreams (cm)."""
    return float(np.linalg.norm(dreams[which][:, 10] - dreams["dots"][:, 9], axis=1).mean() * 100)


def easy_to_see(lines, camera, show=70):
    """Which dreams to show: in the frame, following a line, and apart from each other."""
    order, at = [], []
    for i, dots in enumerate(lines):
        x, y = camera.project(dots.mean(0))
        if (np.ptp(dots, axis=0).max() > 0.012 and 0.06 < x < 0.94 and 0.25 < y < 0.76 and len(order) < show
                and all(np.hypot(x - a, y - b) > 0.045 for a, b in at)):
            order.append(i), at.append((x, y))
    return order


def follow(stage, dreams, which, order, reach):
    """Draw the lines, and where the pen went in the first `reach` steps of each dream."""
    for i in order:
        dots, pen = dreams["dots"][i], dreams[which][i]
        for a, b in zip(dots[:-1], dots[1:]):
            stage.line(a, b, (1.0, 1.0, 1.0), 0.75, 0.0010)
        for h in range(int(np.ceil(reach))):
            end = pen[h] + (pen[h + 1] - pen[h]) * min(1, reach - h)
            stage.line(pen[h], end, (0.62, 0.30, 1.0), 1.0, 0.0016)
        stage.ball(end if reach > 0 else pen[0], 0.0036, (0.75, 0.45, 1.0), 1.0)


def dreaming(stage, dreams, title, below, wave=1.5, hold=0.7):
    """The arm lies still. The same lines, followed in dreams before and after the practice."""
    seconds, order = 2 * (wave + hold), easy_to_see(dreams["dots"], DREAM)

    def frame(t):
        which, now = ("before", t) if t < wave + hold else ("after", t - wave - hold)
        reach = min(now / wave, 1) * 10
        stage.pose(dreams["qpos"][-1])
        extras = lambda: follow(stage, dreams, which, order, reach)
        image = Image.fromarray((np.asarray(stage.shoot(DREAM, extras)) * [0.86, 0.86, 1.0]).astype(np.uint8))
        label = "First dreams end" if which == "before" else "After practice, only"
        image = caption(shade(image), title, below, "each dream lasts 1 second")
        d = ImageDraw.Draw(image)
        d.text((58, SIZE - 178), f"{label} {miss(dreams, which):.1f} cm off the line", font=font(38), fill=(205, 175, 255))
        d.text((58, SIZE - 122), "white: the line to follow     purple: where it imagines its pen",
               font=font(26, "Medium"), fill=GREY)
        return image

    return seconds, frame


def sketch(take, side, span=0.112):
    """A drawing from the front, over what was wanted."""
    big = side * 3
    image = Image.new("RGB", (big, big), (24, 27, 35))
    d = ImageDraw.Draw(image)
    at = lambda p: ((1 + (p[:, 1:] - SHEET[1:]) * [1, -1] / span) / 2 * big).T
    for points, on, width, color in ((take.dots, take.down, 0.013, None), (take.pen, take.ink, 0.011, take.rgb)):
        x, y = at(points)
        for i in np.flatnonzero(on[1:] & on[:-1]):
            ink = (74, 80, 95) if color is None else tuple(int(255 * c) for c in color[i + 1])
            w = width * big / 2
            d.line([x[i], y[i], x[i + 1], y[i + 1]], fill=ink, width=round(2 * w))
            d.ellipse([x[i + 1] - w, y[i + 1] - w, x[i + 1] + w, y[i + 1] + w], fill=ink)
    return image.resize((side, side), Image.LANCZOS)


def page():
    return Image.new("RGB", (SIZE, SIZE), tuple(int(255 * c) for c in BACK))


def comparison(takes, title, below, note, seconds=5.0):
    """takes: [(label, colour, take)], four of them, appearing one by one."""
    side = 350
    small = [sketch(t, side) for _, _, t in takes]

    def frame(t):
        image = caption(page(), title, below)
        d = ImageDraw.Draw(image)
        for i, ((label, color, take), s) in enumerate(zip(takes, small)):
            if t < 0.45 * i:
                break
            x, y = 148 + (i % 2) * (side + 84), 182 + (i // 2) * (side + 54)
            image.paste(s, (x, y))
            d.text((x, y + side + 6), label, font=font(27, "Demi Bold"), fill=color)
            d.text((x + side, y + side + 6), f"{take.off:.1f} cm off", font=font(27, "Medium"), fill=GREY, anchor="ra")
        d.text((58, SIZE - 58), "Simulation", font=font(26, "Medium"), fill=GREY)
        d.text((SIZE - 58, SIZE - 58), note, font=font(24, "Medium"), fill=GREY, anchor="ra")
        return image

    return seconds, frame


def side_by_side(take, picture, title, below, seconds=3.5):
    """The picture that was asked for, next to what the arm drew."""
    side = 460
    drawn = sketch(take, side)
    white = ImageOps.pad(on_white(picture).convert("RGB"), (side, side), Image.LANCZOS, color="white")

    def frame(t):
        image = caption(page(), title, below, "only the movement is learned")
        d = ImageDraw.Draw(image)
        for x, small, label in ((56, white, "The picture"), (SIZE - 56 - side, drawn, "What it drew")):
            image.paste(small, (x, 290))
            d.text((x, 290 + side + 12), label, font=font(30, "Demi Bold"), fill=WHITE)
        d.text((SIZE - 56, 290 + side + 12), f"{take.off:.1f} cm off", font=font(30, "Medium"), fill=GREY, anchor="ra")
        return image

    return seconds, frame


def words(lines, small, seconds=3.5):
    def frame(t):
        image = page()
        d = ImageDraw.Draw(image)
        y = 330
        for text in lines:
            d.text((SIZE / 2, y), text, font=font(66), fill=WHITE, anchor="ma")
            y += 88
        y = max(y + 40, SIZE - 60 - 40 * len(small))
        for text in small:
            d.text((SIZE / 2, y), text, font=font(28, "Medium"), fill=GREY, anchor="ma")
            y += 40
        return image

    return seconds, frame


FINE_PRINT = ["Everything here is in simulation.",
              "The lines come from ordinary image processing. Only the movement is learned."]


def story(stage, runs, film):
    i, picture, j = REPEAT, EXAMPLES / "smiley.png", runs / "step4/jamPitch-1.4/pictures"
    load = lambda p: Take(p, picture)
    before, stuck = load(runs / f"step3/pictures/s{i}_smiley.npz"), load(j / f"jammed/s{i}_smiley.npz")
    after, control = load(j / f"new/new{i}_smiley.npz"), load(j / f"old/old{i}_smiley.npz")
    dreams = dict(np.load(film / "dreams.npz"))
    average = lambda folder: np.mean([s["off"] for who, pics in json.loads((folder / "scores.json").read_text()).items()
                                      if who != "answer_key" for s in pics.values()])
    means = [average(f) for f in (runs / "step3/pictures", j / "jammed", j / "new", j / "old")]
    note = "Averages, 3 runs × 4 pictures: " + "  ·  ".join(f"{m:.1f}" for m in means) + " cm"
    return [
        drawing(stage, before, picture, "Show it a picture. It draws it.", "It learned to move by dreaming.", 7),
        jam(stage, stuck, "Then its shoulder jams.", "Nothing tells the robot."),
        drawing(stage, stuck, picture, "Same picture. Stuck shoulder.", "It still moves as if it were healthy.", 9, color=RED, jammed=True),
        moving(stage, dreams, "It moves around for a minute…", "…and updates its model of its own body."),
        dreaming(stage, dreams, "…then practices in its dreams.", "The arm doesn't move at all."),
        drawing(stage, after, picture, "Shoulder still stuck. It adapted.", "Only its body model and its movement were retrained.", 7, hold=1.5, jammed=True),
        comparison([("Healthy", WHITE, before), ("Shoulder stuck", RED, stuck), ("New body model", WHITE, after),
                    ("Old body model", GREY, control)], "Updating its body model matters.",
                   "Bottom row: the same dreaming, with each body model.", note, 5.5),
        words(["Reply with an emoji", "and my broken robot", "will draw it."], FINE_PRINT),
    ]


def tell(image, lines, t, seconds, foot="Simulation"):
    """A line of the story under the picture. lines: [(when it appears, text)]; each fades into the next."""
    fade = np.ones((SIZE, 1, 1))
    fade[740:, 0, 0] = np.linspace(1, 0.3, SIZE - 740)
    image = Image.fromarray((np.asarray(image) * fade).astype(np.uint8))
    for (at, text), until in zip(lines, [a for a, _ in lines[1:]] + [seconds + 1]):
        if at <= t < until:
            told = image.copy()
            ImageDraw.Draw(told).multiline_text((SIZE / 2, 890), text, font=font(56, "Bold", BOOK), fill=WHITE,
                                                anchor="mm", align="center", spacing=16)
            image = Image.blend(image, told, float(min(ease((t - at) / 0.4), ease((until - t) / 0.25))))
    d = ImageDraw.Draw(image)
    d.text((SIZE / 2, SIZE - 42), foot, font=font(24, "Medium"), fill=GREY, anchor="mm")
    return image


def scene(stage, seconds, act, lines, foot="Simulation", start=TALE, stop=CLOSE, tint=(1, 1, 1), dark=0.3, first=False):
    """act(t) poses the arm and returns what else to draw. The camera drifts from start to stop."""

    def frame(t):
        extras = act(t)
        image = np.asarray(stage.shoot(between(start, stop, ease(t / seconds)), extras)) * tint
        image = np.asarray(tell(Image.fromarray(image.astype(np.uint8)), lines, t, seconds, foot))
        light = min(1 if first else ease(t / dark), ease((seconds - t) / dark))
        return Image.fromarray((image * light).astype(np.uint8))

    return seconds, frame


def years(stage, runs, film, still=False):
    """The New Year story. Every movement and dream in it was recorded; only the words are made up."""
    i, old, new = REPEAT, EXAMPLES / "2026.png", EXAMPLES / "2027.png"
    before = Take(runs / f"step3/pictures/s{i}_heart.npz", EXAMPLES / "heart.png")
    stuck = Take(film / f"years/jammed/s{i}_2026.npz", old)
    after = Take(film / f"years/new/new{i}_2027.npz", new)
    dreams = dict(np.load(film / "dreams.npz"))
    sore = lambda size=0.036, alpha=0.45: stage.ball(stage.shoulder(), size, (1.0, 0.25, 0.2), alpha)

    def draws(take, speed, broken):
        def act(t):
            stage.pose(take.at(t * 10 * speed))

            def extras():
                take.wanted(stage)
                take.drawn(stage, t * 10 * speed)
                if broken:
                    sore()
            return extras
        return act

    def sticks(t):
        stage.pose(stuck.at(0))
        pulse = 0.3 + 0.35 * np.sin(2 * np.pi * 0.8 * t) ** 2
        return lambda: sore(0.034 + 0.012 * pulse, pulse)

    def wanders(t, speed=16):
        qpos, pen = dreams["qpos"], dreams["pen"]
        step = min(int(t * speed * 10), len(qpos) - 1)
        stage.pose(qpos[step])

        def extras():
            sore()
            for k in range(max(0, step - 90), step):
                stage.line(pen[k], pen[k + 1], (0.45, 0.66, 1.0), 0.75 * (1 - (step - k) / 90), 0.001)
        return extras

    seen = easy_to_see(dreams["dots"], DREAM)

    def dreams_of(which, wave):
        def act(t):
            stage.pose(dreams["qpos"][-1])
            return lambda: follow(stage, dreams, which, seen, min(max(t - 0.4, 0) / wave, 1) * 10)
        return act

    night = dict(start=NIGHT, stop=NIGHT, tint=(0.86, 0.86, 1.0))
    both = Image.new("RGB", (900, 440), tuple(int(255 * c) for c in BACK))
    both.paste(sketch(stuck, 440), (0, 0))
    both.paste(sketch(after, 440), (460, 0))
    fast = lambda speed: "Simulation" + (f"  ·  {speed}× speed" if not still else "")
    length = lambda take, speed: len(take) / 10 / speed
    return [
        scene(stage, length(before, 5) + 0.9, draws(before, 5, False),
              [(-1, "There was once a little robot\nwho loved to draw.")], fast(5), first=True),
        scene(stage, 3.2, sticks, [(0.2, "One day in 2026,\nits shoulder got stuck.")]),
        scene(stage, length(stuck, 10) + 0.9, draws(stuck, 10, True),
              [(0.2, "It tried to draw the year."), (3.0, "Every line landed\nin the wrong place.")], fast(10)),
        scene(stage, 4.0, wanders, [(0.2, "So it stopped, and felt out\nhow its body moved now.")], fast(16),
              start=ROAM, stop=ROAM),
        scene(stage, 4.8, dreams_of("before", 3.0),
              [(0.2, "Then it fell asleep,\nand dreamed of drawing."), (2.9, "Even there, it missed.")],
              f"Simulation  ·  white: the line, purple: its imagined pen, {miss(dreams, 'before'):.1f} cm off", **night),
        scene(stage, 3.8, dreams_of("after", 2.2), [(0.2, "So it kept dreaming,\nuntil the lines came right.")],
              f"Simulation  ·  white: the line, purple: its imagined pen, {miss(dreams, 'after'):.1f} cm off", **night),
        scene(stage, length(after, 9) + 2.4, draws(after, 9, True),
              [(0.2, "When it woke up,\nit tried again."), (length(after, 9) - 0.8, "Its shoulder is still stuck.\nIt draws anyway.")],
              fast(9)),
        ending(both),
    ]


# The New Year story as one picture: which shot, and how many seconds in (or before its end).
PANELS = [(0, -0.5), (1, 1.56), (2, 2.5), (2, -0.5), (3, 0.9), (4, 2.6), (5, -0.5), (6, -0.5), (7, -0.1)]


def strip(shots, side=720, gap=12, across=3):
    """Nine moments of the story, read like a comic."""
    down = -(-len(PANELS) // across)
    image = Image.new("RGB", (across * (side + gap) - gap, down * (side + gap) - gap), (58, 63, 76))
    for n, (k, t) in enumerate(PANELS):
        seconds, frame = shots[k]
        panel = frame(t if t >= 0 else seconds + t).convert("RGB").resize((side, side), Image.LANCZOS)
        image.paste(panel, (n % across * (side + gap), n // across * (side + gap)))
    return image


def ending(picture, seconds=4.6):
    def frame(t):
        image = page()
        d = ImageDraw.Draw(image)
        image.paste(picture, ((SIZE - picture.width) // 2, 110))
        d.text((SIZE / 2, 650), "Happy New Year.", font=font(76, "Bold", BOOK), fill=WHITE, anchor="mm")
        d.multiline_text((SIZE / 2, 800), "Reply with an emoji,\nand the robot will draw it.", font=font(54, "Roman", BOOK),
                         fill=WHITE, anchor="mm", align="center", spacing=16)
        for k, text in enumerate(FINE_PRINT):
            d.text((SIZE / 2, 962 + 40 * k), text, font=font(28, "Medium"), fill=GREY, anchor="mm")
        return Image.fromarray((np.asarray(image) * ease(t / 0.4)).astype(np.uint8))

    return seconds, frame


def main():
    p = argparse.ArgumentParser()
    p.add_argument("which", choices=["story", "years"])
    p.add_argument("runs", type=Path, help="where step3 and step4 are")
    p.add_argument("film", type=Path, help="where the dreams and the drawn years are")
    p.add_argument("--still", type=float, nargs="*", help="save only these moments (s), as pictures")
    p.add_argument("--strip", action="store_true", help="save the New Year story as one picture of nine panels")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.strip and args.which != "years":
        p.error("--strip is only for the New Year story")
    if args.strip:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        strip(years(Stage(), args.runs, args.film, still=True)).save(args.out)
        return
    shots = dict(story=story, years=years)[args.which](Stage(), args.runs, args.film)
    if args.still is None:
        save(shots, args.out)
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    starts, moment = timeline(shots)
    print("shots start at", [round(float(s), 1) for s in starts], "s")
    for t in args.still:
        moment(t).save(args.out.with_name(f"{args.out.stem}_{t:05.1f}.png"))


def timeline(shots):
    """When each shot starts, and a function that gives the frame at any moment."""
    starts = np.cumsum([0] + [s for s, _ in shots])

    def moment(t):
        k = min(int(np.searchsorted(starts, t, side="right")) - 1, len(shots) - 1)
        return shots[k][1](t - starts[k]).convert("RGB")

    return starts, moment


def save(shots, out):
    """Write the shots, one after another, as an mp4."""
    out.parent.mkdir(parents=True, exist_ok=True)
    starts, moment = timeline(shots)
    pipe = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{SIZE}x{SIZE}",
         "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p",
         "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
    for n in range(int(starts[-1] * FPS)):
        pipe.stdin.write(np.asarray(moment(n / FPS)).tobytes())
    pipe.stdin.close()
    if pipe.wait():
        raise SystemExit("ffmpeg failed")
    print(f"{out}: {starts[-1]:.0f} s")


if __name__ == "__main__":
    main()
