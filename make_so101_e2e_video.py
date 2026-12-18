"""Video of one end-to-end SO-101 task, run live with Clef-Flash (refined finding, as so101_e2e.py --refine).

Three panels: front camera, wrist camera, and the gridded picture the model is being asked about (chosen square
outlined; after the zoom question, the probability-weighted aim point as a dot). The clock is robot time: arm
motion plus model time. This reruns the task, so it can differ from the recorded run of the same layout.

  python make_so101_e2e_video.py NAME TASK SEED     # e.g. e2e_all_s7 all 7 -> so101_data/videos/NAME.mp4
"""
import os
import subprocess
import sys

os.environ.setdefault("MUJOCO_GL", "egl")  # before mujoco is imported

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import so101_e2e as X
import so101_eval as E
import so101_locate_probe as L
from so101_skills import Skills

W, H, HEAD, TOP = 400, 300, 70, 44
DT, FPS, MAX_VIDEO_S = 0.1, 15, 45.0
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
STEP_NAMES = ("whole table", "wrist close-up", "zoom")


def record(task: str, seed: int) -> tuple[list, dict]:
    frames: list[tuple[np.ndarray, np.ndarray, Image.Image | None, str]] = []
    st = {"cap": "Starting", "ask": None, "next_t": 0.0, "wait": 0.0, "q": 0, "world": None}

    def grab(w) -> None:
        t = w.sk.steps / 30 + st["wait"]
        while t >= st["next_t"]:
            frames.append((cam(w, "front"), cam(w, "wrist_cam"), st["ask"], st["cap"]))
            st["next_t"] += DT

    def cam(w, name: str) -> np.ndarray:
        w.small.update_scene(w.sk.d, camera=name)
        return w.small.render().copy()

    def waited(ms: float) -> None:  # the table is frozen while the model answers: hold the frame
        st["wait"] += ms / 1000
        grab(st["world"])

    class World(E.World):
        def __init__(self, seed: int) -> None:
            super().__init__(seed)
            self.small = mujoco.Renderer(self.sk.m, H, W)
            self.sk.on_step = lambda sk: grab(self)
            st["world"] = self

        def close(self) -> None:
            self.small.close()
            super().close()

    real_clef, real_ask, real_locate, real_place = E.d_clef, L.ask_setup, L.locate_in, Skills.place_in_box

    def d_clef(*a, **k):
        st["cap"], st["ask"] = "Choosing the next step (Clef-Flash)", None
        grab(st["world"])
        d = real_clef(*a, **k)
        pick = d["pick"].replace("pick_", "pick ")
        st["cap"] = f"Decided: {pick}  ({100 * d.get('top', 0):.0f}% sure)"
        waited(d["ms"])
        return d

    def locate_in(w, setup, color, *a, **k):
        st["q"], st["color"] = 0, color
        return real_locate(w, setup, color, *a, **k)

    def ask_setup(setup, pic, color, labels, *a, **k):
        name = STEP_NAMES[min(st["q"], 2)]
        st["cap"], st["ask"] = f"Finding the {color} cube: {name}", pic
        grab(st["world"])
        r = real_ask(setup, pic, color, labels, *a, **k)
        st["ask"] = mark(pic, labels, r)
        st["cap"] = f"Finding the {color} cube: {name} -> square {r['cell']}"
        st["q"] += 1
        waited(r["ms"])
        if st["q"] == 3:
            st["cap"] = f"Grabbing the {color} cube at the found spot"
        return r

    def place(sk, *a, **k):
        st["cap"] = "Putting it in the box"
        return real_place(sk, *a, **k)

    E.World, E.d_clef, L.ask_setup, L.locate_in, Skills.place_in_box = World, d_clef, ask_setup, locate_in, place
    X.REFINE = True
    try:
        row = E.run_episode(X.DECIDER["clef"], task, "none", seed, pick_fn=X.vision_pick("clef"), cap_s=X.CAP_S,
                            max_decisions=X.MAX_DECISIONS)
    finally:
        E.d_clef, L.ask_setup, L.locate_in, Skills.place_in_box = real_clef, real_ask, real_locate, real_place
    last = frames[-1]
    frames.append((last[0], last[1], last[2], ("Done: task complete" if row["success"] else "Task failed")))
    return frames, row


def mark(pic: Image.Image, labels: list[str], r: dict) -> Image.Image:
    """Outline the chosen square; with probabilities, also the weighted aim point (zoom step, as --refine)."""
    img = pic.copy()
    d = ImageDraw.Draw(img)
    nc = max(L.COLS.index(c[0]) for c in labels) + 1
    nr = max(int(c[1:]) for c in labels)
    cw, ch = img.width / nc, img.height / nr
    i, j = L.COLS.index(r["cell"][0]), int(r["cell"][1:]) - 1
    d.rectangle((i * cw, j * ch, (i + 1) * cw, (j + 1) * ch), outline=(255, 210, 0), width=4)
    if "probs" in r and len(labels) == L.ZOOM_GRID[0] * L.ZOOM_GRID[1]:
        centers = {c: ((L.COLS.index(c[0]) + 0.5) * cw, (int(c[1:]) - 0.5) * ch) for c in labels}
        x, y = L.local_mean(r["probs"], centers, r["cell"])
        d.ellipse((x - 9, y - 9, x + 9, y + 9), fill=(0, 220, 255), outline=(0, 0, 0), width=2)
    return img


def panel(img: np.ndarray | Image.Image | None, title: str) -> Image.Image:
    out = Image.new("RGB", (W, H + 30), (16, 18, 22))
    ImageDraw.Draw(out).text((10, 6), title, font=ImageFont.truetype(BOLD, 15), fill=(235, 236, 240))
    if img is not None:
        im = img if isinstance(img, Image.Image) else Image.fromarray(img)
        im = im.copy()
        im.thumbnail((W, H))
        out.paste(im, ((W - im.width) // 2, 30 + (H - im.height) // 2))
    return out


def main() -> None:
    name, task, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
    frames, row = record(task, seed)
    longest = len(frames) * DT
    speed = max(1.0, longest / MAX_VIDEO_S)
    n_out = int(longest / speed * FPS) + FPS * 3
    path = E.OUT / "videos" / f"{name}.mp4"
    path.parent.mkdir(exist_ok=True)
    tw, th = 3 * W, TOP + HEAD + H + 30
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                           "-s", f"{tw}x{th}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                           "-crf", "23", "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)
    big, small = ImageFont.truetype(BOLD, 22), ImageFont.truetype(FONT, 15)
    for n in range(n_out):
        t = n / FPS * speed
        k = min(int(t / DT), len(frames) - 1)
        front, wrist, ask, cap = frames[k]
        final = k == len(frames) - 1
        c = Image.new("RGB", (tw, th), (16, 18, 22))
        d = ImageDraw.Draw(c)
        d.text((10, 12), f"{row['instruction']}   (Clef-Flash alone, from the cameras; layout {seed}; "
                         f"video {speed:.1f}x robot time)", font=small, fill=(170, 175, 185))
        colour = ((80, 200, 120) if row["success"] else (240, 80, 90)) if final else (235, 236, 240)
        d.text((10, TOP + 8), cap, font=big, fill=colour)
        d.text((tw - 230, TOP + 12), f"robot time {min(t, longest):5.1f} s", font=small, fill=(170, 175, 185))
        for j, (img, title) in enumerate(((front, "Front camera"), (wrist, "Wrist camera"),
                                          (ask, "What the model is asked"))):
            c.paste(panel(img, title), (j * W, TOP + HEAD))
        ff.stdin.write(c.tobytes())
    ff.stdin.close()
    if ff.wait() != 0:
        raise SystemExit("ffmpeg failed")
    print(f"wrote {path} ({n_out / FPS:.0f} s video, {speed:.1f}x); success={row['success']} "
          f"clock={row['clock_s']} s decisions={len(row['decisions'])}")


if __name__ == "__main__":
    main()
