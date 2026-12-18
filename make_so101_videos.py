"""Side-by-side replay videos of recorded SO-101 episodes, on one shared robot-time clock.

Replays each chosen episode with its recorded decisions (no model calls), grabs a frame every 0.1 s of robot
time, and holds the frame while a decider is thinking. Writes so101_data/videos/<name>.mp4.

  python make_so101_videos.py NAME TASK PERTURB SEED DECIDER [DECIDER ...]
"""
import os
import subprocess
import sys

os.environ.setdefault("MUJOCO_GL", "egl")  # before mujoco is imported

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import so101_eval as E

W, H = 400, 300  # one panel
HEAD = 92  # caption strip above each panel
DT = 0.1  # robot seconds per captured frame
FPS = 15
MAX_VIDEO_S = 45.0  # speed-up is chosen so the longest panel fits in this
BANNER_VIDEO_S = 2.0  # how long a surprise banner stays up, in video seconds
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
NAMES = {"clef": "Clef-Flash (old prompt)", "clefnh": "Clef-Flash (attempts-only history)", "think2knh": "Qwen3.5-35B-A3B only (2k think)",
         "combo": "Combo: Clef-Flash + Qwen3.5 checks", "oracle": "Oracle"}


def timeline(row: dict) -> tuple[list[tuple[np.ndarray, str]], list[tuple[float, str]]]:
    """One (frame, caption) per DT of robot time from a replay of the recorded episode, and the surprises
    as (robot time, text)."""
    events: list[tuple[float, str]] = []
    recorded = iter(row["decisions"])
    out: list[tuple[np.ndarray, str]] = []
    state = {"wait": 0.0, "caption": "", "next_t": 0.0}
    real_world, real_fns = E.World, (E.d_clef, E.d_think, E.d_gate, E.d_nothink)

    class World(real_world):
        def __init__(self, seed: int) -> None:
            super().__init__(seed)
            self.small = mujoco.Renderer(self.sk.m, H, W)
            self.sk.on_step = lambda sk: grab(self)

        def close(self) -> None:
            self.small.close()
            super().close()

    def render(w) -> np.ndarray:
        w.small.update_scene(w.sk.d, camera="front")
        return w.small.render().copy()

    def grab(w) -> None:
        t = w.sk.steps / 30 + state["wait"]
        if t >= state["next_t"]:
            out.append((render(w), state["caption"]))
            state["next_t"] += DT

    def replay(*_a, **_k) -> dict:
        d = next(recorded)
        w = WORLD[0]
        frame = render(w)
        sec = d["ms"] / 1000
        who = "Qwen" if d.get("used") == "think" or row["decider"] == "think2knh" else "Clef-Flash"
        why = {"done": " (check done)", "unsure": " (Clef unsure)", "repeat": " (repeat pick)"}.get(
            d.get("why"), "")
        pick = d["pick"].replace("pick_", "pick ")
        if sec >= DT:  # hold the frame while the model thinks
            for i in range(int(sec / DT)):
                out.append((frame, f"{who} thinking{why} {i * DT:.0f}/{sec:.0f} s" if sec >= 1
                            else f"{who} deciding ({sec:.1f} s)"))
        state["wait"] += sec
        state["next_t"] = max(state["next_t"], E_clock(w) + DT)
        state["caption"] = f"{who}: {pick}" + (f"  ({sec:.1f} s)" if sec >= 0.05 else f"  ({sec * 1000:.0f} ms)")
        return {k: v for k, v in d.items() if k not in ("step", "correct", "acceptable", "clock_s")}

    def E_clock(w) -> float:
        return w.sk.steps / 30 + state["wait"]

    WORLD: list = []

    class Tracked(World):
        def __init__(self, seed: int) -> None:
            super().__init__(seed)
            WORLD.append(self)

        def teleport_to_table(self, color: str) -> None:
            knock = self.sk.in_box(color)
            super().teleport_to_table(color)
            events.append((E_clock(self), f"THE TEST MOVED A CUBE ON PURPOSE: {color} cube knocked out of box" if knock
                           else f"THE TEST MOVED A CUBE ON PURPOSE: {color} cube slipped from grip"))

    E.World = Tracked
    E.d_clef = E.d_think = E.d_gate = E.d_nothink = replay
    try:
        if row["decider"] == "oracle":
            raise SystemExit("oracle needs no replay")
        ep = E.run_episode(row["decider"], row["task"], row["perturb"], row["seed"])
    finally:
        E.World = real_world
        E.d_clef, E.d_think, E.d_gate, E.d_nothink = real_fns
    assert [d["pick"] for d in ep["decisions"]] == [d["pick"] for d in row["decisions"]], "replay diverged"
    assert ep["success"] == row["success"] and abs(ep["clock_s"] - row["clock_s"]) < 0.5, "replay outcome differs"
    if row["success"]:
        end = f"SUCCESS at {row['clock_s']:.0f} s robot time"
    elif row["first_success_s"] is not None:
        end = f"FAILED: goal at {row['first_success_s']:.0f} s, never said done"
    elif set(row["in_box"]) - set(E.make_task(row["task"], np.random.default_rng(row["seed"]))["targets"]):
        end = f"FAILED: wrong cube put in the box ({row['clock_s']:.0f} s)"
    elif row["decisions"][-1]["pick"] == "done":
        end = (f"FAILED: wrong order, said done at {row['clock_s']:.0f} s"
               if row["task"] == "order" and len(row["in_box"]) == 4
               else f"FAILED: said done too early ({row['clock_s']:.0f} s)")
    elif row["decisions"][-1].get("timed_out"):
        end = "FAILED: out of time (15 min)"
    else:
        end = f"FAILED: out of decisions ({row['clock_s']:.0f} s)"
    out.append((out[-1][0], end))
    assert len(events) == len(row["events"]), "surprises differ from the recorded episode"
    return out, events


def panel(frame: np.ndarray, title: str, caption: str, t: float, final: bool, ok: bool, banner: str = "") -> Image.Image:
    img = Image.new("RGB", (W, H + HEAD), (16, 18, 22))
    img.paste(Image.fromarray(frame), (0, HEAD))
    d = ImageDraw.Draw(img)
    d.text((10, 8), title, font=ImageFont.truetype(BOLD, 17), fill=(235, 236, 240))
    d.text((10, 34), f"robot time {t:5.0f} s", font=ImageFont.truetype(FONT, 16), fill=(170, 175, 185))
    colour = ((80, 200, 120) if ok else (240, 80, 90)) if final else (
        (245, 170, 60) if "thinking" in caption else (210, 212, 218))
    if banner:  # make a surprise impossible to miss
        head, what = banner.split(": ", 1)  # two lines: the panel is too narrow for one
        d.rectangle((0, HEAD + H - 48, W, HEAD + H), fill=(190, 30, 45))
        d.text((10, HEAD + H - 44), head, font=ImageFont.truetype(BOLD, 14), fill=(255, 255, 255))
        d.text((10, HEAD + H - 23), what, font=ImageFont.truetype(BOLD, 15), fill=(255, 255, 255))
    d.text((10, 60), caption[:48], font=ImageFont.truetype(BOLD if final else FONT, 16), fill=colour)
    return img


def main() -> None:
    name, task, perturb, seed, *deciders = sys.argv[1:]
    rows = {(r["decider"], r["task"], r["perturb"], r["seed"]): r for r in E.load()}
    lines = {d: timeline(rows[(d, task, perturb, int(seed))]) for d in deciders}
    ok = {d: rows[(d, task, perturb, int(seed))]["success"] for d in deciders}
    longest = max(len(v[0]) for v in lines.values()) * DT
    speed = max(1.0, longest / MAX_VIDEO_S)
    n_out = int(longest / speed * FPS) + FPS * 2  # 2 s of final hold
    text = rows[(deciders[0], task, perturb, int(seed))]["instruction"]
    out_dir = E.OUT / "videos"
    out_dir.mkdir(exist_ok=True)
    path = out_dir / f"{name}.mp4"
    total_w, top = W * len(deciders), 44
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                           "-s", f"{total_w}x{H + HEAD + top}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
                           "-pix_fmt", "yuv420p", "-crf", "23", "-movflags", "+faststart", str(path)],
                          stdin=subprocess.PIPE)
    for i in range(n_out):
        t = i / FPS * speed
        canvas = Image.new("RGB", (total_w, H + HEAD + top), (16, 18, 22))
        ImageDraw.Draw(canvas).text(
            (10, 12), f"{text}   ({'the test moves cubes' if perturb == 'runtime' else 'the test moves no cubes'}, "
                      f"seed {seed}, video {speed:.0f}x robot time)",
            font=ImageFont.truetype(FONT, 15), fill=(170, 175, 185))
        for j, d in enumerate(deciders):
            seq, events = lines[d]
            k = min(int(t / DT), len(seq) - 1)
            final = k == len(seq) - 1
            frame, cap = seq[k]
            banner = next((txt for et, txt in events if et <= t < et + BANNER_VIDEO_S * speed and not final), "")
            canvas.paste(panel(frame, NAMES.get(d, d), cap, min(t, (len(seq) - 1) * DT), final, ok[d], banner),
                         (j * W, top))
        ff.stdin.write(canvas.tobytes())
    ff.stdin.close()
    if ff.wait() != 0:
        raise SystemExit("ffmpeg failed")
    print(f"wrote {path} ({n_out / FPS:.0f} s, {speed:.1f}x)")


if __name__ == "__main__":
    main()
