"""Side-by-side replay of two recorded end-to-end SO-101 tasks (so101_e2e.py rows), on one shared robot clock.

Replays each row with its recorded answers (no model calls): the chosen cube, the three grid squares and the
recorded grab spot, and holds the frame while the model was answering. Asserts the replay ends like the record.
Plays at real speed until shortly after the faster setup finishes, then speeds up so the slower one fits.
Writes so101_data/videos/NAME.mp4 and NAME.jpg (a thumbnail just after the faster setup finishes).

  python make_so101_compare_video.py NAME TASK SEED CFG:SETUP CFG:SETUP
  e.g. compare_order_s5 order 5 e2e-v3-refine:clef e2e-v3-refine-cap7200:qwen
"""
import json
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

W, H, TOP, HEAD, FOOT = 560, 420, 74, 76, 44
DT, FPS = 0.1, 15
REAL_TAIL_S, FAST_VIDEO_S, HOLD_S = 4.0, 20.0, 3.0  # real speed until the faster one is done + 4 s; rest in 20 s
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
NAMES = {"clef": "Clef-Flash alone", "qwen": "Qwen3.5-35B-A3B alone", "combo": "Clef-Flash + Qwen when unsure"}
STEP_NAMES = ("whole table", "wrist close-up", "zoom")


def load(cfg: str, setup: str, task: str, seed: int) -> dict:
    rows = [r for r in map(json.loads, (E.OUT / "e2e.jsonl").open())
            if r.get("cfg") == cfg and r["setup"] == setup and r["task"] == task and r["seed"] == seed
            and "error" not in r]
    if len(rows) != 1:
        raise SystemExit(f"expected one row for {cfg} {setup} {task} s{seed}, found {len(rows)}")
    return rows[0]


def timeline(row: dict) -> list[tuple[np.ndarray, str]]:
    """One (front frame, caption) per DT of robot time, from a replay of the recorded row."""
    out: list[tuple[np.ndarray, str]] = []
    st = {"wait": 0.0, "next_t": 0.0, "cap": "Starting", "w": None, "q": 0, "loc": None}
    who = "Qwen" if row["setup"] == "qwen" else "Clef-Flash"
    decisions = iter(row["decisions"])

    class World(E.World):
        def __init__(self, seed: int) -> None:
            super().__init__(seed)
            self.small = mujoco.Renderer(self.sk.m, H, W)
            self.sk.on_step = lambda sk: grab(self)
            st["w"] = self

        def close(self) -> None:
            self.small.close()
            super().close()

    def render(w) -> np.ndarray:
        w.small.update_scene(w.sk.d, camera="front")
        return w.small.render().copy()

    def grab(w) -> None:
        t = w.sk.steps / 30 + st["wait"]
        while t >= st["next_t"]:
            out.append((render(w), st["cap"]))
            st["next_t"] += DT

    def hold(ms: float, what: str) -> None:  # the table is frozen while the model answers
        w = st["w"]
        frame, start = render(w), w.sk.steps / 30 + st["wait"]
        st["wait"] += ms / 1000
        while st["next_t"] <= start + ms / 1000:
            el = max(0.0, st["next_t"] - start)
            out.append((frame, f"{who} thinking: {what}  {el:.0f} s" if ms >= 1000 else f"{who}: {what}"))
            st["next_t"] += DT

    def decide(*_a, **_k) -> dict:
        d = next(decisions)
        hold(d["ms"], "what next?")
        st["cap"] = f"{who} decided: {d['pick'].replace('pick_', 'pick ')}"
        st["loc"] = d.get("locate")
        return {k: v for k, v in d.items() if k not in ("step", "correct", "acceptable", "clock_s", "locate")}

    def ask_setup(setup, pic, color, labels, *a, **k) -> dict:
        s = st["loc"]["steps"][st["q"]]
        name = STEP_NAMES[min(st["q"], 2)]
        hold(s["ms"], f"where is {color}? ({name})")
        st["q"] += 1
        st["cap"] = f"Grabbing the {color} cube" if st["q"] == 3 else f"{who}: {color} is in square {s['cell']}"
        return {"cell": s["cell"], "top": s.get("top", 1.0), "ms": s["ms"], "used": s["used"]}

    def locate_in(w, setup, color, *a, **k) -> dict:
        st["q"] = 0
        res = real_locate(w, setup, color, *a, **k)
        return {**res, "est": st["loc"]["est"]}  # the recorded grab spot (the zoom answer's probabilities)

    def place(sk, *a, **k):
        st["cap"] = "Putting it in the box"
        return real_place(sk, *a, **k)

    real = (E.World, E.d_clef, E.d_think, E.d_gate, E.d_nothink, L.ask_setup, L.locate_in, Skills.place_in_box)
    real_locate, real_place = L.locate_in, Skills.place_in_box
    E.World, L.ask_setup, L.locate_in, Skills.place_in_box = World, ask_setup, locate_in, place
    E.d_clef = E.d_think = E.d_gate = E.d_nothink = decide
    X.REFINE = row["cfg"].startswith("e2e-v3")
    cap = 7200.0 if "cap7200" in row["cfg"] else X.CAP_S
    try:
        ep = E.run_episode(X.DECIDER[row["setup"]], row["task"], "none", row["seed"],
                           pick_fn=X.vision_pick(row["setup"]), cap_s=cap, max_decisions=X.MAX_DECISIONS)
    finally:
        E.World, E.d_clef, E.d_think, E.d_gate, E.d_nothink, L.ask_setup, L.locate_in, Skills.place_in_box = real
    assert [d["pick"] for d in ep["decisions"]] == [d["pick"] for d in row["decisions"]], "replay diverged"
    assert ep["success"] == row["success"] and abs(ep["clock_s"] - row["clock_s"]) < 1.0, \
        f"replay ends differently: {ep['success']} {ep['clock_s']} vs {row['success']} {row['clock_s']}"
    end = f"DONE at {fmt(row['clock_s'])}" if row["success"] else f"FAILED ({fmt(row['clock_s'])})"
    out.append((out[-1][0], end))
    return out


def fmt(s: float) -> str:
    return f"{s:.0f} s" if s < 120 else f"{int(s // 60)} min {int(s % 60):02d} s"


def main() -> None:
    name, task, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
    rows = [load(*spec.split(":"), task, seed) for spec in sys.argv[4:6]]
    lines = [timeline(r) for r in rows]
    ends = [len(x) * DT for x in lines]
    real_s = min(ends) + REAL_TAIL_S
    fast = max(1.0, (max(ends) - real_s) / FAST_VIDEO_S)

    def robot_t(v: float) -> float:
        return v if v <= real_s else real_s + (v - real_s) * fast

    n_out = int((real_s + (max(ends) - real_s) / fast + HOLD_S) * FPS)
    tw, th = 2 * W + 20, TOP + HEAD + H + FOOT
    path = E.OUT / "videos" / f"{name}.mp4"
    path.parent.mkdir(exist_ok=True)
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                           "-s", f"{tw}x{th}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                           "-crf", "23", "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)
    size = 24  # shrink the task line until it fits
    while ImageFont.truetype(BOLD, size).getlength(rows[0]["instruction"]) > tw - 28:
        size -= 1
    title, big, mid, small = (ImageFont.truetype(BOLD, size), ImageFont.truetype(BOLD, 21),
                              ImageFont.truetype(BOLD, 17), ImageFont.truetype(FONT, 15))
    thumb_n = int((min(ends) + 1.5) * FPS)
    for n in range(n_out):
        t = robot_t(n / FPS)
        c = Image.new("RGB", (tw, th), (16, 18, 22))
        d = ImageDraw.Draw(c)
        d.text((14, 10), rows[0]["instruction"], font=title, fill=(240, 241, 245))
        d.text((14, 44), f"Same layout ({seed}), same task. Each model picks the next cube AND finds it in the "
                         f"cameras; the table is frozen while it thinks.", font=small, fill=(170, 175, 185))
        for j, (row, line) in enumerate(zip(rows, lines)):
            k = min(int(t / DT), len(line) - 1)
            frame, cap = line[k]
            final = k == len(line) - 1
            x0 = j * (W + 20)
            d.text((x0 + 10, TOP + 6), NAMES[row["setup"]], font=big, fill=(240, 241, 245))
            colour = ((80, 200, 120) if row["success"] else (240, 80, 90)) if final else \
                ((245, 170, 60) if "thinking" in cap else (210, 212, 218))
            d.text((x0 + 10, TOP + 40), cap, font=mid, fill=colour)
            c.paste(Image.fromarray(frame), (x0, TOP + HEAD))
            if final:
                d.rectangle((x0, TOP + HEAD, x0 + W - 1, TOP + HEAD + H - 1), outline=colour, width=5)
        speed = "real speed" if t <= real_s else f"fast forward {fast:.0f}x"
        d.text((14, TOP + HEAD + H + 12), f"robot time {fmt(min(t, max(ends)))}   ({speed})", font=mid,
               fill=(235, 236, 240))
        ff.stdin.write(c.tobytes())
        if n == thumb_n:
            c.save(path.with_suffix(".jpg"), quality=90)
    ff.stdin.close()
    if ff.wait() != 0:
        raise SystemExit("ffmpeg failed")
    print(f"wrote {path} ({n_out / FPS:.0f} s video; real speed to {real_s:.0f} s, then {fast:.0f}x); "
          + "; ".join(f"{r['setup']} success={r['success']} clock={r['clock_s']}" for r in rows))


if __name__ == "__main__":
    main()
