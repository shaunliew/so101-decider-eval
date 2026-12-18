"""All 20 end-to-end tasks (4 task types x layouts 5-9) run live with Clef-Flash alone (refined finding), in one
grid video on a shared robot clock. Failures are shown, not dropped. This is a fresh live rerun, so its score can
differ from the recorded e2e-v3-refine rows; it is printed and written to NAME.json next to the video.

  python make_so101_montage_video.py NAME [CACHE.pkl]   # -> so101_data/videos/NAME.mp4, NAME.jpg, NAME.json
With CACHE.pkl: reuse its recorded frames if it exists (no model calls), else record and save them there.
"""
import json
import os
import pickle
import re
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import make_so101_e2e_video as V
import so101_eval as E

PW, PH, CAP_H, GAP, LEFT, TOP, COL_H = 288, 216, 44, 6, 146, 84, 30
TASKS = (("all", "All four\ncubes"), ("order", "In a set\norder"), ("subset", "Only two\nnamed cubes"),
         ("except", "All but\none cube"))
SEEDS = range(5, 10)
DT, FPS, TAIL_S, FAST_VIDEO_S, HOLD_S = 0.1, 15, 3.0, 8.0, 3.0
SHORT = (("Choosing the next step (Clef-Flash)", "Choosing next step"), ("Decided: ", ""),
         ("Finding the ", "Find "), (" cube: whole table", ": table"), (" cube: wrist close-up", ": wrist"),
         (" cube: zoom", ": zoom"), ("Grabbing the ", "Grab "), (" cube at the found spot", ""),
         ("Putting it in the box", "Into the box"), ("-> square ", "-> "))


def short_goal(task: str, instruction: str) -> str:
    if task == "order":
        return "order: " + re.search(r"order: (.*?)\.", instruction).group(1)
    if task == "subset":
        a, b = re.search(r"only the (\w+) and (\w+)", instruction).groups()
        return f"only {a} + {b}"
    if task == "except":
        return "all except " + re.search(r"except the (\w+)", instruction).group(1)
    return "all four"


def shorten(cap: str) -> str:
    for a, b in SHORT:
        cap = cap.replace(a, b)
    return cap


def main() -> None:
    name = sys.argv[1]
    V.W, V.H = PW, PH  # record() renders at these sizes
    cache = sys.argv[2] if len(sys.argv) > 2 else None
    if cache and os.path.exists(cache):
        with open(cache, "rb") as f:
            runs = pickle.load(f)
    else:
        runs = record_all()
        if cache:
            with open(cache, "wb") as f:
                pickle.dump(runs, f)
    render(name, runs)


def record_all() -> dict:
    runs = {}
    for seed in SEEDS:
        for task, _ in TASKS:
            frames, row = V.record(task, seed)
            line = [(f, shorten(c)) for f, _w, _a, c in frames]  # front camera only
            end = f"DONE at {row['clock_s']:.0f} s" if row["success"] else f"FAILED ({row['clock_s']:.0f} s)"
            line[-1] = (line[-1][0], end)
            runs[(task, seed)] = (line, row)
            print(f"{task:6s} s{seed} success={row['success']} clock={row['clock_s']} s "
                  f"decisions={len(row['decisions'])}", flush=True)
    return runs


def render(name: str, runs: dict) -> None:
    ends = {k: len(line) * DT for k, (line, _) in runs.items()}
    ok_ends = [ends[k] for k, (_, r) in runs.items() if r["success"]] or [0.0]
    real_s = min(max(ok_ends) + TAIL_S, max(ends.values()))
    fast = max(1.0, (max(ends.values()) - real_s) / FAST_VIDEO_S)

    def robot_t(v: float) -> float:
        return v if v <= real_s else real_s + (v - real_s) * fast

    n_out = int((real_s + (max(ends.values()) - real_s) / fast + HOLD_S) * FPS)
    tw = LEFT + len(SEEDS) * (PW + GAP)
    th = TOP + COL_H + len(TASKS) * (CAP_H + PH + GAP)
    tw, th = tw + tw % 2, th + th % 2
    path = E.OUT / "videos" / f"{name}.mp4"
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                           "-s", f"{tw}x{th}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                           "-crf", "24", "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)
    title, head, cap_f, small = (ImageFont.truetype(V.BOLD, 26), ImageFont.truetype(V.BOLD, 17),
                                 ImageFont.truetype(V.BOLD, 13), ImageFont.truetype(V.FONT, 13))
    n_ok = sum(r["success"] for _, r in runs.values())
    for n in range(n_out):
        t = robot_t(n / FPS)
        c = Image.new("RGB", (tw, th), (16, 18, 22))
        d = ImageDraw.Draw(c)
        done_now = sum(r["success"] and t >= ends[k] for k, (_, r) in runs.items())
        d.text((14, 10), f"Clef-Flash alone, 20 tasks, cubes found from the cameras:  {done_now}/20 done", font=title,
               fill=(240, 241, 245))
        speed = "real speed" if t <= real_s else f"fast forward {fast:.0f}x"
        d.text((14, 48), f"4 kinds of task x 5 table layouts, each run on its own, shown side by side.  robot time {min(t, max(ends.values())):5.1f} s  ({speed})",
               font=head, fill=(170, 175, 185))
        for j, seed in enumerate(SEEDS):
            d.text((LEFT + j * (PW + GAP) + 6, TOP + 6), f"Layout {seed}", font=head, fill=(210, 212, 218))
        for i, (task, label) in enumerate(TASKS):
            y0 = TOP + COL_H + i * (CAP_H + PH + GAP)
            d.multiline_text((10, y0 + CAP_H + PH // 2 - 20), label, font=head, fill=(235, 236, 240), spacing=4)
            for j, seed in enumerate(SEEDS):
                line, row = runs[(task, seed)]
                k = min(int(t / DT), len(line) - 1)
                frame, cap = line[k]
                final = k == len(line) - 1
                x0 = LEFT + j * (PW + GAP)
                colour = ((80, 200, 120) if row["success"] else (240, 80, 90)) if final else (210, 212, 218)
                d.text((x0 + 4, y0 + 4), short_goal(task, row["instruction"]), font=small, fill=(160, 165, 175))
                d.text((x0 + 4, y0 + 22), cap, font=cap_f, fill=colour)
                c.paste(Image.fromarray(frame), (x0, y0 + CAP_H))
                if final:
                    d.rectangle((x0, y0 + CAP_H, x0 + PW - 1, y0 + CAP_H + PH - 1), outline=colour, width=4)
        ff.stdin.write(c.tobytes())
        if n == n_out - 1:
            c.save(path.with_suffix(".jpg"), quality=90)
    ff.stdin.close()
    if ff.wait() != 0:
        raise SystemExit("ffmpeg failed")
    summary = {f"{task}_s{seed}": {"success": r["success"], "clock_s": r["clock_s"], "decisions": len(r["decisions"])}
               for (task, seed), (_, r) in runs.items()}
    path.with_suffix(".json").write_text(json.dumps(summary, indent=1))
    print(f"wrote {path} ({n_out / FPS:.0f} s video, real speed to {real_s:.0f} s then {fast:.0f}x); "
          f"{n_ok}/20 done")


if __name__ == "__main__":
    main()
