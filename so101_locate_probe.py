"""Feasibility probe: can the decision models find a cube well enough to grab it, without reading its position
from the simulator?

For each scene a target cube is named. Each setup (clef, qwen = Qwen3.5-35B-A3B with 4k thinking, combo) finds it
in three multiple-choice steps, because Clef-Flash's /v1/systemone can only answer choice, yes/no or score:
  1. front camera, table area cropped and gridded: "which cell holds the center of the <color> cube?"
  2. the arm hovers 9 cm up, aimed so that spot is mid-picture; wrist camera, gridded: same question
  3. a zoomed crop of the wrist picture around the chosen cell, gridded finer: same question
  Steps 2 and 3 also send the plain front picture first, so the model sees the whole table and the close-up.
A chosen cell's center pixel becomes a table position by intersecting its camera ray with the plane of the cube
centers (camera pose and lens from the model: perfect calibration). The true cube pose is used only to score:
position error, and whether a grasp at the found spot (with the jaws at a fixed angle, and at the true angle)
actually lifts the cube.

  python so101_locate_probe.py run [--scenes 50] [--setups clef qwen combo]   # appends to so101_data/locate.jsonl
  python so101_locate_probe.py report
"""
import argparse
import hashlib
import json
import os
import re
import statistics as st
import sys
import time

os.environ.setdefault("MUJOCO_GL", "egl")  # before mujoco is imported

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import so101_eval as E
from so101_skills import CARRY_Z, GRASP_Z, GRIP_CLOSED, GRIP_OPEN, HOVER

OUT = E.OUT / "locate.jsonl"
IMGS = E.OUT / "locate"
CUBE_Z = 0.015  # cube centers rest 1.5 cm above the table top (z = 0)
WORK_X, WORK_Y = (0.15, 0.31), (-0.16, 0.16)  # cube spawn area (0.23 +- 0.06, 0 +- 0.14) plus margin
HOVER_Z = HOVER  # 9 cm, as in Skills.pick: the arm cannot point straight down from 14 cm
FRONT_GRID, WRIST_GRID, ZOOM_GRID = (6, 4), (6, 4), (5, 5)  # (columns, rows); Qwen's /v1/decisions takes at most 26 options
ZOOM_CELLS = 3  # the zoom crop spans 3 x 3 cells of the wrist grid, centered on the chosen cell
GATE = 0.5
QWEN_MAX_TOKENS = 4096  # locating needs more thinking than choosing: at 2048 it often ran out
AIM_PX = (320, 200)  # where the estimate should appear in the wrist picture: centered, above the jaws
RETRY_PX = (AIM_PX, (240, 240), (400, 240), (320, 280))  # look again from another hover spot on retries
SEED0 = 100  # probe scenes never overlap the eval layouts (0-9)
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
COLS = "ABCDEFGH"


# ---------- geometry ----------
def cam(m, d, name: str):
    c = m.camera(name).id
    return d.cam_xpos[c].copy(), d.cam_xmat[c].reshape(3, 3).copy(), float(m.cam_fovy[c])


def project(camera, p: np.ndarray, w: int, h: int) -> tuple[float, float]:
    pos, r, fovy = camera
    f = (h / 2) / np.tan(np.deg2rad(fovy) / 2)
    q = r.T @ (p - pos)
    return w / 2 + f * q[0] / -q[2], h / 2 - f * q[1] / -q[2]


def unproject(camera, u: float, v: float, w: int, h: int, z: float = CUBE_Z) -> np.ndarray:
    pos, r, fovy = camera
    f = (h / 2) / np.tan(np.deg2rad(fovy) / 2)
    ray = r @ np.array([(u - w / 2) / f, -(v - h / 2) / f, -1.0])
    return pos + (z - pos[2]) / ray[2] * ray


# ---------- gridded pictures ----------
def gridded(img: np.ndarray, box: tuple[int, int, int, int], grid: tuple[int, int], out_w: int = 640):
    """Crop img to box (x0, y0, x1, y1), scale to out_w wide, draw a labeled grid. Returns the picture and
    {label: center pixel in the original image}."""
    x0, y0, x1, y1 = box
    crop = Image.fromarray(img).crop(box)
    scale = out_w / crop.width
    pic = crop.resize((out_w, round(crop.height * scale)), Image.LANCZOS)
    d = ImageDraw.Draw(pic)
    nc, nr = grid
    cw, ch = pic.width / nc, pic.height / nr
    font = ImageFont.truetype(FONT, max(11, int(min(cw, ch) / 4)))
    cells = {}
    for i in range(nc):
        for j in range(nr):
            label = f"{COLS[i]}{j + 1}"
            d.rectangle((i * cw, j * ch, (i + 1) * cw, (j + 1) * ch), outline=(255, 255, 255), width=1)
            d.text((i * cw + 3, j * ch + 2), label, font=font, fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
            cells[label] = (x0 + (i + 0.5) * cw / scale, y0 + (j + 0.5) * ch / scale)
    return pic, cells


# ---------- asking the models ----------
CACHE: dict[str, dict] = {}


def jpeg(pic: Image.Image) -> bytes:
    import io
    buf = io.BytesIO()
    pic.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def ask(model: str, pic: Image.Image, color: str, labels: list[str], scene_pic: Image.Image | None = None,
        deadline: float = float("inf")) -> dict:
    """One multiple-choice 'which cell' question. With scene_pic, the front view is sent first as context and the
    gridded picture second. Same pictures + question -> cached answer."""
    import base64
    raws = ([jpeg(scene_pic)] if scene_pic is not None else []) + [jpeg(pic)]
    key = f"{model}:{color}:" + ":".join(hashlib.sha1(r).hexdigest() for r in raws)
    if key in CACHE:
        return {**CACHE[key], "cached": True}
    urls = ["data:image/jpeg;base64," + base64.b64encode(r).decode() for r in raws]
    url = urls[-1]
    ctx = (f"A robot arm must grab the {color} cube. "
           + ("The first picture shows the whole table from the front camera. The second picture, from the "
              "camera on the robot's wrist, " if scene_pic is not None else "The picture ")
           + "is covered by a grid of labeled cells (column letter, row number).")
    question = f"Which cell contains the center of the {color} cube?"
    t = time.perf_counter()
    left = lambda cap: min(cap, deadline - time.perf_counter())  # post() raises TimeoutError at <= 0
    if model == "clef":
        a = E.post(f"{E.CLEF_URL}/v1/systemone", {
            "model": "clef", "state": ctx, "images": urls,
            "questions": {"cell": {"type": "choice", "instructions": question,
                                   "criteria": {c: f"cell {c}" for c in labels}}}}, left(600))["answers"]["cell"]
        res = {"cell": a["choice"], "top": max(a["probabilities"].values()), "probs": a["probabilities"]}
    else:
        text = f"{ctx}\n\n{question}\nCells: {', '.join(labels)}.\nAnswer with the cell label only, like {labels[0]}."
        body_req = {"model": "default", "temperature": 0, "max_tokens": QWEN_MAX_TOKENS,
                    "chat_template_kwargs": {"enable_thinking": True},
                    "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": u}} for u in urls]
                                  + [{"type": "text", "text": text}]}]}
        out = E.post(f"{E.QWEN_URL}/v1/chat/completions", body_req, left(1200))
        body = out["choices"][0]["message"]["content"] or ""
        finished = "</think>" in body
        found = re.findall(r"\b([A-H][1-8])\b", body.split("</think>")[-1]) if finished else []
        found = [c for c in found if c in labels]
        res = {"tokens": out["usage"]["completion_tokens"], "finished": finished}
        if found:
            res["cell"] = found[-1]
        else:  # out of tokens or no label: forced choice, given the partial reasoning (same as d_think)
            reasoning = body.split("</think>")[0].replace("<think>", "").strip()
            q = {"id": "cell", "type": "choice", "question": question,
                 "options": [{"name": c, "description": f"cell {c}"} for c in labels]}
            res["cell"] = E.post(f"{E.QWEN_URL}/v1/decisions", {
                "input": f"{ctx}\n\nAnalysis of the pictures:\n{reasoning}", "images": [{"url": u} for u in urls],
                "questions": [q]}, left(600))["answers"]["cell"]["choice"]
            res["read_from_partial"] = True
    res["ms"] = (time.perf_counter() - t) * 1000
    CACHE[key] = res
    return res


def ask_setup(setup: str, pic: Image.Image, color: str, labels: list[str], scene_pic=None,
              deadline: float = float("inf")) -> dict:
    if setup in ("clef", "qwen"):
        return {**ask(setup, pic, color, labels, scene_pic, deadline), "used": setup}
    c = ask("clef", pic, color, labels, scene_pic, deadline)
    if c["top"] >= GATE:
        return {**c, "used": "clef"}
    q = ask("qwen", pic, color, labels, scene_pic, deadline - c["ms"] / 1000 if c.get("cached") else deadline)
    return {**q, "ms": c["ms"] + q["ms"], "used": "qwen", "clef_cell": c["cell"], "top": c["top"]}


# ---------- one scene ----------
def locate(setup: str, seed: int, color: str, save: bool) -> dict:
    """Run the three steps for one setup in a fresh copy of the scene. Returns the found spot and the steps."""
    w = E.World(seed)
    try:
        return locate_in(w, setup, color, f"{seed}_{setup}" if save else None)
    finally:
        w.close()


class OutOfTime(Exception):
    pass


def local_mean(probs: dict, cells: dict, choice: str) -> tuple[float, float]:
    """Probability-weighted mean pixel over the chosen cell and its 8 neighbors."""
    ci, cj = COLS.index(choice[0]), int(choice[1:])
    near = [c for c in cells if abs(COLS.index(c[0]) - ci) <= 1 and abs(int(c[1:]) - cj) <= 1]
    wsum = sum(probs.get(c, 0.0) for c in near)
    return tuple(sum(probs.get(c, 0.0) * cells[c][k] for c in near) / wsum for k in (0, 1))


def locate_in(w, setup: str, color: str, save_as: str | None = None, budget_s: float = float("inf"),
              aim_px: tuple = AIM_PX, refine: bool = False) -> dict:
    """The three steps in a given (possibly mid-task) world; moves its arm. save_as: file prefix for pictures.
    Raises OutOfTime before a question once model time plus arm time used here exceeds budget_s.
    refine: the final ray hits the cube's top face (what the camera sees) and, when Clef answered, aims at the
    probability-weighted mean of the chosen cell and its neighbors (so101_locate_methods.py)."""
    sk, m, d = w.sk, w.sk.m, w.sk.d
    r = mujoco.Renderer(m, E.IMG_H, E.IMG_W)
    save = save_as is not None
    steps0 = sk.steps
    try:
        steps = []
        def timed(*a, **k):  # ask_setup with a deadline: the time left from budget_s (model + arm time so far)
            spent = sum(s["ms"] for s in steps)
            left = budget_s - spent / 1000 - (sk.steps - steps0) / 30
            if left <= 0:
                raise OutOfTime(spent)
            t0 = time.perf_counter()
            try:
                return ask_setup(*a, **k, deadline=t0 + left)
            except TimeoutError:  # the budget ran out mid-question: a charged failure, not a server error
                E.abort_all(E.QWEN_URL)
                E.abort_all(E.CLEF_URL)
                raise OutOfTime(spent + (time.perf_counter() - t0) * 1000)

        def snap(camera_name: str) -> np.ndarray:
            r.update_scene(d, camera=camera_name)
            return r.render().copy()

        # 1. front camera, table area only
        fc = cam(m, d, "front")
        corners = [project(fc, np.array([x, y, CUBE_Z]), E.IMG_W, E.IMG_H) for x in WORK_X for y in WORK_Y]
        us, vs = [c[0] for c in corners], [c[1] for c in corners]
        box = (max(0, int(min(us)) - 10), max(0, int(min(vs)) - 25), min(E.IMG_W, int(max(us)) + 10),
               min(E.IMG_H, int(max(vs)) + 10))
        front = snap("front")
        front_pic = Image.fromarray(front)  # sent with the wrist pictures as context
        pic, cells = gridded(front, box, FRONT_GRID)
        a = timed(setup, pic, color, list(cells))
        est = unproject(fc, *cells[a["cell"]], E.IMG_W, E.IMG_H)
        steps.append({"step": "front", **a, "est": est[:2].round(4).tolist()})
        if save:
            pic.save(IMGS / f"{save_as}_1front.jpg", quality=85)

        # 2. hover above that spot, wrist camera
        aim(sk, m, d, est, px=aim_px)
        wc = cam(m, d, "wrist_cam")
        wimg = snap("wrist_cam")
        pic, cells = gridded(wimg, (0, 0, E.IMG_W, E.IMG_H), WRIST_GRID)
        a = timed(setup, pic, color, list(cells), front_pic)
        u, v = cells[a["cell"]]
        est = unproject(wc, u, v, E.IMG_W, E.IMG_H)
        steps.append({"step": "wrist", **a, "est": est[:2].round(4).tolist()})
        if save:
            pic.save(IMGS / f"{save_as}_2wrist.jpg", quality=85)

        # 3. zoomed crop of the same wrist picture around the chosen cell
        cw, ch = E.IMG_W / WRIST_GRID[0], E.IMG_H / WRIST_GRID[1]
        half_w, half_h = ZOOM_CELLS * cw / 2, ZOOM_CELLS * ch / 2
        zx0 = int(min(max(0, u - half_w), E.IMG_W - 2 * half_w))
        zy0 = int(min(max(0, v - half_h), E.IMG_H - 2 * half_h))
        pic, cells = gridded(wimg, (zx0, zy0, int(zx0 + 2 * half_w), int(zy0 + 2 * half_h)), ZOOM_GRID)
        a = timed(setup, pic, color, list(cells), front_pic)
        if refine:
            px = local_mean(a["probs"], cells, a["cell"]) if "probs" in a else cells[a["cell"]]
            est = unproject(wc, *px, E.IMG_W, E.IMG_H, 2 * CUBE_Z)
        else:
            est = unproject(wc, *cells[a["cell"]], E.IMG_W, E.IMG_H)
        steps.append({"step": "zoom", **a, "est": est[:2].round(4).tolist()})
        if save:
            pic.save(IMGS / f"{save_as}_3zoom.jpg", quality=85)
        return {"est": est[:2].tolist(), "steps": steps}
    finally:
        r.close()


def aim(sk, m, d, est: np.ndarray, iters: int = 4, px: tuple = AIM_PX) -> None:
    """Hover so the estimated spot shows at AIM_PX in the wrist picture: that camera looks forward and to the
    side, so hovering straight above the spot puts it at the edge, behind a jaw. Uses only the estimate and the
    arm's own pose."""
    hover = np.array(est[:2], dtype=float)
    for _ in range(iters):
        sk.move_to(np.array([hover[0], hover[1], HOVER_Z]), 0.0)
        seen = unproject(cam(m, d, "wrist_cam"), *px, E.IMG_W, E.IMG_H)[:2]
        hover += np.clip(est[:2] - seen, -0.05, 0.05)


HOLD_STEPS = 20  # strict check: the named cube must stay between the fingertips this long at carry height


def grasp(seed: int, color: str, xy, yaw: float | None) -> bool:
    """Fresh scene: pick at xy with jaws at yaw (None = the cube's true angle).
    True only if the named cube stays between the fingertips, off the table, for HOLD_STEPS."""
    w = E.World(seed)
    try:
        sk = w.sk
        if yaw is None:
            yaw = sk.yaw(f"{color}_cube")
        sk.gripper(GRIP_OPEN, 6)  # same moves as Skills.pick, at the found spot instead of the true one
        sk.move_to(np.array([xy[0], xy[1], HOVER]), yaw)
        sk.move_to(np.array([xy[0], xy[1], GRASP_Z]), yaw)
        sk.gripper(GRIP_CLOSED, 15)
        sk.move_to(np.array([xy[0], xy[1], CARRY_Z]), yaw)
        for _ in range(HOLD_STEPS):
            sk.hold(1)
            p, tip = sk.pos(f"{color}_cube"), sk.d.site_xpos[sk.site]
            if np.linalg.norm(p - tip) >= 0.035 or p[2] <= 0.03:
                return False
        return True
    finally:
        w.close()


def scene(seed: int, setups: list[str], save: bool) -> list[dict]:
    rng = np.random.default_rng(seed)
    color = str(rng.choice(E.COLORS))
    w = E.World(seed)
    true_xy, true_yaw = w.sk.pos(f"{color}_cube")[:2].tolist(), w.sk.yaw(f"{color}_cube")
    w.close()
    base = {"seed": seed, "color": color, "true_xy": true_xy, "true_yaw_deg": round(np.rad2deg(true_yaw), 1),
            "oracle_grasp_fixed_yaw": grasp(seed, color, true_xy, 0.0),
            "oracle_grasp_true_yaw": grasp(seed, color, true_xy, None)}
    rows = []
    for s in setups:
        t = time.perf_counter()
        try:
            loc = locate(s, seed, color, save)
        except Exception as e:  # keep the probe going; record the failure
            rows.append({**base, "setup": s, "error": f"{type(e).__name__}: {e}"})
            continue
        err = [100 * float(np.linalg.norm(np.array(st_["est"]) - np.array(true_xy))) for st_ in loc["steps"]]
        rows.append({**base, "setup": s, "est_xy": loc["est"], "err_cm": [round(x, 2) for x in err],
                     "grasp_fixed_yaw": grasp(seed, color, loc["est"], 0.0),
                     "grasp_true_yaw": grasp(seed, color, loc["est"], None),
                     "model_s": round(sum(x["ms"] for x in loc["steps"]) / 1000, 2),
                     "wall_s": round(time.perf_counter() - t, 1), "steps": loc["steps"]})
    return rows


# ---------- run / report ----------
def done() -> set[tuple]:
    if not OUT.exists():
        return set()
    return {(r["seed"], r["setup"]) for r in map(json.loads, OUT.open()) if "error" not in r}


def run(n: int, setups: list[str]) -> None:
    IMGS.mkdir(parents=True, exist_ok=True)
    have = done()
    for seed in range(SEED0, SEED0 + n):
        todo = [s for s in setups if (seed, s) not in have]
        if not todo:
            continue
        for row in scene(seed, todo, save=seed < SEED0 + 5):
            with OUT.open("a") as f:
                f.write(json.dumps(row) + "\n")
            print(seed, row["setup"], row.get("err_cm"), row.get("grasp_fixed_yaw"), row.get("grasp_true_yaw"),
                  row.get("model_s"), row.get("error", ""), flush=True)


STRICT = OUT.with_name("locate_strict.jsonl")


def regrade() -> None:
    """Re-score every saved row with the strict grasp check (no model calls)."""
    oracle, out = {}, []
    for r in map(json.loads, OUT.open()):
        if "error" not in r:
            sd, c = r["seed"], r["color"]
            if sd not in oracle:
                oracle[sd] = (grasp(sd, c, r["true_xy"], 0.0), grasp(sd, c, r["true_xy"], None))
            r = {**r, "oracle_grasp_fixed_yaw": oracle[sd][0], "oracle_grasp_true_yaw": oracle[sd][1],
                 "grasp_fixed_yaw": grasp(sd, c, r["est_xy"], 0.0), "grasp_true_yaw": grasp(sd, c, r["est_xy"], None)}
        out.append(r)
    STRICT.write_text("".join(json.dumps(r) + "\n" for r in out))
    print(f"regraded {len(out)} rows -> {STRICT}")


def report(path=OUT) -> None:
    allr = list(map(json.loads, path.open()))
    errs = [r for r in allr if "error" in r]
    clean = {(r["seed"], r["setup"]): r for r in allr if "error" not in r}  # last row per key wins
    have = {}
    for sd, su in clean:
        have.setdefault(sd, set()).add(su)
    # compare setups only on scenes every setup finished
    want = set().union(*have.values()) if have else set()
    seeds = sorted(sd for sd, su in have.items() if su == want)
    rows = [r for (sd, _), r in clean.items() if sd in seeds]
    first = {r["seed"]: r for r in rows}
    pct = lambda xs: f"{100 * sum(xs) / len(xs):.0f}%" if xs else "-"
    print(f"{len(seeds)} matched scenes (all setups done), {len(have) - len(seeds)} partial, {len(errs)} errored rows")
    print(f"oracle (true position): grasp fixed yaw {pct([first[s]['oracle_grasp_fixed_yaw'] for s in seeds])}, "
          f"true yaw {pct([first[s]['oracle_grasp_true_yaw'] for s in seeds])}")
    for s in ("clef", "qwen", "combo"):
        rs = [r for r in rows if r["setup"] == s]
        if not rs:
            continue
        e = list(zip(*[r["err_cm"] for r in rs]))
        print(f"{s:6s} n={len(rs):3d}  median error cm front/wrist/zoom "
              f"{st.median(e[0]):.1f}/{st.median(e[1]):.1f}/{st.median(e[2]):.1f}  "
              f"within 1 cm {pct([x <= 1 for x in e[2]])}  within 1.5 cm {pct([x <= 1.5 for x in e[2]])}  "
              f"grasp fixed yaw {pct([r['grasp_fixed_yaw'] for r in rs])}  true yaw {pct([r['grasp_true_yaw'] for r in rs])}  "
              f"median model time {st.median(r['model_s'] for r in rs):.1f} s  "
              f"qwen asked {sum(x['used'] == 'qwen' for r in rs for x in r['steps'])}/{3 * len(rs)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "report", "regrade", "report-strict"))
    ap.add_argument("--scenes", type=int, default=30)
    ap.add_argument("--setups", nargs="+", default=["clef", "qwen", "combo"])
    a = ap.parse_args()
    {"run": lambda: run(a.scenes, a.setups), "report": report, "regrade": regrade,
     "report-strict": lambda: report(STRICT)}[a.cmd]()


if __name__ == "__main__":
    main()
