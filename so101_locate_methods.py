"""Result B follow-up: cheaper ways for Clef-Flash to find a cube more precisely. Clef only (one model call per
question, ~1 s). One pass per scene asks the same questions as so101_locate_probe.py (front, wrist, zoom) plus one
closer look, keeps every probability, and scores several ways of turning the answers into a table position:

  zoom/look, center/top    final picture = the zoom crop, or a second, closer wrist picture (half-size crop)
  argmax/local             the chosen cell's center, or the probability-weighted mean of its 3x3 neighborhood
  plane                    ray hits the cube-center height (1.5 cm, as in the probe) or the top face (3 cm),
                           which is the part the camera sees

Also scored: grid_best (the cell center nearest the truth: the best any answer could do) and whether the crop
contains the cube. Every estimate is grasp-tested in a fresh scene with and without the 1 cm bias toward the robot
used in so101_e2e.py. True poses are used only to score.

  python so101_locate_methods.py run --seeds 130 15        # development scenes
  python so101_locate_methods.py report [--seeds 130 15]
"""
import argparse
import json
import statistics as st
import sys
import time

import mujoco
import numpy as np
from PIL import Image

import so101_eval as E
import so101_locate_probe as L

OUT = E.OUT / "locate_methods.jsonl"
TOP_Z = 2 * L.CUBE_Z  # top face of the 3 cm cube
BIAS_X = 0.01  # as so101_e2e.GRASP_BIAS_X
LOOK_FRAC = 0.5  # the closer look crops half the zoom crop's width and height


def ask_clef(pic, color, labels, scene_pic) -> dict:
    import base64
    pics = (pic,) if scene_pic is None else (scene_pic, pic)
    urls = ["data:image/jpeg;base64," + base64.b64encode(L.jpeg(p)).decode() for p in pics]
    ctx = (f"A robot arm must grab the {color} cube. "  # same wording as so101_locate_probe.ask
           + ("The first picture shows the whole table from the front camera. The second picture, from the "
              "camera on the robot's wrist, " if scene_pic is not None else "The picture ")
           + "is covered by a grid of labeled cells (column letter, row number).")
    t = time.perf_counter()
    a = E.post(f"{E.CLEF_URL}/v1/systemone", {
        "model": "clef", "state": ctx, "images": urls,
        "questions": {"cell": {"type": "choice", "instructions": f"Which cell contains the center of the {color} cube?",
                               "criteria": {c: f"cell {c}" for c in labels}}}}, 600)["answers"]["cell"]
    return {"cell": a["choice"], "probs": a["probabilities"], "ms": (time.perf_counter() - t) * 1000}


def crop_box(u, v, half_w, half_h):
    x0 = int(min(max(0, u - half_w), E.IMG_W - 2 * half_w))
    y0 = int(min(max(0, v - half_h), E.IMG_H - 2 * half_h))
    return x0, y0, int(x0 + 2 * half_w), int(y0 + 2 * half_h)


def final_stage(name, camera, box, probs_cells, choice, true3, out):
    """Score one final picture: estimates for each (argmax|local) x (center|top) plane, grid_best, coverage."""
    probs, cells = probs_cells
    out[f"{name}_raw"] = {"choice": choice, "probs": probs, "cells": {c: [round(x, 1) for x in uv] for c, uv in cells.items()},
                          "cam": [camera[0].tolist(), camera[1].tolist(), camera[2]]}  # to score new variants offline
    px = {"argmax": cells[choice], "local": L.local_mean(probs, cells, choice)}
    for how, (u, v) in px.items():
        for plane, z in (("center", L.CUBE_Z), ("top", TOP_Z)):
            out[f"{name}/{how}/{plane}"] = L.unproject(camera, u, v, E.IMG_W, E.IMG_H, z)[:2].tolist()
    tu, tv = L.project(camera, np.array([true3[0], true3[1], TOP_Z]), E.IMG_W, E.IMG_H)
    out[f"{name}_covered"] = bool(box[0] <= tu < box[2] and box[1] <= tv < box[3])
    world = {c: L.unproject(camera, *uv, E.IMG_W, E.IMG_H, TOP_Z)[:2] for c, uv in cells.items()}
    best = min(world, key=lambda c: np.linalg.norm(world[c] - true3[:2]))  # nearest on the table
    out[f"{name}_best_cell_is_choice"] = best == choice
    out[f"{name}/grid_best/top"] = world[best].tolist()
    out[f"{name}_true_xy"] = true3[:2].tolist()  # cube position when this picture was taken


def scene(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    color = str(rng.choice(E.COLORS))  # same target as the probe picks for this seed
    w = E.World(seed)
    sk, m, d = w.sk, w.sk.m, w.sk.d
    r = mujoco.Renderer(m, E.IMG_H, E.IMG_W)
    snap = lambda name: (r.update_scene(d, camera=name), r.render().copy())[1]
    row = {"seed": seed, "color": color, "true_xy_pre": sk.pos(f"{color}_cube")[:2].tolist()}
    ms = []
    try:
        # 1-3: same as the probe (front grid, aim, wrist grid, zoom crop), clef only
        fc = L.cam(m, d, "front")
        corners = [L.project(fc, np.array([x, y, L.CUBE_Z]), E.IMG_W, E.IMG_H) for x in L.WORK_X for y in L.WORK_Y]
        us, vs = [c[0] for c in corners], [c[1] for c in corners]
        box = (max(0, int(min(us)) - 10), max(0, int(min(vs)) - 25), min(E.IMG_W, int(max(us)) + 10),
               min(E.IMG_H, int(max(vs)) + 10))
        front = snap("front")
        front_pic = Image.fromarray(front)
        pic, cells = L.gridded(front, box, L.FRONT_GRID)
        a = ask_clef(pic, color, list(cells), None)  # front step has no context picture, as in the probe
        ms.append(a["ms"])
        est = L.unproject(fc, *cells[a["cell"]], E.IMG_W, E.IMG_H)
        L.aim(sk, m, d, est)
        wc = L.cam(m, d, "wrist_cam")
        wimg = snap("wrist_cam")
        pic, cells = L.gridded(wimg, (0, 0, E.IMG_W, E.IMG_H), L.WRIST_GRID)
        a = ask_clef(pic, color, list(cells), front_pic)
        ms.append(a["ms"])
        u, v = cells[a["cell"]]
        cw, ch = E.IMG_W / L.WRIST_GRID[0], E.IMG_H / L.WRIST_GRID[1]
        half_w, half_h = L.ZOOM_CELLS * cw / 2, L.ZOOM_CELLS * ch / 2
        zbox = crop_box(u, v, half_w, half_h)
        pic, cells = L.gridded(wimg, zbox, L.ZOOM_GRID)
        a = ask_clef(pic, color, list(cells), front_pic)
        ms.append(a["ms"])
        true3 = sk.pos(f"{color}_cube")
        row["true_xy"] = true3[:2].tolist()  # after aiming: the cube should not have moved; recorded to check
        final_stage("zoom", wc, zbox, (a["probs"], cells), a["cell"], true3, row)

        # 4: closer look. Re-aim at the zoom answer (top plane, local mean), new wrist picture, half-size crop.
        est = np.array(row["zoom/local/top"] + [TOP_Z])
        L.aim(sk, m, d, est)
        wc = L.cam(m, d, "wrist_cam")
        wimg = snap("wrist_cam")
        u, v = L.project(wc, est, E.IMG_W, E.IMG_H)
        lbox = crop_box(u, v, half_w * LOOK_FRAC, half_h * LOOK_FRAC)
        pic, cells = L.gridded(wimg, lbox, L.ZOOM_GRID)
        a = ask_clef(pic, color, list(cells), front_pic)
        ms.append(a["ms"])
        true3 = sk.pos(f"{color}_cube")
        final_stage("look", wc, lbox, (a["probs"], cells), a["cell"], true3, row)
        row["true_xy_end"] = true3[:2].tolist()
    finally:
        r.close()
        w.close()
    row["model_s"] = [round(x / 1000, 2) for x in ms]
    ests = {k: v for k, v in row.items() if k.count("/") == 2}
    truth = lambda k: np.array(row[k.split("/")[0] + "_true_xy"])  # each picture against its own capture time
    row["err_cm"] = {k: 100 * float(np.linalg.norm(np.array(v) - truth(k))) for k, v in ests.items()}
    row["signed_cm"] = {k: (100 * (np.array(v) - truth(k))).tolist() for k, v in ests.items()}
    grade = {}
    for k, v in [*ests.items(), ("oracle", row["true_xy_pre"])]:  # grasps run in a fresh (reset) scene
        if "grid_best" in k:
            continue
        grade[k] = L.grasp(seed, color, v, 0.0)
        grade[k + "+bias"] = L.grasp(seed, color, [v[0] - BIAS_X, v[1]], 0.0)
    row["grasp"] = grade
    return row


def run(seed0: int, n: int) -> None:
    have = {r["seed"] for r in map(json.loads, OUT.open())} if OUT.exists() else set()
    for seed in range(seed0, seed0 + n):
        if seed in have:
            continue
        row = scene(seed)
        with OUT.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(seed, row["color"], {k: round(v, 2) for k, v in row["err_cm"].items() if "local/top" in k or "zoom/argmax/center" in k},
              flush=True)


def replane() -> None:
    """Exploratory, no model calls: replay the old probe's saved answers (seeds 100-129, all setups) through the
    same geometry, check the replay reproduces the saved estimate, then re-hit the final pixel at the top face and
    regrade (strict grasp, no bias). Qwen gives no probabilities, so only the plane changes."""
    rows = [r for r in map(json.loads, L.STRICT.open()) if "error" not in r]
    blank = np.zeros((E.IMG_H, E.IMG_W, 3), np.uint8)  # geometry only: cell centers do not depend on pixels
    res = {}
    for r in rows:
        cells_by_step = {s_["step"]: s_["cell"] for s_ in r["steps"]}
        w = E.World(r["seed"])
        sk, m, d = w.sk, w.sk.m, w.sk.d
        try:
            fc = L.cam(m, d, "front")
            corners = [L.project(fc, np.array([x, y, L.CUBE_Z]), E.IMG_W, E.IMG_H) for x in L.WORK_X for y in L.WORK_Y]
            us, vs = [c[0] for c in corners], [c[1] for c in corners]
            box = (max(0, int(min(us)) - 10), max(0, int(min(vs)) - 25), min(E.IMG_W, int(max(us)) + 10),
                   min(E.IMG_H, int(max(vs)) + 10))
            _, cells = L.gridded(blank, box, L.FRONT_GRID)
            L.aim(sk, m, d, L.unproject(fc, *cells[cells_by_step["front"]], E.IMG_W, E.IMG_H))
            wc = L.cam(m, d, "wrist_cam")
            _, cells = L.gridded(blank, (0, 0, E.IMG_W, E.IMG_H), L.WRIST_GRID)
            u, v = cells[cells_by_step["wrist"]]
            cw, ch = E.IMG_W / L.WRIST_GRID[0], E.IMG_H / L.WRIST_GRID[1]
            _, cells = L.gridded(blank, crop_box(u, v, L.ZOOM_CELLS * cw / 2, L.ZOOM_CELLS * ch / 2), L.ZOOM_GRID)
            px = cells[cells_by_step["zoom"]]
            old = L.unproject(wc, *px, E.IMG_W, E.IMG_H)[:2]
            top = L.unproject(wc, *px, E.IMG_W, E.IMG_H, TOP_Z)[:2]
        finally:
            w.close()
        ok = float(np.linalg.norm(old - np.array(r["est_xy"]))) < 1e-4
        truth = np.array(r["true_xy"])
        res.setdefault(r["setup"], []).append({
            "replay_ok": ok, "old_cm": 100 * float(np.linalg.norm(old - truth)),
            "top_cm": 100 * float(np.linalg.norm(top - truth)),
            "old_grasp": r["grasp_fixed_yaw"], "top_grasp": L.grasp(r["seed"], r["color"], top.tolist(), 0.0)})
    for s_, xs in res.items():
        n = len(xs)
        print(f"{s_:6s} n={n} replay reproduces saved estimate {sum(x['replay_ok'] for x in xs)}/{n}  "
              f"median err old {st.median(x['old_cm'] for x in xs):.2f} -> top {st.median(x['top_cm'] for x in xs):.2f} cm  "
              f"<=1cm {sum(x['old_cm'] <= 1 for x in xs)} -> {sum(x['top_cm'] <= 1 for x in xs)}  "
              f"grasp {sum(x['old_grasp'] for x in xs)} -> {sum(x['top_grasp'] for x in xs)}")


def report(seed0: int | None, n: int | None) -> None:
    rows = [r for r in map(json.loads, OUT.open()) if seed0 is None or seed0 <= r["seed"] < seed0 + n]
    print(f"{len(rows)} scenes; cube moved during aiming in "
          f"{sum(np.linalg.norm(np.subtract(r['true_xy_pre'], r['true_xy_end'])) > 0.002 for r in rows)}")
    for stage in ("zoom", "look"):
        print(f"{stage}: crop holds the cube {sum(r[stage + '_covered'] for r in rows)}/{len(rows)}, "
              f"chosen cell is the nearest one {sum(r[stage + '_best_cell_is_choice'] for r in rows)}/{len(rows)}")
    keys = list(rows[0]["err_cm"])
    print(f"{'estimate':24s} {'median cm':>9s} {'<=1cm':>6s} {'med dx':>7s} {'med dy':>7s} {'grasp':>6s} {'+bias':>6s}")
    for k in keys + ["oracle"]:
        g = lambda key: f"{sum(r['grasp'][key] for r in rows)}/{len(rows)}" if key in rows[0]["grasp"] else "-"
        if k == "oracle":
            print(f"{k:24s} {'0':>9s} {'':>6s} {'':>7s} {'':>7s} {g(k):>6s} {g(k + '+bias'):>6s}")
            continue
        e = [r["err_cm"][k] for r in rows]
        dx = st.median(r["signed_cm"][k][0] for r in rows)
        dy = st.median(r["signed_cm"][k][1] for r in rows)
        print(f"{k:24s} {st.median(e):9.2f} {sum(x <= 1 for x in e):3d}/{len(e):<2d} {dx:7.2f} {dy:7.2f} "
              f"{g(k):>6s} {g(k + '+bias'):>6s}")
    print("model time per scene, median s:", round(st.median(sum(r["model_s"][:3]) for r in rows), 2),
          "(3 questions),", round(st.median(sum(r["model_s"]) for r in rows), 2), "(with the closer look)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "report", "replane"])
    ap.add_argument("--seeds", nargs=2, type=int, metavar=("START", "N"))
    a = ap.parse_args()
    s0, n = a.seeds if a.seeds else (None, None)
    if a.cmd == "run":
        if not a.seeds:
            sys.exit("run needs --seeds START N")
        run(s0, n)
    elif a.cmd == "replane":
        replane()
    else:
        report(s0, n)
