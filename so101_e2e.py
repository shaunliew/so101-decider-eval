"""End to end: vision-based selection and grasping with simulator-assisted placement. In the full SO-101 task,
every "pick X" first finds X from the cameras with the same model setup that chose the step
(so101_locate_probe.locate_in), then grabs at the found spot with the jaws at a fixed 0 degrees. Choosing and
grabbing never read cube poses; the simulator's pose of the target is recorded for scoring only.

Still given, as on a calibrated real work cell: camera poses and the table height. Placing is simulator-assisted:
place_in_box reads the box pose and the cubes already in it to choose a free quarter (same for every setup).

  python so101_e2e.py run [--seeds 5 --seed-start 5 --setups clef qwen combo]   # resumable
  python so101_e2e.py report
"""

import argparse
import json
import statistics as st
import time

import numpy as np

import so101_eval as E
import so101_locate_probe as L
from so101_skills import CARRY_Z, GRASP_Z, GRIP_CLOSED, GRIP_OPEN, HOVER

OUT = E.OUT / "e2e.jsonl"
CFG = "e2e-v2"  # rows from other configurations are ignored by resume and report
GRASP_BIAS_X = 0.01  # aim 1 cm toward the robot: at 1 cm find error, lifts go 45% -> 69% (8 scenes x 8 directions)
# --refine: final estimate on the cube's top face + Clef probability mean, no bias (dev seeds 130-144: 3 -> 12/15
# strict lifts; the bias then hurt, 12 -> 9/15). Its rows use their own CFG.
REFINE = False
CAP_S = 1800.0  # 30 min: Qwen alone spends several minutes finding each cube
MAX_DECISIONS = 20  # missed grabs need retries (Result A: 12)
DECIDER = {"clef": "clefnh", "qwen": "think2knh", "combo": "combo"}  # same deciders as Result A, honest history
TASKS = ("all", "order", "subset", "except")


def vision_pick(setup: str):
    tries: dict[str, int] = {}  # per episode: a repeat search for a color looks from another hover spot

    def pick(w, color: str, budget_s: float) -> dict:
        sk, steps0 = w.sk, w.sk.steps
        n = tries[color] = tries.get(color, -1) + 1
        try:
            loc = L.locate_in(w, setup, color, budget_s=budget_s, aim_px=L.RETRY_PX[n % len(L.RETRY_PX)],
                              refine=REFINE)
        except L.OutOfTime as e:
            return {"ms": e.args[0], "timed_out": True}
        loc_ms = sum(s["ms"] for s in loc["steps"])
        if loc_ms / 1000 + (sk.steps - steps0) / 30 > budget_s:
            return {"ms": loc_ms, "timed_out": True}
        true_xy = sk.pos(f"{color}_cube")[:2].copy()  # scoring only, after aiming (the arm may nudge cubes)
        est = np.array(loc["est"])
        x, y = est[0] - (0.0 if REFINE else GRASP_BIAS_X), est[1]
        sk.gripper(GRIP_OPEN, 6)  # same moves as Skills.pick, at the found spot, jaws at 0 degrees
        sk.move_to(np.array([x, y, HOVER]), 0.0)
        sk.move_to(np.array([x, y, GRASP_Z]), 0.0)
        sk.gripper(GRIP_CLOSED, 15)
        sk.move_to(np.array([x, y, CARRY_Z]), 0.0)
        return {"ms": loc_ms, "est": est.round(4).tolist(), "view": n % len(L.RETRY_PX),
                "err_cm": round(100 * float(np.linalg.norm(est - true_xy)), 2),
                "lifted": sk.held() == color,  # one check right after lifting
                "steps": [{k: s[k] for k in ("step", "cell", "top", "used", "ms", "cached") if k in s}
                          for s in loc["steps"]]}
    return pick


def done_keys() -> set:
    if not OUT.exists():
        return set()
    return {(r["setup"], r["task"], r["seed"]) for r in map(json.loads, OUT.open())
            if "error" not in r and r.get("cfg") == CFG}


def run(setups: list[str], seeds: int, seed_start: int) -> None:
    OUT.parent.mkdir(exist_ok=True)
    have = done_keys()
    for s in setups:
        for seed in range(seed_start, seed_start + seeds):
            for task in TASKS:
                if (s, task, seed) in have:
                    continue
                t = time.time()
                for attempt in range(2):  # one retry for infrastructure errors
                    try:
                        r = {"setup": s, "cfg": CFG, **E.run_episode(DECIDER[s], task, "none", seed,
                                                         pick_fn=vision_pick(s), cap_s=CAP_S,
                                                         max_decisions=MAX_DECISIONS)}
                        break
                    except Exception as e:
                        r = {"setup": s, "cfg": CFG, "task": task, "seed": seed, "error": repr(e)[:500],
                             "attempt": attempt}
                with OUT.open("a") as f:
                    f.write(json.dumps(r) + "\n")
                print(f"{s:5} {task:6} s{seed} -> {'OK ' if r.get('success') else 'FAIL'} clock {r.get('clock_s')}s "
                      f"wait {r.get('wait_s')}s decisions {len(r.get('decisions', []))} (wall {time.time() - t:.0f}s)"
                      f"{' ERR ' + r['error'] if 'error' in r else ''}", flush=True)


def report(setups: list[str], seeds: int, seed_start: int) -> None:
    allr = [r for r in map(json.loads, OUT.open()) if r.get("cfg") == CFG] if OUT.exists() else []
    want = [(t, sd) for sd in range(seed_start, seed_start + seeds) for t in TASKS]
    clean = {(r["setup"], r["task"], r["seed"]): r for r in allr if "error" not in r}
    matched = [k for k in want if all((s, *k) in clean for s in setups)]  # compare on shared episodes only
    missing = {s: sum((s, *k) not in clean for k in want) for s in setups}
    unresolved = sum((r["setup"], r["task"], r["seed"]) not in clean for r in allr if "error" in r
                     and r["setup"] in setups and (r["task"], r["seed"]) in want)
    print(f"{len(matched)}/{len(want)} matched episodes; missing per setup {missing}; "
          f"{unresolved} unresolved errored episodes")
    med = lambda xs: f"{st.median(xs):.1f}" if xs else "N/A"
    for s in setups:
        rs = [clean[(s, *k)] for k in matched]
        if not rs:
            print(f"{s:5} N/A")
            continue
        picks = [d["locate"] for r in rs for d in r["decisions"] if "locate" in d]
        done = [p for p in picks if not p.get("timed_out")]
        steps = [x for p in done for x in p["steps"]]
        charged = [r["clock_s"] if r["success"] else CAP_S for r in rs]  # a failure costs the whole cap
        print(f"{s:5} success {sum(r['success'] for r in rs)}/{len(rs)}  "
              f"mean time, failures counted as {CAP_S:.0f} s: {st.mean(charged):.0f} s  "
              f"median time of successes {med([r['clock_s'] for r in rs if r['success']])} s  "
              f"lifted {sum(p['lifted'] for p in done)}/{len(done)} grabs  "
              f"median find error {med([p['err_cm'] for p in done])} cm  "
              f"ran out of time while finding {len(picks) - len(done)}  "
              f"finding questions routed to qwen {sum(x['used'] == 'qwen' for x in steps)}/{len(steps)} (completed searches)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "report"))
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--seed-start", type=int, default=5)
    ap.add_argument("--setups", nargs="+", default=["clef", "combo", "qwen"], choices=list(DECIDER))
    ap.add_argument("--refine", action="store_true")
    ap.add_argument("--cap", type=float, help="episode time cap in s (default: CAP_S); rows get their own CFG")
    a = ap.parse_args()
    global CFG, REFINE, CAP_S
    if a.refine:
        CFG, REFINE = "e2e-v3-refine", True
    if a.cap:
        CFG, CAP_S = f"{CFG}-cap{a.cap:.0f}", a.cap
    (run if a.cmd == "run" else report)(a.setups, a.seeds, a.seed_start)


if __name__ == "__main__":
    main()
