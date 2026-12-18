"""SO-101 decision eval: does a fast decision model (Clef-Flash) make a sim robot finish sooner?

Each episode is a cube task in the SO-101 MuJoCo tabletop. A decider sees the front camera, the task
and the actions tried so far, and picks the next skill: pick_<color> (pick that cube, put it in the box)
or done. Scripted skills (so101_skills.py) do the motion. The arm waits while a decider thinks.

Episode clock = simulated motion time + wall-clock decision latency (the arm idles meanwhile; nothing
in the world moves on its own, so this equals running the sim in real time).

    python so101_eval.py run [--deciders ...] [--seeds N]   # resumable, appends to so101_data/results.jsonl
    python so101_eval.py report
    python so101_eval.py selftest                            # oracle only, no servers needed

Servers: Qwen (chat + /v1/decisions) on :30000, Clef-Flash (/v1/systemone) on :30001.
"""

import argparse
import base64
import io
import json
import os
import socket
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")  # headless GPU rendering; must be set before importing mujoco

import mujoco
import numpy as np
from PIL import Image

from so101_skills import COLORS, Skills

REV = "4684f500b94d07194f2c860314c4e27cb9349e8c"  # reviewed env.py of lerobot/so101-tabletop-mujoco
SNAP = Path(os.environ.get("HF_HUB_CACHE", os.path.expanduser("~/.cache/huggingface/hub")),
            "models--lerobot--so101-tabletop-mujoco", "snapshots", REV)
QWEN_URL = "http://127.0.0.1:30000"
CLEF_URL = "http://127.0.0.1:30001"
OUT = Path(__file__).parent / "so101_data"
RESULTS = OUT / "results.jsonl"

TASKS = ("all", "order", "subset", "except")  # "except": unseen task, held-out seeds only
PERTURBS = ("none", "runtime")
DECIDERS = ("oracle", "clef", "nothink", "gate", "think", "think2k", "verify", "clefnh", "verifynh", "think2knh", "combo")
NEUTRAL = {"clefnh", "verifynh", "think2knh", "combo"}  # deciders that get the honest history text
OPTIONS = tuple(f"pick_{c}" for c in COLORS) + ("done",)
LETTERS = "ABCDE"
THINK_MAX_TOKENS = 16384  # same budget as the ERQA thinking run
GATE = 0.5  # gate: trust Clef when its top option has probability >= this, else ask Qwen thinking
MAX_DECISIONS = 12
CLOCK_CAP_S = 900.0  # episode fails past 15 min of robot time
BUDGETS_S = (60, 120, 300, 900)
IMG_H, IMG_W = 480, 640


# ---------- episode setup ----------


def make_task(kind: str, rng: np.random.Generator) -> dict:
    if kind == "all":
        return {"kind": kind, "targets": list(COLORS), "text": "Put all four cubes in the green box."}
    if kind == "order":
        order = [str(c) for c in rng.permutation(COLORS)]
        return {"kind": kind, "targets": order,
                "text": f"Put all four cubes in the green box in this order: {', '.join(order)}."}
    if kind == "except":
        skip = str(rng.choice(COLORS))
        return {"kind": kind, "targets": [c for c in COLORS if c != skip],
                "text": f"Put every cube except the {skip} cube in the green box. Leave the {skip} cube on the table."}
    pair = sorted(rng.choice(COLORS, 2, replace=False).tolist(), key=COLORS.index)
    return {"kind": kind, "targets": pair,
            "text": f"Put only the {pair[0]} and {pair[1]} cubes in the green box. Leave the other cubes on the table."}


class World:
    """Env + skills + a high-res renderer for decision frames + ground truth."""

    def __init__(self, seed: int) -> None:
        sys.path.insert(0, str(SNAP))
        from env import DEFAULTS, HOME, SO101Env

        cfg = {**DEFAULTS, "cameras": {"front": "front"}}
        self.env = SO101Env(**cfg, observation_height=96, observation_width=128)
        self.env.reset(seed=seed)
        self.home = np.array(HOME)
        self.sk = Skills(self.env)
        self.renderer = mujoco.Renderer(self.sk.m, IMG_H, IMG_W)
        self.rng = np.random.default_rng(10_000 + seed)

    def image(self) -> np.ndarray:
        self.renderer.update_scene(self.sk.d, camera="front")
        return self.renderer.render().copy()

    def in_box(self) -> set[str]:
        return {c for c in COLORS if self.sk.in_box(c)}

    def teleport_to_table(self, color: str) -> None:
        """Runtime perturbation: put a cube back on the table at a free random spot."""
        w, d = self.env._world, self.sk.d
        body = self.sk.m.body(f"{color}_cube").id
        a = w._free_qadr(body)
        box = self.sk.pos("box")[:2]
        others = [self.sk.pos(f"{c}_cube")[:2] for c in COLORS if c != color]
        for _ in range(200):
            xy = np.array([self.rng.uniform(0.18, 0.29), self.rng.uniform(-0.15, 0.05)])
            if np.linalg.norm(xy - box) > 0.09 and all(np.linalg.norm(xy - o) > 0.05 for o in others):
                break
        d.qpos[a:a + 3] = [xy[0], xy[1], 0.016]
        d.qpos[a + 3:a + 7] = [1, 0, 0, 0]
        d.qvel[self.sk.m.body_dofadr[body]:self.sk.m.body_dofadr[body] + 6] = 0
        mujoco.mj_forward(self.sk.m, d)

    def close(self) -> None:
        self.renderer.close()
        self.env.close()


def recoverable(task: dict, in_box: set[str], arrived: list[str]) -> bool:
    """False once no skill sequence can succeed: there is no skill that takes a cube out of the box."""
    t = task["targets"]
    if task["kind"] in ("subset", "except") and in_box - set(t):
        return False
    return task["kind"] != "order" or arrived == t[: len(arrived)]


def acceptable(task: dict, in_box: set[str], arrived: list[str]) -> set[str]:
    """Decisions an all-knowing decider could make now; empty once the episode cannot succeed."""
    if not recoverable(task, in_box, arrived):
        return set()
    t = task["targets"]
    missing = [c for c in t if c not in in_box]
    if not missing:
        return {"done"}
    if task["kind"] == "order":
        knocked = {c for c in arrived if c not in in_box}  # re-placing keeps first-arrival order
        nxt = next((c for c in t if c not in arrived), None)
        return {f"pick_{c}" for c in knocked | ({nxt} if nxt else set())}
    return {f"pick_{c}" for c in missing}


def success(task: dict, in_box: set[str], arrived: list[str]) -> bool:
    if in_box != set(task["targets"]):
        return False
    return task["kind"] != "order" or arrived == task["targets"]


# ---------- server calls ----------


def post(url: str, body: dict, timeout: float = 1200) -> dict:
    """POST JSON; any timeout (connect, wrapped in URLError, or read) is raised as TimeoutError."""
    if timeout <= 0:
        raise TimeoutError("no time left")
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)
    except urllib.error.URLError as e:
        if isinstance(e.reason, (TimeoutError, socket.timeout)):
            raise TimeoutError(str(e)) from e
        raise


def abort_all(url: str) -> None:
    """Stop leftover generation after a client timeout, so it can't slow later decisions."""
    try:
        post(f"{url}/abort_request", {"abort_all": True}, 10)
    except Exception:  # best effort: SGLang also aborts on client disconnect
        pass


def data_url(img: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=92)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def context(task: dict, history: list[str], neutral: bool = False) -> str:
    if neutral:  # don't claim picks succeeded: the claim made Clef say "done" early (debug_clef_done.py)
        tried = "; ".join(f"tried to pick the {h.split()[2]} cube" for h in history) or "none yet"
        return (f"A robot arm is doing a tabletop task, seen from a front camera. Task: {task['text']} "
                f"Actions tried so far: {tried}. Picks can fail and cubes can be moved, so the image shows "
                "which cubes are really in the box.")
    done = "; ".join(history) if history else "none yet"
    return (f"A robot arm is doing a tabletop task, seen from a front camera. Task: {task['text']} "
            f"Actions tried so far: {done}. A pick can fail and cubes can be moved, so trust the image, "
            f"not the history.")


QUESTION = "What should the robot do next?"
OPTION_TEXT = {**{f"pick_{c}": f"pick up the {c} cube and put it in the green box" for c in COLORS},
               "done": "stop: the task is already complete"}


def letter_prompt(ctx: str) -> str:
    lines = "\n".join(f"{LETTERS[i]}. {OPTION_TEXT[o]}" for i, o in enumerate(OPTIONS))
    return f"{ctx}\n\n{QUESTION}\n{lines}\nAnswer with the option's letter."


def qwen_chat(img: str, text: str, thinking: bool, max_tokens: int, regex: str | None = None,
              timeout: float = 1200) -> dict:
    body = {"model": "default", "temperature": 0, "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": thinking},
            "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": img}},
                                                      {"type": "text", "text": text}]}]}
    if regex:
        body["regex"] = regex
    return post(f"{QWEN_URL}/v1/chat/completions", body, timeout)


def qwen_decisions(img: str, ctx: str, timeout: float = 1200) -> dict:
    q = {"id": "next", "type": "choice", "question": QUESTION,
         "options": [{"name": o, "description": OPTION_TEXT[o]} for o in OPTIONS]}
    return post(f"{QWEN_URL}/v1/decisions", {"input": ctx, "images": [{"url": img}], "questions": [q]},
                timeout)["answers"]["next"]


def letter_to_option(text: str) -> str | None:
    found = [ch for ch in text if ch in LETTERS]
    return OPTIONS[LETTERS.index(found[-1])] if found else None


def d_clef(img: str, ctx: str, budget_s: float = 1200) -> dict:
    t = time.perf_counter()
    a = post(f"{CLEF_URL}/v1/systemone", {
        "model": "clef", "state": ctx, "images": [img],
        "questions": {"next": {"type": "choice", "instructions": QUESTION,
                               "criteria": {o: OPTION_TEXT[o] for o in OPTIONS}}}}, budget_s)["answers"]["next"]
    return {"pick": a["choice"], "ms": (time.perf_counter() - t) * 1000,
            "top": max(a["probabilities"].values()), "probs": a["probabilities"], "confidence": a.get("confidence")}


def d_nothink(img: str, ctx: str, budget_s: float = 1200) -> dict:
    t = time.perf_counter()
    out = qwen_chat(img, letter_prompt(ctx), False, 2, "[A-E]", budget_s)
    text = out["choices"][0]["message"]["content"] or ""
    return {"pick": letter_to_option(text) or "done", "ms": (time.perf_counter() - t) * 1000, "text": text}


def d_think(img: str, ctx: str, budget_s: float = 1200, max_tokens: int = THINK_MAX_TOKENS) -> dict:
    t = time.perf_counter()
    out = qwen_chat(img, letter_prompt(ctx), True, max_tokens, timeout=budget_s)
    text = out["choices"][0]["message"]["content"] or ""
    finished = "</think>" in text
    pick = letter_to_option(text.split("</think>")[-1]) if finished else None
    res = {"tokens": out["usage"]["completion_tokens"], "finished": finished}
    if pick is None:  # budget hit or no letter: read an answer from the (partial) reasoning
        reasoning = text.split("</think>")[0].replace("<think>", "").strip()
        left = budget_s - (time.perf_counter() - t)
        pick = qwen_decisions(img, f"{ctx}\n\nAnalysis of the scene:\n{reasoning}", left)["choice"]
        res["read_from_partial"] = True
    return {"pick": pick, "ms": (time.perf_counter() - t) * 1000, **res}


def d_gate(img: str, ctx: str, budget_s: float = 1200, check_done: bool = False,
           max_tokens: int = THINK_MAX_TOKENS, last_pick: str | None = None) -> dict:
    """Clef first; escalate to thinking when unsure, (check_done) when Clef says done, or when Clef
    repeats the previous pick (last_pick), which is how a finished task looked when Clef kept re-picking."""
    c = d_clef(img, ctx, budget_s)
    why = ("unsure" if c["top"] < GATE else "done" if check_done and c["pick"] == "done"
           else "repeat" if last_pick is not None and c["pick"] == last_pick else None)
    if why is None:
        return {**c, "used": "clef"}
    t = time.perf_counter()
    try:
        th = d_think(img, ctx, budget_s - c["ms"] / 1000, max_tokens)
    except TimeoutError:  # keep the escalation visible; the episode stops on "timeout"
        ms = (time.perf_counter() - t) * 1000
        abort_all(QWEN_URL)
        return {"pick": "timeout", "ms": c["ms"] + ms, "timed_out": True, "used": "think",
                "clef_pick": c["pick"], "top": c["top"], "why": why}
    return {**th, "ms": c["ms"] + th["ms"], "used": "think", "clef_pick": c["pick"], "top": c["top"], "why": why}


# ---------- episode ----------


def run_episode(decider: str, task_kind: str, perturb: str, seed: int, save_frames: bool = False,
                pick_fn=None, cap_s: float = CLOCK_CAP_S, max_decisions: int = MAX_DECISIONS) -> dict:
    """pick_fn(world, color) -> dict with "ms": replaces the scripted pick (which reads the cube pose from the
    simulator); its model time counts toward the episode clock. cap_s: episode time cap."""
    w = World(seed)
    task = make_task(task_kind, np.random.default_rng(seed))
    history, arrived, decisions = [], [], []
    think_ms = 0.0
    picks = 0
    knocked = False
    first_success_s = None
    events = []
    try:
        for step in range(max_decisions):
            clock = w.sk.steps / 30 + think_ms / 1000
            if clock > cap_s:
                break
            in_box = w.in_box()
            ok_set = acceptable(task, in_box, arrived)
            frame = w.image()
            if save_frames:
                Image.fromarray(frame).save(OUT / f"frame_{decider}_{task_kind}_{perturb}_{seed}_{step}.jpg")
            if decider == "oracle":
                # earliest eligible cube in task order (in "order", that is the knocked one if any)
                pick = next((f"pick_{c}" for c in task["targets"] if f"pick_{c}" in ok_set), "done")
                d = {"pick": pick, "ms": 0.0}
            else:
                last = decisions[-1]["pick"] if decisions else None  # for combo's repeat check
                fn = {"clef": d_clef, "nothink": d_nothink, "think": d_think, "gate": d_gate,
                      "think2k": lambda i, c, b: d_think(i, c, b, 2048),
                      "verify": lambda i, c, b: d_gate(i, c, b, True, 2048), "clefnh": d_clef,
                      "verifynh": lambda i, c, b: d_gate(i, c, b, True, 2048),
                      "think2knh": lambda i, c, b: d_think(i, c, b, 2048),
                      "combo": lambda i, c, b: d_gate(i, c, b, True, 2048, last)}[decider]
                t0 = time.perf_counter()
                try:
                    d = fn(data_url(frame), context(task, history, decider in NEUTRAL), cap_s - clock)
                except TimeoutError:  # past the episode cap: the robot would still be waiting
                    d = {"pick": "timeout", "ms": (time.perf_counter() - t0) * 1000, "timed_out": True}
                    abort_all(CLEF_URL if decider in ("clef", "gate", "verify", "clefnh", "verifynh", "combo") else QWEN_URL)  # gate's think handles its own
            d.update(step=step, correct=(d["pick"] in ok_set) if ok_set else None,
                     acceptable=sorted(ok_set), clock_s=round(clock, 2))
            decisions.append(d)
            think_ms += d["ms"]
            if d["pick"] in ("done", "timeout") or w.sk.steps / 30 + think_ms / 1000 > cap_s:
                break  # a decision that ends past the cap is not acted on
            color = d["pick"].removeprefix("pick_")
            if pick_fn is None:
                w.sk.pick(color)
            else:
                d["locate"] = pick_fn(w, color, cap_s - (w.sk.steps / 30 + think_ms / 1000))
                think_ms += d["locate"]["ms"]
                if d["locate"].get("timed_out") or w.sk.steps / 30 + think_ms / 1000 > cap_s:
                    break  # ran out of time while finding the cube: no grab, no placing
            picks += 1
            if perturb == "runtime" and picks == 1 and w.sk.held() == color:
                w.teleport_to_table(color)  # slip: the first grasped cube falls back on the table
                events.append({"type": "slip", "color": color, "step": step, "to": w.sk.pos(f"{color}_cube")[:2].round(3).tolist()})
            w.sk.place_in_box()
            w.sk.hold(10)
            history.append(f"picked the {color} cube and moved it to the box")
            now = w.in_box()
            arrived += [c for c in COLORS if c in now and c not in arrived]
            if perturb == "runtime" and not knocked and len(arrived) >= 2 and arrived[0] in now:
                w.teleport_to_table(arrived[0])  # knock: the first cube placed is pushed back out
                w.sk.hold(10)
                events.append({"type": "knock", "color": arrived[0], "step": step,
                               "to": w.sk.pos(f"{arrived[0]}_cube")[:2].round(3).tolist()})
                knocked = True
            if first_success_s is None and success(task, w.in_box(), arrived):
                first_success_s = round(w.sk.steps / 30 + think_ms / 1000, 2)
        in_box = w.in_box()
        clock = w.sk.steps / 30 + think_ms / 1000
        ok = (success(task, in_box, arrived) and bool(decisions) and decisions[-1]["pick"] == "done"
              and clock <= cap_s)
        return {"decider": decider, "task": task_kind, "perturb": perturb, "seed": seed, "instruction": task["text"],
                "success": ok, "clock_s": round(clock, 2), "motion_s": round(w.sk.steps / 30, 2),
                "wait_s": round(think_ms / 1000, 2), "first_success_s": first_success_s,
                "in_box": sorted(in_box), "arrived": arrived, "events": events, "decisions": decisions}
    finally:
        w.close()


# ---------- run / report ----------


def done_keys() -> set[tuple]:
    if not RESULTS.exists():
        return set()
    return {(r["decider"], r["task"], r["perturb"], r["seed"]) for r in map(json.loads, RESULTS.open())
            if "error" not in r}  # errored episodes are retried


def run(deciders: list[str], seeds: int, seed_start: int = 0) -> None:
    OUT.mkdir(exist_ok=True)
    if not (SNAP / "env.py").is_file():
        raise SystemExit(f"missing {SNAP}: set HF_HUB_CACHE or run hf download lerobot/so101-tabletop-mujoco --revision {REV}")
    have = done_keys()
    for dec in deciders:
        for seed in range(seed_start, seed_start + seeds):
            for task in TASKS:
                for perturb in PERTURBS:
                    if (dec, task, perturb, seed) in have:
                        continue
                    t = time.time()
                    for attempt in range(2):  # one retry for infrastructure errors (server hiccup, GL)
                        try:
                            r = run_episode(dec, task, perturb, seed)
                            break
                        except Exception as e:  # keep the overnight run going; record the failure
                            r = {"decider": dec, "task": task, "perturb": perturb, "seed": seed,
                                 "error": repr(e)[:500], "attempt": attempt}
                    with RESULTS.open("a") as f:
                        f.write(json.dumps(r) + "\n")
                    print(f"{dec:8} {task:6} {perturb:7} s{seed} -> {'OK ' if r.get('success') else 'FAIL'} "
                          f"clock {r.get('clock_s')}s wait {r.get('wait_s')}s decisions {len(r.get('decisions', []))} "
                          f"(wall {time.time() - t:.0f}s){' ERR ' + r['error'] if 'error' in r else ''}", flush=True)


def load() -> list[dict]:
    """Latest clean row per episode key (a retried episode supersedes its earlier error row)."""
    rows = {}
    for r in map(json.loads, RESULTS.open()) if RESULTS.exists() else []:
        if "error" not in r:
            rows[(r["decider"], r["task"], r["perturb"], r["seed"])] = r
    return list(rows.values())


def summarize(rows: list[dict]) -> dict:
    all_decs = [d for r in rows for d in r["decisions"]]
    decs = [d for d in all_decs if d["correct"] is not None]  # accuracy only where a right answer exists
    ok_times = [r["clock_s"] for r in rows if r["success"]]
    return {
        "n": len(rows),
        "success": sum(r["success"] for r in rows) / len(rows),
        **{f"within_{b}s": sum(r["success"] and r["clock_s"] <= b for r in rows) / len(rows) for b in BUDGETS_S},
        "median_clock_ok_s": statistics.median(ok_times) if ok_times else None,
        "median_clock_all_s": statistics.median(r["clock_s"] for r in rows),
        "mean_wait_s": statistics.mean(r["wait_s"] for r in rows),
        "mean_motion_s": statistics.mean(r["motion_s"] for r in rows),
        "decision_acc": sum(d["correct"] for d in decs) / len(decs) if decs else None,
        "median_decision_ms": statistics.median(d["ms"] for d in all_decs) if all_decs else None,
        "n_decisions": len(all_decs),
        "gate_escalations": sum(d.get("used") == "think" for r in rows for d in r["decisions"]),
        "timeouts": sum(d.get("timed_out", False) for r in rows for d in r["decisions"]),
    }


def report(seed_start: int = 0, seeds: int | None = None, tag: str = "") -> None:
    keep = lambda r: r["seed"] >= seed_start and (seeds is None or r["seed"] < seed_start + seeds)
    rows = [r for r in load() if keep(r)]
    clean = {(r["decider"], r["task"], r["perturb"], r["seed"]) for r in rows}
    errors = list({(r["decider"], r["task"], r["perturb"], r["seed"]): r for r in map(json.loads, RESULTS.open())
                   if "error" in r and keep(r) and (r["decider"], r["task"], r["perturb"], r["seed"]) not in clean}.values()
                  ) if RESULTS.exists() else []
    out = [f"SO-101 decision eval: {len(rows)} episodes ({len(errors)} errored)\n"]
    hdr = (f"{'decider':8} {'cond':14} {'n':>3} {'succ':>5} {'<=60s':>5} {'<=120':>5} {'<=300':>5} "
           f"{'med t ok':>8} {'wait/ep':>8} {'dec acc':>7} {'med ms':>8} {'esc':>4} {'t/o':>4}")
    for group in (None, "task", "perturb"):
        out.append(f"\n== by decider{' x ' + group if group else ''} ==\n{hdr}")
        for dec in DECIDERS:
            sub = [r for r in rows if r["decider"] == dec]
            keys = [None] if group is None else (TASKS if group == "task" else PERTURBS)
            for k in keys:
                s_rows = sub if k is None else [r for r in sub if r[group] == k]
                if not s_rows:
                    continue
                s = summarize(s_rows)
                med = f"{s['median_clock_ok_s']:.0f}s" if s["median_clock_ok_s"] is not None else "-"
                acc = f"{s['decision_acc']:.0%}" if s["decision_acc"] is not None else "-"
                ms = f"{s['median_decision_ms']:.0f}" if s["median_decision_ms"] is not None else "-"
                out.append(f"{dec:8} {k or 'all':14} {s['n']:>3} {s['success']:>5.0%} {s['within_60s']:>5.0%} "
                           f"{s['within_120s']:>5.0%} {s['within_300s']:>5.0%} {med:>8} {s['mean_wait_s']:>7.0f}s "
                           f"{acc:>7} {ms:>8} {s['gate_escalations']:>4} {s['timeouts']:>4}")
    for r in errors:
        out.append(f"UNRESOLVED ERROR {r['decider']} {r['task']} {r['perturb']} s{r['seed']}: {r['error'][:200]}")
    text = "\n".join(out)
    print(text)
    (OUT / f"report{tag}.txt").write_text(text + "\n")
    (OUT / f"summary{tag}.json").write_text(json.dumps(
        {dec: summarize([r for r in rows if r["decider"] == dec]) for dec in DECIDERS
         if any(r["decider"] == dec for r in rows)}, indent=1))


def selftest() -> None:
    task = {"kind": "order", "targets": ["blue", "red", "green", "yellow"], "text": ""}
    assert acceptable(task, set(), []) == {"pick_blue"}
    assert acceptable(task, {"red"}, ["blue", "red"]) == {"pick_blue", "pick_green"}  # blue knocked out
    assert success(task, set(COLORS), ["blue", "red", "green", "yellow"])
    assert not success(task, set(COLORS), ["red", "blue", "green", "yellow"])
    sub = {"kind": "subset", "targets": ["red", "blue"], "text": ""}
    assert acceptable(sub, {"red", "blue"}, ["red", "blue"]) == {"done"}
    assert not success(sub, {"red", "blue", "green"}, ["red", "blue", "green"])
    assert letter_to_option("<think>A or B</think> E") == "done"
    assert "moved it to the box" not in context(task, ["picked the red cube and moved it to the box"], True)
    assert acceptable(sub, {"red", "blue", "green"}, ["red", "blue", "green"]) == set()  # can't undo green
    assert acceptable(sub, {"red", "green"}, ["red", "green"]) == set()
    assert acceptable(task, set(COLORS), ["red", "blue", "green", "yellow"]) == set()  # wrong order, too late
    assert acceptable(task, {"blue"}, ["blue"]) == {"pick_red"}
    exc = make_task("except", np.random.default_rng(0))
    skip = next(c for c in COLORS if c not in exc["targets"])
    assert len(exc["targets"]) == 3 and skip in exc["text"] and acceptable(exc, {skip}, [skip]) == set()
    real = urllib.request.urlopen
    try:
        def fake(*a, **k):
            raise urllib.error.URLError(socket.timeout("timed out"))  # how a connect timeout arrives
        urllib.request.urlopen = fake
        try:
            post("http://x/y", {}, 5)
            raise AssertionError("expected a timeout")
        except TimeoutError:
            pass
    finally:
        urllib.request.urlopen = real
    try:
        post("http://x/y", {}, 0)
        raise AssertionError("expected no-time-left timeout")
    except TimeoutError:
        pass
    global d_clef, d_think
    real_clef, real_think = d_clef, d_think
    try:  # verify: a confident Clef "done" still goes to thinking; a confident pick does not
        d_think = lambda i, c, b, m=0: {"pick": "pick_red", "ms": 1.0}
        d_clef = lambda i, c, b: {"pick": "done", "ms": 1.0, "top": 0.95}
        assert d_gate("", "", 10, True, 2048)["used"] == "think" and d_gate("", "", 10)["used"] == "clef"
        d_clef = lambda i, c, b: {"pick": "pick_blue", "ms": 1.0, "top": 0.95}
        assert d_gate("", "", 10, True, 2048)["used"] == "clef"
        assert d_gate("", "", 10, True, 2048, "pick_red")["used"] == "clef"  # a new pick stays with Clef
        r = d_gate("", "", 10, True, 2048, "pick_blue")  # a repeated pick goes to thinking
        assert r["used"] == "think" and r["why"] == "repeat" and r["pick"] == "pick_red"
        d_clef = lambda i, c, b: {"pick": "pick_blue", "ms": 1.0, "top": 0.3}
        assert d_gate("", "", 10, True, 2048)["why"] == "unsure"
    finally:
        d_clef, d_think = real_clef, real_think
    OUT.mkdir(exist_ok=True)
    for task_kind in TASKS:
        for perturb in PERTURBS:
            r = run_episode("oracle", task_kind, perturb, 0, save_frames=(task_kind, perturb) == ("all", "runtime"))
            print(f"oracle {task_kind:6} {perturb:7} success={r['success']} clock={r['clock_s']}s "
                  f"decisions={[d['pick'] for d in r['decisions']]} arrived={r['arrived']} events={r['events']}")
            assert r["success"], f"oracle failed {task_kind}/{perturb} on seed 0"
            assert perturb == "none" or r["events"], "runtime perturbation did not fire"
    print("selftest OK")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "report", "selftest"])
    ap.add_argument("--deciders", nargs="+", default=list(DECIDERS), choices=DECIDERS)
    ap.add_argument("--seeds", type=int, default=None, help="run: default 5; report: default all")
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--tag", default="", help="report: suffix for report/summary file names")
    a = ap.parse_args()
    {"run": lambda: run(a.deciders, 5 if a.seeds is None else a.seeds, a.seed_start),
     "report": lambda: report(a.seed_start, a.seeds, a.tag),
     "selftest": selftest}[a.cmd]()


if __name__ == "__main__":
    main()
