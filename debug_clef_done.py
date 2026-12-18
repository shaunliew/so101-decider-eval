"""Why does Clef-Flash say "done" too early? Replay recorded Clef episodes and re-ask with prompt variants.

Replays every clean `clef` episode in so101_data/results.jsonl with its recorded picks (no model calls during
replay), captures each decision state, then asks Clef-Flash the same state under several prompt variants and
scores them against the ground-truth acceptable answers. Writes so101_data/clef_done_debug.json.
"""
import json
import statistics
import sys
from collections import defaultdict

import so101_eval as E

VARIANTS = {
    "A_current": dict(hist="claims", done_text=None),
    "B_neutral_history": dict(hist="neutral", done_text=None),
    "C_no_history": dict(hist="none", done_text=None),
    "D_neutral_strict_done": dict(hist="neutral",
                                  done_text="stop: every cube the task needs is visibly inside the green box"),
}


def ctx_for(task: dict, history: list[str], hist: str) -> str:  # B variant == E.context(..., neutral=True)
    if hist == "claims":
        return E.context(task, history)
    base = f"A robot arm is doing a tabletop task, seen from a front camera. Task: {task['text']} "
    if hist == "none":
        return base + "Look at the image to see which cubes are already in the green box."
    tried = "; ".join(f"tried to pick the {h.split()[2]} cube" for h in history) or "none yet"
    return (base + f"Actions tried so far: {tried}. Picks can fail and cubes can be moved, so the image shows "
            "which cubes are really in the box.")


def ask(img: str, ctx: str, done_text: str | None) -> dict:
    old = E.OPTION_TEXT["done"]
    if done_text:
        E.OPTION_TEXT["done"] = done_text
    try:
        return E.d_clef(img, ctx, 30)
    finally:
        E.OPTION_TEXT["done"] = old


def capture(row: dict) -> list[dict]:
    """Replay one episode with its recorded picks; return every decision state."""
    picks = iter([d["pick"] for d in row["decisions"]])
    states, seen = [], {}
    real_context = E.context

    def spy_context(task, history, neutral=False):
        seen["task"], seen["history"] = task, list(history)
        return real_context(task, history, neutral)

    def replay(img, ctx, budget):
        states.append({"img": img, "task": seen["task"], "history": seen["history"]})
        return {"pick": next(picks), "ms": 0.0, "top": 1.0}

    E.context, E.d_clef = spy_context, replay
    try:
        ep = E.run_episode("clef", row["task"], row["perturb"], row["seed"])
    finally:
        E.context, E.d_clef = real_context, REAL_CLEF
    assert [d["pick"] for d in ep["decisions"]] == [d["pick"] for d in row["decisions"]], "replay diverged"
    assert [d["acceptable"] for d in ep["decisions"]] == [d["acceptable"] for d in row["decisions"]], "states diverged"
    assert ep["events"] == row["events"], "perturbations diverged"
    for s, d in zip(states, ep["decisions"]):
        s["acceptable"], s["correct_recorded"] = d["acceptable"], d["correct"]
    return states


REAL_CLEF = E.d_clef


def main() -> None:
    rows = [r for r in E.load() if r["decider"] == "clef" and r["seed"] < 5]  # dev seeds only; 5+ are held out
    out, score = [], defaultdict(lambda: defaultdict(list))
    for r in rows:
        for i, s in enumerate(capture(r)):
            if not s["acceptable"]:
                continue  # unrecoverable state: no right answer
            truth_done = s["acceptable"] == ["done"]
            rec = {"key": [r["task"], r["perturb"], r["seed"], i], "acceptable": s["acceptable"]}
            for name, v in VARIANTS.items():
                a = ask(s["img"], ctx_for(s["task"], s["history"], v["hist"]), v["done_text"])
                rec[name] = {"pick": a["pick"], "p_done": round(a["probs"]["done"], 3)}
                sc = score[name]
                sc["acc"].append(a["pick"] in s["acceptable"])
                (sc["done_when_done"] if truth_done else sc["done_when_not"]).append(a["pick"] == "done")
            out.append(rec)
        print(f"{r['task']:6} {r['perturb']:7} s{r['seed']} states={len(out)}", flush=True)
    summary = {n: {"n": len(s["acc"]), "acc": statistics.mean(s["acc"]),
                   "false_done_rate": statistics.mean(s["done_when_not"]),
                   "true_done_rate": statistics.mean(s["done_when_done"]) if s["done_when_done"] else None}
               for n, s in score.items()}
    (E.OUT / "clef_done_debug.json").write_text(json.dumps({"summary": summary, "states": out}, indent=1))
    for n, s in summary.items():
        print(f"{n:24} n={s['n']} acc={s['acc']:.0%} false-done={s['false_done_rate']:.0%} "
              f"done-when-done={s['true_done_rate']:.0%}")


if __name__ == "__main__":
    sys.exit(main())
