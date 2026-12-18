"""Time-to-success chart for the SO-101 decision eval: writes so101_data/time_to_success.svg and report.html.

Reads so101_data/results.jsonl (from so101_eval.py run), so rerun after any new episodes.
Each line: share of episodes finished successfully within t seconds of robot time (log scale).
"""

import argparse
import json
import math
import random
import statistics as st
from html import escape
from pathlib import Path

DATA = Path(__file__).parent / "so101_data"
W, H, ML, MR, MT, MB = 1060, 520, 64, 330, 24, 56
X0, X1 = 5.0, 900.0  # seconds, log scale
# key, label, colour role, dashed
DECIDERS = [
    ("oracle", "Oracle (knows the truth, no wait)", "ctx", True),
    ("clef", "Clef-Flash, claims-success history", "clef", False),
    ("gate", "Clef-Flash, thinking when unsure", "clef", True),
    ("clefnh", "Clef-Flash, attempts-only history", "nh", False),
    ("verify", "Clef-Flash, thinking checks every done", "verify", False),
    ("verifynh", "Clef-Flash, attempts-only history + done check", "verify", True),
    ("combo", "Combo: Clef-Flash + Qwen checks", "combo", False),
    ("think2knh", "Qwen3.5-35B-A3B, 2k thinking", "think", True),
    ("think", "Qwen3.5-35B-A3B thinking (16k tokens)", "think", False),
    ("think2k", "Qwen3.5-35B-A3B thinking (2k tokens)", "think", True),
    ("nothink", "Qwen, no thinking", "ctx", False),
]
LABELS = {k: lab for k, lab, *_ in DECIDERS}
COLOURS = {"clef": "var(--clef,#c1121f)", "think": "var(--think,#257de0)", "ctx": "var(--ctx,#8a8f98)",
           "verify": "var(--verify,#00b894)", "nh": "var(--nh,#6a4ce2)",
           "combo": "var(--combo,#f47230)"}


def load(keep=lambda r: True) -> tuple[dict[str, list[dict]], int]:
    """Latest clean row per episode (retries supersede error rows), and the count of still-errored episodes."""
    clean, errored = {}, set()
    for r in map(json.loads, (DATA / "results.jsonl").open()):
        key = (r["decider"], r["task"], r["perturb"], r["seed"])
        if not keep(r):
            continue
        if "error" in r:
            errored.add(key)
        else:
            clean[key] = r
    rows = list(clean.values())
    eps = {k: [r for r in rows if r["decider"] == k] for k, *_ in DECIDERS if any(r["decider"] == k for r in rows)}
    return eps, len(errored - set(clean))


def exp_time(r: dict) -> float:
    """The pre-chosen speed measure: robot time to success, with a failure counted as the full 900 s."""
    return r["clock_s"] if r["success"] and r["clock_s"] <= X1 else X1


def paired(eps: dict, a: str, b: str, title: str = "") -> str:
    """Same-episode comparison of two deciders, with a seed-level bootstrap (all episodes of a seed resampled together)."""
    if a not in eps or b not in eps:
        return ""
    ra = {(r["task"], r["perturb"], r["seed"]): r for r in eps[a]}
    rb = {(r["task"], r["perturb"], r["seed"]): r for r in eps[b]}
    keys = sorted(ra.keys() & rb.keys())
    if not keys:
        return ""
    both = sum(ra[k]["success"] and rb[k]["success"] for k in keys)
    only_a = sum(ra[k]["success"] and not rb[k]["success"] for k in keys)
    only_b = sum(rb[k]["success"] and not ra[k]["success"] for k in keys)
    seeds = sorted({k[2] for k in keys})
    per = {sd: [k for k in keys if k[2] == sd] for sd in seeds}

    def diffs(sample: list[int]) -> tuple[float, float]:
        ks = [k for sd in sample for k in per[sd]]
        ds = 100 * (sum(ra[k]["success"] for k in ks) - sum(rb[k]["success"] for k in ks)) / len(ks)
        dt = st.mean(exp_time(ra[k]) - exp_time(rb[k]) for k in ks)
        return ds, dt

    obs_s, obs_t = diffs(seeds)
    rng = random.Random(0)
    boot = sorted(diffs([rng.choice(seeds) for _ in seeds]) for _ in range(2000))
    ci = lambda i: (sorted(x[i] for x in boot)[50], sorted(x[i] for x in boot)[1949])
    (sl, sh), (tl, th) = ci(0), ci(1)
    joint = [ra[k]["clock_s"] - rb[k]["clock_s"] for k in keys if ra[k]["success"] and rb[k]["success"]]
    rows = "".join(f"<tr><td>{sd}</td><td>{diffs([sd])[0]:+.0f} points</td><td>{diffs([sd])[1]:+.0f} s</td></tr>"
                   for sd in seeds)
    short = {"combo": "the combo", "think2knh": "Qwen3.5-35B-A3B alone"}
    la, lb = short.get(a, LABELS[a]), short.get(b, LABELS[b])
    return f"""<h3>{escape(title.strip(" ()").capitalize())}</h3>
<p>{len(keys)} tries. Both won {both}; only {escape(la)} won {only_a}; only {escape(lb)} won {only_b}; neither won {len(keys) - both - only_a - only_b}. Win rate: <b>{obs_s:+.0f} points</b> for {escape(la)} (likely range {sl:+.0f} to {sh:+.0f}). Average time, a loss counting as 15 min: <b>{obs_t:+.0f} s</b> (likely range {tl:+.0f} to {th:+.0f}).{f" On the {len(joint)} tries both won, the typical difference was {st.median(joint):+.0f} s." if joint else ""}</p>
<p class="sub">Negative times mean {escape(la)} was faster. A range that includes 0 means "about equal". Ranges come from re-sampling the {len(seeds)} layouts, so they are rough.</p>
<details><summary>Per layout</summary><div class="scroll"><table><thead><tr><th>Layout (seed)</th><th>Win rate difference</th><th>Time difference (loss = 15 min)</th></tr></thead><tbody>{rows}</tbody></table></div></details>"""


def stats(eps: list[dict]) -> dict:
    all_decs = [d for r in eps for d in r["decisions"]]
    decs = [d for d in all_decs if d["correct"] is not None]  # accuracy skips unfixable states
    ok = [r["clock_s"] for r in eps if r["success"] and r["clock_s"] <= X1]  # late successes don't count
    return {
        "n": len(eps),
        "succ": 100 * len(ok) / len(eps),
        "within": {b: 100 * sum(t <= b for t in ok) / len(eps) for b in (60, 120, 300, 900)},
        "med_ok": st.median(ok) if ok else None,
        "exp": st.mean(exp_time(r) for r in eps),
        "reach": 100 * sum(r["first_success_s"] is not None and r["first_success_s"] <= X1 for r in eps) / len(eps),
        "reach_med": st.median(t) if (t := [r["first_success_s"] for r in eps
                                             if r["first_success_s"] is not None and r["first_success_s"] <= X1]) else None,
        "cap": sum(not r["success"] and r["clock_s"] <= X1 and len(r["decisions"]) >= 12 and r["decisions"][-1]["pick"].startswith("pick_")
                   for r in eps),
        "wait": st.mean(r["wait_s"] for r in eps),
        "motion": st.mean(r["motion_s"] for r in eps),
        "acc": 100 * sum(d["correct"] for d in decs) / len(decs) if decs else None,
        "med_ms": st.median(d["ms"] for d in all_decs) if all_decs else None,
        "escalations": sum(d.get("used") == "think" for r in eps for d in r["decisions"]),
        "ndec": len(all_decs),
        "times": sorted(ok),
    }


def sx(s: float) -> float:
    return ML + (W - ML - MR) * math.log10(max(s, X0) / X0) / math.log10(X1 / X0)


def sy(p: float) -> float:
    return MT + (H - MT - MB) * (100 - p) / 100


def svg(s: dict) -> str:
    g = []
    for t, lab in [(5, "5 s"), (10, "10 s"), (30, "30 s"), (60, "1 min"), (120, "2 min"), (300, "5 min"), (900, "15 min")]:
        g.append(f'<line x1="{sx(t):.1f}" x2="{sx(t):.1f}" y1="{MT}" y2="{H-MB}" class="grid"/>'
                 f'<text x="{sx(t):.1f}" y="{H-MB+20}" text-anchor="middle" class="ax">{lab}</text>')
    for p in range(0, 101, 25):
        g.append(f'<line x1="{ML}" x2="{W-MR}" y1="{sy(p):.1f}" y2="{sy(p):.1f}" class="grid"/>'
                 f'<text x="{ML-8}" y="{sy(p)+4:.1f}" text-anchor="end" class="ax">{p}%</text>')
    g.append(f'<text x="{(ML+W-MR)/2}" y="{H-12}" text-anchor="middle" class="ax">'
             'Robot time limit per try (log scale)</text>')
    ends = []
    for key, label, role, dashed in DECIDERS:
        if key not in s:
            continue
        v = s[key]
        n, pts, k = v["n"], [(X0, 0.0)], 0
        for t in v["times"]:
            k += 1
            x = max(t, X0)
            pts += [(x, pts[-1][1]), (x, 100 * k / n)]
        pts.append((X1, pts[-1][1]))
        path = " ".join(f"{'M' if i == 0 else 'L'}{sx(x):.1f} {sy(p):.1f}" for i, (x, p) in enumerate(pts))
        width = 3 if role != "ctx" else 2
        tip = (f"{label}: {v['succ']:.0f}% of {n} episodes succeeded; "
               + (f"median {v['med_ok']:.0f} s when it did" if v["med_ok"] else "none succeeded"))
        g.append(f'<g><title>{escape(tip)}</title><path d="{path}" fill="none" stroke="transparent" stroke-width="14"/>'
                 f'<path d="{path}" fill="none" stroke="{COLOURS[role]}" stroke-width="{width}" '
                 f'{"stroke-dasharray=\"7 5\" " if dashed else ""}stroke-linejoin="round"/></g>')
        ends.append([sy(pts[-1][1]), f"{label} · {v['succ']:.0f}%", role])
    ends.sort()
    for i in range(1, len(ends)):  # keep end labels at least 18 px apart
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 18)
    for y, text, role in ends:
        g.append(f'<text x="{W-MR+10}" y="{y+5:.1f}" class="{"lab" if role != "ctx" else "lab ctx"}">{escape(text)}</text>')
    return (f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" '
            'aria-label="Share of episodes finished within each time budget, per decider">'
            '<style>.grid{stroke:var(--line,#e6e7ea);stroke-width:1}.ax{font:13px sans-serif;fill:var(--ink2,#555b66)}'
            '.lab{font:600 14px sans-serif;fill:var(--ink,#10131a)}.lab.ctx{font-weight:400;fill:var(--ink2,#555b66)}</style>'
            + "".join(g) + "</svg>")


def fmt(v, spec: str, unit: str = "") -> str:
    return "-" if v is None else f"{v:{spec}}{unit}"


SURPRISE_HTML = """<h2>What "the test moves a cube" means</h2>
<ul>
<li><b>Slip:</b> the first cube the robot grabs is dropped back on the table.</li>
<li><b>Knock:</b> after the second cube lands in the box, the first one is pushed back out.</li>
</ul>
<p>Nobody tells the model. It has to notice from the picture.</p>
"""


def html(s: dict, middle: str, n_eps: int, n_err: int, note: str = "", pair: str = "") -> str:
    rows = "".join(
        f"<tr><td>{escape(label)}</td><td>{v['n']}</td><td>{v['succ']:.0f}%</td><td>{v['reach']:.0f}%</td><td>{fmt(v['reach_med'], '.0f', ' s')}</td><td>{v['within'][60]:.0f}%</td>"
        f"<td>{v['within'][300]:.0f}%</td><td>{fmt(v['med_ok'], '.0f', ' s')}</td><td>{v['exp']:.0f} s</td><td>{v['wait']:.0f} s</td><td>{v['cap']}</td>"
        f"<td>{fmt(v['acc'], '.0f', '%')}</td><td>{fmt(v['med_ms'] and v['med_ms'] / 1000, '.2f', ' s')}</td></tr>"
        for key, label, *_ in DECIDERS if (v := s.get(key)))

    return page(s, rows, middle, n_eps, n_err, note, pair)


def figs_html(s: dict) -> str:
    def fig(key: str, cls: str, text: str) -> str:
        if key not in s:
            return ""
        v = s[key]
        return (f'<div><b class="{cls}">{v["succ"]:.0f}% · {fmt(v["med_ok"], ".0f", " s")}</b>'
                f"<span>{text}</span></div>")

    figs = (fig("clef", "c", "Clef-Flash, claims-success history") + fig("gate", "c", "Clef-Flash + thinking when unsure")
            + fig("clefnh", "n", "Clef-Flash, attempts-only history")
            + fig("verify", "v", "Clef-Flash + thinking checks done")
            + fig("combo", "o", "Combo (Clef-Flash + Qwen checks)")
            + fig("think", "t", "Qwen thinking (16k)") + fig("think2k", "t", "Qwen thinking (2k)")
            + fig("think2knh", "t", "Qwen3.5-35B-A3B, 2k thinking"))
    return f'<div class="figs">{figs}</div>'


def page(s: dict, rows: str, middle: str, n_eps: int, n_err: int, note: str, pair: str) -> str:
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SO-101 decision speed</title>
<meta name="claude:search" content="Results page for a simulated SO-101 robot arm doing cube tasks, comparing a fast decision model (Clef-Flash) with a thinking language model (Qwen) as the robot's decision maker. A step-through figure shows, for one recorded try, the camera picture and prompt each model received, how the choice was made, and the arm motion that followed, next to time-to-success charts, replay videos and a results table.">
<link href="https://fonts.googleapis.com/css2?family=Literata:opsz,wght@7..72,400;7..72,600&display=swap" rel="stylesheet">
<style>
:root{{color-scheme:light dark;--bg:light-dark(#fff,#0f1217);--ink:light-dark(#10131a,#eef0f3);--ink2:light-dark(#555b66,#a3a9b3);
--line:light-dark(#e6e7ea,#262b33);--clef:light-dark(#c1121f,#f0505a);--think:light-dark(#257de0,#338ced);--ctx:light-dark(#8a8f98,#6f7680);--verify:light-dark(#00b894,#00a888);--nh:light-dark(#6a4ce2,#9887ef);--combo:light-dark(#f47230,#e76624)}}
:root[data-theme=light]{{color-scheme:light}}:root[data-theme=dark]{{color-scheme:dark}}
*{{box-sizing:border-box;min-width:0}}
body{{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 Literata,Georgia,serif;overflow-x:clip}}
main{{max-width:1100px;margin:0 auto;padding:clamp(24px,4vw,56px) max(4vw,16px)}}
h1{{font-weight:600;font-size:clamp(30px,4.4vw,46px);line-height:1.05;margin:0 0 12px;max-width:24ch}}
p{{max-width:70ch;margin:0 0 12px}}.sub{{color:var(--ink2)}}
.figs{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,220px),1fr));gap:12px 32px;margin:28px 0 8px}}
.figs b{{display:block;font-size:clamp(26px,3.4vw,38px);line-height:1.1;font-weight:600}}.figs span{{color:var(--ink2);font-size:15px}}
.c{{color:var(--clef)}}.t{{color:var(--think)}}.v{{color:var(--verify)}}.n{{color:var(--nh)}}.o{{color:var(--combo)}}
video{{width:100%;height:auto;display:block;margin:8px 0 24px;border-radius:6px;background:#000}}h3{{font-size:18px;margin:28px 0 4px;font-weight:600}}a{{color:var(--think)}}
code{{font-size:.88em;overflow-wrap:anywhere}}
svg{{width:100%;height:auto;display:block;margin:24px 0;font-family:Literata,Georgia,serif}}svg text{{font-family:inherit!important}}
.scroll{{overflow-x:auto}}table{{border-collapse:collapse;width:100%;font-size:15px}}
td,th{{text-align:left;padding:8px 12px 8px 0;border-bottom:1px solid var(--line)}}th{{font-weight:600}}
td:not(:first-child),th:not(:first-child){{text-align:right}}.txt td,.txt th{{text-align:left!important;vertical-align:top}}
h2{{font-size:22px;margin:40px 0 8px;font-weight:600}}summary{{cursor:pointer;color:var(--ink2);margin:4px 0 12px}}ul{{padding-left:20px;max-width:70ch}}li{{margin-bottom:6px}}
</style></head><body><main>
<h1>Should a robot arm use a fast brain, a slow brain, or both?</h1>
<p>A robot arm has one chore: put colored cubes into a green box. Before every move, an AI looks at a photo of the table and picks what to do next: grab the red cube, grab the blue cube, and so on, or say "I'm done".</p>
<p>Think of a quiz show with two players. The quick player answers after one glance, in 0.2 seconds. The careful player thinks out loud first and needs about a minute. The arm stands still while it waits for an answer, so slow thinking costs time. We tried three teams: the quick player alone, the careful player alone, and a pair where the quick player answers and the careful player steps in only on the tricky questions.</p>
<h2>What we found</h2>
<ul>
<li><b>When nothing goes wrong, the quick player alone is best.</b> It won all 20 tries, usually in about 19 seconds.</li>
<li><b>When we knock a cube out of place on purpose, the quick player gets fooled.</b> The pair won 19 of 20, as many as the careful player, and was 2.6 times faster (133 s against 344 s).</li>
<li><b>Across all 40 tries, the pair won 39 and the careful player 38,</b> and the pair was 2.4 times faster (117 s against 275 s).</li>
<li><b>Words matter.</b> Telling the AI "you put the red cube in the box" when the cube had actually fallen made it trust the words over the photo. Saying "you tried to pick the red cube" stopped those early "done"s.</li>
</ul>
<p><b>Why it matters:</b> use the fast brain for the easy calls, and save the slow brain for the moments where a mistake would cost the job.</p>
<p class="sub">This is a computer simulation, not a real robot. {n_eps} tries ran one at a time on one NVIDIA GB10.</p>{note}
<h2>Who the players are</h2>
<div class="scroll"><table class="txt"><thead><tr><th>Setup</th><th>Model</th><th>How it picks</th><th>Time per choice</th></tr></thead><tbody>
<tr><td>Quick player alone</td><td>Clef-Flash<br><code>Cloudflare/clef-flash</code> @ 22b7550, 9B</td><td>Scores all five options and takes the highest.</td><td>0.2 s</td></tr>
<tr><td>Careful player alone</td><td>Qwen3.5-35B-A3B<br><code>Qwen/Qwen3.5-35B-A3B</code> @ 2508b24, 35B, about 3B used per token</td><td>Reasons in writing (up to 2,048 tokens, temperature 0), then answers with a letter.</td><td>40 to 67 s</td></tr>
<tr><td>The pair (the combo)</td><td>Both</td><td>Clef-Flash picks. Qwen decides instead when Clef-Flash is under 50% sure, says stop, or repeats the last cube.</td><td>0.2 s, or about 1 min when Qwen is asked</td></tr>
</tbody></table></div>
<p class="sub">Every team gets the same question and the same menu of five answers, so no player can invent a move that is not on the menu. Both models run in bf16 on SGLang 0.5.22.</p>
<h2>How the arm moves</h2>
<p>The AI is the boss who decides; simple code is the worker who does the moving.</p>
<ul>
<li><b>Deciding (AI):</b> the model picks the next step from the 640 by 480 front camera picture.</li>
<li><b>Moving (scripted, no AI):</b> the code reads the cube positions from the simulator, computes the joint angles (inverse kinematics), then grabs the cube and drops it in the box.</li>
<li><b>On a real arm:</b> the deciding part carries over unchanged. The moving part would need real perception or a learned grasp. This is a simulation result about deciding, not a real-robot result.</li>
</ul>
<h2>The words that mattered</h2>
<p>Each question reminds the AI what the arm has done so far. We tried two ways of saying it.</p>
<div class="scroll"><table class="txt"><thead><tr><th></th><th>Claims-success line (original)</th><th>Attempts-only line (fix)</th></tr></thead><tbody>
<tr><td>After picking red</td><td>"picked the red cube <b>and moved it to the box</b>"</td><td>"<b>tried to pick</b> the red cube"</td></tr>
<tr><td>Still true after a slip?</td><td>No: it says red is in the box while red is on the table</td><td>Yes</td></tr>
</tbody></table></div>
<p>With the first wording, the quick player believed the words instead of the photo, said "done" too early, and lost every try where we moved a cube. The careful player and the pair always use the second wording.</p>
<h2>What counts as a win</h2>
<p>Like homework: you have to do it <b>and</b> hand it in. A try counts only if the right cubes end up in the box (in the right order, for the order task) <b>and</b> the AI then says "done", within 12 moves and 15 minutes. The quick player alone often filled the box but never said "done".</p>
<p class="sub">Big numbers below show the share of tries won and the typical (median) winning time. On the charts, higher and further left is better.</p>
{middle}
<h2>All the numbers</h2>
<div class="scroll"><table><thead><tr><th>Model setup</th><th>Tries</th><th>Won</th><th>Cubes right (even if it never stopped)</th><th>Typical time to get cubes right</th><th>Won within 1 min</th><th>Won within 5 min</th>
<th>Typical time to win</th><th>Average time (a loss counts as 15 min)</th><th>Average waiting per try</th><th>Ran out of choices</th><th>Good choices</th><th>Typical time per choice</th></tr></thead>
<tbody>{rows}</tbody></table></div>
{("<h2>Combo vs Qwen alone on the same tries</h2>" + pair) if pair else ""}
<h2>How to reproduce it</h2>
<ul>
<li><b>Simulator:</b> <code>lerobot/so101-tabletop-mujoco</code> @ 4684f50, MuJoCo 3.3.7, Python 3.12.</li>
<li><b>Models:</b> as above, served by SGLang 0.5.22 (<code>nvcr.io/nvidia/sglang:26.11-py3</code>). The server flags are in the code's README.</li>
<li><b>Run:</b> one setup at a time, e.g. <code>python so101_eval.py run --deciders combo --seeds 5 --seed-start 5</code>.</li>
<li><b>Expect differences:</b> times depend on the GPU, and a few Qwen answers can change between runs.</li>
</ul>
<h2>Limits</h2>
<ul>
<li>Small: {max(v["n"] for v in s.values()) if s else 0} tries per setup on 5 layouts. A difference of one or two tries can be luck.</li>
<li>Robot time is arm motion plus waiting for the model. The table is frozen while a model thinks.</li>
<li>The scripted grasp sometimes misses, even when the test moves nothing. The oracle (a cheat that always picks right, instantly) shows the best the arm can do.</li>
<li>"Good choices" ignores choices made after a try could no longer be won.</li>
<li>{n_err} tries failed to run and are left out.</li>
<li>Development page only: the "done check" lets Qwen decide every stop and every choice under 50% sure; the "gate" hands over only the unsure ones.</li>
</ul>
</main></body></html>"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--seeds", type=int, default=None, help="default: all seeds from --seed-start")
    ap.add_argument("--only", nargs="+", help="deciders to show (default: all)")
    ap.add_argument("--tag", default="", help="suffix for the output file names")
    ap.add_argument("--note", default="", help="HTML paragraph under the intro")
    ap.add_argument("--extra", help="file of HTML inserted after the chart")
    ap.add_argument("--walk", help="file of HTML (make_so101_walkthrough.py) inserted after the arm section")
    ap.add_argument("--split", nargs=2, metavar=("NORMAL_HTML", "SURPRISE_HTML"),
                    help="lead with no-surprise results, then surprise results; each file is inserted after its chart")
    a = ap.parse_args()
    eps, n_err = load(lambda r: r["seed"] >= a.seed_start and (a.seeds is None or r["seed"] < a.seed_start + a.seeds)
                      and (not a.only or r["decider"] in a.only))
    s = {k: stats(v) for k, v in eps.items()}
    chart = svg(s)
    (DATA / f"time_to_success{a.tag}.svg").write_text(chart)
    if a.split:
        part = {p: {k: stats(w) for k, v in eps.items() if (w := [r for r in v if r["perturb"] == p])}
                for p in ("none", "runtime")}
        normal, surprise = (Path(f).read_text() for f in a.split)
        middle = (f"<h2>Result 1: when nothing goes wrong</h2>{normal.split('<!--videos-->')[0]}"
                  f"{figs_html(part['none'])}{svg(part['none'])}{normal.split('<!--videos-->')[1]}"
                  f"<h2>Result 2: when the test moves a cube</h2>{SURPRISE_HTML.replace('<h2>', '<h3>').replace('</h2>', '</h3>')}"
                  f"{surprise.split('<!--videos-->')[0]}{figs_html(part['runtime'])}{svg(part['runtime'])}"
                  f"{surprise.split('<!--videos-->')[1]}<h2>Result 3: everything together</h2>")
    else:
        middle = SURPRISE_HTML + figs_html(s) + chart + (Path(a.extra).read_text() if a.extra else "")
    page_html = html(s, middle, sum(len(v) for v in eps.values()), n_err, a.note,
                  paired({k: [r for r in v if r["task"] != "except"] for k, v in eps.items()}, "combo", "think2knh",
                         " (the three original tasks)")
                  + paired({k: [r for r in v if r["task"] == "except"] for k, v in eps.items()}, "combo", "think2knh",
                           " (the new task: every cube except one)"))
    if a.walk:
        page_html = page_html.replace("<h2>The words that mattered</h2>",
                                      Path(a.walk).read_text() + "<h2>The words that mattered</h2>", 1)
    (DATA / f"report{a.tag}.html").write_text(page_html)
    for k, v in s.items():
        print(f"{k:8s} n={v['n']:3d} success {v['succ']:4.0f}%  median ok {fmt(v['med_ok'], '6.1f', 's')}  "
              f"wait/ep {v['wait']:6.1f}s  decision acc {fmt(v['acc'], '4.0f', '%')}")


if __name__ == "__main__":
    main()
