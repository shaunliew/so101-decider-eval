"""Step-through figure: what each decision model was given, what it chose, and the arm motion that followed.

Replays recorded episodes (no model calls) and saves, per decision, the exact camera picture and prompt text the
model received, plus one motion video per setup with the start time of each step. Writes
so101_data/walkthrough/ (assets) and so101_data/walkthrough.html (a fragment make_so101_chart.py --walk inserts).

  python make_so101_walkthrough.py TASK PERTURB SEED DECIDER [DECIDER ...]
"""
import base64
import html
import io
import json
import os
import subprocess
import sys

os.environ.setdefault("MUJOCO_GL", "egl")  # before mujoco is imported

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import so101_eval as E

W, H = 480, 360  # motion video size
FPS = 20  # one frame per 0.1 s of robot time, so the clips play at 2x robot speed
BANNER_FRAMES = 20
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
NAMES = {"combo": "Combo", "clefnh": "Clef-Flash alone", "think2knh": "Qwen3.5-35B-A3B alone"}
OUT = E.OUT / "walkthrough"


def record(row: dict) -> dict:
    frames: list[np.ndarray] = []
    labels: list[str] = []
    events: list[tuple[int, str]] = []
    steps: list[dict] = []
    recorded = iter(row["decisions"])
    state = {"label": ""}
    real_world, real_fns = E.World, (E.d_clef, E.d_think, E.d_gate, E.d_nothink)

    class World(real_world):
        def __init__(self, seed: int) -> None:
            super().__init__(seed)
            self.small = mujoco.Renderer(self.sk.m, H, W)
            self.sk.on_step = lambda sk: grab(self) if sk.steps % 3 == 0 else None
            WORLD.append(self)

        def close(self) -> None:
            self.small.close()
            super().close()

        def teleport_to_table(self, color: str) -> None:
            knock = self.sk.in_box(color)
            super().teleport_to_table(color)
            events.append((len(frames), f"THE TEST MOVED A CUBE ON PURPOSE: {color} cube {'knocked out of the box' if knock else 'slipped from the grip'}"))

    WORLD: list = []

    def grab(w) -> None:
        w.small.update_scene(w.sk.d, camera="front")
        frames.append(w.small.render().copy())
        labels.append(state["label"])

    def replay(img: str, ctx: str, *_a, **_k) -> dict:
        d = next(recorded)
        n = len(steps)
        Image.open(io.BytesIO(base64.b64decode(img.split(",", 1)[1]))).save(OUT / f"{row['decider']}_{n}.jpg", quality=85)
        steps.append({**{k: v for k, v in d.items() if k != "acceptable"}, "ctx": ctx, "frame": len(frames),
                      "img": f"walkthrough/{row['decider']}_{n}.jpg"})
        state["label"] = "Arm: " + d["pick"].replace("pick_", "pick up the ") + " cube, put it in the box"
        return {k: v for k, v in d.items() if k not in ("step", "correct", "acceptable", "clock_s")}

    E.World = World
    E.d_clef = E.d_think = E.d_gate = E.d_nothink = replay
    try:
        ep = E.run_episode(row["decider"], row["task"], row["perturb"], row["seed"])
    finally:
        E.World = real_world
        E.d_clef, E.d_think, E.d_gate, E.d_nothink = real_fns
    assert [d["pick"] for d in ep["decisions"]] == [d["pick"] for d in row["decisions"]], "replay diverged"
    assert ep["success"] == row["success"] and abs(ep["clock_s"] - row["clock_s"]) < 0.5, "replay outcome differs"
    assert len(events) == len(row["events"]), "surprises differ from the recorded episode"

    path = OUT / f"{row['decider']}.mp4"
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "24", "-g", "10",
                           "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)
    font = ImageFont.truetype(BOLD, 15)
    for i, (f, lab) in enumerate(zip(frames, labels)):
        img = Image.fromarray(f)
        d = ImageDraw.Draw(img)
        if lab:
            d.rectangle((0, 0, W, 26), fill=(16, 18, 22))
            d.text((8, 5), lab, font=font, fill=(235, 236, 240))
        banner = next((t for at, t in events if at <= i < at + BANNER_FRAMES), "")
        if banner:  # a surprise is the test moving a cube on purpose
            head, what = banner.split(": ", 1)
            d.rectangle((0, H - 46, W, H), fill=(190, 30, 45))
            d.text((8, H - 42), head, font=font, fill=(255, 255, 255))
            d.text((8, H - 22), what, font=font, fill=(255, 255, 255))
        ff.stdin.write(img.tobytes())
    ff.stdin.close()
    if ff.wait() != 0:
        raise SystemExit("ffmpeg failed")
    for i, s in enumerate(steps):  # each step's clip runs until the next decision
        s["t0"] = s.pop("frame") / FPS
        s["t1"] = steps[i + 1]["frame"] / FPS if i + 1 < len(steps) else len(frames) / FPS
        nxt = row["decisions"][i + 1]["acceptable"] if i + 1 < len(steps) else []
        s["missed"] = s["pick"].startswith("pick_") and s["pick"] in nxt  # still needed afterwards: the grasp missed
    return {"key": row["decider"], "name": NAMES.get(row["decider"], row["decider"]), "success": row["success"],
            "clock_s": row["clock_s"], "video": f"walkthrough/{row['decider']}.mp4", "steps": steps}


FRAGMENT = """<h2>Step through a real try</h2>
<p class="sub">SURPRISES, layout SEED. Pick a setup, then a step. You see the exact picture and prompt the model got, how it chose, and the arm carrying it out (at 2x speed, with the waiting left out).</p>
<div id="wk">
<div class="wk-task"><span>The task in this try</span><b>TASKTEXT</b></div>
<div class="wk-row" id="wk-setups" role="tablist" aria-label="Setup"></div>
<div class="wk-row" id="wk-steps" aria-label="Step"></div>
<div class="wk-grid">
<div><div class="wk-h">1. What the model is given</div><img id="wk-img" alt="Front camera picture sent to the model at this step"><pre id="wk-ctx"></pre></div>
<div><div class="wk-h">2. How the choice is made</div><div id="wk-flow"></div></div>
<div><div class="wk-h">3. What the arm does</div><video id="wk-vid" muted playsinline preload="auto"></video>
<div class="wk-row"><button id="wk-prev">Previous step</button><button id="wk-play">Play this step</button><button id="wk-next">Next step</button></div>
<p id="wk-end" class="sub"></p></div>
</div>
<details><summary>Exact requests for this step</summary><pre id="wk-req"></pre></details>
</div>
<style>
#wk{border:1px solid var(--line);border-radius:8px;padding:14px;margin:12px 0 28px}
.wk-task{border-left:4px solid var(--combo);padding:4px 0 4px 12px;margin:0 0 14px}.wk-task span{display:block;font-size:13px;color:var(--ink2)}.wk-task b{display:block;font-size:clamp(18px,2.2vw,22px);line-height:1.3}
.wk-row{display:flex;flex-wrap:wrap;gap:6px;margin:0 0 10px}
#wk button{font:inherit;font-size:14px;min-height:44px;padding:6px 12px;border-radius:6px;border:1px solid var(--line);background:transparent;color:var(--ink);cursor:pointer}
#wk button[aria-pressed=true]{background:var(--ink);color:var(--bg);border-color:var(--ink)}
#wk button:focus-visible{outline:2px solid var(--think);outline-offset:2px}
.wk-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,280px),1fr));gap:16px}
.wk-h{font-weight:600;margin:0 0 6px}
#wk img,#wk video{width:100%;height:auto;border-radius:6px;background:#000;margin:0 0 8px;display:block}
#wk pre{white-space:pre-wrap;font-size:13px;line-height:1.45;background:color-mix(in srgb,var(--line) 45%,transparent);padding:10px;border-radius:6px;margin:0;overflow-x:auto}
.wk-box{border:1px solid var(--line);border-radius:6px;padding:8px 10px;margin:0 0 6px}
.wk-box.off{opacity:.35}.wk-box b{display:block;font-size:15px}
.wk-arrow{text-align:center;color:var(--ink2);line-height:1;margin:0 0 6px}
.wk-bar{display:grid;grid-template-columns:7.5em 1fr 3em;gap:6px;align-items:center;font-size:13px}
.wk-bar i{display:block;height:10px;border-radius:0 4px 4px 0;background:var(--clef)}
.wk-bar.top{font-weight:600}
.wk-pick{font-size:18px;font-weight:600}
.wk-q b{color:var(--think)}.wk-c b{color:var(--clef)}
</style>
<script type="application/json" id="wk-data">DATA</script>
<script>
{
const D = JSON.parse(document.getElementById('wk-data').textContent);
const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const OPT = ['pick_red','pick_green','pick_blue','pick_yellow','done'];
const name = p => p === 'done' ? 'stop (done)' : p === 'timeout' ? 'ran out of time' : p.replace('pick_', 'pick ');
const pct = x => Math.round(x * 100) + '%';
const secs = ms => ms < 1000 ? (ms / 1000).toFixed(1) + ' s' : Math.round(ms / 1000) + ' s';
let si = 0, st = 0, stopAt = null, auto = false;
const vid = $('wk-vid');
function setupsRow() {
  $('wk-setups').innerHTML = D.setups.map((s, i) =>
    `<button role="tab" aria-pressed="${i === si}" data-i="${i}">${esc(s.name)} (${s.success ? 'won' : 'lost'}, ${Math.round(s.clock_s)} s)</button>`).join('');
}
function stepsRow() {
  const S = D.setups[si];
  $('wk-steps').innerHTML = S.steps.map((d, i) =>
    `<button aria-pressed="${i === st}" data-i="${i}">${i + 1}. ${esc(name(d.pick))}</button>`).join('');
}
function clefBox(d, on) {
  let body;
  if (d.probs) {
    const top = Math.max(...OPT.map(o => d.probs[o] || 0));
    body = OPT.map(o => { const p = d.probs[o] || 0;
      return `<div class="wk-bar${p === top ? ' top' : ''}"><span>${esc(name(o))}</span><i style="width:${(p * 100).toFixed(1)}%"></i><span>${pct(p)}</span></div>`; }).join('');
  } else if (d.clef_pick) {
    body = `<div>Top choice: <b style="display:inline">${esc(name(d.clef_pick))}</b> at ${pct(d.top)}</div><div class="sub" style="font-size:13px">The other four scores were not saved for this step.</div>`;
  } else body = '';
  return `<div class="wk-box wk-c${on ? '' : ' off'}"><b>Clef-Flash scores the five options</b>${body}</div>`;
}
function flow() {
  const S = D.setups[si], d = S.steps[st], key = S.key, prev = st ? S.steps[st - 1].pick : null;
  const asked = d.used === 'think' || key === 'think2knh';
  let h = '';
  if (key !== 'think2knh') h += clefBox(d, true);
  if (key === 'combo') {
    const cp = d.clef_pick || d.pick, top = d.top;
    const why = {unsure: `its top score (${pct(top)}) is under 50%`, done: 'it chose "stop", so Qwen double-checks',
                 repeat: `it chose ${name(cp)} again, the same as the step before`}[d.why];
    h += `<div class="wk-arrow">↓</div><div class="wk-box"><b>Combo check: ask Qwen?</b>${asked
      ? `Yes: ${esc(why)}.` : `No: ${pct(top)} sure, not "stop", and not the same as the step before${prev ? ` (${esc(name(prev))})` : ''}.`}</div>`;
  }
  if (key !== 'clefnh') {
    const info = asked ? `Wrote ${d.tokens} tokens of reasoning${d.finished ? ', then answered with a letter' : ' and ran out'}${d.read_from_partial ? '; the answer was read from the unfinished reasoning' : ''}.` : 'Not asked at this step.';
    h += `<div class="wk-arrow">↓</div><div class="wk-box wk-q${asked ? '' : ' off'}"><b>Qwen3.5-35B-A3B thinks (2,048-token limit)</b>${esc(info)}</div>`;
  }
  h += `<div class="wk-arrow">↓</div><div class="wk-box"><div class="sub" style="font-size:13px">Choice, after ${esc(secs(d.ms))} of waiting, at robot time ${Math.round(d.clock_s)} s</div><div class="wk-pick">${esc(name(d.pick))}</div>${d.correct === false ? '<div class="sub">Not a useful step here (the robot oracle would not pick it).</div>' : ''}</div>`;
  $('wk-flow').innerHTML = h;
}
function show(play) {
  const S = D.setups[si], d = S.steps[st];
  setupsRow(); stepsRow(); flow();
  $('wk-img').src = d.img;
  $('wk-ctx').textContent = d.ctx + '\\n\\nWhat should the robot do next?\\n' + D.options.join('\\n');
  $('wk-req').textContent = 'Clef-Flash, POST /v1/systemone:\\n' + JSON.stringify({model: 'clef', state: d.ctx, images: ['<this picture>'],
    questions: {next: {type: 'choice', instructions: 'What should the robot do next?', criteria: D.criteria}}}, null, 2)
    + '\\n\\nQwen3.5-35B-A3B, POST /v1/chat/completions (thinking on, temperature 0, max_tokens 2048), with this picture and the text:\\n'
    + d.ctx + '\\n\\nWhat should the robot do next?\\n' + D.letters.join('\\n') + "\\nAnswer with the option's letter.";
  if (!vid.src.endsWith(S.video)) vid.src = S.video;
  const last = st === S.steps.length - 1;
  $('wk-end').textContent = d.pick === 'done' ? (S.success ? `The model says the job is done. This try is a win at ${Math.round(S.clock_s)} s of robot time.` : 'The model says the job is done, but the box is wrong, so this try is lost.')
    : d.missed ? `The grasp missed: the ${d.pick.replace('pick_', '')} cube is still on the table afterwards. The scripted grasp sometimes fails, even when the test moves nothing, so picking it again next is right.`
    : last ? 'Last step of this try.' : '';
  $('wk-prev').disabled = st === 0; $('wk-next').disabled = last;
  const go = () => { vid.currentTime = d.t0; stopAt = d.t1; if (play && d.t1 > d.t0) vid.play().catch(() => {}); else vid.pause(); };
  vid.readyState >= 1 ? go() : vid.addEventListener('loadedmetadata', go, {once: true});
}
vid.addEventListener('timeupdate', () => {
  if (stopAt !== null && vid.currentTime >= stopAt - 0.03) {
    vid.pause(); stopAt = null;
    if (auto && st < D.setups[si].steps.length - 1) { st++; show(true); } else auto = false;
  }
});
$('wk-setups').addEventListener('click', e => { const b = e.target.closest('button'); if (b) { si = +b.dataset.i; st = 0; auto = false; show(false); } });
$('wk-steps').addEventListener('click', e => { const b = e.target.closest('button'); if (b) { st = +b.dataset.i; auto = false; show(true); } });
$('wk-prev').addEventListener('click', () => { st = Math.max(0, st - 1); auto = false; show(true); });
$('wk-next').addEventListener('click', () => { st++; auto = false; show(true); });
$('wk-play').addEventListener('click', () => { auto = true; show(true); });
show(false);
}
</script>"""


def main() -> None:
    task, perturb, seed, *deciders = sys.argv[1:]
    OUT.mkdir(parents=True, exist_ok=True)
    rows = {(r["decider"], r["task"], r["perturb"], r["seed"]): r for r in E.load()}
    setups = [record(rows[(d, task, perturb, int(seed))]) for d in deciders]
    data = {"setups": setups, "criteria": E.OPTION_TEXT,
            "options": [f"- {o}: {E.OPTION_TEXT[o]}" for o in E.OPTIONS],
            "letters": [f"{E.LETTERS[i]}. {E.OPTION_TEXT[o]}" for i, o in enumerate(E.OPTIONS)]}
    text = rows[(deciders[0], task, perturb, int(seed))]["instruction"]
    frag = (FRAGMENT.replace("TASKTEXT", html.escape(text)).replace("SEED", seed)
            .replace("SURPRISES", "The test moves a cube on purpose in this try" if perturb == "runtime" else "Nothing goes wrong in this try (the test moves no cubes)")
            .replace("DATA", json.dumps(data).replace("</", "<\\/")))
    (E.OUT / "walkthrough.html").write_text(frag)
    for s in setups:
        print(s["name"], len(s["steps"]), "steps", "won" if s["success"] else "lost", s["clock_s"])


if __name__ == "__main__":
    main()
