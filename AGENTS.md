# AGENTS.md

Guide for coding agents (Codex, Claude Code) working in this repo. `README.md` is the short human
guide; this file has the full detail: setups, every result table, exact commands, data files and
what each script does.

## Rules

- **Simulation only.** MuJoCo scene `lerobot/so101-tabletop-mujoco`, pinned to revision
  `4684f500b94d07194f2c860314c4e27cb9349e8c`. The scripts import its `env.py`; read it before running
  it and change the revision (`REV` in `so101_eval.py` and `so101_smoke.py`) only after re-reading it.
- **Environment.** Python 3.12 venv `.venv-so101` (from `requirements.txt`); set `MUJOCO_GL=egl`.
  Model servers are SGLang 0.5.22 or newer (Clef-Flash on port 30001, Qwen3.5-35B-A3B on 30000).
  `so101_eval.py selftest` needs no servers; run it after any change.
- **Results are data, never edit them by hand.** `so101_data/*.jsonl` hold every try behind the
  published numbers. `run` commands append and skip tries already recorded. Part 2 rows carry a `cfg`
  label (`e2e-v2`, `e2e-v3-refine`, `e2e-v3-refine-cap7200`); never mix labels in one report.
- **Held-out discipline.** Part 1 was designed on seeds 0 to 4 and reported on 5 to 9. Part 2's
  reading was designed on seeds 130 to 144 and checked on 145 to 174. Do not tune on the reporting seeds.
- **Times are machine-specific.** Compare setups only when they ran on the same machine, one at a time.
- **Claims stay inside the data.** Report win counts with their denominators (20 tries per cell can
  differ by one or two from luck), and say "simulation" with any number.

## Part 1: choosing the next step (cube positions from the simulator)

This repo compares three ways to make those choices:

| Setup (name in the code) | What it does |
|---|---|
| Fast model alone (`clef`, `clefnh`) | [Clef-Flash](https://huggingface.co/Cloudflare/clef-flash) makes every choice, about 0.2 s each. |
| Slow model alone (`think2knh`) | [Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B) reasons in writing (up to 2,048 tokens), then chooses, about 40 to 67 s each. |
| Combo (`combo`) | Clef-Flash makes every choice and asks Qwen3.5-35B-A3B only when it wants to stop, is under 0.5 sure, or picks the same cube twice in a row. |
| Oracle (`oracle`) | A cheat that reads the true cube positions and always chooses right, instantly. It shows the best the scripted arm moves can do. |

### Results (held-out layouts, seeds 5 to 9)

The combo and the prompt fix were designed on seeds 0 to 4. These numbers come from seeds 5 to 9 and from a
task type never used while designing ("every cube except one"). There are 40 tries per setup: 20 with nothing
going wrong, 20 with surprises (a cube slips from the gripper, and a placed cube is knocked out of the box).

| | Nothing goes wrong: won, typical time | With surprises: won, typical time |
|---|---|---|
| Clef-Flash, claims-success history (`clef`) | 20/20, 19 s | 0/20 |
| Clef-Flash, attempts-only history (`clefnh`) | 18/20, 17 s | 12/20, 25 s |
| Qwen3.5-35B-A3B, 2k thinking (`think2knh`) | 19/20, 195 s | 19/20, 344 s |
| Combo (`combo`) | 20/20, 54 s | 19/20, 133 s |

"Typical time" is the median robot time of the winning tries. A try is a win only if the right cubes are in the
box (in the right order for the order task) and the model then says it is done, within 12 choices and 15 minutes.

When nothing goes wrong, the fast model alone is best. With surprises, the combo wins as often as the slow model
and its typical win is about 2.6 times faster. With 20 tries per cell, a difference of one or two tries can be luck.

### What this does and does not test

The arm has two layers:

1. Deciding (the AI models): a 640 by 480 front camera picture plus a text prompt go in; the next step comes out.
2. Moving (`so101_skills.py`, no AI): reads the exact cube and box positions from the simulator, uses inverse
   kinematics to get joint angles, and moves the joints at up to 90 degrees per second. Commands are joint angles
   in degrees plus a gripper opening from 0 to 100, 30 times per simulated second.

Only the deciding layer would carry over to a real SO-101 as is. A real arm cannot ask a simulator where the
cubes are, so it needs its own perception (for example a calibrated camera with color detection) or a learned
grasping skill. This is a simulation result about the deciding layer, not a real-robot result.

### The prompt detail that mattered

Each prompt has one line listing what the robot has done so far.

- Claims-success history (`clef`): "picked the red cube and moved it to the box". The code writes this after every
  pick without checking, so after a slip or knock it is false, and Clef-Flash believed it and stopped too early.
- Attempts-only history (`clefnh`, `think2knh`, `combo`): "tried to pick the red cube. Picks can fail and cubes can
  be moved, so the image shows which cubes are really in the box."

`debug_clef_done.py` replays the recorded Clef-Flash tries and re-asks it with both wordings on the same pictures.

## Setup

Tested on one NVIDIA GB10 (aarch64, 119 GB memory shared by CPU and GPU) with Python 3.12.

### 1. Simulator

```bash
uv venv --python 3.12 .venv-so101
VIRTUAL_ENV=$PWD/.venv-so101 uv pip install -r requirements.txt
hf download lerobot/so101-tabletop-mujoco --revision 4684f500b94d07194f2c860314c4e27cb9349e8c
MUJOCO_GL=egl .venv-so101/bin/python so101_smoke.py   # renders a frame and checks the arm holds still
```

The scripts import `env.py` from that pinned snapshot of `lerobot/so101-tabletop-mujoco`. Read it before
running it, and change the revision (`REV` in `so101_eval.py` and `so101_smoke.py`) only after re-reading it.
If your Hugging Face cache is not in the default place, set `HF_HUB_CACHE`.

### 2. Model servers (SGLang 0.5.22)

The slow-model fallback uses SGLang's `/v1/decisions` endpoint and Clef-Flash uses `/v1/systemone`, so use
SGLang 0.5.22 or newer. We used the container `nvcr.io/nvidia/sglang:26.11-py3`:

```bash
docker run -d --name sglang --gpus all --ipc=host --shm-size=16g --network=host \
  -v "$HF_HOME":/root/.cache/huggingface -e HF_HOME=/root/.cache/huggingface \
  nvcr.io/nvidia/sglang:26.11-py3 sleep infinity
```

Inside the container, start Clef-Flash first. On a 119 GB GB10 both fit only with capped caches:

```bash
python -m sglang.launch_server --model-path Cloudflare/clef-flash --revision 22b75507981345858dd152fbd9a6f8c0c4068b0a \
  --host 127.0.0.1 --port 30001 --mem-fraction-static 0.93 --max-running-requests 4 --max-total-tokens 32768
python -m sglang.launch_server --model-path Qwen/Qwen3.5-35B-A3B --revision 2508b2437e382c605eb0fc52b83f5545960f6b4a \
  --host 127.0.0.1 --port 30000 --mem-fraction-static 0.85 --max-running-requests 4 --max-total-tokens 65536
```

With two GPUs, put one server on each and drop the memory flags.

## Run

```bash
export MUJOCO_GL=egl
.venv-so101/bin/python so101_eval.py selftest   # unit checks + oracle tries, no servers needed

# held-out evaluation: seeds 5-9, 4 tasks, with and without surprises; run one setup at a time
for d in combo think2knh clefnh clef oracle; do
  .venv-so101/bin/python so101_eval.py run --deciders $d --seeds 5 --seed-start 5
done
.venv-so101/bin/python so101_eval.py report --seed-start 5 --seeds 5 --tag _heldout   # so101_data/report_heldout.txt

# results page and replay videos (from recorded results, no model calls)
.venv-so101/bin/python make_so101_walkthrough.py except none 8 combo clefnh think2knh  # step-through figure, used by the page
python3 make_so101_chart.py --seed-start 5 --seeds 5 --only oracle clef clefnh think2knh combo --tag _heldout \
  --split so101_data/videos/normal.html so101_data/videos/surprise.html \
  --walk so101_data/walkthrough.html                                            # so101_data/report_heldout.html
.venv-so101/bin/python make_so101_videos.py n1_all_normal all none 7 clefnh think2knh combo
```

`run` is resumable: it appends to `so101_data/results.jsonl` and skips tries already recorded. Delete or move that
file to start fresh. The included `results.jsonl` holds every try behind the published numbers (seeds 0 to 9).

Video names and episodes used on the results page:

| Video | Task | Surprise | Seed |
|---|---|---|---|
| n1_all_normal | all | none | 7 |
| n2_subset_normal | subset | none | 8 |
| n3_clef_no_stop | all | none | 5 |
| s1_order_surprise | order | runtime | 5 |
| s2_all_surprise | all | runtime | 7 |
| s3_unseen_except | except | runtime | 7 |
| s4_combo_failure | all | runtime | 9 |

## Part 2: finding the cube from the cameras (no cheating)

Part 1 lets the scripted arm read the true cube positions from the simulator. Part 2 removes that: the model also
finds the cube. Clef-Flash answers three "which square?" questions: a 6 by 4 grid on the front picture, a 6 by 4
grid on the wrist camera after the arm hovers over that square, then a 5 by 5 grid on a zoomed wrist crop. The
arm grabs where the last answer points.

The fix that mattered: Clef-Flash returns a probability for every square. Averaging the chosen square and its 8
neighbours by those probabilities, and aiming at the cube's top face (3 cm) instead of its middle, cut the miss.

Finding and grabbing one cube, 30 untouched layouts (seeds 145 to 174), same Clef-Flash answers:

| How the answer is read (`so101_locate_methods.py`) | Median miss | Within 1 cm | Grab works |
|---|---|---|---|
| Best square's center, cube middle height (`zoom/argmax/center`) | 2.02 cm | 9/30 | 10/30 |
| Probability-weighted, top face (`zoom/local/top`) | 0.77 cm | 22/30 | 21/30 |
| Oracle (true position) | 0 | | 27/30 |

Whole tasks, choosing and finding with no true positions, layouts 5 to 9 (`so101_e2e.py`, cap 30 minutes):

| Setup | Won | Typical time of a win |
|---|---|---|
| Clef-Flash, new reading (`e2e-v3-refine`) | 18/20 | 30 s |
| Clef-Flash, first reading (`e2e-v2`) | 7/20 | 76 s |
| Combo, first reading | 3/20 | most tries hit the 30 minute cap |
| Combo, new reading, pilot on layouts 5 and 6 | 6/8 | 9 min (Clef-Flash alone on the same 8: 7/8, 23 s) |
| Qwen alone, new reading, 2 hour cap, pilot on layout 5 | 4/4 | 44 min (Clef-Flash alone on the same 4: 3/4, 21 s) |

Two fresh live reruns of all 20 tasks with Clef-Flash scored 19/20 and 18/20 (the second is `so101_data/videos/clef_all20.mp4`); the set-order task on layout 9 failed in all three runs.

The two pilots are small. They show the slow model can also do the job but takes about 100 times longer per
task, not that it is more or less accurate. Seeds 130 to 144 were used to design the new reading; 145 to 174 were
not looked at until the final check.

```bash
export MUJOCO_GL=egl
# finding only: compare ways of reading the same answers (needs the Clef-Flash server)
.venv-so101/bin/python so101_locate_methods.py run --seeds 145 30
.venv-so101/bin/python so101_locate_methods.py report --seeds 145 30
# whole tasks, layouts 5 to 9 (resumable, appends to so101_data/e2e.jsonl)
.venv-so101/bin/python so101_e2e.py run --refine --setups clef --seeds 5 --seed-start 5
.venv-so101/bin/python so101_e2e.py report --refine --setups clef --seeds 5 --seed-start 5
.venv-so101/bin/python so101_e2e.py run --refine --setups combo --seeds 2 --seed-start 5
.venv-so101/bin/python so101_e2e.py run --refine --cap 7200 --setups qwen --seeds 1 --seed-start 5
# drop --refine for the first reading. Replay video of one task (reruns it live with Clef-Flash):
.venv-so101/bin/python make_so101_e2e_video.py e2e_all_s7 all 7
# side-by-side replay of recorded rows (no model servers), plus a thumbnail .jpg:
.venv-so101/bin/python make_so101_compare_video.py compare_subset_s5 subset 5 e2e-v3-refine:clef e2e-v3-refine-cap7200:qwen
# all 20 tasks in one grid, a fresh live rerun with Clef-Flash (score written to clef_all20.json); optional frame cache:
.venv-so101/bin/python make_so101_montage_video.py clef_all20 /tmp/clef_all20.pkl
```

The included `e2e.jsonl`, `locate*.jsonl` hold every try behind these numbers. Rows carry a `cfg` label
(`e2e-v2`, `e2e-v3-refine`, `e2e-v3-refine-cap7200`) so the two readings never mix. A rerun of a video may not
match the recorded try (the recorded order s8 succeeded; its video rerun failed and is kept as a failure example).

## What will differ when you rerun

- Times depend on your GPU. The comparison holds only when every setup runs on the same machine, one at a time.
- Qwen3.5-35B-A3B runs at temperature 0, but GPU math is not perfectly repeatable, so a few answers may differ.
- The scripted arm and the surprises are deterministic for a given seed and sequence of choices.

## Files

| File | Purpose |
|---|---|
| `so101_eval.py` | Tasks, surprises, prompts, model calls, scoring, `run` / `report` / `selftest` |
| `so101_skills.py` | Scripted pick and place with inverse kinematics |
| `so101_smoke.py` | Checks the simulator renders and the arm holds still |
| `make_so101_chart.py` | Builds the results page and chart |
| `make_so101_videos.py` | Side-by-side replay videos on one shared robot-time clock |
| `make_so101_walkthrough.py` | Step-through figure: picture and prompt sent at each step, how the choice was made, the arm motion |
| `so101_locate_probe.py` | Part 2 finding: the three grid questions, turning an answer into a table position, the grab test |
| `so101_locate_methods.py` | Part 2: compares ways of reading the same Clef-Flash answers on untouched layouts |
| `so101_e2e.py` | Part 2 whole tasks: choosing plus finding, no true positions |
| `make_so101_compare_video.py` | Part 2 side-by-side replay of two recorded tasks on one clock; checks the replay ends like the record |
| `make_so101_montage_video.py` | Part 2 grid video of all 20 tasks, rerun live; failures stay in |
| `make_so101_e2e_video.py` | Part 2 video: front, wrist and the grid the model was asked about |
| `debug_clef_done.py` | Replays recorded tries and re-asks Clef-Flash with different history wordings |
| `so101_data/results.jsonl` | One JSON row per try |

Other setups in the code (`nothink`, `gate`, `think`, `think2k`, `verify`, `verifynh`) were development
experiments on seeds 0 to 4.
