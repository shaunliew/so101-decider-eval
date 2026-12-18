# Can a frozen decision model run a robot arm?

A small personal project: a frozen decision model, [Clef-Flash](https://huggingface.co/Cloudflare/clef-flash),
runs a simulated SO-101 arm from its cameras. No robot training, no fine-tuning.

Write-up: [shaunliew.com/writing/so101-decision-model](https://shaunliew.com/writing/so101-decision-model/)

[![Same task side by side: Clef-Flash 13 s, a big reasoning model 16 min 36 s](so101_data/videos/compare_subset_s5.jpg)](so101_data/videos/compare_subset_s5.mp4)

## Why

At an embodied AI hackathon, our SO-101 arm was very very slow, and most of the waiting was the AI
deciding what to do next. So I wanted to see: can a fast decision model, used as it is, do the
deciding and still get good accuracy?

## How it works

Clef-Flash only answers multiple-choice questions. Scripted code moves the arm.

1. **What next?** Pick the red, green, blue or yellow cube, or say the job is done.
2. **Where is it?** Pick a square on a grid over the front camera, then the wrist camera, then a
   zoomed view. The arm aims at the probability-weighted middle of the best square and its neighbours.
3. **Grab and place.** Scripted inverse kinematics does the motion.

## Results (simulation)

| | Clef-Flash | Big reasoning model (Qwen3.5-35B-A3B) |
|---|---|---|
| Same 4 tasks on one layout | 3/4 done, about 21 s each | 4/4 done, about 44 min each |
| All 20 tasks (4 task types x 5 layouts) | 18/20 done, most under a minute | not run (too slow) |

Reading all of the model's probabilities, not just its top answer, took Clef-Flash from 7/20 to
18/20 tasks done. Three full reruns scored 18, 19 and 18.

[![All 20 tasks side by side, 18 done](so101_data/videos/clef_all20.jpg)](so101_data/videos/clef_all20.mp4)

## Limits

- Simulation only. Camera positions are known exactly and pictures are clean.
- Dropping a cube in the box still reads the box position from the simulator.
- 20 tasks is a small test. A real arm will probably score lower. That is the next step.

## Try it

Needs Python 3.12, an NVIDIA GPU and SGLang 0.5.22 or newer serving Clef-Flash.

```bash
uv venv --python 3.12 .venv-so101
VIRTUAL_ENV=$PWD/.venv-so101 uv pip install -r requirements.txt
export MUJOCO_GL=egl
.venv-so101/bin/python so101_eval.py selftest                       # no model server needed
.venv-so101/bin/python so101_e2e.py report --refine --setups clef --seeds 5 --seed-start 5   # recorded 18/20
```

Full setup, every result table and all commands: [AGENTS.md](AGENTS.md). That file is also the guide
for coding agents working in this repo.

## License

MIT, see [LICENSE](LICENSE). The models and the simulator have their own licenses.
