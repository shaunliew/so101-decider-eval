"""Smoke test: SO-101 tabletop sim (MuJoCo) headless on the GPU, step it, save both cameras.

Loads env.py from the pinned, reviewed commit of lerobot/so101-tabletop-mujoco in the HF cache
(get it with: hf download lerobot/so101-tabletop-mujoco --revision <REV>).
Run: MUJOCO_GL=egl .venv-so101/bin/python so101_smoke.py
"""

import os
import sys
import time

import numpy as np
from PIL import Image

REV = "4684f500b94d07194f2c860314c4e27cb9349e8c"  # reviewed 2026-12-16; change only after re-reading env.py
SNAP = os.path.join(
    os.environ.get("HF_HUB_CACHE", os.path.expanduser("~/.cache/huggingface/hub")),
    "models--lerobot--so101-tabletop-mujoco",
    "snapshots",
    REV,
)
STEPS = 90
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "so101_frame.png")


def main() -> None:
    if not os.path.isfile(os.path.join(SNAP, "env.py")):
        raise SystemExit(f"missing {SNAP}; run: hf download lerobot/so101-tabletop-mujoco --revision {REV}")
    sys.path.insert(0, SNAP)
    from env import DEFAULTS, HOME, SO101Env

    env = SO101Env(**DEFAULTS, observation_height=256, observation_width=320)
    obs, _ = env.reset(seed=0)
    home = np.array(HOME, np.float32)
    t = time.time()
    for _ in range(STEPS):
        obs, _, _, _, info = env.step(home)
    ms = (time.time() - t) * 1000 / STEPS
    front, wrist = obs["pixels"]["front"], obs["pixels"]["wrist"]
    assert front.std() > 10 and wrist.std() > 10, "blank camera image"
    assert np.allclose(obs["agent_pos"][:5], home[:5], atol=5), f"arm did not hold home: {obs['agent_pos']}"
    Image.fromarray(np.concatenate([front, wrist], 1)).save(OUT)
    env.close()
    print(f"task: {env.task_description}\nOK {ms:.1f} ms/step (30 fps -> 33 ms budget), {info}, frame -> {OUT}")


if __name__ == "__main__":
    main()
