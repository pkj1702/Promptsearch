"""Simulation rollouts for prompt_search.py: measure the success rate of one prompt with a running policy server.

The config picks the backend. server.checkpoint selects GR00T N1.5 (run_custom_task_eval.py of an Isaac-GR00T checkout,
$GROOT_ROOT, default ../Isaac-GR00T next to this repository); otherwise the openpi server is used (main_single_task.py).
Both clients print a line "Success rate: X/Y (Z%)".
"""

from __future__ import annotations

import logging
import os
import pathlib
import re
import subprocess
import time

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
GROOT_ROOT = pathlib.Path(os.environ.get("GROOT_ROOT", REPO_ROOT.parent / "Isaac-GR00T"))
RATE_RE = re.compile(r"Success rate: (\d+)/(\d+) \(([\d.]+)%\)")

logger = logging.getLogger("prompt_search")


def rollout_command(cfg: dict, prompt: str, seed: int) -> tuple[list[str], dict]:
    """Command line and environment of the LIBERO client."""
    ev = cfg["eval"]
    groot = bool(cfg["server"].get("checkpoint"))
    client = GROOT_ROOT / "examples/Libero/eval/run_custom_task_eval.py" if groot else "examples/libero/main_single_task.py"
    w = float(ev["guidance_scale"])
    early_stop = str(cfg["search"].get("early_stop_after", 8))
    cmd = [
        str(REPO_ROOT / "examples/libero/.venv/bin/python"),
        str(client),
        "--args.host", "127.0.0.1",
        "--args.port", str(cfg["server"]["port"]),
        "--args.custom-bddl", ev["bddl"],
        "--args.custom-init-states", ev["init_states"],
        "--args.custom-objects", ev["objects"],
        "--args.prompt", prompt,
        # w == 1 is plain inference: without a negative prompt the server skips the negative branch.
        "--args.cpg-negative-prompt", ev["negative_prompt"] if w != 1.0 else "",
        "--args.cpg-guidance-scale", str(ev["guidance_scale"]),
        "--args.init-state-index", str(ev["init_state_index"]),
        "--args.num-trials", str(ev["num_trials"]),
        "--args.seed", str(seed),
        "--args.no-save-videos",
    ]  # fmt: skip
    if groot:
        cmd += ["--args.early-stop-zero-after", early_stop]
    else:
        # Only an all-fail first block may cut an evaluation short.
        cmd += ["--args.early-stop-after", early_stop, "--args.early-stop-success-rate", "None"]
    if ev.get("author_obs"):
        cmd.append("--args.author-obs")
    env = {
        "PATH": "/usr/bin:/bin:/usr/local/bin",
        "HOME": str(pathlib.Path.home()),
        # Physical GPU id: the client pins its EGL renderer to this GPU (examples/libero/egl_device.py).
        "CUDA_VISIBLE_DEVICES": str(cfg["server"]["gpu"]),
        "PYTHONPATH": str(REPO_ROOT / "third_party/libero"),
        "MUJOCO_GL": "egl",
    }
    if groot:
        env |= {"OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4"}
    return cmd, env


def eval_prompt(cfg: dict, prompt: str, run_dir: pathlib.Path, index: int, seed: int, suffix: str = "") -> dict:
    tag = re.sub(r"[^a-z0-9]+", "_", prompt.lower()).strip("_")[:60]
    log_path = run_dir / "logs" / f"p{index:02d}{suffix}_{tag}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    cmd, env = rollout_command(cfg, prompt, seed)
    t0 = time.time()
    for attempt in range(3):
        with open(log_path, "w") as f:
            proc = subprocess.run(cmd, cwd=REPO_ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
        # The success-rate line decides, not the exit code: EGL cleanup can fail at interpreter shutdown.
        if rates := RATE_RE.findall(log_path.read_text()):
            break
        logger.warning("rollout attempt %d failed for %r (exit code %s); retrying", attempt + 1, prompt, proc.returncode)
        time.sleep(30)
    else:
        raise RuntimeError(f"rollout failed for {prompt!r} (exit code {proc.returncode}); see {log_path}")
    successes, episodes, percent = rates[-1]
    return {
        "index": index,
        "prompt": prompt,
        "successes": int(successes),
        "episodes": int(episodes),
        "success_rate": float(percent) / 100.0,
        "seconds": round(time.time() - t0),
    }
