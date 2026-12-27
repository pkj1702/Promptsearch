"""Prompt search on a real UFACTORY xArm 7.

Same search as examples/libero/prompt_search/prompt_search.py (the VLM proposes the axes, one design stage, then exploit
rounds that see every score). The differences:

  * Rollouts: an RLinf real-robot launcher (server.launcher) is started once with the entry point serve_eval_icon_arm.py. It
    keeps the policy loaded and runs one episode per request. The operator at the robot resets the scene and judges each
    episode with s / f. Episodes aborted by a robot fault are not counted and are measured again.
  * Budget: fewer prompts and episodes than in simulation, set in the config. A prompt with a promising first result gets
    extra episodes.
  * Exploit rounds: the system prompt (SYSTEM_PROMPT_XARM) suggests new ways of referring to the objects as exploration,
    where the simulation one suggests new verb frames and clause structures.

Config keys beyond the simulation ones (see configs/*.yaml):
  server.launcher               launcher script; environment variables such as $RLINF_ROOT are expanded
  server.robot_port             optional, port of the robot env server (default: the launcher's)
  eval.step                     checkpoint step passed to the launcher
  search.extra_trials           extra episodes for a prompt whose first eval.num_trials episodes gave at least
  search.extra_min_successes    this many successes (its rate is then over all episodes)

--step and --w override eval.step and eval.guidance_scale, and are required when the config leaves those null. Without
--run-dir the results go to data/xarm/prompt_search/<config name>_s<step>_w<w>_run<--run>. One run directory holds one
setting: resuming it with another step / w / negative prompt is refused.

Interrupting (Ctrl-C) is safe: run the same command again. Finished episodes are kept (episodes.jsonl), also those of the
prompt that was being measured.

Usage (from the repository root, robot server and ssh tunnel running):
  export RLINF_ROOT=<hardware checkout>/VLA_RL
  uv run python examples/xarm/prompt_search_xarm.py --config examples/xarm/configs/eggplant_on_plate.yaml \
      [--step 5000] [--w 1.25] [--run 1] [--gpu 0]
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import pathlib
import re
import subprocess
import sys
import time

import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "libero/prompt_search"))
import prompt_search as ps  # noqa: E402

logger = logging.getLogger("xarm")

NOISE_RE = re.compile(r"NumPy C-API|ConnectionResetError")  # harmless (import, wandb teardown)
PREFIX_RE = re.compile(r"^\(.*? pid=\d+\)\s*(\[INFO [^\]]*\]\[[^\]]*\]\s*)?")  # Ray worker / logger prefix
# Launcher output worth showing to whoever watches the search terminal; everything else stays in the log file.
SHOW_RE = re.compile(
    r"episode \d+ done|^SERVE |robot server|connection lost|reset failed|step failed|Ray head|^ERROR|Error:|out of memory|not found"
)


# System prompt of the exploit rounds, instead of ps.SYSTEM_PROMPT.
SYSTEM_PROMPT_XARM = (
    "You are helping search for a natural-language instruction that makes a fine-tuned robot"
    " policy perform an out-of-distribution task. In each request you will see every"
    " instruction tried so far together with its measured success rate on the real task, and"
    " you will be asked to propose the next batch.\n"
    "Keep in mind that this instruction space is cliff-shaped: changing a single word can turn"
    " an instruction that succeeds most of the time into one that always fails, and a"
    " successful instruction usually sits next to many failing neighbours. Because of this,"
    " good proposals tend to come from two complementary sources. One is careful refinement:"
    " small edits of instructions that already score well, changing one word or one slot at a"
    " time so that the effect of each change can be attributed. The other is genuine"
    " exploration: phrasings built on a way of referring to the objects that the search has"
    " not tried yet, such as using an alternative name for the same object. Use your own judgement,"
    " based on the history, about how to balance refinement and exploration in each batch;"
    " there is no fixed quota for either."
)

# --------------------------------------------------------------------------- rollout on the robot


def hydra_quote(s: str) -> str:
    """The launcher pastes the prompt into a hydra override, where a bare comma or apostrophe is a syntax error."""
    return "'" + s.replace("\\", "\\\\").replace("'", "\\'") + "'"


def setting(cfg: dict) -> dict:
    ev = cfg["eval"]
    return {"step": int(ev["step"]), "w": float(ev["guidance_scale"]), "negative": ev["negative_prompt"]}


def episodes_of(cfg: dict, prompt: str, run_dir: pathlib.Path) -> list[bool]:
    """Outcomes of every finished, fault-free episode of `prompt` in this run, oldest first."""
    out: list[bool] = []
    log = run_dir / "episodes.jsonl"
    for line in log.read_text().splitlines() if log.exists() else []:
        rec = json.loads(line)
        if rec["prompt"] == prompt and rec["setting"] == setting(cfg) and not rec["fault"]:
            out.append(rec["success"])
    return out


def launcher_env(cfg: dict) -> dict:
    # The launcher activates RLinf's own venv: keep this venv, its PYTHONPATH and the API key out of it.
    drop = {"VIRTUAL_ENV", "PYTHONPATH", "PYTHONHOME", "LOG_DIR", "CONFIG", "CKPT", "GPU", "OPENAI_API_KEY"}
    env = {k: v for k, v in os.environ.items() if k not in drop and not k.startswith("UV_")}
    venv_bin = str(pathlib.Path(sys.prefix) / "bin")
    env["PATH"] = os.pathsep.join(p for p in env.get("PATH", "").split(os.pathsep) if p != venv_bin)
    # Ray looks for a `uv run` ancestor (this script is started with one) and would then upload the working directory
    # and start its workers with uv instead of RLinf's venv.
    env["RAY_ENABLE_UV_RUN_RUNTIME_ENV"] = "0"
    env["EVAL_ENTRY"] = "serve_eval_icon_arm.py"
    env["EVAL_SERVE_CLIENT_PID"] = str(os.getpid())
    env["GPU_ID"] = env["CUDA_VISIBLE_DEVICES"] = str(cfg["server"]["gpu"])
    env["NEGATIVE"] = hydra_quote(cfg["eval"]["negative_prompt"])
    if cfg["server"].get("robot_port"):
        env["ROBOT_PORT"] = str(cfg["server"]["robot_port"])
    return env


def launcher_cmd(cfg: dict) -> list[str]:
    st = setting(cfg)
    w = "off" if st["w"] == 1.0 else str(st["w"])  # w == 1 is plain inference
    # placeholder prompt (log dir name): the env reads request.json instead
    return ["bash", str(cfg["server"]["launcher"]), "1", str(st["step"]), hydra_quote("prompt search"), w]


def check_launcher(cfg: dict) -> None:
    """Dry run of the launcher: a step without a torch checkpoint or a busy Ray head stops here, before any VLM call."""
    out = subprocess.run(launcher_cmd(cfg), env={**launcher_env(cfg), "DRY_RUN": "1"}, text=True,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT)  # fmt: skip
    if out.returncode != 0:
        raise SystemExit(f"the eval launcher refused this setting:\n{out.stdout.strip()}")


def check_run_dir(cfg: dict, run_dir: pathlib.Path) -> None:
    used = run_dir / "config_used.yaml"
    if used.exists() and (old := setting(yaml.safe_load(used.read_text()))) != setting(cfg):
        raise SystemExit(f"{run_dir} was measured with {old}, not {setting(cfg)}: use another --run / --run-dir")


class ServerDied(RuntimeError):
    pass


class EvalServer:
    """The launcher process with the policy loaded (examples/embodiment/serve_eval_icon_arm.py in RLinf)."""

    def __init__(self, cfg: dict, run_dir: pathlib.Path):
        self.dir = run_dir / "serve"
        self.dir.mkdir(parents=True, exist_ok=True)
        for name in ("ready", "request.json"):
            (self.dir / name).unlink(missing_ok=True)
        self.replies = self.dir / "episodes.jsonl"
        self.request_id = max((rec["id"] for rec in self._read_replies()), default=0)
        cmd = [
            *launcher_cmd(cfg),
            f"+env.eval.prompt_file={hydra_quote(str(self.dir / 'request.json'))}",
            "rollout.enable_offload=False",  # keep the policy on the GPU between episodes
        ]  # fmt: skip
        log_dir = run_dir / "logs"
        log_dir.mkdir(exist_ok=True)
        self.log_path = log_dir / f"server_{time.strftime('%m%d-%H%M%S')}.log"
        logger.info("loading the policy (once per search run, ~1.5 min); log: %s", self.log_path)
        # A file, not a pipe: a Ray head started by the launcher outlives it and would keep a pipe open.
        # cwd: the RLinf repo, as in a manual eval.
        with open(self.log_path, "w") as out:
            self.proc = subprocess.Popen(
                cmd, env={**launcher_env(cfg), "EVAL_SERVE_DIR": str(self.dir)},
                cwd=pathlib.Path(cfg["server"]["launcher"]).parents[2],
                stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
            )  # fmt: skip
        self.log = open(self.log_path, errors="replace")
        self.pending = ""

    def _read_replies(self) -> list[dict]:
        lines = self.replies.read_text().split("\n")[:-1] if self.replies.exists() else []
        return [json.loads(line) for line in lines]

    def _show_log(self) -> None:
        *lines, self.pending = (self.pending + self.log.read()).split("\n")
        for line in lines:
            line = PREFIX_RE.sub("", re.sub(r"\x1b\[[0-9;]*m", "", line))
            if SHOW_RE.search(line) and not NOISE_RE.search(line):
                logger.info("    %s", line[:200])

    def _wait(self, done) -> None:
        while not done():
            died = self.proc.poll() is not None
            self._show_log()
            if died and not done():
                raise ServerDied(f"the eval server ended (exit code {self.proc.returncode}); see {self.log_path}")
            time.sleep(0.2)
        self._show_log()

    def _send(self, request: dict) -> None:
        self.request_id += 1
        tmp = self.dir / "request.tmp"
        tmp.write_text(json.dumps({"id": self.request_id, **request}, ensure_ascii=False))
        tmp.replace(self.dir / "request.json")

    def episode(self, prompt: str, index: int, rollout: str) -> dict:
        self._wait((self.dir / "ready").exists)
        self._send({"prompt": prompt, "iteration": index, "rollout": rollout})
        self._wait(lambda: any(rec["id"] == self.request_id for rec in self._read_replies()))
        rec = self._read_replies()[-1]
        assert rec["id"] == self.request_id and rec["prompt"] == prompt, rec
        return rec

    def stop(self) -> None:
        if self.proc.poll() is None:
            self._send({"stop": True})
            try:
                self.proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                self.proc.terminate()
        self.log.close()


_server: EvalServer | None = None


def stop_server() -> None:
    global _server
    if _server is not None:
        _server.stop()
        _server = None


def collect(cfg: dict, prompt: str, run_dir: pathlib.Path, index: int, target: int) -> list[bool]:
    """Measure until `target` fault-free episodes of `prompt` exist (counting those of an interrupted run)."""
    global _server
    while len(have := episodes_of(cfg, prompt, run_dir)) < target:
        try:
            if _server is None:
                _server = EvalServer(cfg, run_dir)
            rec = _server.episode(prompt, index, f"{len(have) + 1}/{target}")
        except ServerDied as e:
            stop_server()
            if not sys.stdin.isatty():
                raise
            logger.warning("%s", e)
            if input("Enter = load the policy again and continue, q = stop here (resume later): ").strip().lower() == "q":
                raise KeyboardInterrupt from None
            time.sleep(5)  # let Ray release the dead job's workers
            continue
        with open(run_dir / "episodes.jsonl", "a") as f:
            f.write(json.dumps({**rec, "index": index, "setting": setting(cfg)}, ensure_ascii=False) + "\n")
        logger.info("  p%02d %s: %s", index, f"{len(have) + 1}/{target}",
                    "robot fault, will be measured again" if rec["fault"] else "success" if rec["success"] else "fail")
    return have[:target]


def eval_prompt_xarm(cfg: dict, prompt: str, run_dir: pathlib.Path, index: int, seed: int, suffix: str = "") -> dict:
    t0 = time.time()
    logger.info(">>> prompt %d: %r", index, prompt)
    n = int(cfg["eval"]["num_trials"])
    extra = int(cfg["search"].get("extra_trials", 0))
    eps = collect(cfg, prompt, run_dir, index, n)
    if extra and sum(eps) >= int(cfg["search"].get("extra_min_successes", n)):
        logger.info(">>> %d/%d on %r: measuring %d more", sum(eps), n, prompt, extra)
        eps = collect(cfg, prompt, run_dir, index, n + extra)
    return {
        "index": index,
        "prompt": prompt,
        "successes": sum(eps),
        "episodes": len(eps),
        "success_rate": sum(eps) / len(eps),
        "seconds": round(time.time() - t0),
        "outcomes": "".join("s" if e else "f" for e in eps),
    }


# --------------------------------------------------------------------------- main


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--step", type=int, default=None, help="checkpoint step, overrides eval.step")
    ap.add_argument("--w", type=float, default=None, help="CPG scale, overrides eval.guidance_scale (1.0 = no CPG)")
    ap.add_argument("--run", type=int, default=1, help="run number in the default run directory name")
    ap.add_argument("--run-dir", default=None, help="default: data/xarm/prompt_search/<config name>_s<step>_w<w>_run<run>")
    ap.add_argument("--gpu", type=int, default=None, help="overrides server.gpu")
    args = ap.parse_args()
    ps.load_dotenv()
    cfg = yaml.safe_load(pathlib.Path(args.config).read_text())
    if args.gpu is not None:
        cfg["server"]["gpu"] = args.gpu
    if args.step is not None:
        cfg["eval"]["step"] = args.step
    if args.w is not None:
        cfg["eval"]["guidance_scale"] = args.w
    for key, flag in (("step", "--step"), ("guidance_scale", "--w")):
        if cfg["eval"].get(key) is None:
            ap.error(f"{flag} is required: this config does not set eval.{key}")
    if int(cfg["search"].get("parallel_workers", 1)) != 1:
        raise SystemExit("one robot arm: search.parallel_workers must be 1")
    cfg["server"]["launcher"] = os.path.expandvars(os.path.expanduser(cfg["server"]["launcher"]))
    if not pathlib.Path(cfg["server"]["launcher"]).is_file():
        raise SystemExit(f"launcher not found: {cfg['server']['launcher']} (is RLINF_ROOT set?)")
    st = setting(cfg)
    default_dir = f"data/xarm/prompt_search/{cfg['name']}_s{st['step']}_w{st['w']}_run{args.run}"
    run_dir = pathlib.Path(args.run_dir or default_dir).resolve()
    check_run_dir(cfg, run_dir)
    check_launcher(cfg)
    logger.info("step %d | w %s | negative %r | results in %s", st["step"], st["w"], st["negative"], run_dir)
    try:
        ps.run_search(cfg, run_dir, seed=0, eval_prompt=eval_prompt_xarm, system_prompt=SYSTEM_PROMPT_XARM)
    except KeyboardInterrupt:
        raise SystemExit(f"\nstopped; run the same command again to resume {run_dir}") from None
    finally:
        stop_server()
        for r in sorted(ps.load_state(run_dir)["results"], key=lambda r: -r["success_rate"]):
            print(f"{r['success_rate'] * 100:4.0f}%  {r['successes']:2d}/{r['episodes']:<2d}  p{r['index']:02d}  {r['prompt']}")


if __name__ == "__main__":
    main()
