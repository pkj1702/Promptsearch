"""Search for the instruction wording that makes a fine-tuned policy do a new task.

  1. Axes: one VLM call proposes search.num_axes axes of prompt variation for this base / negative instruction pair.
  2. Design: one VLM call writes 2 prompts per axis, each changing that axis only (one factor at a time).
  3. Exploit: rounds of search.exploit_batch prompts. Every call sees all prompts measured so far with their success rates.

The base prompt is measured first. The run ends after search.max_prompts prompts, or at the first prompt that reaches
search.threshold when search.stop_on_hit is true. state.json is written after every measurement, so running the same
command again resumes an interrupted search.

examples/xarm/prompt_search_xarm.py runs the same search on a real robot.

Usage (from the repository root, policy server running):
  uv run python examples/libero/prompt_search/prompt_search.py \
      --config examples/libero/prompt_search/configs/t6_right_plate_pi05.yaml \
      --run-dir data/libero/prompt_search/t6_right_plate_pi05_run1
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
import concurrent.futures
import json
import logging
import os
import pathlib
import re
import time

import requests
import rollout
import yaml

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
WORD_CAP = 12

logger = logging.getLogger("prompt_search")


# --------------------------------------------------------------------------- VLM call


def load_dotenv() -> None:
    env_file = REPO_ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip("'\""))


def vlm_json(cfg: dict, messages: list[dict], run_dir: pathlib.Path, tag: str) -> dict:
    vlm = cfg["vlm"]
    key_name = vlm.get("api_key_env", "OPENAI_API_KEY")
    api_key = os.environ.get(key_name)
    if not api_key:
        raise RuntimeError(f"{key_name} not set (put it in .env at the repository root)")
    payload = {
        "model": vlm["model"],
        "messages": messages,
        "response_format": {"type": "json_object"},
    }
    if vlm.get("max_completion_tokens"):
        payload["max_completion_tokens"] = vlm["max_completion_tokens"]
    vlm_dir = run_dir / "vlm"
    vlm_dir.mkdir(parents=True, exist_ok=True)
    last_err: Exception | None = None
    for attempt in range(3):
        try:
            resp = requests.post(
                f"{vlm.get('api_base', 'https://api.openai.com/v1')}/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json=payload,
                timeout=300,
            )
            resp.raise_for_status()
            data = resp.json()
            (vlm_dir / f"{tag}.json").write_text(json.dumps(data, indent=2))
            return json.loads(data["choices"][0]["message"]["content"])
        except Exception as e:  # noqa: BLE001
            last_err = e
            logger.warning("VLM call %s attempt %d failed: %s", tag, attempt + 1, e)
            time.sleep(10)
    raise RuntimeError(f"VLM call {tag} failed 3 times: {last_err}")


# --------------------------------------------------------------------------- prompt filters


def norm(p: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", p.lower()).strip()


def canon_case(p: str, base: str) -> str:
    """Match the base instruction's case style: a capital letter alone can change the success rate."""
    return p.lower() if base == base.lower() else p


def negative_only_words(base: str, negative: str) -> set[str]:
    return set(norm(negative).split()) - set(norm(base).split())


def family_saturated(p: str, evaluated: list[str], jaccard: float = 0.8, cap: int = 3) -> bool:
    """True when at least `cap` measured prompts are near-duplicates of `p` (token Jaccard >= `jaccard`).
    Blocks endless one-adjective swaps within one sentence pattern."""
    cand = set(norm(p).split())
    close_n = 0
    for q in evaluated:
        toks = set(norm(q).split())
        union = cand | toks
        if union and len(cand & toks) / len(union) >= jaccard:
            close_n += 1
    return close_n >= cap


def prompt_ok(p: str, base: str, negative: str, seen: set[str], evaluated: list[str] | None = None) -> bool:
    if not p or norm(p) in seen:
        return False
    if len(p.split()) > WORD_CAP:
        return False
    if set(norm(p).split()) & negative_only_words(base, negative):
        return False  # never mention the negative target
    if re.search(r"\bnot\b|n't\b|\bnever\b|\bavoid\b|\bdon.t\b", p.lower()):
        return False  # no negations
    return not (evaluated and family_saturated(p, evaluated))


# --------------------------------------------------------------------------- VLM messages


# System prompt of the exploit rounds. The axis and design requests have no system prompt.
SYSTEM_PROMPT = (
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
    " exploration: phrasings built on a verb frame or clause structure that the search has"
    " not tried yet, rather than new adjectives inside an old frame. Use your own judgement,"
    " based on the history, about how to balance refinement and exploration in each batch;"
    " there is no fixed quota for either."
)


def task_block(cfg: dict) -> str:
    ev = cfg["eval"]
    return (
        f"Base instruction (out-of-distribution task): \"{ev['base_prompt']}\"\n"
        f"Negative-guidance instruction (the trained, in-distribution task): "
        f"\"{ev['negative_prompt']}\"\n"
        "The robot policy was fine-tuned on the negative instruction's task and is being\n"
        "steered to the base instruction's task via classifier-free guidance (positive minus\n"
        "negative). A prompt works when it is lexically close to the trained skeleton but\n"
        "semantically far from the negative instruction along the words that differ.\n"
        f"Hard rules: at most {WORD_CAP} words; never use any word that appears only in the\n"
        "negative instruction; no negations (not / don't / avoid); output English prompts;\n"
        "match the base instruction's letter case exactly (it is all lowercase — never\n"
        "capitalize the first word or any other word)."
    )


def axes_block(axes: list[dict]) -> str:
    return f"\n\n{len(axes)} axes of prompt variation (proposed by you in an earlier step):\n" + "\n".join(
        f"- {ax['id']}: {ax['desc']}" for ax in axes
    )


def axes_messages(cfg: dict, k: int) -> list[dict]:
    user = (
        task_block(cfg)
        + f"\n\nBefore any prompt is evaluated, lay out the SEARCH SPACE: propose exactly {k}"
        " axes of prompt variation. Each axis is one independent structural factor of the"
        " instruction wording that plausibly changes what the policy does.\n"
        "Rules:\n"
        "- axes must be independently variable: changing one must not force changing another;\n"
        "- no axis of pure punctuation or capitalization;\n"
        "- each desc explains the axis and names 2-4 concrete sub-strategies, with short"
        " illustrative examples;\n"
        "- order the axes from expected-most-important to least;\n"
        "- id is a short snake_case identifier, unique across axes.\n"
        'Answer as JSON: {"axes": [{"id": "...", "desc": "..."}, ...]}'
    )
    return [{"role": "user", "content": user}]


def design_messages(cfg: dict, axes: list[dict]) -> list[dict]:
    answer = [f'"{axes[0]["id"]}": ["p1", "p2"]'] + [f'"{ax["id"]}": [...]' for ax in axes[1:]]
    user = (
        task_block(cfg)
        + axes_block(axes)
        + "\n\nFor EACH axis produce exactly 2 candidate prompts. Each candidate must be a"
        " complete instruction that differs from the base instruction along THAT SINGLE AXIS"
        " ONLY (one-factor-at-a-time), keeping every other aspect of the base wording."
        " Make the 2 levels of an axis meaningfully different from each other (e.g. one"
        " moderate, one extreme).\n"
        "Answer as JSON: {" + ", ".join(answer) + "}"
    )
    return [{"role": "user", "content": user}]


def exploit_messages(
    cfg: dict, results: list[dict], n: int, axes: list[dict], *, stagnant: bool, system_prompt: str = SYSTEM_PROMPT
) -> list[dict]:
    hist = "\n".join(
        f"{r['success_rate']*100:4.0f}%  ({r['successes']}/{r['episodes']})  \"{r['prompt']}\""
        for r in sorted(results, key=lambda r: -r["success_rate"])
    )
    user = (
        task_block(cfg)
        + axes_block(axes)
        + "\n\nEvery prompt scored so far (success rate on the real robot task):\n"
        + hist
        + f"\n\nPropose exactly {n} NEW prompts (none repeated from the list above), ranked"
        " most-promising first. Strategy: identify which axis levels scored highest, push"
        " the winning axis further in the same direction (more extreme synonym or"
        " intensifier), and combine the best level of the top axis with the best level of"
        " the second axis. Keep losers out: any wording pattern that scored 0% must be"
        " dropped entirely.\n"
        "Diversity rules (mandatory): at most 2 of your prompts may share one sentence"
        " pattern (differing only by a single swapped word); at least 1 prompt must try an"
        " axis sub-strategy that no scored prompt has used yet."
        + (
            "\nSTAGNATION: the last round kept one wording family without beating the best"
            " score. Abandon that dominant sentence pattern entirely this round — every"
            " prompt must come from a different axis or a different sub-strategy."
            if stagnant
            else ""
        )
        + '\nAnswer as JSON: {"prompts": ["p1", "p2", ...]}'
    )
    return [{"role": "system", "content": system_prompt}, {"role": "user", "content": user}]


def validate_axes(obj: dict, k: int) -> list[dict]:
    raw = obj.get("axes")
    if not isinstance(raw, list):
        raise ValueError(f"Expected an 'axes' list, got: {obj!r}")
    axes: list[dict] = []
    for ax in raw:
        if not isinstance(ax, dict):
            continue
        ax_id, desc = ax.get("id"), ax.get("desc") or ax.get("description")
        if not isinstance(ax_id, str) or not isinstance(desc, str) or not desc.strip():
            continue
        ax_id = re.sub(r"[^a-z0-9]+", "_", ax_id.strip().lower()).strip("_")
        if ax_id and ax_id not in {a["id"] for a in axes}:
            axes.append({"id": ax_id, "desc": desc.strip()})
    if len(axes) < 2:
        raise ValueError(f"VLM proposed fewer than 2 usable axes: {raw!r}")
    return axes[:k]


# --------------------------------------------------------------------------- search


def load_state(run_dir: pathlib.Path) -> dict:
    f = run_dir / "state.json"
    return json.loads(f.read_text()) if f.exists() else {"results": [], "design_prompts": None}


def save_state(run_dir: pathlib.Path, state: dict) -> None:
    (run_dir / "state.json").write_text(json.dumps(state, indent=2, ensure_ascii=False))


def run_search(
    cfg: dict,
    run_dir: pathlib.Path,
    seed: int,
    *,
    eval_prompt: Callable[..., dict] = rollout.eval_prompt,
    system_prompt: str = SYSTEM_PROMPT,
) -> None:
    """eval_prompt(cfg, prompt, run_dir, index, seed, suffix="") measures one prompt."""
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config_used.yaml").write_text(yaml.safe_dump(cfg))
    search = cfg["search"]
    threshold = search.get("threshold", 0.70)
    max_prompts = search.get("max_prompts", 20)
    exploit_batch = search.get("exploit_batch", 4)
    stop_on_hit = bool(search.get("stop_on_hit", True))
    # The prompts of one group (design, one exploit round) are independent: roll out this many at once.
    parallel_workers = max(1, int(search.get("parallel_workers", 1)))
    base = cfg["eval"]["base_prompt"]
    negative = cfg["eval"]["negative_prompt"]

    state = load_state(run_dir)
    results: list[dict] = state["results"]
    seen = {norm(r["prompt"]) for r in results}

    axes = state.get("axes")
    if not axes:
        k = search.get("num_axes", 4)
        axes = validate_axes(vlm_json(cfg, axes_messages(cfg, k), run_dir, "axes"), k)
        state["axes"] = axes
        save_state(run_dir, state)
        for ax in axes:
            logger.info("axis %s: %s", ax["id"], ax["desc"])

    def hit() -> dict | None:
        return next((r for r in results if r["success_rate"] >= threshold), None)

    def prompt_count() -> int:
        """Prompts proposed so far. Measuring a prompt again uses no budget."""
        return sum(1 for r in results if not r.get("revisit"))

    def finished() -> bool:
        return (stop_on_hit and hit() is not None) or prompt_count() >= max_prompts

    def measure(prompt: str, index: int) -> dict:
        """Roll out one prompt; a result just below the threshold is measured a second time and pooled."""
        logger.info("[%d/%d] evaluating: %r", index, max_prompts, prompt)
        r = eval_prompt(cfg, prompt, run_dir, index, seed)
        if threshold - search.get("remeasure_margin", 0.15) <= r["success_rate"] < threshold:
            logger.info("[%d/%d] %.0f%% is near the threshold, measuring again", index, max_prompts, r["success_rate"] * 100)
            r2 = eval_prompt(cfg, prompt, run_dir, index, seed + 1000, suffix="b")
            s, e = r["successes"] + r2["successes"], r["episodes"] + r2["episodes"]
            r = {
                **r,
                "successes": s,
                "episodes": e,
                "success_rate": s / e,
                "seconds": r["seconds"] + r2["seconds"],
                "remeasured": True,
                "first_rate": r["success_rate"],
            }
        return r

    def record(r: dict) -> None:
        results.append(r)
        seen.add(norm(r["prompt"]))
        save_state(run_dir, state)
        logger.info(
            "[%d/%d] %4.0f%% (%d/%d)  %r",
            r["index"], max_prompts, r["success_rate"] * 100, r["successes"], r["episodes"], r["prompt"],
        )  # fmt: skip

    def evaluate_many(prompts: list[str]) -> None:
        """Measure a group of prompts. Indices and results keep the order of the list."""
        prompts = [p for p in prompts if norm(p) not in seen]
        if parallel_workers == 1 or len(prompts) <= 1:
            for p in prompts:
                record(measure(p, prompt_count() + 1))
                if finished():
                    return
            return
        first = prompt_count() + 1
        with concurrent.futures.ThreadPoolExecutor(max_workers=parallel_workers) as ex:
            futures = [ex.submit(measure, p, first + i) for i, p in enumerate(prompts)]
            measured = [f.result() for f in futures]
        for r in measured:
            record(r)

    # 1. base prompt
    if not results:
        evaluate_many([base])

    # 2. design: 2 prompts per axis
    if not finished():
        if state["design_prompts"] is None:
            obj = vlm_json(cfg, design_messages(cfg, axes), run_dir, "design")
            design: list[str] = []
            for ax in axes:
                prompts = obj.get(ax["id"]) or []
                for p in ([prompts] if isinstance(prompts, str) else prompts)[:2]:
                    if not isinstance(p, str):
                        continue
                    p = canon_case(p, base)
                    if prompt_ok(p, base, negative, seen | {norm(q) for q in design}):
                        design.append(p)
            state["design_prompts"] = design
            save_state(run_dir, state)
        evaluate_many(state["design_prompts"])

    # 3. exploit rounds
    rnd = 0
    while not finished():
        # Measure the best prompt again while its pooled rate stays just below the threshold.
        latest = {norm(r["prompt"]): r for r in results}  # the last entry of a prompt holds its pooled counts
        best = max(latest.values(), key=lambda r: r["success_rate"])
        revisits = sum(1 for r in results if r.get("revisit") and norm(r["prompt"]) == norm(best["prompt"]))
        if (
            threshold - search.get("revisit_margin", 0.15) <= best["success_rate"] < threshold
            and revisits < search.get("max_revisits", 6)
        ):
            k = revisits + 1
            r = eval_prompt(cfg, best["prompt"], run_dir, best["index"], seed + 100 * k, suffix=f"r{k}")
            s, e = best["successes"] + r["successes"], best["episodes"] + r["episodes"]
            results.append(
                {
                    "index": best["index"],
                    "prompt": best["prompt"],
                    "successes": s,
                    "episodes": e,
                    "success_rate": s / e,
                    "seconds": r["seconds"],
                    "revisit": True,
                }
            )
            save_state(run_dir, state)
            logger.info("[p%02d again, %d] pooled %.1f%% (%d/%d)  %r", best["index"], k, s / e * 100, s, e, best["prompt"])
            continue

        rnd += 1
        n = min(exploit_batch, max_prompts - prompt_count())
        best_index = max(results, key=lambda r: r["success_rate"])["index"]
        stagnant = rnd > 1 and best_index <= len(results) - exploit_batch
        evaluated = [r["prompt"] for r in results]
        fresh: list[str] = []
        for attempt in range(2):  # ask once more when no proposal passes the filters
            messages = exploit_messages(cfg, results, n, axes, stagnant=stagnant, system_prompt=system_prompt)
            obj = vlm_json(cfg, messages, run_dir, f"exploit_{rnd}" + ("_retry" if attempt else ""))
            proposals = [canon_case(p, base) for p in (obj.get("prompts") or []) if isinstance(p, str)]
            fresh = [p for p in proposals if prompt_ok(p, base, negative, seen, evaluated)][:n]
            if fresh:
                break
            logger.warning("exploit round %d produced no usable prompts (attempt %d)", rnd, attempt + 1)
        if not fresh:
            break
        evaluate_many(fresh)

    best = max(results, key=lambda r: r["success_rate"])
    h = hit()
    state["summary"] = {
        "found": h is not None,
        "found_index": h["index"] if h else None,
        "found_prompt": h["prompt"] if h else None,
        "n_evaluated": len(results),
        "n_prompts": prompt_count(),
        "best_prompt": best["prompt"],
        "best_rate": best["success_rate"],
        "threshold": threshold,
        "seed": seed,
        "axes": [ax["id"] for ax in axes],
    }
    save_state(run_dir, state)
    logger.info("SUMMARY %s", json.dumps(state["summary"], ensure_ascii=False))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    load_dotenv()
    cfg = yaml.safe_load(pathlib.Path(args.config).read_text())
    run_search(cfg, pathlib.Path(args.run_dir), args.seed)


if __name__ == "__main__":
    main()
