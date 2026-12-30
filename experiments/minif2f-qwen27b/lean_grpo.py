"""GRPO pieces for Lean whole-proof RL on Qwen 3.8 27B (serverless training).

Used by 02_grpo_train.ipynb. The prompt, answer extraction and judge are exactly the
ones the baseline used (run_eval.PROMPT, lean_env.extract_code, LeanPool.check), so
in-loop numbers and the before/after eval measure the same task.

- Prompt: Qwen's own HF chat template at reasoning effort low. The cookbook `qwen3_8`
  renderer always adds the default xhigh system line, so `LowEffortQwen38Renderer` builds
  the prompt from the HF template and borrows the cookbook renderer only for stop tokens
  and parsing.
- Reward: 1.0 if the judge passes the proof, else 0.0 (wrong proof, changed statement,
  sorry, forbidden axiom, truncated, no code block). Binary reward means the mean reward is
  the pass rate. An optional length penalty on passes is off by default.
- One E2B LeanPool, shared by every rollout and in-loop eval, checks proofs in threads
  so the event loop stays free.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import lean_env
import run_eval

BASE_MODEL = run_eval.BASE_MODEL
TOKENIZER = run_eval.TOKENIZER_MODEL
EFFORT = "low"


def to_rl_row(row: dict) -> dict:
    """Dataset row -> recipe row: a one-message chat plus the fields the judge needs."""
    msg = run_eval.PROMPT.format(informal=row["informal statement"], header=row["header"],
                                 formal_statement=row["formal_statement"])
    return {"messages": [{"role": "user", "content": msg}], "id": row.get("id", row["name"]),
            "name": row["name"], "split": row["split"],
            "header": row["header"], "formal_statement": row["formal_statement"],
            "difficulty": row.get("difficulty"), "source": row.get("source")}


def load_train_pool(path: Path) -> list[dict]:
    return [json.loads(l) for l in open(path)]


def assert_disjoint(train: Sequence[Mapping], held: Sequence[Mapping]):
    """No train statement may equal a valid/test statement (normalized text)."""
    core = lambda r: lean_env.statement_core(r["formal_statement"]).split(":", 1)[-1]  # noqa: E731
    overlap = {core(r) for r in train} & {core(r) for r in held}
    assert not overlap, f"{len(overlap)} train statements also appear in held-out data"


class LowEffortQwen38Renderer:
    """HF-template prompt at `reasoning_effort=low`; parsing and stops from the cookbook renderer."""

    def __init__(self, tokenizer, base_renderer, effort: str = EFFORT):
        self.tokenizer, self.base, self.effort = tokenizer, base_renderer, effort

    def build_generation_prompt(self, messages, **_):
        from fireworks.training.sdk import types

        text = self.tokenizer.apply_chat_template(list(messages), tokenize=False, add_generation_prompt=True,
                                                  reasoning_effort=self.effort)
        return types.ModelInput.from_ints(self.tokenizer.encode(text, add_special_tokens=False))

    def get_stop_sequences(self):
        return self.base.get_stop_sequences()

    def parse_response(self, tokens, **kw):
        return self.base.parse_response(tokens, **kw)

    def __getattr__(self, name):
        return getattr(self.base, name)


def check_renderer_parity(tokenizer, renderer, row: dict):
    """The training prompt must equal the baseline prompt token-for-token."""
    a = list(renderer.build_generation_prompt(to_rl_row(row)["messages"]).to_ints())
    b = run_eval.build_prompt_ids(tokenizer, row, EFFORT)
    assert a == b, "training prompt != baseline prompt"
    return len(a)


def make_rollout_fn_factory(pool: lean_env.LeanPool, log_path: Path, *,
                            length_penalty_max: float = 0.0, max_tokens: int = 16384,
                            http_timeout_s: float = 3 * 3600):
    """-> rollout_fn_factory(setup) for async_rl_loop_serverless.main."""
    from training.renderer import get_renderer, get_text_content
    from training.utils.data import prepare_sampling_messages
    from training.utils.rl.rollout import single_turn_renderer_rollout

    lock = threading.Lock()

    def judge(row: dict, text: str, clean: bool) -> float:
        t0 = time.time()
        code = lean_env.extract_code(text) if clean else None
        res = pool.check(row, code) if clean else {"passed": False, "reason": "truncated", "lean_s": 0.0}
        passed = bool(res["passed"])
        reward = 1.0 if passed else 0.0
        if passed and length_penalty_max:
            reward -= length_penalty_max * min(1.0, len(text) / (max_tokens * 3.5))  # ~3.5 chars/token
        with lock, open(log_path, "a") as f:
            f.write(json.dumps({"t": time.time(), "id": row.get("id"), "name": row["name"], "split": row["split"],
                                "difficulty": row.get("difficulty"), "passed": passed,
                                "infra_fail": res["passed"] is None, "reason": res["reason"],
                                "chars": len(text), "lean_s": res.get("lean_s"),
                                "judge_s": round(time.time() - t0, 1), "reward": reward}) + "\n")
        return reward

    def factory(setup):
        renderer = LowEffortQwen38Renderer(setup.tokenizer, get_renderer("qwen3_8", setup.tokenizer))
        sampler = setup.sampler  # borrowed from the recipe; do not close
        # The recipe passes a ServerlessSampler wrapper; a raw FiretitanSamplingClient (smoke test) keeps
        # the method on .deployment_sampler.
        sample_fn = getattr(sampler, "sample_with_prompt_tokens", None) or \
            sampler.deployment_sampler.sample_with_prompt_tokens
        # The SDK's default HTTP timeout is 600 s; a 128k-token sample streams for ~30-40 min.
        # http_timeout is popped by DeploymentSampler.async_completions_stream, not sent to the server.
        sample_kwargs = dict(setup.sample_kwargs or {}) | {"http_timeout": http_timeout_s}

        async def grade(row, message, parse_success: bool):
            return await asyncio.to_thread(judge, row, get_text_content(message), bool(parse_success))

        async def rollout_fn(row):
            return await single_turn_renderer_rollout(
                row, renderer=renderer, sample_with_prompt_tokens=sample_fn,
                message_builder=lambda r: prepare_sampling_messages(r["messages"]),
                reward_fn=grade, sample_kwargs=sample_kwargs, tokenizer=setup.tokenizer)

        return rollout_fn

    return factory


def eval_metrics(rows, runs) -> dict[str, float]:
    """Held-out pass rate; dropped samples count as failures."""
    expected = sum(len(r) for r in runs)
    rewards = [run.segments[0].reward for row_runs in runs for run in row_runs if run is not None]
    return {"eval/pass_rate": sum(r > 0.5 for r in rewards) / expected if expected else 0.0,
            "eval/samples": len(rewards), "eval/return_ratio": len(rewards) / expected if expected else 0.0}


def estimate_cost(steps: int, groups: int, draws: int, eval_points: int, eval_samples: int,
                  prompt_tokens: int, mean_completion: float, cap: int) -> dict[str, float]:
    """USD; rates from the serverless pricing table (2026-12-28): Qwen 3.8 27B prefill $1.86,
    cached prefill $0.372, sample $5.595, train $4.103 per 1M tokens."""
    n_train = steps * groups * draws
    n_eval = eval_points * eval_samples
    out = {}
    for label, comp in [("expected", mean_completion), ("worst_case", cap)]:
        sample = (n_train + n_eval) * comp * 5.595 / 1e6
        prefill = (n_train + n_eval) * prompt_tokens * 0.372 / 1e6  # group prompts share a cached prefix
        train = n_train * (prompt_tokens + comp) * 4.103 / 1e6
        out[label] = {"sampling": sample + prefill, "training": train, "total": sample + prefill + train}
    out["n_train_rollouts"], out["n_eval_rollouts"] = n_train, n_eval
    return out


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in open(p)] if Path(p).exists() else []


def latest_checkpoint(log_path: Path) -> str | None:
    """Last committed training-state path in the recipe's dataloader manifest, or None."""
    from training.utils.checkpoint_manifest import DATALOADER_BASE_NAME, read_manifest

    manifest = Path(log_path) / DATALOADER_BASE_NAME
    if not manifest.exists():
        return None
    states, _ = read_manifest(str(manifest))
    return list(states)[-1] if states else None


def promote_checkpoint(run_dir: Path, output_model_id: str, step: int | None = None) -> dict[str, Any]:
    """Promote a sampler snapshot to a durable model (idempotent; same logic as Q-Less).

    step=None promotes the final snapshot (needs result.json); an int promotes that step's
    snapshot. Do this soon after training: session checkpoints are not kept after the
    session expires. Writes promoted.json or promoted_step{N}.json in run_dir.
    """
    import os

    from fireworks.training.sdk import FireworksClient

    run_dir = Path(run_dir)
    receipt_path = run_dir / ("promoted.json" if step is None else f"promoted_step{step}.json")
    if receipt_path.exists():
        return json.loads(receipt_path.read_text())
    if step is None:
        result = json.loads((run_dir / "result.json").read_text())
        session = result["training_session"]
        snap = result["final_sampler_snapshot"].rsplit("/", 1)[-1]
        wanted = lambda name: name.endswith(snap)  # noqa: E731
    else:
        events = load_jsonl(run_dir / "progress.jsonl")
        session = [e["session"] for e in events if e.get("event") == "session_started"][-1]
        snap = f"-step-{step}-"
        wanted = lambda name: snap in name  # noqa: E731
    fw = FireworksClient(api_key=os.environ["FIREWORKS_API_KEY"])
    cks = fw.list_training_session_checkpoints(session)
    matches = [c for c in cks if c.get("promotable")
               and wanted((c.get("checkpointName") or c.get("name") or "").rsplit("/", 1)[-1])]
    if len(matches) != 1:
        raise RuntimeError(f"expected 1 promotable snapshot matching {snap!r} in {session}, found {len(matches)}")
    model = fw.promote_session_checkpoint(name=matches[0]["name"], output_model_id=output_model_id,
                                          base_model=BASE_MODEL)
    receipt = {"model": model.get("name") or f"accounts/{session.split('/')[1]}/models/{output_model_id}",
               "checkpoint": matches[0]["name"], "session": session, "step": step}
    receipt_path.write_text(json.dumps(receipt, indent=1))
    return receipt


def use_fixed_sampler_concurrency(n: int) -> None:
    """Make every FiretitanServiceClient.create_sampling_client call use a fixed in-flight limit.

    The default AdaptiveConcurrencyController starts at 8 and only re-evaluates every 32 completions;
    with 10-100k-token samples it sat near 8 in flight (a first attempt had not finished step 1 after 75 min).
    The serverless recipe creates one sampler per snapshot without a controller, so patch the factory.
    """
    from fireworks.training.sdk import FiretitanServiceClient
    from fireworks.training.sdk.concurrency import FixedConcurrencyController

    orig = getattr(FiretitanServiceClient.create_sampling_client, "_lean_orig",
                   FiretitanServiceClient.create_sampling_client)

    def patched(self, *args, **kwargs):
        if not kwargs.get("backend_managed_concurrency"):
            kwargs.setdefault("concurrency_controller", FixedConcurrencyController(n))
        return orig(self, *args, **kwargs)

    patched._lean_orig = orig
    FiretitanServiceClient.create_sampling_client = patched
