"""Helpers for the SWE-bench compaction side-by-side (compaction_swe.ipynb).

One Harbor job per arm. An arm is (summarizer model, compaction prompt); the coding
agent, tools, tasks and compaction trigger are identical across arms, so differences
come from compaction alone.

Everything a trial produces is kept: Harbor's result.json and verifier report, the
agent's calls.jsonl / compactions.jsonl / tools.jsonl / snapshot_*.json, and the
final transcript. collect() flattens it into two parquet tables and never deletes
raw files.
"""

from __future__ import annotations

import json
import math
import os
import random
import shutil
import statistics
import subprocess
import time
import tomllib
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATASET = "swebench-verified@1.0"

# USD per 1M tokens: (uncached input, cached input, output), standard serverless.
# Source: https://docs.fireworks.ai/serverless/pricing (checked 2026-11-28).
PRICES = {
    "glm-5p3-flash": (0.15, 0.03, 0.50),
    "muse-spark-open": (1.25, 0.15, 4.25),
    "deepseek-v4p1-flash": (0.30, 0.006, 1.20),
    "deepseek-v4p1-flash-1017": (0.30, 0.006, 1.20),
    "deepseek-v4p1-flash-1017-ultrafast": (1.20, 0.024, 4.80),  # Ultra-fast router, 4x standard
    "kimi-k3p1-pro": (2.00, 0.20, 10.00),
}
E2B_USD_PER_HOUR = 1 * 0.0504 + 4 * 0.0162  # task.toml asks for 1 vCPU, 4 GB

# Failures that say nothing about compaction or the model's coding: rerun these.
INFRA_ERRORS = (
    "CancelledError", "APIError", "APIConnectionError", "ServiceUnavailableError",
    "InternalServerError", "RateLimitError", "Timeout", "RewardFileNotFoundError",
    "RewardFileEmptyError", "VerifierTimeoutError", "EnvironmentStartTimeoutError",
    "SandboxException", "TimeoutException", "RateLimitException", "NotFoundException",
    "BuildException", "TemplateException", "ConnectError", "RemoteProtocolError", "ReadTimeout",
)
# NonZeroAgentExitCodeError is deliberately NOT here. Most agent crashes are a summarizer
# returning an empty summary after spending its whole token budget on reasoning: that is a real
# outcome of the arm and must count, not be rerun until it happens to pass. Serving blips
# (404 / 5xx) are retried inside the agent instead (agent.RetryingModel).


def short(model: str) -> str:
    return model.rstrip("/").split("/")[-1]


# ---------------------------------------------------------------------------
# Tasks
# ---------------------------------------------------------------------------

def download_tasks(dest: Path) -> Path:
    """The 500 SWE-bench Verified task folders (task.toml, instruction, tests). Downloaded once."""
    root = dest / "swebench-verified"
    if root.exists() and len(list(root.iterdir())) >= 500:
        return root
    subprocess.run(["harbor", "datasets", "download", DATASET, "-o", str(dest)], check=True)
    return root


def select_instances(tasks_root: Path, path: Path, *, n: int, buckets: tuple[str, ...], seed: int = 3) -> list[str]:
    """Pick n instances from the given difficulty buckets, spread across repos. Saved once."""
    if path.exists():
        return json.loads(path.read_text())["instances"]
    by_repo: dict[str, list[str]] = {}
    for d in sorted(tasks_root.iterdir()):
        meta = tomllib.loads((d / "task.toml").read_text()).get("metadata", {})
        if meta.get("difficulty") in buckets:
            by_repo.setdefault(d.name.split("__")[0], []).append(d.name)
    rng = random.Random(seed)
    for ids in by_repo.values():
        rng.shuffle(ids)
    picked: list[str] = []
    # round-robin across repos so django does not take all 30 slots
    while len(picked) < n and any(by_repo.values()):
        for repo in sorted(by_repo):
            if by_repo[repo] and len(picked) < n:
                picked.append(by_repo[repo].pop())
    if len(picked) < n:
        raise RuntimeError(f"only {len(picked)} instances in buckets {buckets}")
    difficulty = {i: tomllib.loads((tasks_root / i / "task.toml").read_text())["metadata"]["difficulty"] for i in picked}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"seed": seed, "buckets": list(buckets), "instances": picked,
                                "difficulty": difficulty}, indent=2))
    return picked


def oracle_screen(candidates: list[str], jobs_dir: Path, *, env: str, n_concurrent: int,
                  job_name: str = "oracle_screen") -> dict[str, bool]:
    """Run Harbor's oracle agent (applies the gold patch) on every candidate instance.

    An instance whose own gold patch does not resolve in this sandbox (for example tests
    that need live internet, as psf__requests-1921 does on E2B) would count as a failure
    for every arm no matter what the agent did, so it is dropped. Resumable.
    """
    job_dir = jobs_dir / job_name
    environ = _harbor_env()
    if (job_dir / "config.json").exists():
        cmd = ["harbor", "jobs", "resume", "-p", str(job_dir)]
        for exc in INFRA_ERRORS:
            cmd += ["-f", exc]
    else:
        cmd = ["harbor", "run", "--yes", "-q", "-d", DATASET, "-a", "oracle", "-e", env,
               "-n", str(n_concurrent), "-k", "1", "-o", str(jobs_dir), "--job-name", job_name]
        for inst in candidates:
            cmd += ["-i", inst]
    jobs_dir.mkdir(parents=True, exist_ok=True)
    with open(jobs_dir / f"{job_name}.harbor.log", "a") as log:
        subprocess.run(cmd, env=environ, stdout=log, stderr=subprocess.STDOUT)
    ok: dict[str, bool] = {}
    for t in trial_dirs(job_dir):
        state, _ = trial_state(t)
        if state != "graded":
            continue
        inst = t.name.rsplit("__", 1)[0]
        reward = json.loads((t / "result.json").read_text())["verifier_result"]["rewards"]["reward"]
        ok[inst] = float(reward) >= 1.0
    return ok


def select_screened(tasks_root: Path, path: Path, jobs_dir: Path, *, n: int, buckets: tuple[str, ...],
                    env: str, n_concurrent: int, seed: int = 3) -> list[str]:
    """n instances from the buckets whose gold patch resolves in this sandbox. Saved once."""
    if path.exists():
        return json.loads(path.read_text())["instances"]
    pool_path = path.with_name("candidate_pool.json")
    pool = select_instances(tasks_root, pool_path, n=int(n * 1.5) + 5, buckets=buckets, seed=seed)
    ok = oracle_screen(pool, jobs_dir, env=env, n_concurrent=n_concurrent)
    keep = [i for i in pool if ok.get(i)]
    if len(keep) < n:
        raise RuntimeError(f"only {len(keep)} of {len(pool)} candidates pass the gold-patch screen; "
                           f"unscreened: {[i for i in pool if i not in ok]}")
    picked = keep[:n]
    meta = json.loads(pool_path.read_text())
    path.write_text(json.dumps({
        "seed": seed, "buckets": list(buckets), "instances": picked,
        "difficulty": {i: meta["difficulty"][i] for i in picked},
        "dropped_gold_patch_fails": [i for i in pool if ok.get(i) is False],
        "unscreened": [i for i in pool if i not in ok],
    }, indent=2))
    return picked


# ---------------------------------------------------------------------------
# Arms
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Arm:
    summarizer: str
    prompt: str
    trigger_tokens: int
    keep_messages: int
    regrow_tokens: int = 0

    @property
    def name(self) -> str:
        base = f"{short(self.summarizer)}__{self.prompt}__t{self.trigger_tokens // 1000}k__k{self.keep_messages}"
        # The guard changes behaviour, so guarded runs get their own job folder.
        return base + (f"__g{self.regrow_tokens // 1000}k" if self.regrow_tokens else "")


def make_arms(summarizers: list[str], prompts: list[str], *, trigger_tokens: int, keep_messages: int,
              regrow_tokens: int = 0) -> list[Arm]:
    return [Arm(s, p, trigger_tokens, keep_messages, regrow_tokens) for s in summarizers for p in prompts]


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------

def harbor_command(arm: Arm, *, instances: list[str], agent_model: str, agent_dir: Path, jobs_dir: Path,
                   n_concurrent: int, n_draws: int, max_tokens: int, temperature: float, env: str,
                   job_name: str | None = None, extra_configurable: dict | None = None) -> list[str]:
    configurable = {
        "arm": arm.name, "summarizer_model": arm.summarizer, "summary_prompt": arm.prompt,
        "trigger_tokens": arm.trigger_tokens, "keep_messages": arm.keep_messages,
        "regrow_tokens": arm.regrow_tokens, "summary_max_tokens": max_tokens,
    }
    configurable.update(extra_configurable or {})
    cmd = [
        "harbor", "run", "--yes", "-q",
        "-d", DATASET,
        "-a", "langgraph", "-m", f"fireworks:{agent_model}",
        "--ak", f"project_path={agent_dir}",
        "--ak", "graph=agent",
        "--ak", "model_kwargs=" + json.dumps({"max_tokens": max_tokens, "temperature": temperature}),
        "--ak", "configurable=" + json.dumps(configurable),
        "-e", env, "-n", str(n_concurrent), "-k", str(n_draws),
        "-o", str(jobs_dir), "--job-name", job_name or arm.name,
    ]
    for inst in instances:
        cmd += ["-i", inst]
    return cmd


def _harbor_env() -> dict[str, str]:
    env = os.environ.copy()
    for key in ("FIREWORKS_API_KEY", "E2B_API_KEY"):
        if not env.get(key):
            raise RuntimeError(f"{key} is not set")
    env.pop("FIREWORKS_BASE_URL", None)  # the agent pins its own inference URL
    return env


def trial_dirs(job_dir: Path) -> list[Path]:
    if not job_dir.exists():
        return []
    return sorted(p for p in job_dir.iterdir() if p.is_dir() and "__" in p.name)


def trial_state(trial: Path) -> tuple[str, str | None]:
    """('graded' | 'errored' | 'running', exception type)."""
    res = trial / "result.json"
    if not res.exists() or res.stat().st_size == 0:
        return "running", None
    try:
        r = json.loads(res.read_text())
    except json.JSONDecodeError:
        return "running", None
    exc = (r.get("exception_info") or {}).get("exception_type")
    rewards = (r.get("verifier_result") or {}).get("rewards") or {}
    if "reward" in rewards:
        return "graded", exc
    return "errored", exc


def run_or_resume(arm: Arm, *, instances: list[str], agent_model: str, agent_dir: Path, jobs_dir: Path,
                  n_concurrent: int, n_draws: int, max_tokens: int, temperature: float, env: str,
                  max_rounds: int = 3, job_name: str | None = None,
                  extra_configurable: dict | None = None) -> dict:
    """Start the arm's job, or resume it. Infra failures are deleted and rerun; real outcomes kept."""
    from tqdm.auto import tqdm

    expected = len(instances) * n_draws
    job_name = job_name or arm.name
    job_dir = jobs_dir / job_name
    environ = _harbor_env()
    status: dict = {}
    for round_no in range(1, max_rounds + 1):
        if (job_dir / "config.json").exists():
            cmd = ["harbor", "jobs", "resume", "-p", str(job_dir)]
            for exc in INFRA_ERRORS:
                cmd += ["-f", exc]
            print(f"{job_name}: resuming (round {round_no})", flush=True)
        else:
            cmd = harbor_command(arm, instances=instances, agent_model=agent_model, agent_dir=agent_dir,
                                 jobs_dir=jobs_dir, n_concurrent=n_concurrent, n_draws=n_draws,
                                 max_tokens=max_tokens, temperature=temperature, env=env, job_name=job_name,
                                 extra_configurable=extra_configurable)
            print(f"{job_name}: fresh job", flush=True)
        log_path = jobs_dir / f"{job_name}.harbor.log"
        jobs_dir.mkdir(parents=True, exist_ok=True)
        with open(log_path, "a") as log:
            proc = subprocess.Popen(cmd, env=environ, stdout=log, stderr=subprocess.STDOUT)
            bar = tqdm(total=expected, desc=job_name)
            try:
                while proc.poll() is None:
                    status = job_status(job_dir)
                    bar.n = status["graded"]
                    bar.set_postfix(running=status["running"], errored=status["errored"])
                    bar.refresh()
                    time.sleep(20)
            finally:
                status = job_status(job_dir)
                bar.n = status["graded"]
                bar.refresh()
                bar.close()
        infra = sum(n for exc, n in status["errors"].items() if exc in INFRA_ERRORS)
        print(f"{job_name}: {status['graded']}/{expected} graded, {status['errored']} errored "
              f"({infra} infra), harbor exit {proc.returncode}; log {log_path}", flush=True)
        if status["graded"] + (status["errored"] - infra) >= expected:
            return status
        if infra == 0 and proc.returncode == 0:
            break
    return status


def job_status(job_dir: Path) -> dict:
    counts = {"graded": 0, "errored": 0, "running": 0}
    errors: dict[str, int] = {}
    for t in trial_dirs(job_dir):
        state, exc = trial_state(t)
        counts[state] += 1
        if state == "errored":
            errors[exc or "unknown"] = errors.get(exc or "unknown", 0) + 1
    return {**counts, "errors": errors}


# ---------------------------------------------------------------------------
# Chains: several same-repo tasks in one carried-over conversation
# ---------------------------------------------------------------------------

def build_chains(instances: list[str], path: Path, *, chain_len: int, repos: dict[str, int],
                 seed: int = 5) -> list[dict]:
    """Split the selected instances into per-repo chains of chain_len tasks. Saved once.

    repos maps repo prefix (e.g. 'django__django') to how many tasks of that repo to use;
    the number of chains per repo is that count divided by chain_len. Tasks stay in a fixed
    order so every arm runs the same chains in the same sequence.
    """
    if path.exists():
        return json.loads(path.read_text())["chains"]
    rng = random.Random(seed)
    chains = []
    for repo, n_tasks in repos.items():
        pool = [i for i in instances if i.startswith(repo + "-")]
        rng.shuffle(pool)
        n_chains = n_tasks // chain_len
        if len(pool) < n_chains * chain_len:
            raise RuntimeError(f"{repo}: need {n_chains * chain_len} instances, have {len(pool)}")
        for c in range(n_chains):
            ids = pool[c * chain_len:(c + 1) * chain_len]
            chains.append({"chain": f"{repo.split('__')[0]}-{c + 1}", "repo": repo, "tasks": ids})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"seed": seed, "chain_len": chain_len, "chains": chains}, indent=2))
    return chains


def select_chain_instances(tasks_root: Path, path: Path, jobs_dir: Path, *, repos: dict[str, int],
                           buckets: tuple[str, ...], env: str, n_concurrent: int, seed: int = 9) -> list[str]:
    """Pick tasks per repo for the chains, keeping only those whose gold patch passes here. Saved once."""
    if path.exists():
        return json.loads(path.read_text())["instances"]
    rng = random.Random(seed)
    pool = []
    for repo, n in repos.items():
        ids = sorted(d.name for d in tasks_root.iterdir() if d.name.startswith(repo + "-")
                     and tomllib.loads((d / "task.toml").read_text()).get("metadata", {}).get("difficulty") in buckets)
        rng.shuffle(ids)
        pool += ids[: int(n * 1.6) + 2]
    ok = oracle_screen(pool, jobs_dir, env=env, n_concurrent=n_concurrent, job_name="oracle_screen_chains")
    picked = []
    for repo, n in repos.items():
        good = [i for i in pool if i.startswith(repo + "-") and ok.get(i)]
        if len(good) < n:
            raise RuntimeError(f"{repo}: only {len(good)} candidates pass the gold-patch screen, need {n}")
        picked += good[:n]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"seed": seed, "repos": repos, "buckets": list(buckets), "instances": picked,
                                "dropped_gold_patch_fails": [i for i in pool if ok.get(i) is False],
                                "unscreened": [i for i in pool if i not in ok]}, indent=2))
    return picked


def step_job_name(arm: Arm, chain: dict, step: int) -> str:
    return f"{arm.name}__{chain['chain']}__s{step}"


def step_agent_dir(agent_dir: Path, jobs_dir: Path, job_name: str, kickoff: Path | None) -> Path:
    """A per-step copy of the agent folder, so each step can carry its own carry_in.json / kickoff."""
    dest = jobs_dir / "_agents" / job_name
    if dest.exists():
        shutil.rmtree(dest)
    # The agent reads carry_in.json from its own folder; a step with no history has none.
    shutil.copytree(agent_dir, dest, ignore=shutil.ignore_patterns("__pycache__", "carry_in.json"))
    if kickoff is not None:
        shutil.copy(kickoff, dest / "carry_in.json")
    return dest


def find_step_history(jobs_dir: Path, job_name: str, *, wait_sec: float = 120) -> Path | None:
    """The saved conversation from a finished chain step.

    Cloud sandboxes copy the agent's log folder back after result.json is written, so the
    history can appear a little later than the graded result; poll for it before giving up.
    """
    job_dir = jobs_dir / job_name
    deadline = time.time() + wait_sec
    while True:
        trials = trial_dirs(job_dir)
        for t in trials:
            h = t / "agent" / "history.json"
            if h.exists() and h.stat().st_size > 0:
                return h
        # A failed trial never writes history.json, so don't sit out the whole wait for one.
        failed = all(trial_state(t)[0] == "errored" for t in trials) if trials else False
        if failed or time.time() >= deadline:
            return None
        time.sleep(5)


def run_chain(arm: Arm, chain: dict, *, instances_all: list[str], agent_model: str, agent_dir: Path,
              jobs_dir: Path, n_concurrent: int, n_draws: int, max_tokens: int, temperature: float,
              env: str, reuse_initial: bool = True) -> list[dict]:
    """Run every step of one chain for one arm, carrying the conversation forward.

    Step 1 runs with no carry-in. Each later step gets the previous step's history copied in
    as carry_in.json. Returns one status dict per step. Stops early if a step cannot finish.
    """
    out = []
    prev_history: Path | None = None
    for i, task in enumerate(chain["tasks"], start=1):
        job_name = step_job_name(arm, chain, i)
        carry = jobs_dir / "_carry" / f"{job_name}.json"
        os.makedirs(carry.parent, exist_ok=True)
        if prev_history is not None:
            shutil.copy(prev_history, carry)
        else:
            carry = None
        adir = step_agent_dir(agent_dir, jobs_dir, job_name, kickoff=carry)
        # chain context goes to the agent through --ak configurable
        status = run_or_resume(
            arm, instances=[task], agent_model=agent_model, agent_dir=adir, jobs_dir=jobs_dir,
            n_concurrent=n_concurrent, n_draws=n_draws, max_tokens=max_tokens, temperature=temperature,
            env=env, job_name=job_name,
            extra_configurable={"chain": chain["chain"], "chain_step": i,
                                "chain_tasks": chain["tasks"][:i],
                                "carry_in_file": "carry_in.json" if carry else ""},
        )
        out.append({"chain": chain["chain"], "step": i, "task": task, **status})
        prev_history = find_step_history(jobs_dir, job_name)
        if prev_history is None:
            print(f"{job_name}: no saved history, stopping chain", flush=True)
            break
    return out


# ---------------------------------------------------------------------------
# Collecting every number we logged
# ---------------------------------------------------------------------------

def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass  # a line cut off when the sandbox was killed
    return rows


def _seconds(span: dict | None) -> float | None:
    from datetime import datetime

    if not span or not span.get("started_at") or not span.get("finished_at"):
        return None
    a = datetime.fromisoformat(span["started_at"].replace("Z", "+00:00"))
    b = datetime.fromisoformat(span["finished_at"].replace("Z", "+00:00"))
    return (b - a).total_seconds()


def _cost(model: str, input_tokens: int, cached: int, output: int) -> float:
    p = PRICES.get(short(model))
    if p is None:
        return float("nan")
    return ((input_tokens - cached) * p[0] + cached * p[1] + output * p[2]) / 1e6


def collect(jobs_dir: Path, arms: list[Arm], out_dir: Path, *, agent_model: str):
    """One row per trajectory and one row per compaction, as parquet. Returns (traj_df, comp_df)."""
    import pandas as pd

    traj_rows, comp_rows = [], []
    for arm in arms:
        for t in trial_dirs(jobs_dir / arm.name):
            res_path = t / "result.json"
            if not res_path.exists() or res_path.stat().st_size == 0:
                continue
            r = json.loads(res_path.read_text())
            instance = (r.get("task_name") or t.name.split("__")[0]).split("/")[-1]
            rewards = (r.get("verifier_result") or {}).get("rewards") or {}
            exc = (r.get("exception_info") or {}).get("exception_type")
            agent_dir = t / "agent"
            calls = _read_jsonl(agent_dir / "calls.jsonl")
            comps = _read_jsonl(agent_dir / "compactions.jsonl")
            tools = _read_jsonl(agent_dir / "tools.jsonl")
            started = next((x for x in _read_jsonl(agent_dir / "run.jsonl") if x.get("event") == "start"), {})
            logged_arm = started.get("arm")
            # The agent writes the settings it actually used; a mismatch means the wrong
            # configurable reached the sandbox, and the trial must not be counted for this arm.
            arm_matches = logged_arm is None or (
                logged_arm == arm.name and started.get("summarizer") == arm.summarizer
                and started.get("prompt") == arm.prompt and started.get("trigger_tokens") == arm.trigger_tokens
                and int(started.get("regrow_tokens", 0)) == arm.regrow_tokens
            )
            a_in = sum(c.get("input_tokens", 0) for c in calls)
            a_cached = sum(c.get("cache_read_tokens", 0) for c in calls)
            a_out = sum(c.get("output_tokens", 0) for c in calls)
            s_in = sum(c.get("summary_input_tokens", 0) for c in comps)
            s_cached = sum(c.get("summary_cache_read_tokens", 0) for c in comps)
            s_out = sum(c.get("summary_output_tokens", 0) for c in comps)
            agent_secs = _seconds(r.get("agent_execution"))
            total_secs = _seconds({"started_at": r.get("started_at"), "finished_at": r.get("finished_at")})
            comp_secs = [c.get("summary_seconds") for c in comps if c.get("summary_seconds") is not None]
            stuck = sum(1 for c in comps if c.get("tokens_after", 0) >= arm.trigger_tokens)
            traj_rows.append({
                "arm": arm.name, "summarizer": short(arm.summarizer), "prompt": arm.prompt,
                "trigger_tokens": arm.trigger_tokens, "keep_messages": arm.keep_messages,
                "regrow_tokens": arm.regrow_tokens,
                "compactions_still_over_trigger": stuck,
                "guard_skips": max([c.get("guard_skips_so_far", 0) for c in comps], default=0),
                "instance": instance, "trial": t.name,
                "resolved": float(rewards["reward"]) if "reward" in rewards else None,
                "exception": exc,
                "agent_seconds": agent_secs, "total_seconds": total_secs,
                "agent_calls": len(calls),
                "agent_call_seconds": sum(c.get("seconds", 0) for c in calls),
                "agent_input_tokens": a_in, "agent_cached_tokens": a_cached, "agent_output_tokens": a_out,
                "agent_usd": _cost(agent_model, a_in, a_cached, a_out),
                "compactions": len(comps),
                "compaction_seconds_total": sum(comp_secs) if comp_secs else 0.0,
                "compaction_seconds_median": statistics.median(comp_secs) if comp_secs else None,
                "summary_input_tokens": s_in, "summary_output_tokens": s_out,
                "summarizer_usd": _cost(arm.summarizer, s_in, s_cached, s_out),
                "tool_calls": len(tools),
                "tool_seconds": sum(x.get("seconds", 0) for x in tools),
                "e2b_usd": (total_secs or 0) / 3600 * E2B_USD_PER_HOUR,
                "has_agent_logs": bool(calls),
                "logged_arm": logged_arm,
                "arm_matches_log": arm_matches,
            })
            for c in comps:
                comp_rows.append({"arm": arm.name, "summarizer": short(arm.summarizer), "prompt": arm.prompt,
                                  "regrow_tokens_arm": arm.regrow_tokens,
                                  "instance": instance, "trial": t.name,
                                  "still_over_trigger": c.get("tokens_after", 0) >= arm.trigger_tokens,
                                  **{k: v for k, v in c.items() if k not in ("arm",)}})
    traj = pd.DataFrame(traj_rows)
    comp = pd.DataFrame(comp_rows)
    if len(traj):
        traj["total_usd"] = traj["agent_usd"] + traj["summarizer_usd"].fillna(0) + traj["e2b_usd"]
    out_dir.mkdir(parents=True, exist_ok=True)
    traj.to_parquet(out_dir / "trajectories.parquet", index=False)
    comp.to_parquet(out_dir / "compactions.parquet", index=False)
    return traj, comp


def collect_chains(jobs_dir: Path, arms: list[Arm], chains: list[dict], out_dir: Path, *, agent_model: str):
    """One row per chain step and one row per compaction, for the chained-session runs.

    Reuses collect() on each step's job by treating every step as its own one-arm job,
    then adds chain, step position and carried-in history size.
    """
    import pandas as pd

    traj_parts, comp_parts = [], []
    for arm in arms:
        for chain in chains:
            for i, task in enumerate(chain["tasks"], start=1):
                job_name = step_job_name(arm, chain, i)
                if not (jobs_dir / job_name).exists():
                    continue
                step = Arm(arm.summarizer, arm.prompt, arm.trigger_tokens, arm.keep_messages, arm.regrow_tokens)
                # collect() reads jobs_dir / arm.name; point it at this step's folder
                tmp_root = jobs_dir / "_collect_view"
                tmp_root.mkdir(exist_ok=True)
                link = tmp_root / step.name
                if link.is_symlink() or link.exists():
                    link.unlink()
                link.symlink_to((jobs_dir / job_name).resolve())
                t, c = collect(tmp_root, [step], out_dir / "_scratch", agent_model=agent_model)
                link.unlink()
                if not len(t):
                    continue
                carried = 0
                for tr in trial_dirs(jobs_dir / job_name):
                    ev = next((e for e in _read_jsonl(tr / "agent" / "run.jsonl") if e.get("event") == "carry_in"), None)
                    if ev:
                        carried = ev.get("approx_tokens", 0)
                for df in (t, c):
                    if len(df):
                        df["chain"] = chain["chain"]
                        df["repo"] = chain["repo"]
                        df["step"] = i
                        df["job_name"] = job_name
                t["carried_in_tokens"] = carried
                traj_parts.append(t)
                if len(c):
                    comp_parts.append(c)
    traj = pd.concat(traj_parts, ignore_index=True) if traj_parts else pd.DataFrame()
    comp = pd.concat(comp_parts, ignore_index=True) if comp_parts else pd.DataFrame()
    shutil.rmtree(out_dir / "_scratch", ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    traj.to_parquet(out_dir / "chain_trajectories.parquet", index=False)
    comp.to_parquet(out_dir / "chain_compactions.parquet", index=False)
    return traj, comp


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def bootstrap_mean_ci(values: list[float], *, n_boot: int = 4000, seed: int = 0) -> tuple[float, float, float]:
    vals = [v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    if not vals:
        return float("nan"), float("nan"), float("nan")
    rng = random.Random(seed)
    boots = sorted(statistics.mean(rng.choice(vals) for _ in vals) for _ in range(n_boot))
    return statistics.mean(vals), boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot) - 1]


def paired(a: dict[str, float], b: dict[str, float]) -> list[tuple[float, float]]:
    return [(a[k], b[k]) for k in sorted(a) if k in b and a[k] is not None and b[k] is not None
            and not (isinstance(a[k], float) and math.isnan(a[k])) and not (isinstance(b[k], float) and math.isnan(b[k]))]


def mcnemar_exact(pairs: list[tuple[float, float]]) -> tuple[int, int, float]:
    """Exact McNemar on paired 0/1 outcomes. Returns (a only, b only, two-sided p)."""
    from scipy.stats import binomtest

    a_only = sum(1 for x, y in pairs if x >= 1 and y < 1)
    b_only = sum(1 for x, y in pairs if y >= 1 and x < 1)
    n = a_only + b_only
    p = 1.0 if n == 0 else binomtest(a_only, n, 0.5).pvalue
    return a_only, b_only, p


def cochrans_q(table: list[list[float]]) -> tuple[float, float]:
    """Cochran's Q across k arms; rows are instances solved by every arm (0/1). Returns (Q, p)."""
    from scipy.stats import chi2

    if not table:
        return float("nan"), float("nan")
    k = len(table[0])
    col = [sum(row[j] for row in table) for j in range(k)]
    row = [sum(r) for r in table]
    n_total = sum(row)
    denom = k * n_total - sum(r * r for r in row)
    if denom == 0:
        return 0.0, 1.0
    q = (k - 1) * (k * sum(c * c for c in col) - n_total ** 2) / denom
    return q, float(chi2.sf(q, k - 1))


def wilcoxon_p(pairs: list[tuple[float, float]]) -> float:
    from scipy.stats import wilcoxon

    diffs = [x - y for x, y in pairs]
    if len(diffs) < 5 or all(d == 0 for d in diffs):
        return float("nan")
    return float(wilcoxon(diffs, zero_method="wilcox").pvalue)


def holm(pvals: list[float]) -> list[float]:
    """Holm-adjusted p-values, same order as given; NaNs pass through."""
    idx = [i for i, p in enumerate(pvals) if not math.isnan(p)]
    order = sorted(idx, key=lambda i: pvals[i])
    m = len(order)
    adj = [float("nan")] * len(pvals)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        adj[i] = running
    return adj
