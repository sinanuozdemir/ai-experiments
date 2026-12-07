"""LangChain coding agent for SWE-bench, with instrumented, swappable conversation compaction.

Harbor's `langgraph` agent loads `make_graph` inside each SWE-bench sandbox and invokes it
with the issue text as the first user message. The repo is at /testbed.

Per-run settings arrive in config["configurable"] (from `--ak configurable={...}`):
    summarizer_model   Fireworks model id that writes the compaction summary
    summary_prompt     "langchain" or "terminus2" (see prompts.py)
    trigger_tokens     compaction fires when the history passes this many tokens
    keep_messages      most recent messages kept word for word after compaction
    regrow_tokens      after a compaction, wait until the history grows this much past the
                       post-compaction size before compacting again (0 = off)
    arm                label written into every log line
The agent model comes from Harbor's `-m` flag (config["configurable"]["model"]).

Logs written to /logs/agent/, which Harbor copies into each trial folder:
    calls.jsonl        one line per agent model call: wall time, tokens, finish reason
    compactions.jsonl  one line per compaction: sizes before/after, latency, tokens, summary
    snapshot_<n>.json  the full history right before compaction n, for offline re-judging
    tools.jsonl        one line per tool call: name, seconds, output size, exit code
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from pathlib import Path

from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware, SummarizationMiddleware
from langchain.chat_models import init_chat_model
from langchain_core.messages import messages_from_dict, messages_to_dict
from langchain_core.messages.utils import count_tokens_approximately, get_buffer_string
from langchain_core.tools import tool

from prompts import PROMPTS

COMPLETION_BUDGET_FLOOR = 10_000  # reasoning models return empty content under small caps
FIREWORKS_INFERENCE_URL = "https://api.fireworks.ai/inference"  # langchain-fireworks appends /v1/...
def log_dir() -> Path:
    """Where logs go. Read on every write so a test can redirect it, and so the sandbox's
    /logs/agent is used by default."""
    return Path(os.environ.get("AGENT_LOG_DIR", "/logs/agent"))
REPO = os.environ.get("REPO_DIR", "/testbed")
RECURSION_LIMIT = 400  # graph steps; one agent turn is about 2 steps
OUTPUT_CHARS = 12_000
COMMAND_TIMEOUT = 600

SYSTEM_PROMPT = f"""You are an expert software engineer fixing a GitHub issue in the repository at {REPO}.

Work like this:
1. Explore the code to find where the problem is.
2. Reproduce the bug with a short script if you can.
3. Make the smallest correct change to the source code.
4. Re-run your reproduction and any relevant existing tests to confirm the fix.

Rules:
- Edit source files only. Do not modify or add test files.
- Use the `bash` tool to run commands and the `str_replace` tool to edit files.
- Run commands from {REPO}. The Python environment is already set up there.
- When the fix is done and verified, reply with a one-paragraph description of the change and stop calling tools."""

_log_lock = threading.Lock()


def _log(name: str, row: dict) -> None:
    with _log_lock:
        d = log_dir()
        d.mkdir(parents=True, exist_ok=True)
        with open(d / name, "a") as fh:
            fh.write(json.dumps(row, default=str) + "\n")


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

@tool
def bash(command: str) -> str:
    """Run a bash command in the repository and return exit code, stdout and stderr."""
    start = time.time()
    try:
        proc = subprocess.run(
            ["bash", "-lc", f"cd {REPO} && {command}"],
            capture_output=True, text=True, timeout=COMMAND_TIMEOUT,
        )
        code, out, err = proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired:
        code, out, err = "timeout", "", f"command timed out after {COMMAND_TIMEOUT}s"
    text = f"exit_code: {code}\nstdout:\n{out[-OUTPUT_CHARS:]}\nstderr:\n{err[-OUTPUT_CHARS:]}"
    _log("tools.jsonl", {"t": time.time(), "tool": "bash", "seconds": round(time.time() - start, 3),
                         "exit_code": code, "output_chars": len(out) + len(err), "command": command[:500]})
    return text


@tool
def str_replace(path: str, old_str: str, new_str: str) -> str:
    """Replace exactly one occurrence of old_str with new_str in the file at path.

    old_str must match the file exactly (including whitespace) and appear exactly once.
    To create a new file, pass old_str as an empty string and the full content as new_str.
    """
    start = time.time()
    p = Path(path if path.startswith("/") else f"{REPO}/{path}")
    try:
        if old_str == "":
            if p.exists():
                result = f"error: {p} already exists; pass the text to replace as old_str"
            else:
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(new_str)
                result = f"created {p}"
        else:
            text = p.read_text()
            count = text.count(old_str)
            if count != 1:
                result = f"error: old_str found {count} times in {p}; it must appear exactly once"
            else:
                p.write_text(text.replace(old_str, new_str, 1))
                result = f"edited {p}"
    except Exception as exc:  # missing file, permissions, encoding
        result = f"error: {type(exc).__name__}: {exc}"
    _log("tools.jsonl", {"t": time.time(), "tool": "str_replace", "seconds": round(time.time() - start, 3),
                         "path": str(p), "ok": not result.startswith("error")})
    return result


# ---------------------------------------------------------------------------
# Instrumentation
# ---------------------------------------------------------------------------

def _usage(msg) -> dict:
    u = getattr(msg, "usage_metadata", None) or {}
    details = u.get("input_token_details") or {}
    return {
        "input_tokens": int(u.get("input_tokens") or 0),
        "output_tokens": int(u.get("output_tokens") or 0),
        "cache_read_tokens": int(details.get("cache_read") or 0),
    }


class CallLogger(AgentMiddleware):
    """Logs every agent model call (the summarizer's calls are logged by the compactor)."""

    def __init__(self, arm: str):
        super().__init__()
        self.arm = arm
        self.n = 0

    async def awrap_model_call(self, request, handler):
        start = time.time()
        n_msgs = len(request.messages)
        tokens_in = count_tokens_approximately(request.messages)
        response = await handler(request)
        ai = next((m for m in reversed(getattr(response, "result", []) or []) if getattr(m, "type", "") == "ai"), None)
        self.n += 1
        _log("calls.jsonl", {
            "arm": self.arm, "call": self.n, "t_start": start, "seconds": round(time.time() - start, 3),
            "messages": n_msgs, "approx_tokens_in": tokens_in,
            "tool_calls": len(getattr(ai, "tool_calls", None) or []) if ai else 0,
            "finish_reason": (getattr(ai, "response_metadata", {}) or {}).get("finish_reason") if ai else None,
            **(_usage(ai) if ai else {}),
        })
        return response


class InstrumentedSummarization(SummarizationMiddleware):
    """SummarizationMiddleware with a swappable prompt, timing, token counts and full logs."""

    def __init__(self, model, *, prompt_name: str, summarizer_id: str, arm: str, max_tokens: int,
                 regrow_tokens: int = 0, **kwargs):
        super().__init__(model, trim_tokens_to_summarize=None, **kwargs)
        self.prompt_name = prompt_name
        self.prompt_text = PROMPTS[prompt_name]
        self.summarizer_id = summarizer_id
        self.arm = arm
        self.max_tokens = max_tokens
        # Regrowth guard: after a compaction, do not compact again until the history has
        # grown this many tokens past where that compaction left it. Without it, a long
        # summary can leave the history above the trigger and compaction fires every turn.
        # 0 turns the guard off.
        self.regrow_tokens = regrow_tokens
        self.last_after: int | None = None
        self.guard_skips = 0
        self.n = 0
        self.original_instruction = ""
        self._pending: dict = {}

    def _render(self, messages_to_summarize) -> str:
        transcript = get_buffer_string(messages_to_summarize)
        if self.prompt_name == "terminus2":
            # Terminus keeps the chat as history and appends its handoff request.
            handoff = self.prompt_text.replace("{original_instruction}", self.original_instruction)
            return f"Conversation so far:\n\n{transcript}\n\n{handoff}"
        return self.prompt_text.replace("{messages}", transcript)

    async def abefore_model(self, state, runtime):
        messages = state["messages"]
        if not self.original_instruction:
            first = next((m for m in messages if getattr(m, "type", "") == "human"), None)
            self.original_instruction = str(getattr(first, "content", "") or "")
        tokens_before = self.token_counter(messages)
        if self.regrow_tokens and self.last_after is not None and tokens_before < self.last_after + self.regrow_tokens:
            if self._should_summarize(messages, tokens_before):
                self.guard_skips += 1  # the trigger would have fired; the guard held it back
            return None
        self._pending = {"tokens_before": tokens_before, "messages_before": len(messages),
                         "snapshot": messages}
        start = time.time()
        update = await super().abefore_model(state, runtime)
        if update is None:
            return None
        new_messages = [m for m in update["messages"] if getattr(m, "type", "") != "remove"]
        tokens_after = self.token_counter(new_messages)
        row = {
            "arm": self.arm, "compaction": self.n, "t_start": start,
            "seconds_total": round(time.time() - start, 3),
            "summarizer": self.summarizer_id, "prompt": self.prompt_name,
            "tokens_before": tokens_before, "messages_before": len(messages),
            "tokens_after": tokens_after, "messages_after": len(new_messages),
            "regrow_tokens": self.regrow_tokens, "guard_skips_so_far": self.guard_skips,
            **self._pending.get("summary_call", {}),
        }
        _log("compactions.jsonl", row)
        self.last_after = tokens_after
        return update

    async def _acreate_summary(self, messages_to_summarize) -> str:
        self.n += 1
        snap = log_dir() / f"snapshot_{self.n}.json"
        log_dir().mkdir(parents=True, exist_ok=True)
        snap.write_text(json.dumps({
            "arm": self.arm, "compaction": self.n,
            "history": messages_to_dict(self._pending.get("snapshot", [])),
            "summarized": len(messages_to_summarize),
        }, default=str))
        prompt = self._render(messages_to_summarize)
        start = time.time()
        error = None
        try:
            response = await self.model.ainvoke(prompt)
            text = (response.text if hasattr(response, "text") else str(response.content)).strip()
        except Exception as exc:  # recorded, then re-raised so the trial shows the failure
            error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            self._pending["summary_call"] = {
                "summary_seconds": round(time.time() - start, 3),
                "summary_prompt_chars": len(prompt),
                "summarized_messages": len(messages_to_summarize),
                "error": error,
            }
        if not text:
            meta = getattr(response, "response_metadata", {}) or {}
            _log("compactions.jsonl", {
                "arm": self.arm, "compaction": self.n, "event": "empty_summary",
                "summarizer": self.summarizer_id, "finish_reason": meta.get("finish_reason"),
                **{f"summary_{k}": v for k, v in _usage(response).items()},
                "summary_seconds": self._pending["summary_call"]["summary_seconds"],
            })
            raise RuntimeError(f"summarizer {self.summarizer_id} returned an empty summary "
                               f"(finish_reason={meta.get('finish_reason')})")
        self._pending["summary_call"].update({
            **{f"summary_{k}": v for k, v in _usage(response).items()},
            "summary_chars": len(text), "summary": text,
        })
        return text


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------

def _chat_model(name: str, kwargs: dict):
    kwargs = dict(kwargs)
    kwargs.setdefault("max_tokens", COMPLETION_BUDGET_FLOOR)
    if kwargs["max_tokens"] < COMPLETION_BUDGET_FLOOR:
        raise ValueError(f"max_tokens {kwargs['max_tokens']} is under the {COMPLETION_BUDGET_FLOOR} floor")
    if not name.startswith("fireworks:"):
        name = "fireworks:" + name
    kwargs.setdefault("base_url", FIREWORKS_INFERENCE_URL)
    # The SDK reads the key from FIREWORKS_API_KEY; Harbor may not forward it into the
    # sandbox, so pass it explicitly from either name.
    api_key = os.environ.get("FIREWORKS_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if api_key:
        kwargs.setdefault("api_key", api_key)
    kwargs.setdefault("max_retries", 6)
    return RetryingModel(init_chat_model(name, **kwargs))


class RetryingModel:
    """Retries a chat model on transient serving errors, including 404 "not found".

    A router can briefly report 404 "Model not found, inaccessible, and/or not deployed"
    while it is being re-served; that is not a permanent misconfiguration, and without a
    retry one blip kills a whole trajectory. 404 is retried a few times, then raised.
    """

    RETRY_STATUS = {404, 408, 429, 500, 502, 503, 504}
    ATTEMPTS = 12  # backoff 1, 2, 4 ... capped at 60s: about 8 minutes before giving up
    MAX_WAIT = 60

    def __init__(self, model):
        self.model = model

    def __getattr__(self, name):
        return getattr(self.model, name)

    def _retryable(self, exc: Exception) -> bool:
        text = f"{type(exc).__name__} {exc}"
        if any(k in text for k in ("Connection", "Timeout", "InternalServer", "RateLimit", "ServiceUnavailable")):
            return True
        status = getattr(exc, "status_code", None)
        return isinstance(status, int) and status in self.RETRY_STATUS

    async def ainvoke(self, *args, **kwargs):
        import asyncio

        for attempt in range(self.ATTEMPTS):
            try:
                return await self.model.ainvoke(*args, **kwargs)
            except Exception as exc:
                if not self._retryable(exc) or attempt == self.ATTEMPTS - 1:
                    raise
                wait = min(self.MAX_WAIT, 2 ** attempt)
                _log("run.jsonl", {"t": time.time(), "event": "model_retry", "attempt": attempt + 1,
                                   "error": f"{type(exc).__name__}: {str(exc)[:300]}", "wait_sec": wait})
                await asyncio.sleep(wait)

    def invoke(self, *args, **kwargs):
        import asyncio

        return asyncio.run(self.ainvoke(*args, **kwargs))


def make_graph(config: dict):
    cfg = (config or {}).get("configurable") or {}
    agent_model_id = cfg.get("model") or "accounts/fireworks/models/glm-5p3-flash"
    model_kwargs = dict(cfg.get("model_kwargs") or {})
    arm = str(cfg.get("arm", "unlabelled"))
    summarizer_id = cfg.get("summarizer_model") or agent_model_id
    prompt_name = cfg.get("summary_prompt", "langchain")
    if prompt_name not in PROMPTS:
        raise ValueError(f"unknown summary_prompt {prompt_name!r}; use one of {sorted(PROMPTS)}")

    agent_model = _chat_model(agent_model_id, model_kwargs)
    summary_kwargs = {"max_tokens": int(cfg.get("summary_max_tokens", COMPLETION_BUDGET_FLOOR)),
                      "temperature": float(cfg.get("summary_temperature", 0.7))}
    summarizer = _chat_model(summarizer_id, summary_kwargs)

    regrow_tokens = int(cfg.get("regrow_tokens", 0))
    _log("run.jsonl", {"t": time.time(), "event": "start", "arm": arm, "agent_model": agent_model_id,
                       "summarizer": summarizer_id, "prompt": prompt_name,
                       "trigger_tokens": int(cfg.get("trigger_tokens", 40_000)),
                       "keep_messages": int(cfg.get("keep_messages", 10)),
                       "regrow_tokens": regrow_tokens, "model_kwargs": model_kwargs})
    compactor = InstrumentedSummarization(
        summarizer,
        prompt_name=prompt_name, summarizer_id=summarizer_id, arm=arm,
        max_tokens=summary_kwargs["max_tokens"], regrow_tokens=regrow_tokens,
        trigger=("tokens", int(cfg.get("trigger_tokens", 40_000))),
        keep=("messages", int(cfg.get("keep_messages", 10))),
    )
    agent = create_agent(
        model=agent_model,
        tools=[bash, str_replace],
        system_prompt=SYSTEM_PROMPT,
        middleware=[compactor, CallLogger(arm)],
    ).with_config(recursion_limit=int(cfg.get("recursion_limit", RECURSION_LIMIT)))

    # Always wrap: the wrapper seeds any carried-over conversation from earlier tasks in the
    # chain before Harbor's first user message, and always saves the full history (with tool
    # call ids) so the next step can pick it up.
    return SeededGraph(agent, _load_carry_in(cfg) or [], cfg)


def _load_carry_in(cfg: dict):
    """Earlier tasks' conversation for this chain step, or None.

    Written by the chain runner into the agent folder as carry_in.json. LangChain's
    messages_to_dict output, so tool calls and tool results keep their ids.
    """
    name = cfg.get("carry_in_file", "carry_in.json")  # "" means this step starts fresh
    if not name:
        return None
    path = Path(__file__).resolve().parent / name
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    messages = messages_from_dict(data["messages"])
    _log("run.jsonl", {"t": time.time(), "event": "carry_in", "file": str(path),
                       "messages": len(messages), "prior_tasks": data.get("tasks", []),
                       "approx_tokens": count_tokens_approximately(messages)})
    return messages


class SeededGraph:
    """Wraps the agent so each invoke starts from carried-over history and the result is saved."""

    def __init__(self, graph, carry_in, cfg: dict):
        self.graph = graph
        self.carry_in = carry_in
        self.cfg = cfg

    async def ainvoke(self, input_value: dict, config: dict | None = None):
        new = dict(input_value or {})
        # The carried-over turns go first; the new task's question comes last, untruncated.
        new["messages"] = list(self.carry_in) + list(new.get("messages") or [])
        result = await self.graph.ainvoke(new, config=config)
        messages = result["messages"]
        log_dir().mkdir(parents=True, exist_ok=True)
        (log_dir() / "history.json").write_text(json.dumps({
            "arm": self.cfg.get("arm"), "tasks": self.cfg.get("chain_tasks", []),
            "messages": messages_to_dict(messages),
        }, default=str))
        _log("run.jsonl", {"t": time.time(), "event": "history_saved", "messages": len(messages),
                           "file": str(log_dir() / "history.json")})
        return result

    def invoke(self, input_value: dict, config: dict | None = None):
        import asyncio

        return asyncio.run(self.ainvoke(input_value, config=config))
