"""Serverless LoRA SFT of Inkling 2 Small on the teacher drawings, plus SMI serving helpers.

The training rows (from teacher.build_sft) hold only the final ```python``` code, with no
reasoning. So we train with thinking off (renderer inkling2_disable_thinking, which writes
"Thinking effort level: 0" into the prompt) and sample the adapter with
reasoning_effort="none", which gives the same prompt.
"""
from __future__ import annotations

import json
import os
import signal
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = "accounts/fireworks/models/inkling-2-small"
TOKENIZER = "thinkingmachines/Inkling-2-Small"
RENDERER = "inkling2_disable_thinking"


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def token_lengths(path: Path) -> list[int]:
    """Rendered length of each row with the Inkling chat template (thinking off)."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    out = []
    for row in load_jsonl(path):
        text = tok.apply_chat_template(row["messages"], tokenize=False, reasoning_effort=0.0)
        out.append(len(tok.encode(text, add_special_tokens=False)))
    return out


def _fw():
    from fireworks import Fireworks

    return Fireworks(account_id=os.environ["FIREWORKS_ACCOUNT_ID"], timeout=30)


def adapter_state(output_model_id: str) -> str | None:
    from fireworks import NotFoundError

    try:
        return _fw().models.get(output_model_id).state
    except NotFoundError:
        return None


def train(*, data_dir: Path, output_model_id: str, log_dir: Path, epochs: int, batch_size: int,
          learning_rate: float, lora_rank: int, max_seq_len: int, training_tier: str | None = "free") -> str:
    """Run the SFT; skip if the adapter already exists and is READY. Returns the adapter resource."""
    from fireworks import ConflictError
    from training.recipes import sft_loop
    from training.utils.progress import TerminalProgress

    account = os.environ["FIREWORKS_ACCOUNT_ID"]
    adapter = f"accounts/{account}/models/{output_model_id}"
    state = adapter_state(output_model_id)
    if state == "READY":
        print(f"{adapter} is READY; skipping training.")
        return adapter
    if state is not None:
        raise RuntimeError(f"{adapter} is {state}. Inspect it (or pick a new id) before retrying.")

    log_dir.mkdir(parents=True, exist_ok=True)
    os.environ["COOKBOOK_METRICS_FILE"] = str(log_dir / "metrics.jsonl")
    cfg = sft_loop.Config(
        serverless=True,
        training_tier=training_tier,
        base_model=BASE,
        tokenizer_model=TOKENIZER,
        renderer_name=RENDERER,
        dataset=str(data_dir / "train.jsonl"),
        evaluation_dataset=str(data_dir / "eval.jsonl"),
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        lora_rank=lora_rank,
        lora_alpha=lora_rank,
        max_seq_len=max_seq_len,
        train_on_what="all_assistant_messages",
        log_path=str(log_dir),
        output_model_id=output_model_id,
        save_final_checkpoint=True,
    )
    (log_dir / "config.json").write_text(json.dumps({k: str(v) for k, v in vars(cfg).items()}, indent=2))
    handlers = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)}
    for attempt in range(1, 16):
        try:
            sft_loop.main(cfg, progress_fn=TerminalProgress())
            break
        except ConflictError as e:
            if "capacity" not in str(e).lower() or attempt == 15:
                raise
            print(f"Attempt {attempt}: free training capacity is full; retrying in 2 minutes.")
        finally:
            for s, h in handlers.items():
                signal.signal(s, h)
        time.sleep(120)

    for _ in range(30):  # promotion can lag the loop by a minute or two
        if adapter_state(output_model_id) == "READY":
            print(f"{adapter} is READY.")
            return adapter
        time.sleep(10)
    raise RuntimeError(f"Adapter state after training: {adapter_state(output_model_id)}. Wait for READY.")


def plot_loss(log_dir: Path, out: Path) -> None:
    """Train loss per step and held-out eval loss, from the cookbook metrics ledger."""
    import matplotlib.pyplot as plt

    rows = load_jsonl(log_dir / "metrics.jsonl") if (log_dir / "metrics.jsonl").exists() else []
    series: dict[str, list[tuple[int, float]]] = {}
    for r in rows:
        for k, v in r.items():
            if k in ("train/loss", "train/mean_loss", "eval/loss", "checkpoint_eval/loss") and isinstance(v, (int, float)):
                series.setdefault(k, []).append((r["step"], v))
    if not series:
        print("No loss metrics found yet; keys seen:", sorted({k for r in rows for k in r})[:30])
        return
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for k, pts in series.items():
        xs, ys = zip(*pts)
        ax.plot(xs, ys, marker="o" if "eval" in k else None, ms=4, lw=1.6, label=k)
    ax.set_xlabel("step")
    ax.set_ylabel("loss (per token)")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def load_smi(adapter: str, *, wait_s: int = 900) -> str:
    """Load the adapter on serverless multi-LoRA (SMI); return the name to send as `model`."""
    fw = _fw()
    adapter_id = adapter.rsplit("/", 1)[-1]
    served = next((c for c in fw.lora.list() if c.model == adapter and c.serverless), None)
    already = served is not None and served.state == "DEPLOYED"
    if served is None:
        print(f"Loading {adapter_id} on SMI…")
        served = fw.lora.load(model=adapter, serverless=True)  # full accounts/.../models/... name
    copy_id = served.name.rsplit("/", 1)[-1]
    deadline = time.monotonic() + wait_s
    while served.state in {"DEPLOYING", "UPDATING"} and time.monotonic() < deadline:
        time.sleep(10)
        served = fw.lora.get(copy_id)
    if served.state != "DEPLOYED":
        raise RuntimeError(f"SMI copy is {served.state}")
    if not already:
        print("Waiting 60s for replicas…")
        time.sleep(60)
    print(f"SMI ready: {served.name}; send model={adapter}")
    return adapter  # chat requests use the model name, not the deployedModels copy name


def unload_smi(adapter: str) -> None:
    fw = _fw()
    for c in fw.lora.list():
        if c.model == adapter and c.serverless and c.state != "UNDEPLOYING":
            print(f"Unloading {c.name}…")
            fw.lora.unload(c.name.rsplit("/", 1)[-1])
