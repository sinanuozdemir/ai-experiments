"""Large decontaminated eval: prompted GLM vs SMI LoRA on N=2000 fresh rows."""
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from datasets import load_dataset

from text2sql_agent_baseline import price_usage, record_complete, usage_from_response
from text2sql_smi import (
    executes,
    execution_match,
    extract_sql,
    norm_sql,
    read_json,
    rich_prompt,
    write_json,
)

GLM_PRICE = {'input': 0.15, 'cached': 0.03, 'output': 0.50}
GLM_MAX_TOKENS = 2048
EST_INPUT = 300
EST_OUTPUT_PROMPTED = 500
EST_OUTPUT_LORA = 40
N_TRAIN = 800
N_HELD = 100
N_SHOTS = 3
DEFAULT_N_LARGE = 2000
SEED = 7


def _as_dict(obj):
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj
    if hasattr(obj, 'model_dump'):
        return obj.model_dump()
    if hasattr(obj, 'to_dict'):
        return obj.to_dict()
    out = {}
    for key in (
        'prompt_tokens', 'completion_tokens', 'total_tokens',
        'prompt_tokens_details', 'completion_tokens_details', 'output_tokens_details',
        'cached_prompt_tokens',
    ):
        if hasattr(obj, key):
            val = getattr(obj, key)
            out[key] = _as_dict(val) if hasattr(val, 'model_dump') or hasattr(val, 'to_dict') else val
    return out


def usage_record(resp):
    """Flattened counts for pricing plus the raw provider usage blob."""
    flat = usage_from_response(resp)
    raw = _as_dict(getattr(resp, 'usage', None)) or {}
    flat['usage'] = raw
    details = raw.get('completion_tokens_details') or raw.get('output_tokens_details') or {}
    if isinstance(details, dict):
        flat['reasoning_tokens'] = int(details.get('reasoning_tokens') or 0)
    else:
        flat['reasoning_tokens'] = 0
    return flat


def _text(message):
    content = (getattr(message, 'content', None) or '').strip()
    if content:
        return content
    return (getattr(message, 'reasoning_content', None) or '').strip()


def chat_glm(llm, model, system, user):
    last = None
    for attempt in range(6):
        try:
            resp = llm.chat.completions.create(
                model=model,
                max_tokens=GLM_MAX_TOKENS,
                reasoning_effort='high',
                messages=[
                    {'role': 'system', 'content': system},
                    {'role': 'user', 'content': user},
                ],
            )
            text = _text(resp.choices[0].message)
            if text:
                return extract_sql(text), text, usage_record(resp)
            last = RuntimeError(f'{model} returned empty content')
        except Exception as exc:
            last = exc
            message = str(exc)
            retryable = any(code in message for code in ('404', '429', '500', '502', '503'))
            if not retryable and 'empty content' not in message:
                raise
        time.sleep(min(20, 2 ** attempt))
    raise RuntimeError(f'{model} failed after retries: {last}')


def collect_executable_rows(n_needed, seed=SEED):
    """Same filter + seed shuffle as text2sql_smi.build_splits, but keep going."""
    data = load_dataset('b-mc2/sql-create-context', split='train')
    order = list(range(len(data)))
    import random
    random.Random(seed).shuffle(order)
    rows = []
    for index in order:
        row = data[index]
        schema = row['context'].strip()
        question = row['question'].strip()
        gold = row['answer'].strip()
        if not schema or not question or not gold.upper().startswith(('SELECT', 'WITH')):
            continue
        item = {
            'input': f'Schema:\n{schema}\n\nQuestion: {question}',
            'schema': schema,
            'question': question,
            'gold': gold,
        }
        if executes(schema, gold, question) is None:
            continue
        rows.append(item)
        if len(rows) >= n_needed:
            break
    if len(rows) < n_needed:
        raise RuntimeError(f'Only found {len(rows)} executable rows; need {n_needed}.')
    return rows


def build_large_eval(
    n_large=DEFAULT_N_LARGE,
    n_train=N_TRAIN,
    n_held=N_HELD,
    n_shots=N_SHOTS,
    seed=SEED,
    prior_splits=None,
):
    """Return shots, large eval rows after the original train+heldout prefix.

    Prefix layout matches build_splits(seed): shots | train | heldout | large.
    If prior_splits is given, assert zero input overlap with train/heldout/shots.
    """
    need = n_shots + n_train + n_held + n_large
    rows = collect_executable_rows(need, seed=seed)
    shots = rows[:n_shots]
    train = rows[n_shots:n_shots + n_train]
    heldout = rows[n_shots + n_train:n_shots + n_train + n_held]
    large = rows[n_shots + n_train + n_held:need]

    if prior_splits:
        blocked = {
            r['input']
            for part in ('shots', 'train', 'heldout')
            for r in prior_splits.get(part, [])
        }
        overlap = sum(1 for r in large if r['input'] in blocked)
        if overlap:
            raise RuntimeError(
                f'Large eval overlaps prior split on {overlap} inputs; aborting.'
            )
        # Soft check: prefix should match saved split when present.
        for name, got, want in (
            ('shots', shots, prior_splits.get('shots', [])),
            ('train', train, prior_splits.get('train', [])),
            ('heldout', heldout, prior_splits.get('heldout', [])),
        ):
            if want and [r['input'] for r in got] != [r['input'] for r in want]:
                raise RuntimeError(
                    f'Prefix {name} does not match runs/text2sql-smi/splits.json. '
                    'Do not mix seeds.'
                )
    return {
        'shots': shots,
        'train': train,
        'heldout': heldout,
        'large': large,
        'seed': seed,
        'n_large': n_large,
    }


def pending(store, rows, arms):
    jobs = []
    for arm in arms:
        saved = store.get(arm, {})
        for i, row in enumerate(rows):
            if record_complete(saved.get(str(i), {})):
                continue
            jobs.append((arm, str(i), row))
    return jobs


def estimate_jobs(jobs):
    by = {}
    for arm, _key, _row in jobs:
        by[arm] = by.get(arm, 0) + 1
    expected = ceiling = 0.0
    lines = []
    for arm, n in by.items():
        out = EST_OUTPUT_LORA if 'lora' in arm else EST_OUTPUT_PROMPTED
        exp = n * (EST_INPUT * GLM_PRICE['input'] + out * GLM_PRICE['output']) / 1_000_000
        cap = n * (EST_INPUT * GLM_PRICE['input'] + GLM_MAX_TOKENS * GLM_PRICE['output']) / 1_000_000
        expected += exp
        ceiling += cap
        lines.append(f'  {arm}: {n} calls, about ${exp:.3f} expected, ${cap:.3f} ceiling')
    return expected, ceiling, lines


def generate(llm, path, rows, arms, workers=6):
    """arms: name -> (model_id, system_prompt). Resumable; prints cost before spend."""
    path = Path(path)
    store = read_json(path, {})
    jobs = pending(store, rows, list(arms))
    expected, ceiling, lines = estimate_jobs(jobs)
    print(f'GLM calls remaining: {len(jobs)}')
    print(f'Estimated cost: about ${expected:.3f}, ceiling ${ceiling:.3f}')
    for line in lines:
        print(line)
    if not jobs:
        return store

    def one(job):
        arm, key, row = job
        model, system = arms[arm]
        sql, raw, usage = chat_glm(llm, model, system, row['input'])
        return arm, key, {
            'done': True,
            'sql': sql,
            'raw': raw,
            'prompt_tokens': usage['prompt_tokens'],
            'cached_tokens': usage['cached_tokens'],
            'completion_tokens': usage['completion_tokens'],
            'reasoning_tokens': usage.get('reasoning_tokens', 0),
            'usage': usage.get('usage') or {},
        }

    done = 0
    errors = []
    with ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(one, job) for job in jobs]
        for fut in as_completed(futures):
            try:
                arm, key, record = fut.result()
            except Exception as exc:
                errors.append(exc)
                continue
            store.setdefault(arm, {})
            store[arm][key] = record
            done += 1
            write_json(path, store)
            if done % 50 == 0 or done == len(jobs):
                print(f'  saved {done}/{len(jobs)}', flush=True)
    write_json(path, store)
    if errors:
        raise RuntimeError(
            f'{len(errors)} calls failed. Rerun to retry. First: {errors[0]}'
        )
    return store


def score_store(rows, store, arms):
    summary = {}
    for arm in arms:
        exec_hits = exact_hits = n = 0
        saved = store.get(arm, {})
        for i, row in enumerate(rows):
            rec = saved.get(str(i), {})
            pred = rec.get('sql', '') if isinstance(rec, dict) else ''
            n += 1
            if execution_match(row['schema'], row['question'], row['gold'], pred):
                exec_hits += 1
            if norm_sql(pred) == norm_sql(row['gold']):
                exact_hits += 1
        prompt = cached = completion = reasoning = 0
        for rec in saved.values():
            if not isinstance(rec, dict):
                continue
            prompt += int(rec.get('prompt_tokens') or 0)
            cached += int(rec.get('cached_tokens') or 0)
            completion += int(rec.get('completion_tokens') or 0)
            reasoning += int(rec.get('reasoning_tokens') or 0)
        cost = price_usage(
            prompt, cached, completion,
            GLM_PRICE['input'], GLM_PRICE['cached'], GLM_PRICE['output'],
        )
        summary[arm] = {
            'exec': 100 * exec_hits / n if n else 0.0,
            'exact': 100 * exact_hits / n if n else 0.0,
            'n': n,
            'prompt_tokens': prompt,
            'cached_tokens': cached,
            'completion_tokens': completion,
            'reasoning_tokens': reasoning,
            'cost': cost,
            'cost_per_attempt': cost / n if n else 0.0,
        }
    return summary


ARM_LABELS = {
    'prompted': 'GLM prompted',
    'lora': 'GLM LoRA (SMI)',
}

# Published N=100 scores from text2sql_smi.ipynb (detailed prompt for both).
N100_REF = {
    'prompted': {'exec': 76.0, 'exact': 73.0},
    'lora': {'exec': 92.0, 'exact': 78.0},
}


def exec_hit_vector(rows, store, arm):
    hits = []
    saved = store.get(arm, {})
    for i, row in enumerate(rows):
        pred = (saved.get(str(i)) or {}).get('sql', '')
        hits.append(
            1 if execution_match(row['schema'], row['question'], row['gold'], pred) else 0
        )
    return hits


def plot_scores(summary, out_path, title='Large eval: prompted GLM vs LoRA'):
    """Back-compat: write charts next to out_path's directory."""
    out_path = Path(out_path)
    paths = plot_dashboard(summary, None, out_path.parent, title=title, rows=None)
    accuracy = out_path.parent / 'large_eval_accuracy.png'
    if accuracy.exists() and out_path.name != accuracy.name:
        import shutil
        shutil.copyfile(accuracy, out_path)
    return paths[0] if paths else out_path


def plot_dashboard(summary, store, out_dir, title=None, rows=None, n100_ref=None):
    """Write and return several charts. Always meant to be shown inline too.

    Returns list of saved Path objects. Caller should display the figures
    (this function leaves them closed after save so notebooks can reopen).
    """
    import matplotlib.pyplot as plt
    import numpy as np

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n100_ref = n100_ref or N100_REF
    order = [k for k in ('prompted', 'lora') if k in summary]
    names = [ARM_LABELS[k] for k in order]
    n = summary[order[0]]['n'] if order else 0
    title = title or f'Large eval (N={n}): prompted GLM vs LoRA'
    saved = []

    # --- 1. Accuracy grouped bars ---
    fig1, ax = plt.subplots(figsize=(8, 4.8))
    x = np.arange(len(order))
    width = 0.35
    execs = [summary[k]['exec'] for k in order]
    exacts = [summary[k]['exact'] for k in order]
    b1 = ax.bar(x - width / 2, execs, width, label='Execution match', color='#4C78A8')
    b2 = ax.bar(x + width / 2, exacts, width, label='Exact match', color='#54A24B')
    ax.bar_label(b1, fmt='%.1f', padding=2, fontsize=9)
    ax.bar_label(b2, fmt='%.1f', padding=2, fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 105)
    ax.set_ylabel('Score (%)')
    ax.set_title(title)
    ax.legend(loc='lower right')
    ax.grid(True, axis='y', alpha=0.25)
    fig1.tight_layout()
    p1 = out_dir / 'large_eval_accuracy.png'
    fig1.savefig(p1, dpi=150, bbox_inches='tight')
    saved.append(p1)
    plt.close(fig1)

    # --- 2. Cost per attempt ---
    fig2, ax = plt.subplots(figsize=(7, 4.2))
    costs = [summary[k]['cost_per_attempt'] * 1e4 for k in order]  # ×1e4 for readable scale
    bars = ax.bar(names, costs, color=['#4C78A8', '#E45756'][:len(order)])
    ax.bar_label(bars, fmt='%.2f', padding=2, fontsize=9)
    ax.set_ylabel('Cost per attempt (×10⁻⁴ USD)')
    ax.set_title(f'As-reported $/attempt (N={n})')
    ax.grid(True, axis='y', alpha=0.25)
    fig2.tight_layout()
    p2 = out_dir / 'large_eval_cost.png'
    fig2.savefig(p2, dpi=150, bbox_inches='tight')
    saved.append(p2)
    plt.close(fig2)

    # --- 3. Tokens: completion vs reported reasoning ---
    fig3, ax = plt.subplots(figsize=(7, 4.2))
    comp = [summary[k]['completion_tokens'] / n for k in order]
    reason = [summary[k]['reasoning_tokens'] / n for k in order]
    b1 = ax.bar(x - width / 2, comp, width, label='Completion (incl. reasoning)', color='#B279A2')
    b2 = ax.bar(x + width / 2, reason, width, label='Reasoning (API detail)', color='#FF9DA6')
    ax.bar_label(b1, fmt='%.0f', padding=2, fontsize=9)
    ax.bar_label(b2, fmt='%.0f', padding=2, fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel('Tokens per attempt')
    ax.set_title(f'Token mix per attempt (N={n})')
    ax.legend(loc='upper right')
    ax.grid(True, axis='y', alpha=0.25)
    fig3.tight_layout()
    p3 = out_dir / 'large_eval_tokens.png'
    fig3.savefig(p3, dpi=150, bbox_inches='tight')
    saved.append(p3)
    plt.close(fig3)

    # --- 4. N=100 vs N=2000 execution ---
    fig4, ax = plt.subplots(figsize=(8, 4.8))
    x = np.arange(len(order))
    n100 = [n100_ref[k]['exec'] for k in order]
    nbig = [summary[k]['exec'] for k in order]
    b1 = ax.bar(x - width / 2, n100, width, label='N=100 (quickstart held-out)', color='#9ecae1')
    b2 = ax.bar(x + width / 2, nbig, width, label=f'N={n} (this notebook)', color='#4C78A8')
    ax.bar_label(b1, fmt='%.1f', padding=2, fontsize=9)
    ax.bar_label(b2, fmt='%.1f', padding=2, fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 105)
    ax.set_ylabel('Execution match (%)')
    ax.set_title('Does the win hold at larger N?')
    ax.legend(loc='lower right')
    ax.grid(True, axis='y', alpha=0.25)
    fig4.tight_layout()
    p4 = out_dir / 'large_eval_n100_vs_nbig.png'
    fig4.savefig(p4, dpi=150, bbox_inches='tight')
    saved.append(p4)
    plt.close(fig4)

    # --- 5. Cumulative execution curve ---
    if rows is not None and store is not None:
        fig5, ax = plt.subplots(figsize=(8, 4.8))
        for arm, color in (('prompted', '#4C78A8'), ('lora', '#E45756')):
            if arm not in summary:
                continue
            hits = np.asarray(exec_hit_vector(rows, store, arm), dtype=float)
            cum = 100.0 * np.cumsum(hits) / np.arange(1, len(hits) + 1)
            ax.plot(np.arange(1, len(hits) + 1), cum, color=color, lw=1.8, label=ARM_LABELS[arm])
        ax.set_xlabel('Examples seen')
        ax.set_ylabel('Running execution match (%)')
        ax.set_title(f'Cumulative execution match (N={n})')
        ax.set_ylim(0, 100)
        ax.legend(loc='lower right')
        ax.grid(True, alpha=0.25)
        fig5.tight_layout()
        p5 = out_dir / 'large_eval_cumulative.png'
        fig5.savefig(p5, dpi=150, bbox_inches='tight')
        saved.append(p5)
        plt.close(fig5)

    # Combined 2x2 for a glanceable main figure.
    from matplotlib import image as mpimg
    combo = out_dir / 'large_eval_results.png'
    cum_path = out_dir / 'large_eval_cumulative.png'
    panels = [p1, p2, p4, cum_path if cum_path.exists() else p3]
    figc, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, path in zip(axes.ravel(), panels):
        ax.imshow(mpimg.imread(path))
        ax.axis('off')
    figc.suptitle(title, fontsize=14, y=0.98)
    figc.tight_layout()
    figc.savefig(combo, dpi=140, bbox_inches='tight')
    plt.close(figc)
    saved.insert(0, combo)
    return saved
