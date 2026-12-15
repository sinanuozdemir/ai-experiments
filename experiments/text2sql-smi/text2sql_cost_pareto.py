"""Measure GLM usage and build the cost-vs-success Pareto points."""
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from text2sql_agent import LORA_PRICE
from text2sql_agent_baseline import MODELS, price_usage, record_complete, score_arm, usage_from_response
from text2sql_smi import extract_sql, read_json, write_json

GLM_PRICE = {'input': 0.15, 'cached': 0.03, 'output': 0.50}
GLM_MAX_TOKENS = 2048
EST_INPUT = 300
EST_OUTPUT_BASE = 500
EST_OUTPUT_LORA = 40

def _usage(resp):
    return usage_from_response(resp)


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
                return extract_sql(text), text, _usage(resp)
            last = RuntimeError(f'{model} returned empty content')
        except Exception as exc:
            last = exc
            message = str(exc)
            retryable = any(code in message for code in ('404', '429', '500', '502', '503'))
            if not retryable and 'empty content' not in message:
                raise
        time.sleep(min(20, 2 ** attempt))
    raise RuntimeError(f'{model} failed after retries: {last}')


def pending_glm(store, rows, arms):
    jobs = []
    for arm in arms:
        saved = store.get(arm, {})
        for i, row in enumerate(rows):
            if record_complete(saved.get(str(i), {})):
                continue
            jobs.append((arm, str(i), row))
    return jobs


def estimate_glm(jobs):
    by = {}
    for arm, _key, _row in jobs:
        by[arm] = by.get(arm, 0) + 1
    expected = ceiling = 0.0
    lines = []
    for arm, n in by.items():
        out = EST_OUTPUT_LORA if 'lora' in arm else EST_OUTPUT_BASE
        exp = n * (EST_INPUT * GLM_PRICE['input'] + out * GLM_PRICE['output']) / 1_000_000
        cap = n * (EST_INPUT * GLM_PRICE['input'] + GLM_MAX_TOKENS * GLM_PRICE['output']) / 1_000_000
        expected += exp
        ceiling += cap
        lines.append(f'  {arm}: {n} calls, about ${exp:.3f} expected, ${cap:.3f} ceiling')
    return expected, ceiling, lines


def generate_glm(llm, path, rows, arms, workers=6):
    """arms maps name -> (model_id, system_prompt)."""
    path = Path(path)
    store = read_json(path, {})
    jobs = pending_glm(store, rows, list(arms))
    expected, ceiling, lines = estimate_glm(jobs)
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
            if done % 20 == 0 or done == len(jobs):
                print(f'  saved {done}/{len(jobs)}', flush=True)
    write_json(path, store)
    if errors:
        raise RuntimeError(
            f'{len(errors)} GLM calls failed. Rerun this cell to retry them. First error: {errors[0]}'
        )
    return store


def glm_arm_cost(store, arm):
    prompt = cached = completion = 0
    for rec in store.get(arm, {}).values():
        prompt += rec.get('prompt_tokens', 0)
        cached += rec.get('cached_tokens', 0)
        completion += rec.get('completion_tokens', 0)
    cost = price_usage(
        prompt, cached, completion,
        GLM_PRICE['input'], GLM_PRICE['cached'], GLM_PRICE['output'],
    )
    n = len(store.get(arm, {}))
    return {
        'prompt_tokens': prompt,
        'cached_tokens': cached,
        'completion_tokens': completion,
        'cost': cost,
        'n': n,
        'cost_per_attempt': cost / n if n else 0.0,
    }


def base_cache_hit_rate(glm_store, ref_arm='glm_prompted'):
    """Fraction of prompt tokens reported as cached on the base GLM arm."""
    prompt = cached = 0
    for rec in glm_store.get(ref_arm, {}).values():
        prompt += rec.get('prompt_tokens', 0)
        cached += rec.get('cached_tokens', 0)
    if prompt <= 0:
        return 0.0
    return min(cached / prompt, 1.0)


def glm_arm_cost_assumed_base_cache(store, arm, ref_arm='glm_prompted'):
    """Price `arm` as if each row hit the same cached count as `ref_arm` (capped by prompt).

    Used when SMI LoRA reports cached_tokens=0 but the base model on the same
    prompt shows a real cache hit. This is a what-if, not measured LoRA billing.
    """
    ref = store.get(ref_arm, {})
    prompt = cached = completion = 0
    for key, rec in store.get(arm, {}).items():
        p = int(rec.get('prompt_tokens', 0) or 0)
        c_ref = int((ref.get(key) or {}).get('cached_tokens', 0) or 0)
        prompt += p
        cached += min(c_ref, p)
        completion += int(rec.get('completion_tokens', 0) or 0)
    cost = price_usage(
        prompt, cached, completion,
        GLM_PRICE['input'], GLM_PRICE['cached'], GLM_PRICE['output'],
    )
    n = len(store.get(arm, {}))
    return {
        'prompt_tokens': prompt,
        'cached_tokens': cached,
        'completion_tokens': completion,
        'cost': cost,
        'n': n,
        'cost_per_attempt': cost / n if n else 0.0,
        'assumed_hit_rate': base_cache_hit_rate(store, ref_arm),
    }


def lora_unit_cost(agent_store, assume_base_hit_rate=0.0):
    """Average LoRA tool-call cost from Inkling with-tool rows that billed LoRA tokens.

    If assume_base_hit_rate > 0, replace reported lora_cached_tokens with
    hit_rate * lora_prompt_tokens (SMI often reports 0 cached).
    """
    recs = []
    for rec in agent_store.get('inkling-2-small:with_tool', {}).values():
        if rec.get('lora_prompt_tokens') or rec.get('lora_completion_tokens'):
            recs.append(rec)
    if not recs:
        return 0.0
    prompt = sum(r.get('lora_prompt_tokens', 0) for r in recs) / len(recs)
    if assume_base_hit_rate > 0:
        cached = prompt * min(float(assume_base_hit_rate), 1.0)
    else:
        cached = sum(r.get('lora_cached_tokens', 0) for r in recs) / len(recs)
    completion = sum(r.get('lora_completion_tokens', 0) for r in recs) / len(recs)
    return price_usage(
        prompt, cached, completion,
        LORA_PRICE['input'], LORA_PRICE['cached'], LORA_PRICE['output'],
    )


def agent_points(heldout, agent_store, agent_scores, lora_assume_hit_rate=0.0):
    """Standalone agent costs: without tool, and with tool + full LoRA share."""
    unit = lora_unit_cost(agent_store, assume_base_hit_rate=lora_assume_hit_rate)
    points = []
    for arm_name, spec in MODELS.items():
        for mode, label_mode in (('without_tool', 'without tool'), ('with_tool', 'with tool')):
            key = f'{arm_name}:{mode}'
            score_label = f"{spec['label']}, {label_mode}"
            scored = agent_scores.get(score_label)
            if scored is None:
                scored = score_arm(heldout, {
                    k: rec.get('sql', '') for k, rec in agent_store.get(key, {}).items()
                })
            prompt = cached = completion = 0
            n = 0
            for rec in agent_store.get(key, {}).values():
                n += 1
                prompt += rec.get('prompt_tokens', 0)
                cached += rec.get('cached_tokens', 0)
                completion += rec.get('completion_tokens', 0)
            agent_cost = price_usage(
                prompt, cached, completion, spec['input'], spec['cached'], spec['output'],
            )
            lora_cost = (unit * n) if mode == 'with_tool' else 0.0
            total = agent_cost + lora_cost
            source = 'agent run'
            if mode == 'with_tool':
                source = (
                    'agent run, LoRA share assumes base cache hit rate'
                    if lora_assume_hit_rate > 0
                    else 'agent run, standalone LoRA share as reported'
                )
            points.append({
                'label': score_label,
                'family': spec['label'],
                'mode': label_mode,
                'exec': scored['exec'],
                'exact': scored['exact'],
                'n': n,
                'cost': total,
                'cost_per_attempt': total / n if n else 0.0,
                'prompt_tokens': prompt,
                'cached_tokens': cached,
                'completion_tokens': completion,
                'source': source,
            })
    return points


def glm_points(heldout, glm_store):
    points = []
    if 'glm_prompted' in glm_store:
        preds = {k: rec.get('sql', '') for k, rec in glm_store['glm_prompted'].items()}
        scored = score_arm(heldout, preds)
        cost = glm_arm_cost(glm_store, 'glm_prompted')
        points.append({
            'label': 'GLM 5.3 Flash, prompted',
            'family': 'GLM 5.3 Flash',
            'mode': 'direct',
            'exec': scored['exec'],
            'exact': scored['exact'],
            'n': cost['n'],
            'cost': cost['cost'],
            'cost_per_attempt': cost['cost_per_attempt'],
            'source': 'measured this notebook',
            'prompt_tokens': cost['prompt_tokens'],
            'cached_tokens': cost['cached_tokens'],
            'completion_tokens': cost['completion_tokens'],
        })
    if 'glm_lora' in glm_store:
        preds = {k: rec.get('sql', '') for k, rec in glm_store['glm_lora'].items()}
        scored = score_arm(heldout, preds)
        as_reported = glm_arm_cost(glm_store, 'glm_lora')
        assumed = glm_arm_cost_assumed_base_cache(glm_store, 'glm_lora')
        points.append({
            'label': 'GLM LoRA, as reported (no cache)',
            'family': 'GLM LoRA',
            'mode': 'direct',
            'exec': scored['exec'],
            'exact': scored['exact'],
            'n': as_reported['n'],
            'cost': as_reported['cost'],
            'cost_per_attempt': as_reported['cost_per_attempt'],
            'source': 'measured this notebook; SMI reported cached_tokens=0',
            'prompt_tokens': as_reported['prompt_tokens'],
            'cached_tokens': as_reported['cached_tokens'],
            'completion_tokens': as_reported['completion_tokens'],
        })
        points.append({
            'label': 'GLM LoRA, assume base cache',
            'family': 'GLM LoRA',
            'mode': 'direct (est. cache)',
            'exec': scored['exec'],
            'exact': scored['exact'],
            'n': assumed['n'],
            'cost': assumed['cost'],
            'cost_per_attempt': assumed['cost_per_attempt'],
            'source': (
                f"what-if: per-row cached counts from glm_prompted "
                f"(base hit rate {assumed['assumed_hit_rate']:.1%})"
            ),
            'prompt_tokens': assumed['prompt_tokens'],
            'cached_tokens': assumed['cached_tokens'],
            'completion_tokens': assumed['completion_tokens'],
        })
    return points


def pareto_frontier(points):
    """Maximize exec, minimize cost_per_attempt."""
    ordered = sorted(points, key=lambda p: (p['cost_per_attempt'], -p['exec']))
    frontier = []
    best_exec = -1.0
    for point in ordered:
        if point['exec'] > best_exec:
            frontier.append(point)
            best_exec = point['exec']
    return frontier


def qwen_busy_seconds(qwen_meta):
    """GPU seconds while the agent run was actively issuing requests."""
    seconds = float(qwen_meta.get('last_run_seconds') or 0)
    return seconds if seconds > 0 else 0.0


def qwen_points(heldout, qwen_store, qwen_scores, qwen_meta, lora_assume_hit_rate=0.0):
    """On-demand Qwen3 0.6B points priced by busy-run GPU wall clock.

    Agent inference is not per-token. Cost per attempt = (busy run wall clock ×
    H200 rate) / n_attempts, plus the LoRA tool token share on with-tool rows.
    Create wait and post-run idle until delete are excluded so a one-shot eval
    is not punished for cold start / forgotten teardown.
    """
    from text2sql_qwen06_agent import (
        ARM, GPU_USD_PER_HOUR, LABEL, gpu_cost_from_seconds,
    )

    if not qwen_store:
        return []
    seconds = qwen_busy_seconds(qwen_meta)
    if seconds <= 0:
        return []
    gpu_total = gpu_cost_from_seconds(seconds)
    rate = float(qwen_meta.get('gpu_usd_per_hour') or GPU_USD_PER_HOUR)

    points = []
    # Count attempts that finished in the shared active window.
    n_all = 0
    for mode in ('without_tool', 'with_tool'):
        n_all += sum(
            1 for rec in qwen_store.get(f'{ARM}:{mode}', {}).values() if rec.get('done')
        )
    if n_all <= 0:
        return []
    gpu_per = gpu_total / n_all

    for mode, label_mode, chart_mode in (
        ('without_tool', 'without tool', 'on-demand without tool'),
        ('with_tool', 'with tool', 'on-demand with tool'),
    ):
        key = f'{ARM}:{mode}'
        score_label = f'{LABEL}, {label_mode}'
        scored = (qwen_scores or {}).get(score_label)
        if scored is None:
            scored = score_arm(heldout, {
                k: rec.get('sql', '') for k, rec in qwen_store.get(key, {}).items()
            })
        recs = [r for r in qwen_store.get(key, {}).values() if r.get('done')]
        n = len(recs)
        if n <= 0:
            continue
        lora_prompt = sum(r.get('lora_prompt_tokens', 0) for r in recs)
        lora_completion = sum(r.get('lora_completion_tokens', 0) for r in recs)
        if mode == 'with_tool' and lora_assume_hit_rate > 0:
            lora_cached = lora_prompt * min(float(lora_assume_hit_rate), 1.0)
        else:
            lora_cached = sum(r.get('lora_cached_tokens', 0) for r in recs)
        lora_cost = 0.0
        if mode == 'with_tool':
            lora_cost = price_usage(
                lora_prompt, lora_cached, lora_completion,
                LORA_PRICE['input'], LORA_PRICE['cached'], LORA_PRICE['output'],
            )
        # GPU share for this arm's rows (equal split of active-run GPU bill).
        gpu_cost = gpu_per * n
        total = gpu_cost + lora_cost
        if mode == 'without_tool':
            chart_label = score_label
        elif lora_assume_hit_rate > 0:
            chart_label = f'{score_label} [GPU busy + tool est. cache]'
        else:
            chart_label = f'{score_label} [GPU busy]'
        points.append({
            'label': chart_label,
            'family': LABEL,
            'mode': chart_mode,
            'exec': scored['exec'],
            'exact': scored['exact'],
            'n': n,
            'cost': total,
            'cost_per_attempt': total / n if n else 0.0,
            'prompt_tokens': sum(r.get('prompt_tokens', 0) for r in recs),
            'cached_tokens': sum(r.get('cached_tokens', 0) for r in recs),
            'completion_tokens': sum(r.get('completion_tokens', 0) for r in recs),
            'lora_prompt_tokens': lora_prompt,
            'lora_cached_tokens': int(round(lora_cached)),
            'lora_completion_tokens': lora_completion,
            'gpu_seconds_busy': seconds,
            'gpu_usd_per_hour': rate,
            'source': (
                f'on-demand H200 while busy ({seconds:.1f}s run wall clock); '
                + (
                    (
                        f'LoRA share assumes base hit rate {lora_assume_hit_rate:.1%}'
                        if lora_assume_hit_rate > 0
                        else 'LoRA share as reported'
                    )
                    if mode == 'with_tool'
                    else 'no LoRA tokens'
                )
            ),
        })
    return points


def build_points(heldout, agent_store, agent_scores, glm_store, qwen_store=None, qwen_scores=None, qwen_meta=None):
    """Build Pareto points from as-reported usage only (no cache-hit estimates).

    Agent +tool LoRA share uses stored lora_cached_tokens (often 0 on SMI).
    Direct GLM LoRA uses reported cached_tokens. Qwen uses busy GPU seconds
    plus reported LoRA usage on with-tool rows.
    """
    points = agent_points(heldout, agent_store, agent_scores, lora_assume_hit_rate=0.0)
    points.extend([
        p for p in glm_points(heldout, glm_store)
        if 'assume base cache' not in p['label']
    ])
    points.extend(qwen_points(
        heldout, qwen_store or {}, qwen_scores or {}, qwen_meta or {},
        lora_assume_hit_rate=0.0,
    ))
    return points


# Display names: full model + published param size (+tool where relevant).
CHART_LABELS = {
    'Inkling 2 Small, without tool': 'Inkling 2 Small 594B',
    'Inkling 2 Small, with tool': 'Inkling 2 Small 594B +tool',
    'Inkling 2 Mini, without tool': 'Inkling 2 Mini 26.3B',
    'Inkling 2 Mini, with tool': 'Inkling 2 Mini 26.3B +tool',
    'HY4 Flash, without tool': 'HY4 Flash 220B',
    'HY4 Flash, with tool': 'HY4 Flash 220B +tool',
    'Nemotron 3.5 Lightning, without tool': 'Nemotron 3.5 Lightning 30B A3B',
    'Nemotron 3.5 Lightning, with tool': 'Nemotron 3.5 Lightning 30B A3B +tool',
    'GLM 5.3 Flash, prompted': 'GLM 5.3 Flash 320B prompted',
    'GLM LoRA, as reported (no cache)': 'GLM 5.3 Flash 320B LoRA',
    'Qwen3 0.6B, without tool': 'Qwen3 0.6B',
    'Qwen3 0.6B, with tool [GPU busy]': 'Qwen3 0.6B +tool',
}

# Manual label offsets (points, pixels). Tuned for log-x + long names.
LABEL_OFFSETS = {
    'GLM 5.3 Flash 320B prompted': (8, -18),
    'HY4 Flash 220B': (8, -18),
    'Inkling 2 Mini 26.3B': (12, -18),
    'Nemotron 3.5 Lightning 30B A3B': (-90, -16),
    'Nemotron 3.5 Lightning 30B A3B +tool': (20, -36),
    'Inkling 2 Small 594B': (8, -18),
    'Inkling 2 Small 594B +tool': (12, -32),
    'Qwen3 0.6B': (-8, -18),
    'Qwen3 0.6B +tool': (-8, 12),
}

# Crowded labels: absolute (x, y, ha, va) in data coords — exclusive lanes.
LABEL_XY = {
    'GLM 5.3 Flash 320B LoRA': (7.5e-5, 101.5, 'left', 'bottom'),
    'HY4 Flash 220B +tool': (7.5e-5, 84.0, 'right', 'top'),
    'Inkling 2 Mini 26.3B +tool': (2.1e-4, 101.5, 'left', 'bottom'),
}


def plot_pareto(points, frontier, out_path):
    """Readable cost-vs-success scatter with short labels on a log-x axis."""
    import matplotlib.pyplot as plt

    out_path = Path(out_path)
    colors = {
        'without tool': '#4C78A8',
        'with tool': '#E45756',
        'direct': '#54A24B',
        'on-demand without tool': '#B279A2',
        'on-demand with tool': '#FF9DA6',
    }
    markers = {
        'without tool': 'o',
        'with tool': 'o',
        'direct': 'o',
        'on-demand without tool': 'D',
        'on-demand with tool': 'D',
    }
    arrow_pairs = [
        ('without tool', 'with tool'),
        ('on-demand without tool', 'on-demand with tool'),
    ]
    fig, ax = plt.subplots(figsize=(13, 7.5))

    # Arrow from each without-tool point to its +tool twin.
    by_family = {}
    for point in points:
        by_family.setdefault(point['family'], []).append(point)
    for _family, group in by_family.items():
        for src_mode, dst_mode in arrow_pairs:
            src = next((p for p in group if p['mode'] == src_mode), None)
            dst = next((p for p in group if p['mode'] == dst_mode), None)
            if not src or not dst:
                continue
            ax.annotate(
                '',
                xy=(dst['cost_per_attempt'], dst['exec']),
                xytext=(src['cost_per_attempt'], src['exec']),
                arrowprops={
                    'arrowstyle': '->',
                    'color': '#888888',
                    'lw': 1.2,
                    'shrinkA': 6,
                    'shrinkB': 6,
                },
                zorder=2,
            )

    for point in points:
        mode = point['mode']
        ax.scatter(
            point['cost_per_attempt'], point['exec'], s=90,
            color=colors.get(mode, '#B279A2'),
            marker=markers.get(mode, 'o'),
            edgecolors='white', linewidths=0.6, zorder=3,
        )
        name = CHART_LABELS.get(point['label'], point['label'])
        x0, y0 = point['cost_per_attempt'], point['exec']
        if name in LABEL_XY:
            tx, ty, ha, va = LABEL_XY[name]
            ax.annotate(
                name,
                (x0, y0),
                xytext=(tx, ty),
                textcoords='data',
                fontsize=8.5, color='#222222', zorder=4,
                ha=ha, va=va, clip_on=False,
                arrowprops={
                    'arrowstyle': '-',
                    'color': '#999999',
                    'lw': 0.6,
                    'shrinkA': 0,
                    'shrinkB': 4,
                },
            )
        else:
            dx, dy = LABEL_OFFSETS.get(name, (8, 6))
            ax.annotate(
                name,
                (x0, y0),
                textcoords='offset points', xytext=(dx, dy),
                fontsize=8.5, color='#222222', zorder=4,
                ha='left' if dx >= 0 else 'right',
                va='bottom' if dy >= 0 else 'top',
                clip_on=False,
                arrowprops={
                    'arrowstyle': '-',
                    'color': '#999999',
                    'lw': 0.6,
                    'shrinkA': 0,
                    'shrinkB': 4,
                } if abs(dx) > 20 or abs(dy) > 20 else None,
            )

    if len(frontier) >= 2:
        ax.plot(
            [p['cost_per_attempt'] for p in frontier],
            [p['exec'] for p in frontier],
            color='#333333', linewidth=1.4, zorder=2,
        )

    xs = [p['cost_per_attempt'] for p in points if p['cost_per_attempt'] > 0]
    ys = [p['exec'] for p in points]
    ax.set_xscale('log')
    if xs:
        # Extra left room so long left-edge labels stay inside the axes.
        ax.set_xlim(min(xs) * 0.35, max(xs) * 1.55)
    ax.set_ylim(max(0, min(ys) - 8) if ys else 0, min(106, max(ys) + 14) if ys else 100)
    ax.set_xlabel('Cost per attempt (USD, log scale; serverless = tokens, Qwen = GPU while busy)')
    ax.set_ylabel('Execution match (%)')
    ax.set_title('Text-to-SQL: cost per attempt vs success')
    ax.grid(True, alpha=0.25, which='both')
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches='tight', pad_inches=0.45)
    plt.close(fig)
    return out_path

