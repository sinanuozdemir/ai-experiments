"""No-tool baselines for serverless small models on the text-to-SQL held-out set."""
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from text2sql_smi import extract_sql, read_json, write_json

# Standard serverless prices, USD per 1M tokens: input, cached input, output.
# https://docs.fireworks.ai/serverless/pricing
MODELS = {
    'inkling-2-small': {
        'label': 'Inkling 2 Small',
        'id': 'accounts/fireworks/models/inkling-2-small',
        'input': 0.30,
        'cached': 0.03,
        'output': 1.00,
        'reasoning_effort': 'high',
        'max_tokens': 2048,
    },
    'inkling-2-mini': {
        'label': 'Inkling 2 Mini',
        'id': 'accounts/fireworks/models/inkling-2-mini',
        'input': 0.15,
        'cached': 0.015,
        'output': 0.50,
        'reasoning_effort': 'high',
        'max_tokens': 2048,
    },
    'hy4-flash': {
        'label': 'HY4 Flash',
        'id': 'accounts/fireworks/models/hy4-flash',
        'input': 0.07,
        'cached': 0.003,
        'output': 0.281,
        'reasoning_effort': 'low',
        'max_tokens': 2048,
    },
    'nemotron-lightning': {
        'label': 'Nemotron 3.5 Lightning',
        'id': 'accounts/fireworks/models/nemotron-lightning-3p5-30b-a3b',
        'input': 0.05,
        'cached': 0.01,
        'output': 0.20,
        'reasoning_effort': 'low',
        'max_tokens': 2048,
    },
}

# Rough tokens for a cost estimate before any call. Input covers the detailed
# prompt, three examples, and one schema-plus-question. Output covers thinking
# plus the SQL. The ceiling prices every call at max_tokens.
EST_INPUT_TOKENS = 500
EST_OUTPUT_TOKENS = 700


def _get(obj, key, default=None):
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def usage_from_response(resp):
    """Pull prompt, cached-input, and completion tokens from a chat response."""
    usage = _get(resp, 'usage')
    if usage is None:
        return {'prompt_tokens': 0, 'cached_tokens': 0, 'completion_tokens': 0}
    prompt = int(_get(usage, 'prompt_tokens', 0) or 0)
    completion = int(_get(usage, 'completion_tokens', 0) or 0)
    details = _get(usage, 'prompt_tokens_details')
    cached = int(_get(details, 'cached_tokens', 0) or 0) if details is not None else 0
    if not cached:
        cached = int(_get(usage, 'cached_prompt_tokens', 0) or 0)
    cached = min(max(cached, 0), prompt)
    return {
        'prompt_tokens': prompt,
        'cached_tokens': cached,
        'completion_tokens': completion,
    }


def price_usage(prompt_tokens, cached_tokens, completion_tokens, input_rate, cached_rate, output_rate):
    """USD for one usage blob. Uncached input = prompt - cached."""
    cached = min(max(int(cached_tokens or 0), 0), int(prompt_tokens or 0))
    uncached = max(int(prompt_tokens or 0) - cached, 0)
    return (
        uncached * input_rate
        + cached * cached_rate
        + int(completion_tokens or 0) * output_rate
    ) / 1_000_000


def record_complete(rec):
    return bool(rec) and rec.get('done') and 'cached_tokens' in rec


def pending_jobs(store, rows, models=None):
    models = models or MODELS
    jobs = []
    for arm, spec in models.items():
        saved = store.get(arm, {})
        for i, row in enumerate(rows):
            if record_complete(saved.get(str(i), {})):
                continue
            jobs.append((arm, spec, str(i), row['input']))
    return jobs


def estimate_cost(jobs, models=None):
    models = models or MODELS
    by_arm = {}
    for arm, spec, _key, _user in jobs:
        by_arm[arm] = by_arm.get(arm, 0) + 1
    expected = 0.0
    ceiling = 0.0
    lines = []
    for arm, n in by_arm.items():
        spec = models[arm]
        exp = n * (EST_INPUT_TOKENS * spec['input'] + EST_OUTPUT_TOKENS * spec['output']) / 1_000_000
        cap = n * (EST_INPUT_TOKENS * spec['input'] + spec['max_tokens'] * spec['output']) / 1_000_000
        expected += exp
        ceiling += cap
        lines.append(
            f"  {spec['label']}: {n} calls, about ${exp:.3f} expected, ${cap:.3f} if every call hits max_tokens"
        )
    return expected, ceiling, lines


def _usage(resp):
    return usage_from_response(resp)


def _message_text(message):
    content = (getattr(message, 'content', None) or '').strip()
    if content:
        return content
    reasoning = (getattr(message, 'reasoning_content', None) or '').strip()
    return reasoning


def chat_sql(llm, spec, system, user):
    """Call one model and return extracted SQL plus token usage."""
    effort = spec.get('reasoning_effort')
    drop_effort = False
    last = None
    for attempt in range(6):
        kwargs = {
            'model': spec['id'],
            'max_tokens': spec['max_tokens'],
            'messages': [
                {'role': 'system', 'content': system},
                {'role': 'user', 'content': user},
            ],
        }
        if effort and not drop_effort:
            kwargs['reasoning_effort'] = effort
        try:
            resp = llm.chat.completions.create(**kwargs)
            text = _message_text(resp.choices[0].message)
            usage = _usage(resp)
            if text:
                return extract_sql(text), text, usage
            last = RuntimeError(f"{spec['id']} returned empty content")
        except Exception as exc:
            last = exc
            message = str(exc)
            if effort and not drop_effort and 'reasoning' in message.lower() and '400' in message:
                drop_effort = True
                continue
            retryable = any(code in message for code in ('404', '429', '500', '502', '503'))
            if not retryable and 'empty content' not in message:
                # A rejected reasoning field can arrive without the word 400 in some clients.
                if effort and not drop_effort and 'reasoning_effort' in message:
                    drop_effort = True
                    continue
                raise
        time.sleep(min(20, 2 ** attempt))
    raise RuntimeError(f"{spec['id']} failed after retries: {last}")


def generate_missing(llm, path, rows, system, workers=8, models=None):
    path = Path(path)
    models = models or MODELS
    store = read_json(path, {})
    jobs = pending_jobs(store, rows, models)
    expected, ceiling, lines = estimate_cost(jobs, models)
    print(f'Generation calls remaining: {len(jobs)}')
    print(f'Estimated cost for the remaining calls: about ${expected:.3f}, ceiling ${ceiling:.3f}')
    for line in lines:
        print(line)
    if not jobs:
        return store

    def one(job):
        arm, spec, key, user = job
        sql, raw, usage = chat_sql(llm, spec, system, user)
        return arm, key, sql, raw, usage

    done = 0
    errors = []
    with ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(one, job) for job in jobs]
        for fut in as_completed(futures):
            try:
                arm, key, sql, raw, usage = fut.result()
            except Exception as exc:
                errors.append(exc)
                continue
            store.setdefault(arm, {})
            store[arm][key] = {
                'done': True,
                'sql': sql,
                'raw': raw,
                'prompt_tokens': usage['prompt_tokens'],
                'cached_tokens': usage['cached_tokens'],
                'completion_tokens': usage['completion_tokens'],
            }
            done += 1
            write_json(path, store)
            if done % 20 == 0 or done == len(jobs):
                print(f'  saved {done}/{len(jobs)}', flush=True)
    write_json(path, store)
    if errors:
        raise RuntimeError(f'{len(errors)} generation calls failed. Rerun this cell to retry them. First error: {errors[0]}')
    return store


def predictions(store, arm):
    return {key: rec.get('sql', '') for key, rec in store.get(arm, {}).items()}


def score_arm(rows, preds):
    from text2sql_smi import execution_match, norm_sql

    exec_hits, exact_hits, n = 0, 0, 0
    misses = []
    for i, row in enumerate(rows):
        pred = preds.get(str(i), '')
        n += 1
        matched = bool(execution_match(row['schema'], row['question'], row['gold'], pred))
        if matched:
            exec_hits += 1
        else:
            misses.append(i)
        if norm_sql(pred) == norm_sql(row['gold']):
            exact_hits += 1
    return {
        'exec': 100 * exec_hits / n if n else 0,
        'exact': 100 * exact_hits / n if n else 0,
        'n': n,
        'misses': misses,
    }


def billed_cost(store, models=None):
    models = models or MODELS
    total = 0.0
    rows = []
    for arm, spec in models.items():
        prompt = cached = completion = 0
        for rec in store.get(arm, {}).values():
            prompt += rec.get('prompt_tokens', 0)
            cached += rec.get('cached_tokens', 0)
            completion += rec.get('completion_tokens', 0)
        cost = price_usage(prompt, cached, completion, spec['input'], spec['cached'], spec['output'])
        total += cost
        rows.append((spec['label'], prompt, cached, completion, cost))
    return total, rows
