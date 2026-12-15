"""Agent runs for the four small models, with and without the text-to-SQL LoRA tool."""
import hashlib
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from text2sql_agent_baseline import MODELS, price_usage, record_complete, usage_from_response
from text2sql_smi import RICH, extract_sql, read_json, write_json

LORA_PRICE = {'input': 0.15, 'cached': 0.03, 'output': 0.50}

TOOL = {
    'type': 'function',
    'function': {
        'name': 'text_to_sql',
        'description': (
            'Write one SQLite query for a table schema and an English question. '
            'Pass the schema and the question unchanged. Returns the SQL.'
        ),
        'parameters': {
            'type': 'object',
            'properties': {
                'schema': {
                    'type': 'string',
                    'description': 'The CREATE TABLE statements, copied from the user message.',
                },
                'question': {
                    'type': 'string',
                    'description': 'The English question, copied from the user message.',
                },
            },
            'required': ['schema', 'question'],
        },
    },
}

WITHOUT_TOOL_SYSTEM = (
    'You answer questions about a database schema. '
    'Write one SQLite query that answers the question using only the given schema. '
    'Reply with the SQL only, no code fence and no explanation. '
    'Use the exact table and column names from the CREATE TABLE statements.'
)

WITH_TOOL_SYSTEM = (
    'You answer questions about a database schema. '
    'You have a text_to_sql tool that writes SQLite for a schema and a question. '
    'Call text_to_sql with the schema and the question copied unchanged from the user message. '
    'After the tool returns, reply with that SQL only, no code fence and no explanation. '
    'If you do not call the tool, reply with the SQL only.'
)

MAX_TURNS = 4
LORA_MAX_TOKENS = 2048


def tool_prompt(shots):
    examples = '\n\n'.join(f"{row['input']}\nSQL:\n{row['gold']}" for row in shots)
    return RICH + '\n\nExamples:\n' + examples


def _usage(resp):
    return usage_from_response(resp)


def _add_usage(total, piece):
    total['prompt_tokens'] += piece['prompt_tokens']
    total['cached_tokens'] += piece.get('cached_tokens', 0)
    total['completion_tokens'] += piece['completion_tokens']
    return total


def _dump_message(message):
    content = getattr(message, 'content', None)
    dumped = {'role': 'assistant', 'content': content if content is not None else ''}
    reasoning = getattr(message, 'reasoning_content', None)
    if reasoning:
        dumped['reasoning_content'] = reasoning
    calls = getattr(message, 'tool_calls', None) or []
    if calls:
        dumped['tool_calls'] = [
            {
                'id': call.id,
                'type': 'function',
                'function': {'name': call.function.name, 'arguments': call.function.arguments},
            }
            for call in calls
        ]
    return dumped


def _create(llm, spec, messages, tools=None):
    effort = spec.get('reasoning_effort')
    drop_effort = False
    last = None
    for attempt in range(6):
        kwargs = {
            'model': spec['id'],
            'max_tokens': spec['max_tokens'],
            'temperature': 0.2,
            'messages': messages,
        }
        if effort and not drop_effort:
            kwargs['reasoning_effort'] = effort
        if tools:
            kwargs['tools'] = tools
            kwargs['tool_choice'] = spec.get('tool_choice', 'auto')
        try:
            return llm.chat.completions.create(**kwargs)
        except Exception as exc:
            last = exc
            message = str(exc)
            if effort and not drop_effort and 'reasoning_effort' in message:
                drop_effort = True
                continue
            retryable = any(code in message for code in ('404', '429', '500', '502', '503'))
            if not retryable:
                raise
        time.sleep(min(20, 2 ** attempt))
    raise RuntimeError(f"{spec['id']} failed after retries: {last}")


def call_lora(llm, model, system, schema, question):
    user = f'Schema:\n{schema}\n\nQuestion: {question}'
    last = None
    for attempt in range(6):
        try:
            resp = llm.chat.completions.create(
                model=model,
                max_tokens=LORA_MAX_TOKENS,
                reasoning_effort='high',
                messages=[
                    {'role': 'system', 'content': system},
                    {'role': 'user', 'content': user},
                ],
            )
            text = (resp.choices[0].message.content or '').strip()
            if not text:
                text = (getattr(resp.choices[0].message, 'reasoning_content', None) or '').strip()
            if text:
                return extract_sql(text), _usage(resp)
            last = RuntimeError(f'{model} returned empty content')
        except Exception as exc:
            last = exc
            message = str(exc)
            retryable = any(code in message for code in ('404', '429', '500', '502', '503'))
            if not retryable and 'empty content' not in message:
                raise
        time.sleep(min(20, 2 ** attempt))
    raise RuntimeError(f'{model} failed after retries: {last}')


def _cache_key(schema, question, system):
    blob = json.dumps({'schema': schema, 'question': question, 'system': system}, ensure_ascii=False)
    return hashlib.sha256(blob.encode()).hexdigest()


def lookup_tool(llm, lora_model, system, schema, question, cache, lock):
    key = _cache_key(schema, question, system)
    with lock:
        hit = cache.get(key)
    if hit:
        return hit['sql'], {'prompt_tokens': 0, 'cached_tokens': 0, 'completion_tokens': 0}
    sql, usage = call_lora(llm, lora_model, system, schema, question)
    with lock:
        cache[key] = {'sql': sql}
    return sql, usage


def _parse_args(raw):
    try:
        data = json.loads(raw or '{}')
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    return data


def run_one(llm, spec, row, with_tool, lora_model, lora_system, cache, lock):
    system = WITH_TOOL_SYSTEM if with_tool else WITHOUT_TOOL_SYSTEM
    messages = [
        {'role': 'system', 'content': system},
        {'role': 'user', 'content': row['input']},
    ]
    usage = {'prompt_tokens': 0, 'cached_tokens': 0, 'completion_tokens': 0}
    lora_usage = {'prompt_tokens': 0, 'cached_tokens': 0, 'completion_tokens': 0}
    tool_sqls = []
    tool_calls = 0
    final = ''
    for _turn in range(MAX_TURNS):
        resp = _create(llm, spec, messages, tools=[TOOL] if with_tool else None)
        _add_usage(usage, _usage(resp))
        message = resp.choices[0].message
        calls = list(getattr(message, 'tool_calls', None) or [])
        if with_tool and calls:
            messages.append(_dump_message(message))
            for call in calls:
                tool_calls += 1
                args = _parse_args(call.function.arguments) or {}
                schema = str(args.get('schema') or row['schema']).strip() or row['schema']
                question = str(args.get('question') or row['question']).strip() or row['question']
                if call.function.name != 'text_to_sql':
                    result = 'Unknown tool. Call text_to_sql.'
                else:
                    sql, piece = lookup_tool(
                        llm, lora_model, lora_system, schema, question, cache, lock,
                    )
                    _add_usage(lora_usage, piece)
                    tool_sqls.append(sql)
                    result = sql
                messages.append({
                    'role': 'tool',
                    'tool_call_id': call.id,
                    'content': result,
                })
            continue
        final = (message.content or '').strip()
        if not final:
            final = (getattr(message, 'reasoning_content', None) or '').strip()
        break
    sql = extract_sql(final) if final else ''
    looks_sql = sql.upper().startswith(('SELECT', 'WITH'))
    if tool_sqls and not looks_sql:
        sql = tool_sqls[-1]
    return {
        'done': True,
        'sql': sql,
        'raw': final,
        'tool_calls': tool_calls,
        'tool_sql': tool_sqls[-1] if tool_sqls else '',
        'prompt_tokens': usage['prompt_tokens'],
        'cached_tokens': usage['cached_tokens'],
        'completion_tokens': usage['completion_tokens'],
        'lora_prompt_tokens': lora_usage['prompt_tokens'],
        'lora_cached_tokens': lora_usage['cached_tokens'],
        'lora_completion_tokens': lora_usage['completion_tokens'],
    }


def pending(store, rows):
    jobs = []
    for arm_name, spec in MODELS.items():
        for mode in ('without_tool', 'with_tool'):
            key_arm = f'{arm_name}:{mode}'
            saved = store.get(key_arm, {})
            for i, row in enumerate(rows):
                if record_complete(saved.get(str(i), {})):
                    continue
                jobs.append((key_arm, spec, mode, str(i), row))
    return jobs


def estimate_cost(jobs):
    """Expected and ceiling cost for the remaining agent rows."""
    expected = 0.0
    ceiling = 0.0
    by = {}
    for _key, spec, mode, _i, _row in jobs:
        label = spec['label']
        by.setdefault(label, {'spec': spec, 'without_tool': 0, 'with_tool': 0})
        by[label][mode] += 1
    lines = []
    lora_calls = 0
    for label, counts in by.items():
        spec = counts['spec']
        n_without = counts['without_tool']
        n_with = counts['with_tool']
        exp_without = n_without * (450 * spec['input'] + 400 * spec['output']) / 1_000_000
        cap_without = n_without * (450 * spec['input'] + spec['max_tokens'] * spec['output']) / 1_000_000
        exp_with = n_with * (1400 * spec['input'] + 550 * spec['output']) / 1_000_000
        cap_with = n_with * 2 * (900 * spec['input'] + spec['max_tokens'] * spec['output']) / 1_000_000
        expected += exp_without + exp_with
        ceiling += cap_without + cap_with
        lora_calls += n_with
        lines.append(
            f"  {label}: {n_without} without the tool, {n_with} with the tool, "
            f"about ${exp_without + exp_with:.3f} expected"
        )
    lora_exp = lora_calls * (500 * LORA_PRICE['input'] + 400 * LORA_PRICE['output']) / 1_000_000
    lora_cap = lora_calls * (500 * LORA_PRICE['input'] + LORA_MAX_TOKENS * LORA_PRICE['output']) / 1_000_000
    expected += lora_exp
    ceiling += lora_cap
    if lora_calls:
        lines.append(f'  LoRA tool calls: up to {lora_calls}, about ${lora_exp:.3f} expected')
    return expected, ceiling, lines


def generate_missing(llm, path, cache_path, rows, lora_model, lora_system, workers=6):
    path = Path(path)
    cache_path = Path(cache_path)
    store = read_json(path, {})
    cache = read_json(cache_path, {})
    lock = threading.Lock()
    jobs = pending(store, rows)
    expected, ceiling, lines = estimate_cost(jobs)
    print(f'Agent rows remaining: {len(jobs)}')
    print(f'Estimated cost for the remaining rows: about ${expected:.3f}, ceiling ${ceiling:.3f}')
    for line in lines:
        print(line)
    if not jobs:
        return store

    def one(job):
        key_arm, spec, mode, key, row = job
        record = run_one(
            llm, spec, row, mode == 'with_tool', lora_model, lora_system, cache, lock,
        )
        return key_arm, key, record

    done = 0
    errors = []
    with ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(one, job) for job in jobs]
        for fut in as_completed(futures):
            try:
                key_arm, key, record = fut.result()
            except Exception as exc:
                errors.append(exc)
                continue
            with lock:
                store.setdefault(key_arm, {})
                store[key_arm][key] = record
                done += 1
                write_json(path, store)
                write_json(cache_path, cache)
                if done % 20 == 0 or done == len(jobs):
                    print(f'  saved {done}/{len(jobs)}', flush=True)
    write_json(path, store)
    write_json(cache_path, cache)
    if errors:
        raise RuntimeError(
            f'{len(errors)} agent rows failed. Rerun this cell to retry them. First error: {errors[0]}'
        )
    return store


def predictions(store, key_arm):
    return {key: rec.get('sql', '') for key, rec in store.get(key_arm, {}).items()}


def billed_cost(store):
    total = 0.0
    rows = []
    lora_prompt = lora_cached = lora_completion = 0
    for arm_name, spec in MODELS.items():
        for mode in ('without_tool', 'with_tool'):
            prompt = cached = completion = 0
            for rec in store.get(f'{arm_name}:{mode}', {}).values():
                prompt += rec.get('prompt_tokens', 0)
                cached += rec.get('cached_tokens', 0)
                completion += rec.get('completion_tokens', 0)
                lora_prompt += rec.get('lora_prompt_tokens', 0)
                lora_cached += rec.get('lora_cached_tokens', 0)
                lora_completion += rec.get('lora_completion_tokens', 0)
            cost = price_usage(
                prompt, cached, completion, spec['input'], spec['cached'], spec['output'],
            )
            total += cost
            rows.append((f"{spec['label']}, {mode.replace('_', ' ')}", prompt, cached, completion, cost))
    lora_cost = price_usage(
        lora_prompt, lora_cached, lora_completion,
        LORA_PRICE['input'], LORA_PRICE['cached'], LORA_PRICE['output'],
    )
    total += lora_cost
    rows.append(('LoRA tool', lora_prompt, lora_cached, lora_completion, lora_cost))
    return total, rows


def tool_use(store, arm_name):
    recs = store.get(f'{arm_name}:with_tool', {})
    if not recs:
        return 0, 0
    used = sum(1 for rec in recs.values() if rec.get('tool_calls'))
    return used, len(recs)
