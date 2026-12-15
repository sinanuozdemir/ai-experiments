"""Helpers for the text-to-SQL SMI notebook: data, execution scoring, cached generation."""
import json
import random
import re
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from datasets import load_dataset

LEAN = 'Write a SQL query that answers the question. Reply with the query only.'
RICH = (
    'Write one SQLite query that answers the question using only the given schema. '
    'Output only the SQL, no code fence, no explanation. '
    'Use the exact table and column names from the CREATE TABLE statements.'
)


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding='utf-8')
    tmp.replace(path)


def read_json(path, default):
    path = Path(path)
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else default


def build_splits(n_train=800, n_eval=100, seed=7):
    data = load_dataset('b-mc2/sql-create-context', split='train')
    order = list(range(len(data)))
    random.Random(seed).shuffle(order)
    rows = []
    for index in order:
        row = data[index]
        schema, question, gold = row['context'].strip(), row['question'].strip(), row['answer'].strip()
        if not schema or not question or not gold.upper().startswith(('SELECT', 'WITH')):
            continue
        user = f'Schema:\n{schema}\n\nQuestion: {question}'
        item = {'input': user, 'schema': schema, 'question': question, 'gold': gold}
        if executes(schema, gold, question) is None:
            continue
        rows.append(item)
        if len(rows) >= n_train + n_eval + 3:
            break
    if len(rows) < n_train + n_eval + 3:
        raise RuntimeError(f'Only found {len(rows)} executable SQL rows.')
    shots, rest = rows[:3], rows[3:]
    return shots, rest[:n_train], rest[n_train:n_train + n_eval]


def rich_prompt(shots):
    examples = '\n\n'.join(f"{row['input']}\nSQL:\n{row['gold']}" for row in shots)
    return RICH + '\n\nExamples:\n' + examples


def write_train_jsonl(path, train):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as handle:
        for row in train:
            handle.write(json.dumps({'messages': [
                {'role': 'system', 'content': LEAN},
                {'role': 'user', 'content': row['input']},
                {'role': 'assistant', 'content': row['gold']},
            ]}, ensure_ascii=False) + '\n')


def extract_sql(text):
    text = (text or '').strip()
    fence = re.search(r'```(?:sql)?\s*(.*?)```', text, re.S | re.I)
    if fence:
        text = fence.group(1).strip()
    match = re.search(r'\b(SELECT|WITH)\b.*', text, re.S | re.I)
    sql = (match.group(0) if match else text).strip()
    return sql.split(';')[0].strip()


def norm_sql(text):
    sql = extract_sql(text).lower().replace('"', "'")
    sql = re.sub(r'\s+', ' ', sql).strip().rstrip(';')
    return sql


def parse_tables(schema):
    tables = []
    for match in re.finditer(r'CREATE TABLE\s+["`]?(\w+)["`]?\s*\((.*?)\)', schema, re.I | re.S):
        cols = []
        for part in match.group(2).split(','):
            bits = part.strip().split()
            if bits:
                cols.append((bits[0].strip('"`'), bits[1].upper() if len(bits) > 1 else 'VARCHAR'))
        if cols:
            tables.append((match.group(1), cols))
    return tables


def literals(text):
    found = []
    for a, b, n in re.findall(r"'([^']*)'|\"([^\"]*)\"|\b(\d+(?:\.\d+)?)\b", text):
        found.append(a or b or n)
    return found


def seed_db(schema, question, gold):
    tables = parse_tables(schema)
    if not tables:
        return None
    conn = sqlite3.connect(':memory:')
    try:
        conn.executescript(schema if schema.endswith(';') else schema + ';')
    except sqlite3.Error:
        conn.close()
        return None
    pool = literals(question + ' ' + gold) or ['alpha', 'beta']
    for name, cols in tables:
        for i in range(8):
            values = []
            for col, typ in cols:
                if 'INT' in typ or 'REAL' in typ or 'NUM' in typ or 'DEC' in typ:
                    nums = [x for x in pool if re.fullmatch(r'\d+(?:\.\d+)?', str(x))]
                    values.append(nums[i % len(nums)] if nums else str(i + 1))
                else:
                    values.append(pool[i % len(pool)] if i < len(pool) else f'{col}_{i}')
            placeholders = ','.join('?' for _ in cols)
            try:
                conn.execute(f'INSERT INTO {name} ({",".join(c for c, _ in cols)}) VALUES ({placeholders})', values)
            except sqlite3.Error:
                try:
                    conn.execute(f'INSERT INTO {name} VALUES ({placeholders})', values)
                except sqlite3.Error:
                    pass
    conn.commit()
    return conn


def run_sql(conn, sql):
    cur = conn.execute(sql)
    rows = cur.fetchall()
    return [tuple('' if v is None else str(v) for v in row) for row in rows]


def executes(schema, sql, question):
    conn = seed_db(schema, question, sql)
    if conn is None:
        return None
    try:
        return run_sql(conn, sql)
    except sqlite3.Error:
        return None
    finally:
        conn.close()


def execution_match(schema, question, gold, pred):
    gold_rows = executes(schema, gold, question)
    if gold_rows is None:
        return None
    conn = seed_db(schema, question, gold)
    if conn is None:
        return False
    try:
        pred_rows = run_sql(conn, extract_sql(pred))
    except sqlite3.Error:
        return False
    finally:
        conn.close()
    ordered = bool(re.search(r'\border\s+by\b', gold, re.I))
    if ordered:
        return pred_rows == gold_rows
    return sorted(pred_rows) == sorted(gold_rows)


def chat(llm, model, system, user, max_tokens=None, reasoning_effort=None):
    is_deepseek = 'deepseek' in model.lower()
    if reasoning_effort is None:
        reasoning_effort = 'none' if is_deepseek else 'high'
    if max_tokens is None:
        max_tokens = 400 if is_deepseek else 2048
    last = None
    for attempt in range(6):
        try:
            resp = llm.chat.completions.create(
                model=model, max_tokens=max_tokens, reasoning_effort=reasoning_effort,
                messages=[{'role': 'system', 'content': system}, {'role': 'user', 'content': user}],
            )
            text = (resp.choices[0].message.content or '').strip()
            if text:
                return text
            last = RuntimeError(f'{model} returned empty content')
        except Exception as exc:
            last = exc
            message = str(exc)
            if '404' not in message and '429' not in message and '500' not in message and '503' not in message:
                raise
        time.sleep(min(20, 2 ** attempt))
    raise RuntimeError(f'{model} failed after retries: {last}')


def generate_missing(llm, path, rows, arms, workers=8):
    path = Path(path)
    store = read_json(path, {})
    jobs = []
    for i, row in enumerate(rows):
        key = str(i)
        store.setdefault(key, {})
        for arm, (model, system) in arms.items():
            if store[key].get(arm):
                continue
            jobs.append((key, arm, model, system, row['input']))
    print(f'Generation calls remaining: {len(jobs)}')
    if not jobs:
        return store

    def one(job):
        key, arm, model, system, user = job
        return key, arm, extract_sql(chat(llm, model, system, user))

    done = 0
    with ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(one, job) for job in jobs]
        for fut in as_completed(futures):
            key, arm, text = fut.result()
            store[key][arm] = text
            done += 1
            if done % 20 == 0 or done == len(jobs):
                write_json(path, store)
                print(f'  saved {done}/{len(jobs)}', flush=True)
    write_json(path, store)
    return store


def score_rows(rows, preds, arms):
    summary = {}
    for arm in arms:
        exec_hits, exact_hits, n = 0, 0, 0
        for i, row in enumerate(rows):
            pred = preds.get(str(i), {}).get(arm, '')
            n += 1
            if execution_match(row['schema'], row['question'], row['gold'], pred):
                exec_hits += 1
            if norm_sql(pred) == norm_sql(row['gold']):
                exact_hits += 1
        summary[arm] = {
            'exec': 100 * exec_hits / n,
            'exact': 100 * exact_hits / n,
            'n': n,
        }
    return summary
