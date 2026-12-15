"""Qwen3 0.6B on-demand agent with the text2sql-smi LoRA tool.

Qwen3 0.6B is not on serverless. This module creates a Minimal on-demand
deployment (1x H200 FP8), runs the same 100 held-out questions with and
without the text_to_sql tool, then expects the caller to delete the
deployment. Agent tokens are covered by GPU-second billing; LoRA tool
tokens are billed at GLM 5.3 Flash SMI rates.
"""
from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path

from text2sql_agent import (
    LORA_MAX_TOKENS,
    LORA_PRICE,
    run_one,
    tool_prompt,
    tool_use,
)
from text2sql_agent_baseline import price_usage, record_complete
from text2sql_smi import read_json, write_json

BASE_MODEL = 'accounts/fireworks/models/qwen3-0p6b'
DEPLOYMENT_ID = 'text2sql-qwen06-agent'
DEPLOYMENT_SHAPE = 'accounts/fireworks/deploymentShapes/qwen3-0p6b-minimal'
ARM = 'qwen3-0p6b'
LABEL = 'Qwen3 0.6B'

# Published On Demand H200 rate: https://fireworks.ai/pricing
GPU_USD_PER_HOUR = 8.0
GPU_TYPE = 'NVIDIA_H200_141GB'

# Wall-clock guess used only for the pre-spend estimate print.
EST_DEPLOY_MINUTES = 10
EST_RUN_MINUTES = 25


def deployment_model_id(account_id, deployment_id=DEPLOYMENT_ID):
    return f'accounts/{account_id}/deployments/{deployment_id}'


def make_spec(model_id):
    """Agent spec. tool_choice applies only when tools are passed."""
    return {
        'label': LABEL,
        'id': model_id,
        # Token rates unused for the agent bill; GPU-seconds cover inference.
        'input': 0.0,
        'cached': 0.0,
        'output': 0.0,
        'reasoning_effort': 'none',
        'max_tokens': 2048,
        'tool_choice': 'required',
    }


def pending(store, rows):
    jobs = []
    for mode in ('without_tool', 'with_tool'):
        key_arm = f'{ARM}:{mode}'
        saved = store.get(key_arm, {})
        for i, row in enumerate(rows):
            if record_complete(saved.get(str(i), {})):
                continue
            jobs.append((key_arm, mode, str(i), row))
    return jobs


def estimate_lora_cost(jobs):
    """Expected and ceiling LoRA token cost for remaining with-tool rows."""
    n_with = sum(1 for _k, mode, _i, _r in jobs if mode == 'with_tool')
    expected = n_with * (500 * LORA_PRICE['input'] + 400 * LORA_PRICE['output']) / 1_000_000
    ceiling = n_with * (500 * LORA_PRICE['input'] + LORA_MAX_TOKENS * LORA_PRICE['output']) / 1_000_000
    return n_with, expected, ceiling


def estimate_gpu_cost(minutes=EST_DEPLOY_MINUTES + EST_RUN_MINUTES):
    return (minutes / 60.0) * GPU_USD_PER_HOUR


def print_cost_estimate(jobs, gpu_minutes=None):
    gpu_minutes = EST_DEPLOY_MINUTES + EST_RUN_MINUTES if gpu_minutes is None else gpu_minutes
    gpu = estimate_gpu_cost(gpu_minutes)
    n_with, lora_exp, lora_cap = estimate_lora_cost(jobs)
    n_without = sum(1 for _k, mode, _i, _r in jobs if mode == 'without_tool')
    print(f'Remaining agent rows: {len(jobs)} ({n_without} without tool, {n_with} with tool)')
    print(
        f'On-demand GPU estimate: 1x H200 at ${GPU_USD_PER_HOUR:.2f}/hr for about '
        f'{gpu_minutes} minutes → about ${gpu:.2f} '
        f'(deploy ~{EST_DEPLOY_MINUTES} min + run ~{EST_RUN_MINUTES} min)'
    )
    print(
        f'LoRA tool tokens (GLM 5.3 Flash SMI): up to {n_with} calls, '
        f'about ${lora_exp:.3f} expected, ceiling ${lora_cap:.3f}'
    )
    print(f'Total expected (GPU + LoRA): about ${gpu + lora_exp:.2f}')
    return gpu, lora_exp, lora_cap


def get_deployment(fw, deployment_id=DEPLOYMENT_ID):
    try:
        return fw.deployments.get(deployment_id)
    except Exception as exc:
        if '404' in str(exc) or type(exc).__name__ == 'NotFoundError':
            return None
        raise


def ensure_deployment(fw, deployment_id=DEPLOYMENT_ID, expire_hours=2):
    """Create the Minimal deployment if missing, then wait until READY.

    Prints a GPU cost reminder before create. Sets expire_time so a forgotten
    teardown still stops billing.
    """
    existing = get_deployment(fw, deployment_id)
    if existing is not None and getattr(existing, 'state', None) not in {'DELETING', 'DELETED'}:
        print(f'Deployment already exists: {existing.name} ({existing.state})')
        return wait_until_ready(fw, deployment_id)

    gpu_est = estimate_gpu_cost(EST_DEPLOY_MINUTES + EST_RUN_MINUTES)
    print(
        f'About to create on-demand deployment {deployment_id} '
        f'({DEPLOYMENT_SHAPE}, 1x H200). '
        f'Expected GPU spend for this notebook: about ${gpu_est:.2f}. '
        f'Idle scale-to-zero after 1 hour; expire_time in {expire_hours}h as a backstop.',
        flush=True,
    )
    expire = datetime.now(timezone.utc) + timedelta(hours=expire_hours)
    created = fw.deployments.create(
        base_model=BASE_MODEL,
        deployment_id=deployment_id,
        deployment_shape=DEPLOYMENT_SHAPE,
        min_replica_count=1,
        max_replica_count=1,
        expire_time=expire.isoformat().replace('+00:00', 'Z'),
        display_name='text2sql Qwen3 0.6B agent',
        description='Temporary eval deployment for text2sql-smi Qwen agent notebook',
    )
    print(f'Created {created.name}; waiting for READY.', flush=True)
    return wait_until_ready(fw, deployment_id)


def wait_until_ready(fw, deployment_id=DEPLOYMENT_ID, timeout_s=45 * 60):
    started = time.monotonic()
    while True:
        dep = fw.deployments.get(deployment_id)
        state = getattr(dep, 'state', None)
        ready = 0
        stats = getattr(dep, 'replica_stats', None)
        if stats is not None:
            ready = int(getattr(stats, 'ready_replica_count', 0) or 0)
        elapsed = int(time.monotonic() - started)
        print(f'  {state}, ready_replicas={ready} after {elapsed}s', flush=True)
        if state == 'READY' and ready >= 1:
            return dep
        if state in {'FAILED', 'DELETED', 'DELETING'}:
            raise RuntimeError(f'Deployment {deployment_id} entered {state}')
        if elapsed >= timeout_s:
            raise RuntimeError(
                f'Deployment {deployment_id} not READY after {elapsed}s (state={state})'
            )
        time.sleep(15)


def delete_deployment(fw, deployment_id=DEPLOYMENT_ID):
    existing = get_deployment(fw, deployment_id)
    if existing is None:
        print(f'No deployment {deployment_id} to delete.')
        return None
    print(f'Deleting {existing.name} (was {existing.state})...', flush=True)
    # Recent inference blocks delete for an hour unless ignore_checks is set.
    fw.deployments.delete(deployment_id, ignore_checks=True)
    print('Delete requested. Confirm in the console that the deployment is gone.')
    return existing


def generate_missing(llm, path, cache_path, rows, spec, lora_model, lora_system, workers=4):
    path = Path(path)
    cache_path = Path(cache_path)
    store = read_json(path, {})
    cache = read_json(cache_path, {})
    lock = threading.Lock()
    jobs = pending(store, rows)
    print_cost_estimate(jobs)
    if not jobs:
        return store

    def one(job):
        key_arm, mode, key, row = job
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
                if done % 10 == 0 or done == len(jobs):
                    print(f'  saved {done}/{len(jobs)}', flush=True)
    write_json(path, store)
    write_json(cache_path, cache)
    if errors:
        raise RuntimeError(
            f'{len(errors)} agent rows failed. Rerun this cell to retry them. '
            f'First error: {errors[0]}'
        )
    return store


def predictions(store, mode):
    return {key: rec.get('sql', '') for key, rec in store.get(f'{ARM}:{mode}', {}).items()}


def billed_lora_cost(store):
    prompt = cached = completion = 0
    for mode in ('without_tool', 'with_tool'):
        for rec in store.get(f'{ARM}:{mode}', {}).values():
            prompt += rec.get('lora_prompt_tokens', 0)
            cached += rec.get('lora_cached_tokens', 0)
            completion += rec.get('lora_completion_tokens', 0)
    cost = price_usage(
        prompt, cached, completion,
        LORA_PRICE['input'], LORA_PRICE['cached'], LORA_PRICE['output'],
    )
    return cost, prompt, cached, completion


def agent_token_totals(store):
    prompt = cached = completion = 0
    for mode in ('without_tool', 'with_tool'):
        for rec in store.get(f'{ARM}:{mode}', {}).values():
            prompt += rec.get('prompt_tokens', 0)
            cached += rec.get('cached_tokens', 0)
            completion += rec.get('completion_tokens', 0)
    return prompt, cached, completion


def gpu_cost_from_seconds(seconds):
    return (seconds / 3600.0) * GPU_USD_PER_HOUR
