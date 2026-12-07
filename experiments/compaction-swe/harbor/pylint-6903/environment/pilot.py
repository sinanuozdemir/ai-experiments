"""Validate or replay one pinned Compact-Bench checkpoint in Harbor."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path('/bench')
INSTANCE = 'pylint-dev__pylint-6903'
REVISION = 'ff20521e6a2293ba74317efb076f0c338ca5fb6b'
OUTPUT = Path('/tmp/compactbench-results')
REWARD = Path('/tmp/compactbench-reward.json')


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def smoke():
    os.environ['CB_DATA_REVISION'] = REVISION
    sys.path.insert(0, str(ROOT / 'harness'))
    from cb_data import ensure_data
    import e1_runner as runner

    inst = next(row for row in read_json(Path(ensure_data('e1/instances.json')))
                if row['instance_id'] == INSTANCE)
    root, venv = runner.setup_instance(inst)
    tests = runner.resolve_f2p(inst, root)
    if not tests:
        raise RuntimeError('No FAIL_TO_PASS tests resolved')
    runner.force_state(venv, root)
    passed, _ = runner.run_tests(root, venv, tests)
    if passed:
        raise RuntimeError('Pristine repository unexpectedly passes FAIL_TO_PASS')
    history, _, checkout, _ = runner.phase_a_state(inst, root, venv)
    if not isinstance(history, list) or not history:
        raise RuntimeError('Frozen conversation history is missing')
    runner.force_state(venv, checkout)
    snapshot_pass, _ = runner.run_tests(checkout, venv, tests)
    print(f'Loaded {len(history)} frozen messages; FAIL_TO_PASS: {tests}')
    print(f'Pristine repository: fail as expected. Frozen snapshot pass: {snapshot_pass}.')
    return {'checkpoint_smoke': 1, 'snapshot_already_passes': int(snapshot_pass)}


def live(summarizer):
    subprocess.run([
        sys.executable, str(ROOT / 'run.py'), '--track', 'task',
        '--instance', INSTANCE, '--rounds', '1', '--prompt', 'claude',
        '--revision', REVISION, '--output', str(OUTPUT), f'--model={summarizer}',
    ], cwd=ROOT, check=True)
    baselines = list(OUTPUT.glob(f'*/task/{INSTANCE}__baseline.json'))
    summaries = list(OUTPUT.glob(f'*/task/{INSTANCE}__xb-*.claude.json'))
    if len(baselines) != 1 or len(summaries) != 1:
        raise RuntimeError('Expected exactly one PRE and one POST result')
    pre = read_json(baselines[0])
    post = read_json(summaries[0])
    if post['backbone'] != summarizer or pre['f2p'] != post['f2p']:
        raise RuntimeError('Runner returned unexpected model or mismatched tests')
    if type(pre['pre_pass']) is not bool or type(post['post_pass']) is not bool:
        raise RuntimeError('Runner did not return binary results')
    print(f"Full history pass: {pre['pre_pass']}; compacted history pass: {post['post_pass']}")
    return {'full_history_pass': int(pre['pre_pass']),
            'summary_pass': int(post['post_pass']),
            'summary_chars': len(post['S'])}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--smoke', action='store_true')
    mode.add_argument('--summarizer')
    args = parser.parse_args()
    REWARD.unlink(missing_ok=True)
    os.environ['CB_REGENERATE_STATE'] = '0'
    metrics = smoke() if args.smoke else live(args.summarizer)
    REWARD.write_text(json.dumps(metrics) + '\n', encoding='utf-8')
