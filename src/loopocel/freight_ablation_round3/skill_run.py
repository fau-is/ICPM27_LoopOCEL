"""Frozen skill-only extension of the existing narrow-disclosure freight cells.

Original generation modules remain byte-identical. A fresh worker appends one
fixed Markdown skill to the original system Instruction and runs one scheduled
trajectory. Failed attempts are retained, never replaced. Dedicated provider
executors wait for the corresponding original 80-slot batch before inference.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from loopocel.freight_ablation_round3 import run as base
from loopocel.freight_ablation_round3.verify import verify

SKILL_PATH = ROOT / 'src/loopocel/freight_ablation_round3/skills/freight-recovery/SKILL.md'
DELIMITER = '\n\n# Freight recovery guidance\n\n'
ORIGINAL_SYSTEM = base.SYSTEM
VERSION = 'freight-multiturn-skill-extension/1'


def require(value, message):
    if not value:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_bytes())


def text_sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def write(path, data):
    base.write(Path(path), data)


def source_paths(baseline):
    paths = [ROOT / name for name in baseline['source_hashes']]
    paths += [Path(__file__).resolve(), SKILL_PATH,
              ROOT / 'src/loopocel/freight_ablation_round3/verify.py',
              ROOT / 'src/loopocel/freight_ablation_round3/execute.py',
              ROOT / 'src/loopocel/freight_round1/verify.py',
              ROOT / 'src/loopocel/freight_round1/ocel20-schema-json.json']
    analyzer = ROOT / 'src/loopocel/freight_ablation_round3/analyze_skill.py'
    if analyzer.is_file():
        paths.append(analyzer)
    return sorted(set(paths))


def prepare(root, baseline_root):
    """Freeze 80 paired guided slots; copies cases/checkpoints without regeneration."""
    root, baseline_root = Path(root).resolve(), Path(baseline_root).resolve()
    require(not (root / 'study-protocol.json').exists(), 'Extension is already frozen')
    require(root != baseline_root, 'Extension must have a separate evidence root')
    baseline_path = baseline_root / 'study-protocol.json'
    baseline = read(baseline_path)
    require(baseline['formal_trajectories'] == 160 and baseline['per_model_condition'] == 20,
            'Expected original 160-slot/20-per-cell baseline')
    for name, expected in baseline['source_hashes'].items():
        require(base.sha(ROOT / name) == expected, f'Original frozen source changed: {name}')
    require(SKILL_PATH.is_file(), 'Final skill Markdown must exist before preparation')
    raw_skill = SKILL_PATH.read_text()
    require(bool(raw_skill.strip()), 'Skill must not be empty')
    addendum = DELIMITER + raw_skill
    root.mkdir(parents=True, exist_ok=True)
    for name in ('cases', 'checkpoints'):
        # dirs_exist_ok: the released archive may already have placed the frozen checkpoints here;
        # the byte-copy check below still compares every file with the baseline.
        shutil.copytree(baseline_root / name, root / name, dirs_exist_ok=True)
    # Compare all copied files, including capture provenance, not merely JSON values.
    copies = {}
    for name in ('cases', 'checkpoints'):
        for src in sorted((baseline_root / name).rglob('*')):
            if src.is_file():
                rel = src.relative_to(baseline_root)
                require(base.sha(src) == base.sha(root / rel), f'Byte-copy mismatch: {rel}')
                copies[str(rel)] = base.sha(src)
    schedule = []
    for original in baseline['trajectories']:
        if original['condition']['disclosure'] != 'narrow':
            continue
        row = deepcopy(original)
        row['baseline_directory'] = original['directory']
        row['condition']['skill'] = 'guided'
        row['directory'] = f"trajectories/{row['provider']}/narrow-{row['condition']['history']}-skill/{row['case_id']}"
        spec = read(root / 'cases' / (row['case_id'] + '.json'))
        row['baseline_case_sha256'] = baseline['case_hashes'][row['case_id']]
        row['baseline_checkpoint_sha256'] = spec['source_checkpoint']['sha256']
        schedule.append(row)
    require(len(schedule) == 80, 'Expected eighty guided slots')
    for provider in baseline['providers']:
        for history in ('full', 'headless'):
            rows = [r for r in schedule if r['provider'] == provider and r['condition']['history'] == history]
            require(len(rows) == 20 and len({r['case_id'] for r in rows}) == 20, 'Each extension cell needs twenty paired cases')
    protocol = {**{k: deepcopy(baseline[k]) for k in ('providers', 'models', 'case_ids', 'case_hashes',
                 'sampling', 'schedule_seed', 'max_turns', 'landmarks')},
        'version': VERSION, 'frozen_at': base.now(), 'formal_trajectories': 80, 'per_model_condition': 20,
        'conditions': [{'disclosure': 'narrow', 'history': h, 'skill': 'guided'} for h in ('full', 'headless')],
        'trajectories': schedule, 'source_hashes': {str(p.relative_to(ROOT)): base.sha(p) for p in source_paths(baseline)},
        'copied_file_hashes': copies, 'baseline': {'root': os.path.relpath(baseline_root, root),
            'original_absolute_root': str(baseline_root),
            'study_protocol_sha256': base.sha(baseline_path),
            'execution_manifest_sha256': base.sha(baseline_root / 'execution-manifest.json')
                if (baseline_root / 'execution-manifest.json').exists() else None},
        'skill': {'path': str(SKILL_PATH.relative_to(ROOT)), 'sha256': base.sha(SKILL_PATH),
                  'addendum': addendum, 'addendum_sha256': text_sha(addendum),
                  'baseline_system_sha256': text_sha(ORIGINAL_SYSTEM)},
        'primary_comparisons': 'Within provider and history, guided narrow versus original unguided narrow; same twenty paired worlds/seeds.',
        'scope': 'Separately frozen exploratory instruction intervention; earlier baseline/pilot outcomes informed motivation. Not an independent confirmatory holdout.',
        'freeze_rule': 'Only fixed skill text is added. World, case, tools, sampling, seeds, history/disclosure and maximum turns remain unchanged. No replacement samples.'}
    write(root / 'study-protocol.json', protocol)
    return protocol


def validate_frozen(root):
    root = Path(root).resolve()
    plan = read(root / 'study-protocol.json')
    require(plan['version'] == VERSION, 'Unexpected extension version')
    for name, expected in plan['source_hashes'].items():
        require(base.sha(ROOT / name) == expected, f'Frozen source changed: {name}')
    for name, expected in plan['copied_file_hashes'].items():
        require(base.sha(root / name) == expected, f'Copied baseline source changed: {name}')
    skill = plan['skill']; body = (ROOT / skill['path']).read_text()
    require(base.sha(ROOT / skill['path']) == skill['sha256'], 'Frozen skill changed')
    require(skill['addendum'] == DELIMITER + body, 'Skill addendum mismatch')
    require(text_sha(skill['addendum']) == skill['addendum_sha256'], 'Skill addendum hash mismatch')
    require(text_sha(ORIGINAL_SYSTEM) == skill['baseline_system_sha256'], 'Baseline system changed')
    require(base.SAMPLING == plan['sampling'] and base.MODELS == plan['models'], 'Provider controls changed')
    baseline_root = (root / plan['baseline']['root']).resolve()
    baseline_path = baseline_root / 'study-protocol.json'
    require(base.sha(baseline_path) == plan['baseline']['study_protocol_sha256'], 'Baseline protocol changed')
    if plan['baseline']['execution_manifest_sha256']:
        require(base.sha(baseline_root / 'execution-manifest.json') == plan['baseline']['execution_manifest_sha256'],
                'Baseline execution manifest changed')
    original = read(baseline_path)
    require(plan['sampling'] == original['sampling'] and plan['max_turns'] == original['max_turns'], 'Sampling/turn limit drift')
    for row in plan['trajectories']:
        matches = [r for r in original['trajectories'] if r['directory'] == row['baseline_directory']]
        require(len(matches) == 1, 'Missing unique baseline slot')
        expected = matches[0]
        require(all(row[k] == expected[k] for k in ('provider', 'model', 'case_id', 'seed')), 'Pair identity/seed drift')
        require(row['condition'] == {**expected['condition'], 'skill': 'guided'}, 'Non-skill condition drift')
        require(row['condition']['disclosure'] == 'narrow', 'Extension must retain narrow disclosure')
    return plan


@contextmanager
def installed_skill(plan):
    require(base.SYSTEM == ORIGINAL_SYSTEM, 'Unexpected system mutation before skill injection')
    base.SYSTEM = ORIGINAL_SYSTEM + plan['skill']['addendum']
    try:
        yield
    finally:
        base.SYSTEM = ORIGINAL_SYSTEM


def evidence_hashes(directory):
    """Immutable captured evidence; derived reports are checked separately."""
    directory = Path(directory)
    names = ('protocol.json', 'capture.jsonl', 'service.jsonl', 'harness-oracle.json', 'loopocel.json',
             'run-result.json', 'decision-index.json', 'provider-models.json', 'provider-props.json', 'skill-provenance.json')
    files = [directory / n for n in names if (directory / n).is_file()]
    files += [p for p in (directory / 'provider').rglob('*') if p.is_file()] if (directory / 'provider').is_dir() else []
    return {str(p.relative_to(directory)): base.sha(p) for p in sorted(files)}


def wait_for_baseline(root, provider, poll_seconds=30):
    require(0 < poll_seconds <= 30, 'Polling must be bounded to thirty seconds')
    root = Path(root).resolve(); plan = validate_frozen(root)
    baseline_root = (root / plan['baseline']['root']).resolve()
    marker = baseline_root / 'execution' / f'{provider}-completed.json'
    state_path = root / 'execution' / f'{provider}-state.json'
    while not marker.exists():
        write(state_path, {'provider': provider, 'status': 'waiting_for_original_provider_batch',
                           'updated_at': base.now(), 'marker': str(marker)})
        time.sleep(poll_seconds)
        validate_frozen(root)
    completion = read(marker)
    require(completion.get('provider') == provider and completion.get('slots') == 80,
            'Baseline completion marker has wrong provider/slot count')
    require(completion['study_protocol_sha256'] == plan['baseline']['study_protocol_sha256'], 'Wrong completed baseline version')
    original = read(baseline_root / 'study-protocol.json')
    bindings = {}
    for row in original['trajectories']:
        if row['provider'] != provider:
            continue
        directory = baseline_root / row['directory']
        require(read(directory / 'verification.json')['passed'], f'Baseline integrity failed: {directory}')
        bindings[row['directory']] = {name: base.sha(directory / name) for name in
                                      ('protocol.json', 'loopocel.json', 'run-result.json', 'verification.json')}
    require(len(bindings) == 80, 'Expected eighty completed original trajectories')
    binding = {'provider': provider, 'study_protocol_sha256': plan['baseline']['study_protocol_sha256'],
               'completed_marker_sha256': base.sha(marker), 'trajectories': bindings}
    receipt = root / 'execution' / f'{provider}-baseline-binding.json'
    if receipt.exists():
        require(read(receipt) == binding, 'Bound baseline evidence changed during extension/resume')
    else:
        write(receipt, binding)
    write(state_path, {'provider': provider, 'status': 'baseline_verified_ready', 'updated_at': base.now(), 'baseline_slots': 80})
    return binding


def skill_check(directory, root, plan=None):
    """Verify actual OCEL Instruction and raw requests contain exactly the addendum."""
    directory, root = Path(directory), Path(root)
    plan = plan or validate_frozen(root)
    protocol, log = read(directory / 'protocol.json'), read(directory / 'loopocel.json')
    rows = [r for r in plan['trajectories'] if (root / r['directory']).resolve() == directory.resolve()]
    require(len(rows) == 1, 'Trajectory not uniquely scheduled')
    row = rows[0]; spec = read(root / 'cases' / (row['case_id'] + '.json'))
    expected_base = [{'role': 'system', 'content': ORIGINAL_SYSTEM + plan['skill']['addendum']},
                     {'role': 'user', 'content': spec['task_instruction']}]
    instructions = [o for o in log['objects'] if o['type'] == 'Instruction']
    instruction_payloads = [a for o in instructions for a in o['attributes'] if a['name'] == 'payload']
    instruction_exact = len(instructions) == 1 and bool(instruction_payloads) and all(
        json.loads(a['value']).get('messages') == expected_base for a in instruction_payloads)
    raw_paths = sorted((directory / 'provider').glob('turn-*-request.raw'))
    raw_checks = []
    for path in raw_paths:
        request = read(path)
        raw_checks.append({'file': path.name, 'system_and_task_exact': request['messages'][:2] == expected_base,
                           'sampling_exact': all(request.get(k) == v for k, v in plan['sampling'].items()),
                           'model_exact': request.get('model') == row['model'],
                           'seed_exact': request.get('seed') == row['seed'] + int(path.name.split('-')[1]),
                           'schema_exact': request.get('response_format', {}).get('json_schema', {}).get('schema') == spec['output_schema']})
    result = {'passed': protocol['base_messages'] == expected_base and instruction_exact
              and protocol.get('skill_sha256') == plan['skill']['sha256']
              and protocol['condition'] == row['condition'] and protocol['seed'] == row['seed']
              and protocol['max_turns'] == plan['max_turns'] and protocol['sampling'] == plan['sampling']
              and protocol['source_checkpoint']['sha256'] == row['baseline_checkpoint_sha256']
              and all(all(c[k] for k in ('system_and_task_exact', 'sampling_exact', 'model_exact', 'schema_exact', 'seed_exact')) for c in raw_checks),
              'skill_sha256': plan['skill']['sha256'], 'addendum_sha256': plan['skill']['addendum_sha256'],
              'instruction_exact': instruction_exact, 'raw_request_count': len(raw_checks), 'raw_request_checks': raw_checks,
              'baseline_directory': row['baseline_directory'],
              'scope': 'Exact fixed skill suffix in the captured Instruction and every raw model request; task, schema, sampling, seed and world preserved.'}
    write(directory / 'skill-verification.json', result)
    return result


def worker(root, relative_directory):
    root = Path(root).resolve(); plan = validate_frozen(root)
    rows = [r for r in plan['trajectories'] if r['directory'] == relative_directory]
    require(len(rows) == 1, 'Worker must select exactly one frozen slot')
    row = rows[0]; directory = root / relative_directory
    require(not directory.exists(), 'Prior attempt exists; replacement prohibited')
    with installed_skill(plan):
        result = base.run(root, directory, row['provider'], row['case_id'], row['condition'], row['seed'],
                          cohort='formal', max_turns=plan['max_turns'])
    protocol = read(directory / 'protocol.json')
    protocol.update(skill_sha256=plan['skill']['sha256'], skill_addendum_sha256=plan['skill']['addendum_sha256'],
                    skill_path=plan['skill']['path'], baseline_directory=row['baseline_directory'])
    write(directory / 'protocol.json', protocol)
    write(directory / 'skill-provenance.json', {'skill': plan['skill'], 'baseline': plan['baseline'],
          'baseline_directory': row['baseline_directory'], 'study_protocol_sha256': base.sha(root / 'study-protocol.json')})
    return result


def execute(root, provider):
    root = Path(root).resolve(); plan = validate_frozen(root)
    require(provider in plan['providers'], 'Unknown provider')
    plan_hash = base.sha(root / 'study-protocol.json')
    wait_for_baseline(root, provider)
    receipts = root / 'execution' / f'{provider}.jsonl'
    failures, processed = 0, 0
    for row in plan['trajectories']:
        if row['provider'] != provider:
            continue
        validate_frozen(root)
        require(base.sha(root / 'study-protocol.json') == plan_hash, 'Extension schedule changed')
        directory = root / row['directory']; integrity = directory / 'skill-integrity.json'
        resumed = integrity.exists()
        if resumed:
            saved = read(integrity)
            require(saved['study_protocol_sha256'] == plan_hash, 'Resume study identity changed')
            require(saved['evidence_hashes'] == evidence_hashes(directory), 'Captured extension evidence changed')
            require(read(directory / 'verification.json')['passed'] and read(directory / 'skill-verification.json')['passed'],
                    'Prior verification failed; needs audit, not replacement')
        else:
            if not directory.exists():
                console = root / 'logs' / f"{provider}-{row['case_id']}-{row['condition']['history']}-skill.log"
                console.parent.mkdir(parents=True, exist_ok=True)
                command = [sys.executable, str(Path(__file__).resolve()), 'worker', str(root), row['directory']]
                with console.open('w') as stream:
                    subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, timeout=2400, check=True)
            require((directory / 'run-result.json').is_file() and (directory / 'skill-provenance.json').is_file(),
                    f'Incomplete prior attempt needs audit, not replacement: {directory}')
        result = read(directory / 'run-result.json')
        checked, skill_verified = verify(directory), skill_check(directory, root, plan)
        receipt = {'finished_at': base.now(), **row, 'status': result['status'], 'turns': result['turns'],
                   'business_success': result['business_success'], 'verification_passed': checked['passed'],
                   'skill_verification_passed': skill_verified['passed'], 'resumed': resumed}
        if not resumed:
            with receipts.open('a') as stream:
                stream.write(base.canonical(receipt) + '\n')
        print(base.canonical(receipt), flush=True)
        require(checked['passed'] and skill_verified['passed'], f'Extension capture integrity failed: {directory}')
        write(integrity, {'study_protocol_sha256': plan_hash, 'evidence_hashes': evidence_hashes(directory)})
        processed += 1
        write(root / 'execution' / f'{provider}-state.json', {'provider': provider, 'status': 'running',
               'processed_slots': processed, 'expected_slots': 40, 'updated_at': base.now()})
        failures = failures + 1 if result['status'] in ('provider_error', 'worker_error', 'failed') else 0
        require(failures < 2, 'Two consecutive infrastructure failures; all attempts retained')
    require(processed == 40, 'Expected forty extension slots per provider')
    write(root / 'execution' / f'{provider}-completed.json',
          {'provider': provider, 'finished_at': base.now(), 'study_protocol_sha256': plan_hash, 'slots': processed})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('prepare', 'worker', 'execute'))
    parser.add_argument('root', type=Path)
    parser.add_argument('directory', nargs='?')
    parser.add_argument('--baseline-root', type=Path)
    parser.add_argument('--provider', choices=base.MODELS)
    args = parser.parse_args()
    if args.mode == 'prepare':
        require(args.baseline_root is not None, '--baseline-root is required')
        plan = prepare(args.root, args.baseline_root)
        print(base.canonical({'formal_trajectories': plan['formal_trajectories'], 'frozen_at': plan['frozen_at']}))
    elif args.mode == 'execute':
        require(args.provider is not None, '--provider is required')
        execute(args.root, args.provider)
    else:
        require(args.directory is not None, 'Scheduled relative directory is required')
        print(base.canonical(worker(args.root, args.directory)))


if __name__ == '__main__':
    main()
