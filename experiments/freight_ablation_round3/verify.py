"""Independent round-three capture checks; never imports harness or converter.

The round-one OCEL decoder and native PM4Py decoder are reused unchanged.
History treatment, raw HTTP evidence and restored source-world checks are new.
Capture fidelity and task completion are deliberately separate outcomes.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path

_CORE_PATH = Path(__file__).resolve().parents[1] / 'freight_round1' / 'verify.py'
_spec = importlib.util.spec_from_file_location('freight_round1_independent_verifier', _CORE_PATH)
core = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(core)
VerificationError, require = core.VerificationError, core.require


def read(path):
    return json.loads(Path(path).read_bytes())


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def payload(obj, *, latest=True):
    attrs = [a for a in obj['attributes'] if a['name'] == 'payload']
    require(bool(attrs), f'Missing payload: {obj["id"]}')
    attr = (max if latest else min)(attrs, key=lambda a: core.utc(a['time']))
    return json.loads(attr['value'])


def links(obj, qualifier):
    return [r['objectId'] for r in obj.get('relationships', []) if r['qualifier'] == qualifier]


def history_treatment_check(ocel, recovered, protocol):
    """Rebuild expected inputs from actual earlier outputs/results, not oracle."""
    declared_mode = protocol['condition']['history']
    mode = {'full': 'H1', 'headless': 'H0', 'H1': 'H1', 'H0': 'H0'}.get(declared_mode)
    require(mode is not None, f'Unknown history treatment: {declared_mode}')
    base = protocol['base_messages']
    require(isinstance(base, list), 'Protocol needs exact base_messages')
    objects = {o['id']: o for o in ocel['objects']}
    results = {}
    for result in recovered['results']:
        require(result['request_id'] not in results, 'Profile expects one result per request')
        results[result['request_id']] = result
    prior, latest_result, checks = [], None, []
    for turn in recovered['turns']:
        expected = deepcopy(base) + ([message for _, message in prior] if mode == 'H1'
                                    else ([latest_result[1]] if latest_result else []))
        prompt = objects[turn['prompt_id']]
        hids = links(prompt, 'hasHistory')
        direct_result_ids = links(prompt, 'hasActionResult')
        expected_direct = [latest_result[0]] if latest_result else []
        expected_sources = [oid for oid, _ in prior]
        if latest_result and expected_sources and expected_sources[-1] == latest_result[0]:
            expected_sources.pop()
        if mode == 'H0':
            expected_sources = []
        actual_sources = [source for hid in hids for source in payload(objects[hid])['sources']]
        passed = (turn['request']['messages'] == expected
                  and direct_result_ids == expected_direct
                  and actual_sources == expected_sources
                  and len(hids) == (1 if expected_sources else 0))
        checks.append({'turn_id': turn['id'], 'passed': passed,
                       'expected_messages': len(expected), 'actual_messages': len(turn['request']['messages']),
                       'expected_history_sources': expected_sources, 'actual_history_sources': actual_sources})
        if turn['message'] is not None:
            prior.append((turn['response_id'], deepcopy(turn['message'])))
        for aid in turn['action_request_ids']:
            if aid in results:
                result = results[aid]
                latest_result = (result['id'], deepcopy(result['message']))
                prior.append(latest_result)
    history_objects = [o['id'] for o in ocel['objects'] if o['type'] == 'History']
    no_unused_history = set(history_objects) == {
        hid for turn in recovered['turns'] for hid in links(objects[turn['prompt_id']], 'hasHistory')}
    return {'passed': bool(checks) and all(c['passed'] for c in checks)
            and no_unused_history and (mode != 'H0' or not history_objects),
            'history': declared_mode, 'history_objects': len(history_objects),
            'no_unused_history': no_unused_history, 'multi_turn': len(checks) >= 2,
            'checks': checks,
            'scope': 'H1 exact ordered prior Responses/ActionResults; H0 exact base plus latest actual ActionResult. No hidden summaries.'}


def raw_http_check(directory, ocel, recovered):
    objects = {o['id']: o for o in ocel['objects']}
    checks = []
    for turn in recovered['turns']:
        index = payload(objects[turn['id']])['index']
        stem = directory / 'provider' / f'turn-{index:02d}'
        request_path = Path(str(stem) + '-request.raw')
        response_path = Path(str(stem) + '-response.raw')
        request_equal = request_path.is_file() and read(request_path) == turn['request']
        request_json = Path(str(stem) + '-request.json')
        request_json_equal = not request_json.exists() or read(request_json) == turn['request']
        response_equal = True
        if turn['response_id'] is not None:
            response_equal = response_path.is_file() and read(response_path) == turn['provider_response']
        checks.append({'turn_id': turn['id'], 'request_equal': request_equal,
                       'request_json_equal': request_json_equal, 'response_equal': response_equal,
                       'response_captured': turn['response_id'] is not None,
                       'request_sha256': hashlib.sha256(request_path.read_bytes()).hexdigest() if request_path.exists() else None,
                       'response_sha256': hashlib.sha256(response_path.read_bytes()).hexdigest() if response_path.exists() else None})
    return {'passed': bool(checks) and all(c['request_equal'] and c['request_json_equal']
                                         and c['response_equal'] for c in checks), 'checks': checks,
            'scope': 'Structured JSON equality against preserved HTTP request/response bytes, including message order and provider fields.'}


def checkpoint_check(directory, ocel, protocol):
    """Read standalone checkpoint ProcessObjects independently of restoration code."""
    ref = protocol['source_checkpoint']
    source_path = Path(ref['path'])
    if not source_path.is_absolute():
        source_path = directory / source_path
    raw = source_path.read_bytes()
    actual_sha = hashlib.sha256(raw).hexdigest()
    source = json.loads(raw)
    expected = {}
    for obj in source['objects']:
        if obj['type'] != 'ProcessObject':
            continue
        state = [a for a in obj['attributes'] if a['name'] == 'state']
        expected[obj['id']] = json.loads(max(state, key=lambda a: core.utc(a['time']))['value']) if state else payload(obj)
    initial_ids = {r['objectId'] for e in ocel['events'] if e['type'] == 'ProcessObject.Registered'
                   for r in e['relationships'] if r['qualifier'] == 'subject'}
    actual = {o['id']: payload(o, latest=False) for o in ocel['objects']
              if o['type'] == 'ProcessObject' and o['id'] in initial_ids}
    # A separate raw capture is evidence about the restoration boundary, never
    # an input to the OCEL decoder or substitute for the standalone checkpoint.
    capture_initial = []
    for line in (directory / 'capture.jsonl').read_text().splitlines():
        row = json.loads(line)
        if row['kind'] == 'business_initial':
            capture_initial.append(row['data']['objects'])
    captured_equal = len(capture_initial) == 1 and capture_initial[0] == expected
    declared_state_hash_matches = ref.get('initial_state_sha256', digest(expected)) == digest(expected)
    return {'passed': actual_sha == ref['sha256'] and bool(expected) and actual == expected
            and captured_equal and declared_state_hash_matches,
            'source_path': str(source_path), 'source_sha256': actual_sha,
            'source_hash_matches': actual_sha == ref['sha256'],
            'source_world_sha256': digest(expected), 'ocel_initial_world_sha256': digest(actual),
            'declared_state_hash_matches': declared_state_hash_matches,
            'source_object_count': len(expected), 'registered_initial_objects': len(actual),
            'captured_initial_world_matches': captured_equal,
            'initial_state_matches': actual == expected,
            'scope': 'All initial business state restored from one hashed OCEL checkpoint; treatment changes model-visible context, not restored world.'}


def termination_check(ocel, recovered, result):
    turns = recovered['turns']
    failed_ids = {r['objectId'] for event in ocel['events'] if event['type'] == 'Turn.Failed'
                  for r in event['relationships'] if r['qualifier'] == 'subject'}
    missing = [t['id'] for t in turns if t['response_id'] is None]
    failed_responses_recorded = all(tid in failed_ids for tid in missing)
    no_continuation_after_missing_response = all(t['response_id'] is not None for t in turns[:-1])
    known_status = result.get('status') in {'completed', 'turn_limit', 'provider_error', 'invalid_response', 'failed'}
    completed = result.get('status') == 'completed'
    last_final = False
    if turns and turns[-1]['message']:
        try:
            last_final = json.loads(turns[-1]['message']['content']).get('name') == 'final'
        except (ValueError, AttributeError, KeyError, TypeError):
            pass
    return {'passed': known_status and bool(turns) and failed_responses_recorded and no_continuation_after_missing_response
            and (not completed or (not missing and last_final)),
            'status': result.get('status'), 'task_completed': completed,
            'business_success': result.get('business_success'), 'turns': len(turns),
            'multi_turn_observed': len(turns) >= 2, 'missing_response_turns': missing,
            'missing_responses_have_failure_events': failed_responses_recorded,
            'scope': 'A valid failed/turn-limit capture does not count as a completed task or full successful multi-turn trajectory.'}


def verify(directory, output_directory=None):
    directory = Path(directory)
    output = Path(output_directory) if output_directory is not None else directory
    output.mkdir(parents=True, exist_ok=True)
    path = directory / 'loopocel.json'
    ocel = read(path)
    report = {'profile': 'freight-round3-nine-class/1', 'ocel_file': path.name,
              'ocel_sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'eod_view': 'retired',
              'reconstruction_input': 'OCEL only; harness oracle excluded from both JSON and native PM4Py decoders',
              'core_decoder_sha256': hashlib.sha256(_CORE_PATH.read_bytes()).hexdigest()}
    oracle = None
    try:
        report['schema'] = core.validate_schema(ocel, directory)
        recovered = core.reconstruct(ocel)
        (output / 'reconstructed.json').write_text(json.dumps(recovered, indent=2, ensure_ascii=False) + '\n')
        oracle = read(directory / 'harness-oracle.json')
        report['reconstruction'] = core.compare_to_oracle(recovered, oracle)
        report['provenance'] = core.provenance_check(recovered, directory / 'capture.jsonl')
        report['history_treatment'] = history_treatment_check(ocel, recovered, read(directory / 'protocol.json'))
        report['raw_http'] = raw_http_check(directory, ocel, recovered)
        report['checkpoint'] = checkpoint_check(directory, ocel, read(directory / 'protocol.json'))
        service_path = directory / 'service.jsonl'
        if service_path.exists():
            report['business_evidence'] = core.business_evidence_check(ocel, service_path)
        else:
            # An early final/transport failure can produce no service calls.
            # Do not manufacture a journal file or label absence as observed data.
            no_service_objects = not any(o['type'] in ('ActionRequest', 'Execution', 'ActionResult')
                                         for o in ocel['objects'])
            report['business_evidence'] = {
                'passed': no_service_objects, 'journal_present': False,
                'journal_execution_coverage': no_service_objects,
                'scope': 'No service journal exists; accepted only when no request/execution/result was captured.'}
        report['termination'] = termination_check(ocel, recovered, read(directory / 'run-result.json'))
    except Exception as exc:
        report['verification_error'] = f'{type(exc).__name__}: {exc}'
    try:
        report['pm4py'] = core.pm4py_check(path, ocel, oracle, output_directory=output,
                                           capture_path=directory / 'capture.jsonl')
    except Exception as exc:
        report['pm4py'] = {'ingestion_passed': False, 'error': f'{type(exc).__name__}: {exc}'}
    counts = Counter(obj['type'] for obj in ocel['objects'])
    report['object_type_counts'] = {kind: counts[kind] for kind in sorted(core.CLASSES)}
    total = sum(counts.values())
    report['object_type_proportions'] = {kind: counts[kind] / total if total else 0 for kind in sorted(core.CLASSES)}
    required = ('schema', 'reconstruction', 'provenance', 'history_treatment', 'raw_http', 'checkpoint', 'business_evidence', 'termination')
    pm = report['pm4py']
    report['passed'] = (not report.get('verification_error') and all(report.get(k, {}).get('passed', False) for k in required)
                        and pm.get('ingestion_passed', False) and pm.get('ocdfg_discovery_passed', False)
                        and pm.get('qualified_graph_and_payload_preserved', False)
                        and pm.get('reconstruction_from_native_tables', {}).get('passed', False)
                        and pm.get('provenance_from_native_tables', {}).get('passed', False))
    report['native_reader_lossless'] = False
    report['native_reader_lossless_scope'] = 'Initial object attribute timestamps are not retained in native tables; no full OCEL round-trip claim.'
    report['capture_fidelity_passed'] = report['passed']
    report['completed_trajectory'] = report.get('termination', {}).get('task_completed', False)
    (output / 'verification.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--output', type=Path, help='Keep frozen trajectory evidence untouched')
    args = parser.parse_args()
    report = verify(args.directory, args.output)
    print(json.dumps({'passed': report['passed'], 'completed_trajectory': report['completed_trajectory'],
                      'error': report.get('verification_error'), 'directory': str(args.directory)}, indent=2))
    raise SystemExit(0 if report['passed'] else 1)


if __name__ == '__main__':
    main()
