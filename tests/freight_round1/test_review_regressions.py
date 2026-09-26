"""Adversarial review counterexamples; copies/stubs only, no provider calls."""
from copy import deepcopy
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from loopocel.freight_round1 import run as harness
from loopocel.freight_round1 import verify
from loopocel.freight_round1.convert import convert
from tests.freight_round1.test_verify import fixture

ROOT = Path(__file__).resolve().parents[2]


def payload(obj):
    return json.loads(obj['attributes'][0]['value'])


def set_payload(obj, value):
    obj['attributes'][0]['value'] = json.dumps(value)


class ReviewRegressions(unittest.TestCase):
    def test_equal_content_current_response_cannot_be_its_own_history(self):
        log, _ = fixture()
        objects = {o['id']: o for o in log['objects']}
        set_payload(objects['response:2'], payload(objects['response:1']))
        verify.reconstruct(log)  # Equal content with the correct source is valid.
        set_payload(objects['history:2'], {'sources': ['response:2']})
        objects['history:2']['relationships'][0]['objectId'] = 'response:2'
        with self.assertRaisesRegex(verify.VerificationError, 'earlier Turn'):
            verify.reconstruct(log)

    def test_equal_earlier_response_substitution_fails_capture_identity_check(self):
        directory = ROOT / 'data/freight-round1/gemma-03'
        log = json.loads((directory / 'loopocel.json').read_text())
        objects = {o['id']: o for o in log['objects']}
        # A synthetic equal-output baseline keeps the two occurrence IDs distinct.
        set_payload(objects['response:7'], payload(objects['response:6']))
        before = verify.reconstruct(log)
        self.assertTrue(verify.provenance_check(before, directory / 'capture.jsonl')['passed'])
        history = objects['history:8']
        value = payload(history)
        value['sources'] = ['response:7' if s == 'response:6' else s for s in value['sources']]
        set_payload(history, value)
        history['relationships'] = [r for r in history['relationships'] if r['objectId'] != 'response:6']
        after = verify.reconstruct(log)
        self.assertEqual(before['turns'], after['turns'])
        self.assertFalse(verify.provenance_check(after, directory / 'capture.jsonl')['passed'])

    def test_unordered_containers_can_be_permuted(self):
        log, oracle = fixture()
        log['objects'].reverse()
        log['events'].reverse()
        for row in log['objects'] + log['events']:
            row['relationships'].reverse()
        self.assertTrue(verify.compare_to_oracle(verify.reconstruct(log), oracle)['passed'])

    def assert_detected(self, log, oracle):
        """A rejected decode and a mismatching comparison are both detections."""
        try:
            recovered = verify.reconstruct(log)
        except verify.VerificationError:
            return
        self.assertFalse(verify.compare_to_oracle(recovered, oracle)['passed'])

    def test_event_endpoint_qualifier_time_and_multiplicity_remain_significant(self):
        original, oracle = fixture()
        for change in ('endpoint', 'qualifier', 'time', 'multiplicity'):
            with self.subTest(change=change):
                log = deepcopy(original)
                event = log['events'][0]
                if change == 'endpoint':
                    event['relationships'][0]['objectId'] = 'response:1'
                elif change == 'qualifier':
                    event['relationships'][0]['qualifier'] = 'wrong'
                elif change == 'time':
                    event['time'] = '2026-09-18T16:01:00+00:00'
                else:
                    event['relationships'].append(deepcopy(event['relationships'][0]))
                self.assert_detected(log, oracle)

    def test_native_only_relationship_loss_fails_overall_verification(self):
        import pm4py
        reader = pm4py.read_ocel2_json
        def lossy_reader(*args, **kwargs):
            native = reader(*args, **kwargs)
            index = native.o2o.index[native.o2o['ocel:qualifier'] == 'targetsObject'][0]
            native.o2o = native.o2o.drop(index)
            return native
        with tempfile.TemporaryDirectory() as tmp:
            destination = Path(tmp) / 'run'
            shutil.copytree(ROOT / 'data/freight-round1/gemma-04', destination)
            with patch.object(pm4py, 'read_ocel2_json', side_effect=lossy_reader):
                report = verify.verify(destination)
        self.assertTrue(report['pm4py_reconstruction_passed'])
        self.assertFalse(report['pm4py']['qualified_graph_and_payload_preserved'])
        self.assertFalse(report['passed'])

    def test_failed_and_incomplete_provider_attempts_remain_counted(self):
        for failure in ('timeout', 'incomplete'):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as tmp:
                def fake_http(endpoint, path, body=None, *args, **kwargs):
                    if path == '/v1/models':
                        return {'data': [{'id': harness.MODEL}]}, b'{}'
                    if path == '/props':
                        return {'default_generation_settings': {'n_ctx': 8192}}, b'{}'
                    if path == '/apply-template':
                        return {'prompt': 'test'}, b'{}'
                    if path == '/tokenize':
                        return {'tokens': [1]}, b'{}'
                    self.assertEqual(path, '/v1/chat/completions')
                    if failure == 'timeout':
                        raise TimeoutError('offline injected timeout')
                    response = {'choices': [{'message': {'role': 'assistant', 'content': ''}, 'finish_reason': 'length'}]}
                    return response, json.dumps(response).encode()
                output = Path(tmp) / 'attempt'
                with patch.object(harness.llm, 'http', side_effect=fake_http):
                    with self.assertRaises((TimeoutError, RuntimeError)):
                        harness.run(output, 'offline-test')
                result = json.loads((output / 'run-result.json').read_text())
                oracle = json.loads((output / 'harness-oracle.json').read_text())
                self.assertEqual((result['turns'], result['completed_turns'], result['executions']), (1, 0, 0))
                self.assertEqual(len(oracle['turns']), 1)
                self.assertIsNone(oracle['turns'][0]['response_id'])
                log = convert(output)
                self.assertTrue(verify.compare_to_oracle(verify.reconstruct(log), oracle)['passed'])
                self.assertEqual(sum(e['type'] == 'Turn.Failed' for e in log['events']), 1)


def latest_payload(obj):
    attrs = [a for a in obj['attributes'] if a['name'] == 'payload']
    return json.loads(max(attrs, key=lambda a: a['time'])['value'])


def set_latest_payload(obj, value):
    attrs = [a for a in obj['attributes'] if a['name'] == 'payload']
    max(attrs, key=lambda a: a['time'])['value'] = json.dumps(value)


class SecondReviewRegressions(unittest.TestCase):
    """2026-09-19 counterexamples: state versions, Instruction content, object sets."""

    def log(self, name='gemma-04'):
        directory = ROOT / 'data/freight-round1' / name
        log = json.loads((directory / 'loopocel.json').read_text())
        return directory, log, {o['id']: o for o in log['objects']}

    def test_retained_log_still_reconstructs_and_matches_capture(self):
        directory, log, _ = self.log()
        recovered = verify.reconstruct(log)
        self.assertTrue(verify.provenance_check(recovered, directory / 'capture.jsonl')['passed'])

    def test_state_version_before_the_recorded_world_is_rejected(self):
        directory, log, objects = self.log()
        objects['customer:C1']['attributes'].append(
            {'name': 'state', 'time': '2026-09-18T13:56:05.752506+00:00',
             'value': json.dumps({'kind': 'Customer', 'last_update': None, 'name': 'FABRICATED_HISTORICAL_STATE'})})
        with self.assertRaisesRegex(verify.VerificationError, 'precedes its registration'):
            verify.reconstruct(log)

    def test_state_version_after_the_last_recorded_change_is_rejected(self):
        directory, log, objects = self.log()
        customer = objects['customer:C1']
        latest = max((a for a in customer['attributes'] if a['name'] == 'state'), key=lambda a: a['time'])
        customer['attributes'].append({'name': 'state', 'time': '2026-09-18T21:56:17.929757+00:00',
                                       'value': latest['value']})
        with self.assertRaisesRegex(verify.VerificationError, 'recorded state changes'):
            verify.reconstruct(log)

    def test_recorded_state_change_without_a_state_version_is_rejected(self):
        directory, log, objects = self.log()
        customer = objects['customer:C1']
        customer['attributes'] = [a for a in customer['attributes']
                                  if not (a['name'] == 'state' and a['time'] > '2026-09-18T16:56:06')]
        with self.assertRaisesRegex(verify.VerificationError, 'recorded state changes'):
            verify.reconstruct(log)

    def test_invented_instruction_request_fields_fail_capture_provenance(self):
        directory, log, objects = self.log()
        value = latest_payload(objects['instruction:base'])
        value['request_fields'].update({'seed': 42, 'temperature': 0.0})
        set_latest_payload(objects['instruction:base'], value)
        # Structurally valid: the Prompt really carries those sampling parameters.
        recovered = verify.reconstruct(log)
        report = verify.provenance_check(recovered, directory / 'capture.jsonl')
        self.assertFalse(report['passed'])
        row = next(row for row in report['instruction_checks'] if row['id'] == 'instruction:base')
        self.assertFalse(row['request_fields_match'])
        self.assertEqual(row['request_fields_basis'], 'captured instruction record')

    def test_older_capture_response_format_enrichment_stays_accepted_but_bounded(self):
        directory, log, objects = self.log('gemma-01')
        report = verify.provenance_check(verify.reconstruct(log), directory / 'capture.jsonl')
        self.assertTrue(report['passed'])
        row = next(row for row in report['instruction_checks'] if row['id'] == 'instruction:base')
        self.assertEqual(row['request_fields_basis'], 'captured request parameters')
        value = latest_payload(objects['instruction:base'])
        value['request_fields']['seed'] = 42
        set_latest_payload(objects['instruction:base'], value)
        self.assertFalse(verify.provenance_check(verify.reconstruct(log), directory / 'capture.jsonl')['passed'])

    def test_instruction_and_history_objects_are_enumerated(self):
        directory, log, _ = self.log()
        recovered = verify.reconstruct(log)
        self.assertEqual([row['id'] for row in recovered['instructions']], ['instruction:base'])
        self.assertEqual([row['id'] for row in recovered['histories']],
                         ['history:2', 'history:3', 'history:4', 'history:5', 'history:6'])

    def test_unadmitted_instruction_and_history_objects_are_rejected(self):
        for kind, value, edges in (('Instruction', {'messages': [], 'request_fields': {}}, []),
                                   ('History', {'sources': ['response:1']},
                                    [{'objectId': 'response:1', 'qualifier': 'hasSourceResponse'}])):
            with self.subTest(kind=kind):
                directory, log, _ = self.log()
                log['objects'].append({'id': f'{kind.lower()}:fabricated', 'type': kind,
                                       'attributes': [{'name': 'payload', 'time': '2026-09-18T16:56:05.752652+00:00',
                                                       'value': json.dumps(value)}],
                                       'relationships': edges})
                with self.assertRaisesRegex(verify.VerificationError, f'Unadmitted {kind}'):
                    verify.reconstruct(log)

    def test_native_route_also_checks_captured_instruction_content(self):
        with tempfile.TemporaryDirectory() as tmp:
            destination = Path(tmp) / 'run'
            shutil.copytree(ROOT / 'data/freight-round1/gemma-04', destination)
            log = json.loads((destination / 'loopocel.json').read_text())
            objects = {o['id']: o for o in log['objects']}
            value = latest_payload(objects['instruction:base'])
            value['request_fields'].update({'seed': 42})
            set_latest_payload(objects['instruction:base'], value)
            (destination / 'loopocel.json').write_text(json.dumps(log))
            report = verify.verify(destination, Path(tmp) / 'out')
        self.assertFalse(report['pm4py']['provenance_from_native_tables']['passed'])
        self.assertFalse(report['provenance']['passed'])
        self.assertFalse(report['passed'])


if __name__ == '__main__':
    unittest.main()
