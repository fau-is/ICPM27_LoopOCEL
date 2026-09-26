"""Hand-authored treatments and destructive evidence controls for round three."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from loopocel.freight_ablation_round3.verify import (VerificationError, checkpoint_check, digest, history_treatment_check,
                    raw_http_check, termination_check)


BASE = [{'role': 'system', 'content': 'Manage freight.'}, {'role': 'user', 'content': 'Book order:1.'}]
TIME = '2026-09-18T18:00:00.000001+00:00'


def fixture(mode='full'):
    """Oracle and graph are independently authored, without harness/converter."""
    objects, turns, results = [], [], []
    events = [{'id': 'registered:1', 'type': 'ProcessObject.Registered', 'time': TIME,
               'relationships': [{'objectId': 'order:1', 'qualifier': 'subject'}]}]

    def obj(oid, kind, value, relations=()):
        objects.append({'id': oid, 'type': kind,
                        'attributes': [{'name': 'payload', 'time': TIME, 'value': json.dumps(value)}],
                        'relationships': [{'qualifier': q, 'objectId': t} for q, t in relations]})

    obj('order:1', 'ProcessObject', {'status': 'pending'})
    obj('instruction:base', 'Instruction', {'messages': BASE})
    prior, last = [], None
    for index in (1, 2, 3):
        tid, pid, rid = f'turn:{index}', f'prompt:{index}', f'response:{index}'
        action_ids = [f'request:{index}'] if index < 3 else []
        message = {'role': 'assistant', 'content': json.dumps({'name': 'query' if index < 3 else 'final', 'arguments': {}})}
        provider = {'choices': [{'message': message, 'finish_reason': 'stop'}], 'model': 'fixture'}
        request = {'model': 'fixture', 'messages': deepcopy(BASE) +
                   deepcopy([m for _, m in prior] if mode == 'full' else ([last[1]] if last else []))}
        turns.append({'id': tid, 'prompt_id': pid, 'response_id': rid, 'request': request,
                      'provider_response': provider, 'message': message,
                      'previous_turn': f'turn:{index-1}' if index > 1 else None,
                      'action_request_ids': action_ids})
        obj(tid, 'Turn', {'index': index, 'task_id': 'task:1'})
        relations = [('hasInstruction', 'instruction:base')]
        if mode == 'full' and prior:
            sources = prior[:-1] if last else prior
            hid = f'history:{index}'
            obj(hid, 'History', {'sources': [oid for oid, _ in sources]})
            relations.append(('hasHistory', hid))
        if last:
            relations.append(('hasActionResult', last[0]))
        obj(pid, 'Prompt', {'parameters': {'model': 'fixture'}}, relations)
        obj(rid, 'Response', {'provider': provider, 'message': message})
        prior.append((rid, message))
        if action_ids:
            feedback = {'role': 'user', 'content': f'Result {index}.'}
            result = {'id': f'result:{index}', 'request_id': action_ids[0],
                      'execution_id': f'execution:{index}', 'message': feedback, 'data': {'objects': []}}
            results.append(result)
            obj(result['id'], 'ActionResult', {'message': feedback, 'data': result['data']})
            last = (result['id'], feedback)
            prior.append(last)
    return {'objects': objects, 'events': events}, {'turns': turns, 'results': results}, {
        'base_messages': deepcopy(BASE), 'condition': {'history': mode}}


def object_(log, oid):
    return next(o for o in log['objects'] if o['id'] == oid)


class HistoryTreatmentTests(unittest.TestCase):
    def test_full_history_uses_exact_all_prior_actual_outputs(self):
        log, recovered, protocol = fixture()
        self.assertTrue(history_treatment_check(log, recovered, protocol)['passed'])

    def test_headless_keeps_only_base_and_latest_result(self):
        log, recovered, protocol = fixture('headless')
        report = history_treatment_check(log, recovered, protocol)
        self.assertTrue(report['passed'])
        self.assertEqual(report['history_objects'], 0)
        self.assertTrue(report['multi_turn'])

    def test_headless_hidden_history_object_is_rejected(self):
        log, recovered, protocol = fixture('headless')
        log['objects'].append({'id': 'history:unused', 'type': 'History', 'attributes': [], 'relationships': []})
        self.assertFalse(history_treatment_check(log, recovered, protocol)['passed'])

    def test_summary_instead_of_prior_response_is_rejected(self):
        log, recovered, protocol = fixture()
        recovered['turns'][1]['request']['messages'][2]['content'] = 'Summary'
        self.assertFalse(history_treatment_check(log, recovered, protocol)['passed'])

    def test_history_source_reordering_is_rejected(self):
        log, recovered, protocol = fixture()
        attr = object_(log, 'history:3')['attributes'][0]
        data = json.loads(attr['value']); data['sources'].reverse(); attr['value'] = json.dumps(data)
        self.assertFalse(history_treatment_check(log, recovered, protocol)['passed'])

    def test_old_result_as_latest_is_rejected(self):
        log, recovered, protocol = fixture('headless')
        recovered['turns'][2]['request']['messages'][-1] = recovered['results'][0]['message']
        self.assertFalse(history_treatment_check(log, recovered, protocol)['passed'])

    def test_wrong_declared_base_is_rejected(self):
        log, recovered, protocol = fixture()
        protocol['base_messages'][0]['content'] = 'Changed task'
        self.assertFalse(history_treatment_check(log, recovered, protocol)['passed'])

    def test_unknown_treatment_is_rejected(self):
        log, recovered, protocol = fixture()
        protocol['condition']['history'] = 'summary'
        with self.assertRaises(VerificationError): history_treatment_check(log, recovered, protocol)


class SourceAndWireTests(unittest.TestCase):
    def checkpoint_fixture(self, directory):
        log, recovered, protocol = fixture()
        checkpoint = {'objects': [deepcopy(object_(log, 'order:1'))]}
        path = directory / 'checkpoint.ocel.json'; path.write_text(json.dumps(checkpoint))
        world = {'order:1': {'status': 'pending'}}
        protocol['source_checkpoint'] = {'path': path.name, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                                         'initial_state_sha256': digest(world)}
        (directory / 'capture.jsonl').write_text(json.dumps({'kind': 'business_initial', 'data': {'objects': world}}) + '\n')
        return log, recovered, protocol

    def test_checkpoint_restore_exact_initial_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            log, _, protocol = self.checkpoint_fixture(Path(tmp))
            self.assertTrue(checkpoint_check(Path(tmp), log, protocol)['passed'])

    def test_ocel_initial_state_mutation_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            log, _, protocol = self.checkpoint_fixture(Path(tmp))
            object_(log, 'order:1')['attributes'][0]['value'] = json.dumps({'status': 'booked'})
            self.assertFalse(checkpoint_check(Path(tmp), log, protocol)['passed'])

    def test_raw_restoration_overlay_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); log, _, protocol = self.checkpoint_fixture(root)
            (root / 'capture.jsonl').write_text(json.dumps({'kind': 'business_initial', 'data': {'objects': {}}}) + '\n')
            self.assertFalse(checkpoint_check(root, log, protocol)['passed'])

    def test_checkpoint_file_hash_mutation_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); log, _, protocol = self.checkpoint_fixture(root)
            protocol['source_checkpoint']['sha256'] = '0' * 64
            self.assertFalse(checkpoint_check(root, log, protocol)['passed'])

    def test_wire_request_and_response_match_then_mutation_rejected(self):
        log, recovered, _ = fixture()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); (root / 'provider').mkdir()
            for i, turn in enumerate(recovered['turns'], 1):
                for suffix, value in [('request', turn['request']), ('response', turn['provider_response'])]:
                    (root / 'provider' / f'turn-{i:02d}-{suffix}.raw').write_text(json.dumps(value))
            self.assertTrue(raw_http_check(root, log, recovered)['passed'])
            (root / 'provider' / 'turn-02-request.raw').write_text('{}')
            self.assertFalse(raw_http_check(root, log, recovered)['passed'])


class TerminationTests(unittest.TestCase):
    def test_completion_and_business_success_separate(self):
        log, recovered, _ = fixture()
        report = termination_check(log, recovered, {'status': 'completed', 'business_success': False})
        self.assertTrue(report['passed']); self.assertTrue(report['task_completed']); self.assertFalse(report['business_success'])

    def test_failed_final_turn_without_response_can_be_valid_partial(self):
        log, recovered, _ = fixture()
        recovered['turns'][-1].update(response_id=None, message=None, provider_response=None)
        log['events'].append({'type': 'Turn.Failed', 'relationships': [{'objectId': 'turn:3', 'qualifier': 'subject'}]})
        report = termination_check(log, recovered, {'status': 'provider_error'})
        self.assertTrue(report['passed']); self.assertFalse(report['task_completed'])

    def test_missing_failure_event_rejected(self):
        log, recovered, _ = fixture()
        recovered['turns'][-1].update(response_id=None, message=None, provider_response=None)
        self.assertFalse(termination_check(log, recovered, {'status': 'provider_error'})['passed'])

    def test_nonfinal_response_cannot_be_completed(self):
        log, recovered, _ = fixture()
        recovered['turns'][-1]['message']['content'] = '{"name":"query"}'
        self.assertFalse(termination_check(log, recovered, {'status': 'completed'})['passed'])


if __name__ == '__main__':
    unittest.main()
