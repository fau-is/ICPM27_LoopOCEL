"""Skill-only intervention controls; zero model calls or service mutations."""
from copy import deepcopy
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from loopocel.freight_ablation_round3 import skill_run as skill


class SkillExtensionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix='freight-skill-tests-')
        cls.base_dir = Path(cls.tmp.name)
        cls.frozen = cls.base_dir / 'prepared'
        # Build an isolated preparation fixture for the current code revision.
        # Historical experiments keep their original code hashes and cannot be
        # resumed under modified generation code. No model calls are made here.
        baseline = cls.base_dir / 'baseline-fixture'
        skill.base.prepare(baseline)
        cls.plan = skill.prepare(cls.frozen, baseline)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        self.root = Path(tempfile.mkdtemp(dir=self.base_dir, prefix='case-'))
        shutil.copytree(self.frozen, self.root, dirs_exist_ok=True)
        self.plan = deepcopy(self.__class__.plan)

    def update_plan(self):
        skill.write(self.root / 'study-protocol.json', self.plan)

    def make_capture(self):
        row = self.plan['trajectories'][0]
        directory = self.root / row['directory']; directory.mkdir(parents=True)
        spec = skill.read(self.root / 'cases' / (row['case_id'] + '.json'))
        messages = [{'role': 'system', 'content': skill.ORIGINAL_SYSTEM + self.plan['skill']['addendum']},
                    {'role': 'user', 'content': spec['task_instruction']}]
        protocol = {'base_messages': messages, 'condition': row['condition'], 'seed': row['seed'],
                    'max_turns': self.plan['max_turns'], 'sampling': self.plan['sampling'],
                    'source_checkpoint': spec['source_checkpoint'], 'skill_sha256': self.plan['skill']['sha256']}
        skill.write(directory / 'protocol.json', protocol)
        log = {'objects': [{'id': 'instruction:base', 'type': 'Instruction', 'attributes':
               [{'name': 'payload', 'value': json.dumps({'messages': messages})}]}]}
        skill.write(directory / 'loopocel.json', log)
        request = {'messages': messages, 'model': row['model'], 'seed': row['seed'] + 1,
                   **deepcopy(self.plan['sampling']), 'response_format': {'json_schema': {'schema': spec['output_schema']}}}
        (directory / 'provider').mkdir()
        skill.write(directory / 'provider/turn-01-request.raw', request)
        return directory, request

    def test_all_eighty_slots_pair_same_world_and_seed(self):
        self.assertEqual(len(self.plan['trajectories']), 80)
        original = skill.read(self.root / self.plan['baseline']['root'] / 'study-protocol.json')
        originals = {r['directory']: r for r in original['trajectories']}
        for row in self.plan['trajectories']:
            before = originals[row['baseline_directory']]
            self.assertEqual(row['seed'], before['seed'])
            self.assertEqual(row['condition'], {**before['condition'], 'skill': 'guided'})
        for relative, sha in self.plan['copied_file_hashes'].items():
            self.assertEqual((self.root / relative).read_bytes(), (self.root / self.plan['baseline']['root'] / relative).read_bytes())
            self.assertEqual(skill.base.sha(self.root / relative), sha)
        self.assertEqual(skill.validate_frozen(self.root)['max_turns'], original['max_turns'])

    def test_skill_is_exact_append_and_original_global_is_restored(self):
        before = skill.base.SYSTEM
        with skill.installed_skill(self.plan):
            self.assertEqual(skill.base.SYSTEM, before + self.plan['skill']['addendum'])
        self.assertEqual(skill.base.SYSTEM, before)

    def test_invalid_skill_hash_rejected(self):
        self.plan['skill']['sha256'] = '0' * 64; self.update_plan()
        with self.assertRaisesRegex(ValueError, 'skill changed'):
            skill.validate_frozen(self.root)

    def test_world_overlay_rejected(self):
        relative = next(n for n in self.plan['copied_file_hashes'] if n.endswith('loopocel.json'))
        (self.root / relative).write_text('{}')
        with self.assertRaisesRegex(ValueError, 'Copied baseline source changed'):
            skill.validate_frozen(self.root)

    def test_seed_drift_rejected(self):
        self.plan['trajectories'][0]['seed'] += 1; self.update_plan()
        with self.assertRaisesRegex(ValueError, 'Pair identity/seed drift'):
            skill.validate_frozen(self.root)

    def test_exact_actual_instruction_and_request_pass(self):
        directory, _ = self.make_capture()
        self.assertTrue(skill.skill_check(directory, self.root, self.plan)['passed'])

    def test_missing_skill_in_actual_request_rejected(self):
        directory, request = self.make_capture()
        request['messages'][0]['content'] = skill.ORIGINAL_SYSTEM
        skill.write(directory / 'provider/turn-01-request.raw', request)
        self.assertFalse(skill.skill_check(directory, self.root, self.plan)['passed'])

    def test_actual_request_seed_drift_rejected(self):
        directory, request = self.make_capture(); request['seed'] += 100
        skill.write(directory / 'provider/turn-01-request.raw', request)
        self.assertFalse(skill.skill_check(directory, self.root, self.plan)['passed'])

    def test_actual_request_schema_drift_rejected(self):
        directory, request = self.make_capture(); request['response_format'] = {}
        skill.write(directory / 'provider/turn-01-request.raw', request)
        self.assertFalse(skill.skill_check(directory, self.root, self.plan)['passed'])

    def test_missing_instruction_payload_rejected(self):
        directory, _ = self.make_capture(); log = skill.read(directory / 'loopocel.json')
        log['objects'][0]['attributes'] = []; skill.write(directory / 'loopocel.json', log)
        self.assertFalse(skill.skill_check(directory, self.root, self.plan)['passed'])

    def test_existing_attempt_never_calls_model_or_replaces(self):
        row = self.plan['trajectories'][0]; directory = self.root / row['directory']; directory.mkdir(parents=True)
        with patch.object(skill.base, 'run') as run:
            with self.assertRaisesRegex(ValueError, 'replacement prohibited'):
                skill.worker(self.root, row['directory'])
            run.assert_not_called()

    def test_capture_mutation_changes_resume_integrity(self):
        directory, request = self.make_capture(); before = skill.evidence_hashes(directory)
        request['messages'][1]['content'] = 'Different task'
        skill.write(directory / 'provider/turn-01-request.raw', request)
        self.assertNotEqual(skill.evidence_hashes(directory), before)


if __name__ == '__main__':
    unittest.main()
