"""Source-boundary regressions independent of the converter."""
from pathlib import Path
import tempfile
import unittest

from tests.tau_retail_round2.test_verify import fixture
from loopocel.tau_retail_round2.verify import VerificationError, source_oracle, verify


class SourceAdmissionTests(unittest.TestCase):
    def test_wrong_pinned_bytes_fail_before_ocel_is_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / 'source.json'
            source.write_text('{}')
            with self.assertRaisesRegex(VerificationError, 'pinned retail corpus'):
                verify(source, Path(tmp) / 'missing-ocel.json')

    def test_unknown_terminal_role_is_rejected(self):
        _, source = fixture()
        source['simulations'][0]['messages'][-1]['role'] = 'unsupported-role'
        with self.assertRaisesRegex(VerificationError, 'Unsupported source role'):
            source_oracle(source)

    def test_multiple_terminal_inputs_are_rejected(self):
        _, source = fixture()
        messages = source['simulations'][0]['messages']
        messages.append(dict(messages[-1]))
        with self.assertRaisesRegex(VerificationError, 'terminal user input'):
            source_oracle(source)

    def test_missing_or_duplicate_result_is_rejected(self):
        for duplicate in (False, True):
            with self.subTest(duplicate=duplicate):
                _, source = fixture()
                messages = source['simulations'][0]['messages']
                if duplicate:
                    messages[4] = dict(messages[3])
                else:
                    del messages[4]
                with self.assertRaises(VerificationError):
                    source_oracle(source)

    def test_terminal_user_content_remains_outside_completed_turns(self):
        _, source = fixture()
        expected, _ = source_oracle(source)
        source['simulations'][0]['messages'][-1]['content'] = 'Another permitted terminal utterance.'
        actual, _ = source_oracle(source)
        self.assertEqual(expected, actual)


if __name__ == '__main__':
    unittest.main()
