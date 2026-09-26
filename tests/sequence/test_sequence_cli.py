"""Protect captured content at the HTML publication boundary."""
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from loopocel.sequence.cli import render_html, write_json


class SequenceArtifactTests(unittest.TestCase):
    def test_both_module_entrypoints_display_help(self):
        root = Path(__file__).resolve().parents[2]
        for module in ("loopocel.sequence", "loopocel.sequence.cli"):
            with self.subTest(module=module):
                result = subprocess.run([sys.executable, "-m", module, "--help"],
                                        cwd=root, env={**os.environ, "PYTHONPATH": str(root / "src")},
                                        text=True, capture_output=True, check=True)
                self.assertIn("{build,project}", result.stdout)

    def test_custom_classes_require_custom_preset_at_cli(self):
        root = Path(__file__).resolve().parents[2]
        result = subprocess.run([sys.executable, "-m", "loopocel.sequence", "project", "unused.json",
                                 "--class", "Prompt", "--output", "unused-output.json"],
                                cwd=root, env={**os.environ, "PYTHONPATH": str(root / "src")},
                                text=True, capture_output=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn("--class requires --preset custom", result.stderr)

    def test_payload_cannot_terminate_data_script(self):
        payload = {"content": '</script><img src=x onerror="alert(1)">'}
        rendered = render_html('__SEQUENCE_DATA__', '', '', payload)
        self.assertNotIn('<', rendered)
        self.assertEqual(json.loads(rendered), payload)

    def test_captured_template_tokens_are_never_substituted(self):
        payload = {"content": '__SEQUENCE_JS__ __SEQUENCE_CSS__ __SEQUENCE_DATA__'}
        rendered = render_html('__SEQUENCE_DATA__', 'css content', 'js content', payload)
        self.assertEqual(json.loads(rendered), payload)

    def test_unicode_and_prototype_key_remain_plain_json_data(self):
        payload = {'__proto__': {'name': 'captured'}, 'content': '货代\u2028\u2029'}
        rendered = render_html('__SEQUENCE_DATA__', '', '', payload)
        self.assertEqual(json.loads(rendered), payload)
        self.assertNotIn('\u2028', rendered)

    def test_non_json_numeric_values_are_rejected(self):
        with self.assertRaises(ValueError):
            render_html('__SEQUENCE_DATA__', '', '', {'number': math.nan})
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                write_json(Path(directory) / 'data.json', {'number': math.inf})


if __name__ == '__main__':
    unittest.main()
