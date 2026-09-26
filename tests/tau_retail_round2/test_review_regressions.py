"""Adversarial review counterexamples (2026-09-19); fixtures only, no source edits."""
import json
import unittest

from loopocel.tau_retail_round2.verify import PAYLOAD_KEYS, CLASSES, VerificationError, compare, reconstruct, source_oracle
from tests.tau_retail_round2.test_verify import fixture


FABRICATIONS = (
    ("ActionRequest", {"execution_id": "execution:FABRICATED", "dispatch_outcome": "success"}),
    ("ActionResult", {"business_state_after": {"order_status": "delivered"}, "verified_true": True}),
    ("Response", {"provider_request": {"model": "FABRICATED", "messages": ["complete provider input"]},
                  "capture_completeness": "complete"}),
    ("ProcessObject", {"state": {"status": "FABRICATED", "quantity": 99},
                       "state_reference_time": "2020-01-01T00:00:00"}),
)


class PayloadBoundaryRegressions(unittest.TestCase):
    def setUp(self):
        self.ocel, self.source = fixture()

    def alter(self, kind, transform):
        obj = next(o for o in self.ocel["objects"] if o["type"] == kind)
        attr = obj["attributes"][0]
        payload = json.loads(attr["value"])
        transform(payload)
        attr["value"] = json.dumps(payload)
        return obj["id"]

    def test_unmodified_fixture_still_reconstructs(self):
        oracle, _ = source_oracle(self.source)
        self.assertTrue(compare(reconstruct(self.ocel), oracle)["passed"])

    def test_fabricated_unprojected_payload_keys_are_rejected(self):
        for kind, extra in FABRICATIONS:
            with self.subTest(kind=kind):
                self.ocel, self.source = fixture()
                oid = self.alter(kind, lambda payload: payload.update(extra))
                with self.assertRaisesRegex(VerificationError, f"Undeclared payload keys for {oid}"):
                    reconstruct(self.ocel)

    def test_missing_declared_payload_key_is_rejected(self):
        self.alter("ActionRequest", lambda payload: payload.pop("call_index"))
        with self.assertRaisesRegex(VerificationError, "Undeclared payload keys"):
            reconstruct(self.ocel)

    def test_every_evidenced_class_declares_its_payload_boundary(self):
        self.assertEqual(set(PAYLOAD_KEYS), CLASSES)


if __name__ == "__main__":
    unittest.main()
