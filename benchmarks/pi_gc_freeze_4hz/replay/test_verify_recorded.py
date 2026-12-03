"""Check that the portable replay verifier rejects changes to real evidence."""

import gzip
import json
from pathlib import Path
import unittest

from verify_recorded import verify


class RecordedEvidenceTest(unittest.TestCase):
    def setUp(self):
        with gzip.open(Path(__file__).with_name("evidence.json.gz"), "rt") as stream:
            self.evidence = json.load(stream)

    def test_verified_outputs(self):
        result = verify(self.evidence)
        self.assertTrue(result["passed"])
        self.assertEqual(result["post_trim_exact_pairs"], 8)

    def test_changed_particle_state_after_trim_fails(self):
        particles = self.evidence["runs"]["freeze"]["frame"][-1]["pf"]["particles"]
        particles[-1] = "0" * 64
        with self.assertRaisesRegex(ValueError, "freeze differs from original frame 79 in pf"):
            verify(self.evidence)

    def test_trim_after_next_observation_fails(self):
        run = self.evidence["runs"]["freeze"]
        event = run["trim_events"][0]
        event["policy_end_ns"] = event["at_ns"] = run["frame"][72]["claim_ns"] + 1
        with self.assertRaisesRegex(ValueError, "Native malloc_trim"):
            verify(self.evidence)


if __name__ == "__main__":
    unittest.main()
