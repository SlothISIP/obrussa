"""RH reporting must never overwrite or collide with the trained policy checkpoint."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import rl_teach_repair as R


class ReportTests(unittest.TestCase):
    def test_report_preserves_trained_policy_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            checkpoint = b'{"model":"preserve-these-weights"}'
            (out / "policy.json").write_bytes(checkpoint)
            failed = None
            try:
                R.write_comparison(out, {"development_candidate": False})
            except FileExistsError as error:
                failed = error
            self.assertIsNone(failed, "comparison collides with the trained policy checkpoint")
            self.assertEqual((out / "policy.json").read_bytes(), checkpoint)
            self.assertEqual(json.loads((out / "comparison.json").read_text()), {"development_candidate": False})


if __name__ == "__main__":
    unittest.main()
