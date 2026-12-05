"""A cheaper necessary gate must never turn a full-gate failure into success."""
from pathlib import Path
import random
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import rl_generation as R


class ScreenTests(unittest.TestCase):
    def row(self, cell, arm, count):
        return dict(cell=cell, arm=arm, routed=count, valid=True, final_read={"legalized": 0},
                    attempts=[], budget=10, start_ids=[])

    def test_every_failure_of_the_necessary_gate_implies_full_failure(self):
        rng = random.Random(1)
        fast = tuple(a for a in R.ARMS if a not in ("CG-G", "OM-G", "OM-L")) + ("BC-extra",)
        failures = 0
        for _ in range(200):
            rows = [self.row(c, a, rng.randrange(10, 21)) for c in R.CELLS for a in fast]
            screen = R.gate(rows, fast, ("H", "T4", "PF-G"))
            full = rows + [self.row(c, a, rng.randrange(5, 26)) for c in R.CELLS for a in ("CG-G", "OM-G", "OM-L")]
            if not screen["development_pass"]:
                failures += 1
                self.assertFalse(R.gate(full, R.ARMS + ("BC-extra",))["development_pass"])
        self.assertGreater(failures, 0)

    def test_screen_pass_does_not_establish_full_pass(self):
        fast = tuple(a for a in R.ARMS if a not in ("CG-G", "OM-G", "OM-L")) + ("BC-extra",)
        rows = [self.row(c, a, 15 if a == "EI2" else 10) for c in R.CELLS for a in fast]
        self.assertTrue(R.gate(rows, fast, ("H", "T4", "PF-G"))["development_pass"])
        full = rows + [self.row(c, a, 20) for c in R.CELLS for a in ("CG-G", "OM-G", "OM-L")]
        self.assertFalse(R.gate(full, R.ARMS + ("BC-extra",))["development_pass"])


if __name__ == "__main__":
    unittest.main()
