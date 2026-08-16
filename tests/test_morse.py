import sys
from pathlib import Path
import unittest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tongyun_correction.morse import MorseCorrector, weighted_morse_distance


class MorseTests(unittest.TestCase):
    def setUp(self) -> None:
        self.corrector = MorseCorrector()

    def test_exact_code_is_first_zero_cost_candidate(self) -> None:
        candidate = self.corrector.candidates("....")[0]
        self.assertEqual(candidate.letter, "H")
        self.assertEqual(candidate.cost, 0.0)

    def test_transposition_is_a_single_weighted_operation(self) -> None:
        cost, edits = weighted_morse_distance(".-", "-.")
        self.assertEqual(cost, 0.8)
        self.assertEqual([edit.kind for edit in edits], ["transpose"])

    def test_missing_boundary_can_be_inserted(self) -> None:
        hypotheses = self.corrector.word_hypotheses(["...---"])
        by_text = {hypothesis.text: hypothesis for hypothesis in hypotheses}
        self.assertIn("SO", by_text)
        self.assertTrue(any("insert boundary" in item for item in by_text["SO"].trace))

    def test_extra_boundary_can_be_deleted(self) -> None:
        hypotheses = self.corrector.word_hypotheses([".", "..."])
        by_text = {hypothesis.text: hypothesis for hypothesis in hypotheses}
        self.assertIn("H", by_text)
        self.assertTrue(any("delete boundary" in item for item in by_text["H"].trace))


if __name__ == "__main__":
    unittest.main()
