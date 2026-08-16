import sys
from pathlib import Path
import unittest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tongyun_correction.lexicon import SymDeleteLexicon, damerau_levenshtein


class LexiconTests(unittest.TestCase):
    def test_adjacent_transposition_counts_as_one_edit(self) -> None:
        self.assertEqual(damerau_levenshtein("TEH", "THE"), 1)

    def test_symmetric_delete_index_returns_verified_candidate(self) -> None:
        lexicon = SymDeleteLexicon.from_frequencies({"THE": 10, "THEN": 3})
        candidates = lexicon.lookup("TEH")
        self.assertEqual(candidates[0].word, "THE")
        self.assertEqual(candidates[0].distance, 1)


if __name__ == "__main__":
    unittest.main()
