import sys
from pathlib import Path
import unittest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tongyun_correction import JointCorrectionEngine


CORPUS = [
    "HELLO WORLD",
    "HELLO WORLD",
    "HELLO WORLD",
    "I WANT TO GO THERE",
    "I WANT TO GO THERE",
    "I WANT TO GO THERE",
    "THEIR DOG IS THERE",
    "PLEASE HELP ME",
]


class EngineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = JointCorrectionEngine.from_sentences(CORPUS)

    def test_context_repairs_real_word_error(self) -> None:
        result = self.engine.correct_text("I WANT TO GO THEIR")
        self.assertEqual(result.suggestions[0].corrected_text, "I WANT TO GO THERE")
        self.assertEqual(result.original_text, "I WANT TO GO THEIR")

    def test_morse_and_language_layers_work_jointly(self) -> None:
        result = self.engine.correct_morse(
            [
                ["....", ".", ".-..", ".-..", ".-"],
                [".--", "---", ".-.", ".-..", "-.."],
            ]
        )
        self.assertEqual(result.original_text, "HELLA WORLD")
        self.assertEqual(result.suggestions[0].corrected_text, "HELLO WORLD")
        self.assertIsNotNone(result.raw_morse)

    def test_correct_sentence_is_not_overcorrected(self) -> None:
        result = self.engine.correct_text("HELLO WORLD")
        self.assertEqual(result.suggestions[0].corrected_text, "HELLO WORLD")
        self.assertEqual(result.suggestions[0].edits, ())

    def test_suggestions_always_require_confirmation(self) -> None:
        result = self.engine.correct_text("TEH WORLD")
        self.assertTrue(result.requires_confirmation)
        self.assertTrue(all(item.requires_confirmation for item in result.suggestions))
        self.assertEqual(result.original_text, "TEH WORLD")

    def test_json_ready_contract_preserves_original(self) -> None:
        result = self.engine.correct_text("HELLO WROLD")
        payload = result.as_dict()
        self.assertEqual(payload["original_text"], "HELLO WROLD")
        self.assertTrue(payload["requires_confirmation"])
        self.assertIsInstance(payload["suggestions"], list)


if __name__ == "__main__":
    unittest.main()
