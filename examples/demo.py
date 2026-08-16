"""Run a small end-to-end correction example without installing the package."""

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tongyun_correction import JointCorrectionEngine  # noqa: E402


engine = JointCorrectionEngine.from_corpus_file(ROOT / "data" / "default_corpus.txt")

text_result = engine.correct_text("I WANT TO GO THEIR")
print("Text input:", text_result.original_text)
print("Text suggestion:", text_result.suggestions[0].corrected_text)

morse_result = engine.correct_morse(
    [
        ["....", ".", ".-..", ".-..", ".-"],
        [".--", "---", ".-.", ".-..", "-.."],
    ]
)
print("Morse decode:", morse_result.original_text)
print("Morse suggestion:", morse_result.suggestions[0].corrected_text)
print("Confirmation required:", morse_result.requires_confirmation)
