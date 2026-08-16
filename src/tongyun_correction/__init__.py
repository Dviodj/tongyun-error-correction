"""Morse-aware and context-aware English correction."""

from .engine import (
    CorrectionConfig,
    CorrectionEdit,
    CorrectionResult,
    CorrectionSuggestion,
    JointCorrectionEngine,
)
from .language import NGramLanguageModel
from .lexicon import SymDeleteLexicon, WordCandidate, damerau_levenshtein
from .morse import (
    MORSE_CODE,
    MorseCandidate,
    MorseCorrector,
    MorseEditCosts,
    MorseWordHypothesis,
    weighted_morse_distance,
)

__all__ = [
    "CorrectionConfig",
    "CorrectionEdit",
    "CorrectionResult",
    "CorrectionSuggestion",
    "JointCorrectionEngine",
    "MORSE_CODE",
    "MorseCandidate",
    "MorseCorrector",
    "MorseEditCosts",
    "MorseWordHypothesis",
    "NGramLanguageModel",
    "SymDeleteLexicon",
    "WordCandidate",
    "damerau_levenshtein",
    "weighted_morse_distance",
]
