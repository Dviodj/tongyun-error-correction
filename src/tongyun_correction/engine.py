"""Joint Morse-channel and English-context correction engine."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import exp, log1p
from pathlib import Path
from typing import Iterable, Sequence

from .language import NGramLanguageModel, tokenize
from .lexicon import SymDeleteLexicon
from .morse import MorseCorrector, MorseWordHypothesis


@dataclass(frozen=True)
class CorrectionConfig:
    """Search limits and weights for the joint decoder."""

    morse_weight: float = 1.0
    word_edit_weight: float = 1.25
    language_weight: float = 1.0
    frequency_weight: float = 0.08
    maximum_word_distance: int = 2
    word_candidate_limit: int = 16
    morse_beam_width: int = 64
    sentence_beam_width: int = 64
    candidates_per_morse_segment: int = 8
    maximum_character_cost: float = 3.0

    def __post_init__(self) -> None:
        nonnegative = (
            "morse_weight",
            "word_edit_weight",
            "language_weight",
            "frequency_weight",
            "maximum_word_distance",
            "maximum_character_cost",
        )
        for name in nonnegative:
            if getattr(self, name) < 0:
                raise ValueError(f"{name} cannot be negative")
        positive = (
            "word_candidate_limit",
            "morse_beam_width",
            "sentence_beam_width",
            "candidates_per_morse_segment",
        )
        for name in positive:
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")


@dataclass(frozen=True)
class CorrectionEdit:
    """One proposed word-level edit; it is never applied automatically."""

    word_index: int
    source: str
    target: str
    reason: str

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class CorrectionSuggestion:
    corrected_text: str
    score: float
    confidence: float
    edits: tuple[CorrectionEdit, ...]
    requires_confirmation: bool = True

    def as_dict(self) -> dict[str, object]:
        value = asdict(self)
        value["edits"] = [edit.as_dict() for edit in self.edits]
        return value


@dataclass(frozen=True)
class CorrectionResult:
    original_text: str
    suggestions: tuple[CorrectionSuggestion, ...]
    raw_morse: tuple[tuple[str, ...], ...] | None = None
    requires_confirmation: bool = True

    def as_dict(self) -> dict[str, object]:
        return {
            "original_text": self.original_text,
            "suggestions": [suggestion.as_dict() for suggestion in self.suggestions],
            "raw_morse": self.raw_morse,
            "requires_confirmation": self.requires_confirmation,
        }


@dataclass(frozen=True)
class _WordChoice:
    word: str
    source: str
    morse_cost: float
    word_edit_distance: int
    frequency: int
    trace: tuple[str, ...] = ()


@dataclass(frozen=True)
class _SentenceState:
    words: tuple[str, ...]
    choices: tuple[_WordChoice, ...]
    score: float


class JointCorrectionEngine:
    """Keep multiple Morse and spelling hypotheses until sentence decoding."""

    def __init__(
        self,
        language_model: NGramLanguageModel,
        lexicon: SymDeleteLexicon,
        morse_corrector: MorseCorrector | None = None,
        config: CorrectionConfig | None = None,
    ) -> None:
        self.language_model = language_model
        self.lexicon = lexicon
        self.morse_corrector = morse_corrector or MorseCorrector()
        self.config = config or CorrectionConfig()
        if self.config.maximum_word_distance > self.lexicon.maximum_distance:
            raise ValueError(
                "config.maximum_word_distance exceeds the lexicon index distance"
            )

    @classmethod
    def from_sentences(
        cls,
        sentences: Iterable[str],
        config: CorrectionConfig | None = None,
    ) -> "JointCorrectionEngine":
        materialized = [str(sentence) for sentence in sentences]
        language_model = NGramLanguageModel().fit(materialized)
        maximum_distance = (config or CorrectionConfig()).maximum_word_distance
        lexicon = SymDeleteLexicon.from_frequencies(
            {
                word: count
                for word in language_model.unigrams
                if word != "</S>"
                for count in [language_model.frequency(word)]
                if count > 0
            },
            maximum_distance=maximum_distance,
        )
        return cls(language_model, lexicon, config=config)

    @classmethod
    def from_corpus_file(
        cls,
        path: str | Path,
        config: CorrectionConfig | None = None,
    ) -> "JointCorrectionEngine":
        corpus_path = Path(path)
        sentences = corpus_path.read_text(encoding="utf-8").splitlines()
        return cls.from_sentences(sentences, config=config)

    def _text_choices(self, source: str) -> list[_WordChoice]:
        unique: dict[str, _WordChoice] = {
            source: _WordChoice(
                source,
                source,
                0.0,
                0,
                self.lexicon.frequency(source),
            )
        }
        for candidate in self.lexicon.lookup(
            source,
            maximum_distance=self.config.maximum_word_distance,
            limit=self.config.word_candidate_limit,
        ):
            unique[candidate.word] = _WordChoice(
                candidate.word,
                source,
                0.0,
                candidate.distance,
                candidate.frequency,
            )
        return sorted(
            unique.values(),
            key=lambda item: (
                item.word_edit_distance,
                -item.frequency,
                item.word,
            ),
        )

    def _morse_choices(
        self,
        source: str,
        hypotheses: Sequence[MorseWordHypothesis],
    ) -> list[_WordChoice]:
        unique: dict[str, _WordChoice] = {}
        for hypothesis_index, hypothesis in enumerate(hypotheses):
            direct = _WordChoice(
                hypothesis.text,
                source,
                hypothesis.cost,
                0,
                self.lexicon.frequency(hypothesis.text),
                hypothesis.trace,
            )
            # Keep the literal lowest-cost decode even when it is out of
            # vocabulary, but do not let dozens of other non-words crowd
            # English candidates out of the bounded sentence beam.
            if hypothesis_index == 0 or direct.frequency > 0:
                previous = unique.get(direct.word)
                if (
                    previous is None
                    or self._channel_cost(direct) < self._channel_cost(previous)
                ):
                    unique[direct.word] = direct

            for candidate in self.lexicon.lookup(
                hypothesis.text,
                maximum_distance=self.config.maximum_word_distance,
                limit=self.config.word_candidate_limit,
            ):
                choice = _WordChoice(
                    candidate.word,
                    source,
                    hypothesis.cost,
                    candidate.distance,
                    candidate.frequency,
                    hypothesis.trace,
                )
                previous = unique.get(choice.word)
                if (
                    previous is None
                    or self._channel_cost(choice) < self._channel_cost(previous)
                ):
                    unique[choice.word] = choice

        return sorted(
            unique.values(),
            key=lambda item: (
                self._channel_cost(item),
                -item.frequency,
                item.word,
            ),
        )[: self.config.word_candidate_limit]

    def _channel_cost(self, choice: _WordChoice) -> float:
        return (
            self.config.morse_weight * choice.morse_cost
            + self.config.word_edit_weight * choice.word_edit_distance
        )

    def _decode(
        self,
        choices_by_position: Sequence[Sequence[_WordChoice]],
    ) -> list[_SentenceState]:
        states = [_SentenceState((), (), 0.0)]
        for choices in choices_by_position:
            expanded: list[_SentenceState] = []
            for state in states:
                context = ("<S>", "<S>", *state.words)
                for choice in choices:
                    language_score = self.language_model.log_probability(
                        choice.word, context
                    )
                    local_score = (
                        -self._channel_cost(choice)
                        + self.config.language_weight * language_score
                        + self.config.frequency_weight * log1p(choice.frequency)
                    )
                    expanded.append(
                        _SentenceState(
                            state.words + (choice.word,),
                            state.choices + (choice,),
                            state.score + local_score,
                        )
                    )

            best_by_text: dict[tuple[str, ...], _SentenceState] = {}
            for state in expanded:
                previous = best_by_text.get(state.words)
                if previous is None or state.score > previous.score:
                    best_by_text[state.words] = state
            states = sorted(
                best_by_text.values(),
                key=lambda item: (-item.score, item.words),
            )[: self.config.sentence_beam_width]

        finished = [
            _SentenceState(
                state.words,
                state.choices,
                state.score
                + self.config.language_weight
                * self.language_model.end_log_probability(
                    ("<S>", "<S>", *state.words)
                ),
            )
            for state in states
        ]
        return sorted(finished, key=lambda item: (-item.score, item.words))

    @staticmethod
    def _reason(choice: _WordChoice) -> str:
        reasons = []
        if choice.morse_cost > 0:
            reasons.append(f"Morse channel cost {choice.morse_cost:.2f}")
        if choice.word_edit_distance:
            reasons.append(f"English edit distance {choice.word_edit_distance}")
        if choice.trace and choice.morse_cost > 0:
            reasons.append(choice.trace[-1])
        return "; ".join(reasons) or "context ranking"

    def _result(
        self,
        original_words: Sequence[str],
        states: Sequence[_SentenceState],
        top_n: int,
        raw_morse: tuple[tuple[str, ...], ...] | None = None,
    ) -> CorrectionResult:
        if top_n <= 0:
            raise ValueError("top_n must be positive")
        selected = list(states[:top_n])
        if not selected:
            raise RuntimeError("Decoder produced no sentence hypotheses")

        best_score = selected[0].score
        probabilities = [exp(state.score - best_score) for state in selected]
        probability_sum = sum(probabilities)
        suggestions = []
        for state, probability in zip(selected, probabilities):
            edits = tuple(
                CorrectionEdit(
                    index,
                    original_words[index],
                    word,
                    self._reason(state.choices[index]),
                )
                for index, word in enumerate(state.words)
                if word != original_words[index]
            )
            suggestions.append(
                CorrectionSuggestion(
                    corrected_text=" ".join(state.words),
                    score=state.score,
                    confidence=min(0.99, probability / probability_sum),
                    edits=edits,
                )
            )
        return CorrectionResult(
            original_text=" ".join(original_words),
            suggestions=tuple(suggestions),
            raw_morse=raw_morse,
        )

    def correct_text(self, text: str, top_n: int = 3) -> CorrectionResult:
        original_words = tokenize(text)
        if not original_words:
            raise ValueError("Text contains no English words")
        choices = [self._text_choices(word) for word in original_words]
        return self._result(original_words, self._decode(choices), top_n)

    def correct_morse(
        self,
        morse_words: Iterable[Iterable[str]],
        raw_text: str | None = None,
        top_n: int = 3,
    ) -> CorrectionResult:
        normalized = tuple(
            tuple(str(segment).strip() for segment in word)
            for word in morse_words
        )
        if not normalized or any(not word for word in normalized):
            raise ValueError("Morse input needs at least one non-empty word")

        hypotheses_by_word = [
            self.morse_corrector.word_hypotheses(
                word,
                beam_width=self.config.morse_beam_width,
                candidates_per_segment=self.config.candidates_per_morse_segment,
                maximum_character_cost=self.config.maximum_character_cost,
            )
            for word in normalized
        ]
        if any(not hypotheses for hypotheses in hypotheses_by_word):
            raise ValueError("No Morse hypotheses could be generated")

        deterministic_words = [hypotheses[0].text for hypotheses in hypotheses_by_word]
        if raw_text is not None:
            supplied_words = tokenize(raw_text)
            if len(supplied_words) != len(normalized):
                raise ValueError("raw_text must contain one word per Morse word")
            original_words = supplied_words
        else:
            original_words = deterministic_words

        choices = [
            self._morse_choices(source, hypotheses)
            for source, hypotheses in zip(original_words, hypotheses_by_word)
        ]
        return self._result(
            original_words,
            self._decode(choices),
            top_n,
            raw_morse=normalized,
        )
