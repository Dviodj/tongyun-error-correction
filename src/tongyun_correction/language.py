"""Compact backoff word N-gram language model."""

from __future__ import annotations

from collections import Counter
from math import log
import re
from typing import Iterable, Sequence


TOKEN_PATTERN = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")


def tokenize(text: str) -> list[str]:
    return [match.group(0).upper() for match in TOKEN_PATTERN.finditer(str(text))]


class NGramLanguageModel:
    """Trigram model with explicit bigram/unigram backoff and add-k smoothing."""

    def __init__(self, smoothing: float = 0.10) -> None:
        if smoothing <= 0.0:
            raise ValueError("smoothing must be positive")
        self.smoothing = smoothing
        self.unigrams: Counter[str] = Counter()
        self.bigrams: Counter[tuple[str, str]] = Counter()
        self.trigrams: Counter[tuple[str, str, str]] = Counter()
        self._trained = False

    def fit(self, sentences: Iterable[str]) -> "NGramLanguageModel":
        self.unigrams.clear()
        self.bigrams.clear()
        self.trigrams.clear()
        sentence_count = 0
        for sentence in sentences:
            words = tokenize(sentence)
            if not words:
                continue
            sentence_count += 1
            sequence = ["<S>", "<S>", *words, "</S>"]
            self.unigrams.update(sequence[2:])
            self.bigrams.update(zip(sequence[1:], sequence[2:]))
            self.trigrams.update(zip(sequence, sequence[1:], sequence[2:]))
        if not sentence_count:
            raise ValueError("At least one non-empty sentence is required")
        self._trained = True
        return self

    @property
    def vocabulary_size(self) -> int:
        return max(1, len(self.unigrams))

    def frequency(self, word: str) -> int:
        return self.unigrams.get(str(word).upper(), 0)

    def log_probability(self, word: str, context: Sequence[str] = ()) -> float:
        if not self._trained:
            raise RuntimeError("Language model has not been trained")
        word = str(word).upper()
        context = [str(item).upper() for item in context]
        alpha = self.smoothing
        vocabulary = self.vocabulary_size

        if len(context) >= 2:
            first, second = context[-2], context[-1]
            trigram_count = self.trigrams[(first, second, word)]
            context_count = self.bigrams[(first, second)]
            if trigram_count or context_count:
                return log((trigram_count + alpha) / (context_count + alpha * vocabulary))
        if context:
            previous = context[-1]
            bigram_count = self.bigrams[(previous, word)]
            context_count = self.unigrams[previous]
            if bigram_count or context_count:
                return log((bigram_count + alpha) / (context_count + alpha * vocabulary))

        total = sum(self.unigrams.values())
        return log((self.unigrams[word] + alpha) / (total + alpha * vocabulary))

    def end_log_probability(self, context: Sequence[str]) -> float:
        return self.log_probability("</S>", context)

    def sentence_log_probability(self, words: Sequence[str]) -> float:
        context = ["<S>", "<S>"]
        score = 0.0
        for word in words:
            score += self.log_probability(word, context)
            context.append(str(word).upper())
        score += self.end_log_probability(context)
        return score
