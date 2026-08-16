"""Symmetric-delete candidate index and exact Damerau-Levenshtein filter."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


def normalize_word(word: str) -> str:
    normalized = "".join(character for character in str(word).upper() if character.isalpha())
    if not normalized:
        raise ValueError(f"Word has no alphabetic characters: {word!r}")
    return normalized


def damerau_levenshtein(left: str, right: str) -> int:
    """Optimal string-alignment distance with adjacent transpositions."""

    left = str(left).upper()
    right = str(right).upper()
    rows = len(left) + 1
    columns = len(right) + 1
    distance = [[0] * columns for _ in range(rows)]
    for i in range(rows):
        distance[i][0] = i
    for j in range(columns):
        distance[0][j] = j

    for i in range(1, rows):
        for j in range(1, columns):
            substitution = 0 if left[i - 1] == right[j - 1] else 1
            distance[i][j] = min(
                distance[i - 1][j] + 1,
                distance[i][j - 1] + 1,
                distance[i - 1][j - 1] + substitution,
            )
            if (
                i > 1
                and j > 1
                and left[i - 1] == right[j - 2]
                and left[i - 2] == right[j - 1]
            ):
                distance[i][j] = min(distance[i][j], distance[i - 2][j - 2] + 1)
    return distance[-1][-1]


def _deletes(word: str, maximum_distance: int) -> set[str]:
    values = {word}
    frontier = {word}
    for _ in range(maximum_distance):
        next_frontier = set()
        for value in frontier:
            for index in range(len(value)):
                candidate = value[:index] + value[index + 1 :]
                if candidate not in values:
                    values.add(candidate)
                    next_frontier.add(candidate)
        frontier = next_frontier
        if not frontier:
            break
    return values


@dataclass(frozen=True)
class WordCandidate:
    word: str
    distance: int
    frequency: int


class SymDeleteLexicon:
    """Small dependency-free implementation of the SymSpell lookup idea."""

    def __init__(self, maximum_distance: int = 2) -> None:
        if maximum_distance < 0:
            raise ValueError("maximum_distance cannot be negative")
        self.maximum_distance = maximum_distance
        self.frequencies: dict[str, int] = {}
        self._index: dict[str, set[str]] = {}

    def add(self, word: str, frequency: int = 1) -> None:
        normalized = normalize_word(word)
        if frequency <= 0:
            raise ValueError("frequency must be positive")
        is_new = normalized not in self.frequencies
        self.frequencies[normalized] = self.frequencies.get(normalized, 0) + int(frequency)
        if is_new:
            for delete in _deletes(normalized, self.maximum_distance):
                self._index.setdefault(delete, set()).add(normalized)

    @classmethod
    def from_frequencies(
        cls,
        frequencies: dict[str, int],
        maximum_distance: int = 2,
    ) -> "SymDeleteLexicon":
        lexicon = cls(maximum_distance=maximum_distance)
        for word, frequency in frequencies.items():
            lexicon.add(word, frequency)
        return lexicon

    def __contains__(self, word: str) -> bool:
        try:
            normalized = normalize_word(word)
        except ValueError:
            return False
        return normalized in self.frequencies

    def frequency(self, word: str) -> int:
        try:
            normalized = normalize_word(word)
        except ValueError:
            return 0
        return self.frequencies.get(normalized, 0)

    def lookup(
        self,
        word: str,
        maximum_distance: int | None = None,
        limit: int = 16,
    ) -> list[WordCandidate]:
        normalized = normalize_word(word)
        maximum_distance = (
            self.maximum_distance if maximum_distance is None else maximum_distance
        )
        if maximum_distance < 0 or maximum_distance > self.maximum_distance:
            raise ValueError(
                f"maximum_distance must be in [0, {self.maximum_distance}]"
            )
        if limit <= 0:
            raise ValueError("limit must be positive")

        possible = set()
        for delete in _deletes(normalized, maximum_distance):
            possible.update(self._index.get(delete, ()))
        if normalized in self.frequencies:
            possible.add(normalized)

        candidates = []
        for candidate in possible:
            distance = damerau_levenshtein(normalized, candidate)
            if distance <= maximum_distance:
                candidates.append(
                    WordCandidate(
                        candidate,
                        distance,
                        self.frequencies[candidate],
                    )
                )
        candidates.sort(key=lambda item: (item.distance, -item.frequency, item.word))
        return candidates[:limit]

    def words(self) -> Iterable[str]:
        return self.frequencies.keys()
