"""Morse-aware weighted edit channel and boundary-correction lattice."""

from __future__ import annotations

from dataclasses import dataclass
from math import inf
from typing import Iterable, Literal


MORSE_CODE = {
    "A": ".-", "B": "-...", "C": "-.-.", "D": "-..", "E": ".",
    "F": "..-.", "G": "--.", "H": "....", "I": "..", "J": ".---",
    "K": "-.-", "L": ".-..", "M": "--", "N": "-.", "O": "---",
    "P": ".--.", "Q": "--.-", "R": ".-.", "S": "...", "T": "-",
    "U": "..-", "V": "...-", "W": ".--", "X": "-..-", "Y": "-.--",
    "Z": "--..",
}


@dataclass(frozen=True)
class MorseEditCosts:
    substitution: float = 1.0
    insertion: float = 1.0
    deletion: float = 1.0
    transposition: float = 0.80
    boundary_insertion: float = 1.20
    boundary_deletion: float = 1.20

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            if value < 0.0:
                raise ValueError(f"{name} cannot be negative")


@dataclass(frozen=True)
class MorseEdit:
    kind: Literal["match", "substitute", "insert", "delete", "transpose"]
    source: str
    target: str


@dataclass(frozen=True)
class MorseCandidate:
    letter: str
    morse: str
    cost: float
    edits: tuple[MorseEdit, ...]


@dataclass(frozen=True)
class MorseWordHypothesis:
    text: str
    cost: float
    trace: tuple[str, ...]


@dataclass(frozen=True)
class _LatticeEdge:
    start: int
    end: int
    text: str
    cost: float
    trace: tuple[str, ...]


def _validate_morse(value: str) -> str:
    value = str(value).strip()
    if not value:
        raise ValueError("Morse segment cannot be empty")
    invalid = set(value) - {".", "-"}
    if invalid:
        raise ValueError(f"Morse segment contains invalid symbols: {sorted(invalid)}")
    return value


def weighted_morse_distance(
    observed: str,
    target: str,
    costs: MorseEditCosts | None = None,
) -> tuple[float, tuple[MorseEdit, ...]]:
    """Return weighted Damerau-Levenshtein cost from observed to target."""

    observed = _validate_morse(observed)
    target = _validate_morse(target)
    costs = costs or MorseEditCosts()
    rows = len(observed) + 1
    columns = len(target) + 1
    dp = [[inf] * columns for _ in range(rows)]
    back: list[list[tuple[int, int, MorseEdit] | None]] = [
        [None] * columns for _ in range(rows)
    ]
    dp[0][0] = 0.0

    for i in range(1, rows):
        dp[i][0] = dp[i - 1][0] + costs.deletion
        back[i][0] = (
            i - 1,
            0,
            MorseEdit("delete", observed[i - 1], ""),
        )
    for j in range(1, columns):
        dp[0][j] = dp[0][j - 1] + costs.insertion
        back[0][j] = (
            0,
            j - 1,
            MorseEdit("insert", "", target[j - 1]),
        )

    for i in range(1, rows):
        for j in range(1, columns):
            same = observed[i - 1] == target[j - 1]
            diagonal_cost = dp[i - 1][j - 1] + (0.0 if same else costs.substitution)
            choices: list[tuple[float, int, int, MorseEdit]] = [
                (
                    diagonal_cost,
                    i - 1,
                    j - 1,
                    MorseEdit(
                        "match" if same else "substitute",
                        observed[i - 1],
                        target[j - 1],
                    ),
                ),
                (
                    dp[i - 1][j] + costs.deletion,
                    i - 1,
                    j,
                    MorseEdit("delete", observed[i - 1], ""),
                ),
                (
                    dp[i][j - 1] + costs.insertion,
                    i,
                    j - 1,
                    MorseEdit("insert", "", target[j - 1]),
                ),
            ]
            if (
                i >= 2
                and j >= 2
                and observed[i - 2] == target[j - 1]
                and observed[i - 1] == target[j - 2]
            ):
                choices.append(
                    (
                        dp[i - 2][j - 2] + costs.transposition,
                        i - 2,
                        j - 2,
                        MorseEdit(
                            "transpose",
                            observed[i - 2 : i],
                            target[j - 2 : j],
                        ),
                    )
                )
            best_cost, prev_i, prev_j, operation = min(
                choices,
                key=lambda item: (item[0], item[3].kind != "match"),
            )
            dp[i][j] = best_cost
            back[i][j] = (prev_i, prev_j, operation)

    edits: list[MorseEdit] = []
    i, j = len(observed), len(target)
    while i or j:
        previous = back[i][j]
        if previous is None:
            raise RuntimeError("Incomplete Morse edit backtrace")
        prev_i, prev_j, operation = previous
        edits.append(operation)
        i, j = prev_i, prev_j
    edits.reverse()
    return dp[-1][-1], tuple(edits)


class MorseCorrector:
    """Generate character and word hypotheses without hard-decoding early."""

    def __init__(
        self,
        costs: MorseEditCosts | None = None,
        alphabet: dict[str, str] | None = None,
    ) -> None:
        self.costs = costs or MorseEditCosts()
        self.alphabet = dict(alphabet or MORSE_CODE)

    def candidates(
        self,
        observed: str,
        limit: int = 8,
        maximum_cost: float = 3.0,
    ) -> list[MorseCandidate]:
        observed = _validate_morse(observed)
        if limit <= 0:
            raise ValueError("limit must be positive")
        candidates = []
        for letter, morse in self.alphabet.items():
            cost, edits = weighted_morse_distance(observed, morse, self.costs)
            if cost <= maximum_cost:
                candidates.append(MorseCandidate(letter, morse, cost, edits))
        candidates.sort(key=lambda item: (item.cost, len(item.morse), item.letter))
        return candidates[:limit]

    @staticmethod
    def _candidate_trace(observed: str, candidate: MorseCandidate) -> str:
        edit_count = sum(edit.kind != "match" for edit in candidate.edits)
        return (
            f"segment {observed!r} -> {candidate.letter} "
            f"({candidate.morse}, edits={edit_count}, cost={candidate.cost:.2f})"
        )

    def _edges_from(
        self,
        segments: list[str],
        index: int,
        candidates_per_segment: int,
        maximum_character_cost: float,
    ) -> Iterable[_LatticeEdge]:
        observed = segments[index]
        for candidate in self.candidates(
            observed,
            limit=candidates_per_segment,
            maximum_cost=maximum_character_cost,
        ):
            yield _LatticeEdge(
                index,
                index + 1,
                candidate.letter,
                candidate.cost,
                (self._candidate_trace(observed, candidate),),
            )

        if index + 1 < len(segments):
            merged = observed + segments[index + 1]
            for candidate in self.candidates(
                merged,
                limit=max(2, candidates_per_segment // 2),
                maximum_cost=maximum_character_cost,
            ):
                yield _LatticeEdge(
                    index,
                    index + 2,
                    candidate.letter,
                    candidate.cost + self.costs.boundary_deletion,
                    (
                        f"delete boundary between {observed!r} and "
                        f"{segments[index + 1]!r}",
                        self._candidate_trace(merged, candidate),
                    ),
                )

        for split_at in range(1, len(observed)):
            left_observed = observed[:split_at]
            right_observed = observed[split_at:]
            left_candidates = self.candidates(
                left_observed,
                limit=2,
                maximum_cost=maximum_character_cost,
            )
            right_candidates = self.candidates(
                right_observed,
                limit=2,
                maximum_cost=maximum_character_cost,
            )
            for left in left_candidates:
                for right in right_candidates:
                    yield _LatticeEdge(
                        index,
                        index + 1,
                        left.letter + right.letter,
                        (
                            left.cost
                            + right.cost
                            + self.costs.boundary_insertion
                        ),
                        (
                            f"insert boundary in {observed!r} at {split_at}",
                            self._candidate_trace(left_observed, left),
                            self._candidate_trace(right_observed, right),
                        ),
                    )

    def word_hypotheses(
        self,
        segments: Iterable[str],
        beam_width: int = 64,
        candidates_per_segment: int = 8,
        maximum_character_cost: float = 3.0,
    ) -> list[MorseWordHypothesis]:
        normalized = [_validate_morse(segment) for segment in segments]
        if not normalized:
            raise ValueError("A Morse word needs at least one segment")
        if beam_width <= 0:
            raise ValueError("beam_width must be positive")

        states: dict[int, list[MorseWordHypothesis]] = {
            0: [MorseWordHypothesis("", 0.0, ())]
        }
        for index in range(len(normalized)):
            current = states.get(index, [])
            if not current:
                continue
            edges = list(
                self._edges_from(
                    normalized,
                    index,
                    candidates_per_segment,
                    maximum_character_cost,
                )
            )
            for hypothesis in current:
                for edge in edges:
                    states.setdefault(edge.end, []).append(
                        MorseWordHypothesis(
                            hypothesis.text + edge.text,
                            hypothesis.cost + edge.cost,
                            hypothesis.trace + edge.trace,
                        )
                    )
            for end in {edge.end for edge in edges}:
                unique: dict[str, MorseWordHypothesis] = {}
                for hypothesis in states.get(end, []):
                    previous = unique.get(hypothesis.text)
                    if previous is None or hypothesis.cost < previous.cost:
                        unique[hypothesis.text] = hypothesis
                states[end] = sorted(
                    unique.values(), key=lambda item: (item.cost, item.text)
                )[:beam_width]

        return sorted(
            states.get(len(normalized), []),
            key=lambda item: (item.cost, item.text),
        )[:beam_width]
