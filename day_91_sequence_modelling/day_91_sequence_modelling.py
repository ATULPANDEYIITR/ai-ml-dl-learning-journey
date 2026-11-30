#!/usr/bin/env python3
"""
Sequence Modeling
Sequential data, temporal dependencies, and sequence-to-sequence learning.

Implements:
- Sequential data representation
- Temporal feature extraction
- Sliding-window generation
- Train/test chronological splitting
- Vocabulary and token encoding
- Encoder-decoder recurrent neural network
- Teacher forcing
- Greedy sequence decoding
- Autoregressive numerical forecasting
- Evaluation metrics
- Validation and edge-case handling

Uses only the Python standard library.
"""

from __future__ import annotations

import json
import math
import random
import statistics
from dataclasses import dataclass, asdict
from enum import Enum
from pathlib import Path
from typing import Optional, Sequence


class SequenceError(Exception):
    """Raised when sequence data or operations are invalid."""


class SplitType(Enum):
    TRAIN = "train"
    VALIDATION = "validation"
    TEST = "test"


@dataclass(frozen=True)
class TimeStep:
    timestamp: int
    value: float

    def __post_init__(self):
        if self.timestamp < 0:
            raise SequenceError("Timestamp cannot be negative.")
        if not math.isfinite(self.value):
            raise SequenceError("Sequence values must be finite.")


@dataclass
class SequenceExample:
    source: list[int]
    target: list[int]


@dataclass
class ForecastResult:
    actual: float
    predicted: float
    absolute_error: float


class SequenceDataset:
    """Stores ordered observations and produces temporal windows."""

    def __init__(self, observations: Sequence[TimeStep]):
        if len(observations) < 2:
            raise SequenceError("At least two observations are required.")

        self.observations = list(observations)

        for previous, current in zip(
            self.observations, self.observations[1:]
        ):
            if current.timestamp <= previous.timestamp:
                raise SequenceError(
                    "Timestamps must be strictly increasing."
                )

    def sliding_windows(
        self,
        window_size: int,
        horizon: int = 1
    ) -> list[tuple[list[float], list[float]]]:

        if window_size <= 0 or horizon <= 0:
            raise SequenceError("Window and horizon must be positive.")

        values = [item.value for item in self.observations]
        windows = []

        for index in range(
            len(values) - window_size - horizon + 1
        ):
            source = values[index:index + window_size]
            target = values[
                index + window_size:index + window_size + horizon
            ]
            windows.append((source, target))

        if not windows:
            raise SequenceError("Insufficient data for requested windows.")

        return windows

    def chronological_split(
        self,
        train_ratio: float = 0.7,
        validation_ratio: float = 0.15
    ) -> dict[SplitType, list[TimeStep]]:

        if not 0 < train_ratio < 1:
            raise SequenceError("Invalid training ratio.")

        if not 0 <= validation_ratio < 1:
            raise SequenceError("Invalid validation ratio.")

        if train_ratio + validation_ratio >= 1:
            raise SequenceError("Test partition must be nonempty.")

        size = len(self.observations)
        train_end = int(size * train_ratio)
        validation_end = train_end + int(size * validation_ratio)

        if train_end == 0 or validation_end >= size:
            raise SequenceError("Dataset is too small for this split.")

        return {
            SplitType.TRAIN: self.observations[:train_end],
            SplitType.VALIDATION:
                self.observations[train_end:validation_end],
            SplitType.TEST: self.observations[validation_end:]
        }


class MinMaxScaler:
    """Normalizes numerical sequence values."""

    def __init__(self):
        self.minimum: Optional[float] = None
        self.maximum: Optional[float] = None

    def fit(self, values: Sequence[float]) -> None:
        if not values:
            raise SequenceError("Cannot fit scaler on empty data.")

        if not all(math.isfinite(v) for v in values):
            raise SequenceError("Scaler received non-finite values.")

        self.minimum = min(values)
        self.maximum = max(values)

    def transform(self, values: Sequence[float]) -> list[float]:
        if self.minimum is None or self.maximum is None:
            raise SequenceError("Scaler has not been fitted.")

        difference = self.maximum - self.minimum

        if difference == 0:
            return [0.0 for _ in values]

        return [
            (value - self.minimum) / difference
            for value in values
        ]

    def inverse_transform(self, values: Sequence[float]) -> list[float]:
        if self.minimum is None or self.maximum is None:
            raise SequenceError("Scaler has not been fitted.")

        difference = self.maximum - self.minimum

        return [
            value * difference + self.minimum
            for value in values
        ]


class Vocabulary:
    """Maps sequence tokens to integer identifiers."""

    PAD = "<PAD>"
    SOS = "<SOS>"
    EOS = "<EOS>"
    UNK = "<UNK>"

    def __init__(self):
        self.tokens = [self.PAD, self.SOS, self.EOS, self.UNK]
        self.token_to_id = {
            token: index for index, token in enumerate(self.tokens)
        }

    def fit(self, sequences: Sequence[Sequence[str]]) -> None:
        for sequence in sequences:
            for token in sequence:
                if token not in self.token_to_id:
                    self.token_to_id[token] = len(self.tokens)
                    self.tokens.append(token)

    def encode(self, sequence: Sequence[str]) -> list[int]:
        return [
            self.token_to_id.get(token, self.token_to_id[self.UNK])
            for token in sequence
        ]

    def decode(self, identifiers: Sequence[int]) -> list[str]:
        result = []

        for identifier in identifiers:
            if not 0 <= identifier < len(self.tokens):
                raise SequenceError("Unknown vocabulary identifier.")

            token = self.tokens[identifier]

            if token == self.EOS:
                break

            if token not in (self.PAD, self.SOS):
                result.append(token)

        return result


class RecurrentCell:
    """
    Vanilla recurrent neural cell.

    h_t = tanh(W_x x_t + W_h h_(t-1) + b)
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        rng: random.Random
    ):
        self.input_size = input_size
        self.hidden_size = hidden_size

        scale = math.sqrt(1.0 / hidden_size)

        self.wx = [
            [rng.uniform(-scale, scale) for _ in range(input_size)]
            for _ in range(hidden_size)
        ]

        self.wh = [
            [rng.uniform(-scale, scale) for _ in range(hidden_size)]
            for _ in range(hidden_size)
        ]

        self.bias = [0.0] * hidden_size

    def forward(
        self,
        inputs: Sequence[float],
        previous: Sequence[float]
    ) -> list[float]:

        result = []

        for row in range(self.hidden_size):
            activation = self.bias[row]

            activation += sum(
                self.wx[row][column] * inputs[column]
                for column in range(self.input_size)
            )

            activation += sum(
                self.wh[row][column] * previous[column]
                for column in range(self.hidden_size)
            )

            result.append(math.tanh(activation))

        return result


def softmax(logits: Sequence[float]) -> list[float]:
    if not logits:
        raise SequenceError("Softmax requires at least one value.")

    maximum = max(logits)
    exponentials = [math.exp(value - maximum) for value in logits]
    total = sum(exponentials)

    return [value / total for value in exponentials]


class Seq2SeqModel:
    """
    Encoder-decoder sequence-to-sequence model.

    The encoder processes the complete input sequence.
    The decoder generates target tokens autoregressively.

    Teacher forcing supplies the correct preceding target token
    during training-oriented forward passes.

    This implementation demonstrates forward inference rather
    than gradient-based parameter training.
    """

    def __init__(
        self,
        vocabulary_size: int,
        embedding_size: int = 8,
        hidden_size: int = 12,
        seed: int = 42
    ):
        if vocabulary_size < 4:
            raise SequenceError("Vocabulary is too small.")

        self.vocabulary_size = vocabulary_size
        self.embedding_size = embedding_size
        self.hidden_size = hidden_size

        rng = random.Random(seed)

        self.embedding = [
            [
                rng.uniform(-0.2, 0.2)
                for _ in range(embedding_size)
            ]
            for _ in range(vocabulary_size)
        ]

        self.encoder = RecurrentCell(
            embedding_size, hidden_size, rng
        )

        self.decoder = RecurrentCell(
            embedding_size, hidden_size, rng
        )

        self.output_weights = [
            [
                rng.uniform(-0.2, 0.2)
                for _ in range(hidden_size)
            ]
            for _ in range(vocabulary_size)
        ]

        self.output_bias = [0.0] * vocabulary_size

    def _validate_token(self, token: int) -> None:
        if not 0 <= token < self.vocabulary_size:
            raise SequenceError("Token ID is outside vocabulary.")

    def encode(self, source: Sequence[int]) -> list[float]:
        if not source:
            raise SequenceError("Source sequence cannot be empty.")

        hidden = [0.0] * self.hidden_size

        for token in source:
            self._validate_token(token)
            hidden = self.encoder.forward(
                self.embedding[token], hidden
            )

        return hidden

    def decode_step(
        self,
        token: int,
        hidden: Sequence[float]
    ) -> tuple[list[float], list[float]]:

        self._validate_token(token)

        next_hidden = self.decoder.forward(
            self.embedding[token], hidden
        )

        logits = []

        for index in range(self.vocabulary_size):
            value = self.output_bias[index]

            value += sum(
                self.output_weights[index][j] * next_hidden[j]
                for j in range(self.hidden_size)
            )

            logits.append(value)

        return next_hidden, softmax(logits)

    def teacher_forced_pass(
        self,
        source: Sequence[int],
        target: Sequence[int]
    ) -> list[list[float]]:

        if not target:
            raise SequenceError("Target sequence cannot be empty.")

        hidden = self.encode(source)
        current_token = 1  # SOS token
        predictions = []

        for expected_token in target:
            self._validate_token(expected_token)

            hidden, probabilities = self.decode_step(
                current_token, hidden
            )

            predictions.append(probabilities)
            current_token = expected_token

        return predictions

    def generate(
        self,
        source: Sequence[int],
        maximum_length: int = 20,
        eos_token: int = 2
    ) -> list[int]:

        if maximum_length <= 0:
            raise SequenceError("Maximum length must be positive.")

        hidden = self.encode(source)
        current_token = 1
        generated = []

        for _ in range(maximum_length):
            hidden, probabilities = self.decode_step(
                current_token, hidden
            )

            next_token = max(
                range(len(probabilities)),
                key=probabilities.__getitem__
            )

            if next_token == eos_token:
                break

            generated.append(next_token)
            current_token = next_token

        return generated


def mean_absolute_error(
    actual: Sequence[float],
    predicted: Sequence[float]
) -> float:

    if len(actual) != len(predicted) or not actual:
        raise SequenceError("Invalid evaluation sequences.")

    return statistics.mean(
        abs(a - p) for a, p in zip(actual, predicted)
    )


def autoregressive_forecast(
    history: Sequence[float],
    steps: int,
    smoothing: float = 0.5
) -> list[float]:
    """
    Simple exponential smoothing forecast.

    This is a numerical forecasting baseline, not the neural
    sequence-to-sequence model.
    """

    if not history or steps <= 0:
        raise SequenceError("History and forecast horizon are required.")

    if not 0 < smoothing <= 1:
        raise SequenceError("Smoothing must be in (0, 1].")

    if not all(math.isfinite(value) for value in history):
        raise SequenceError("History contains invalid values.")

    level = history[0]

    for observation in history[1:]:
        level = (
            smoothing * observation
            + (1 - smoothing) * level
        )

    return [level] * steps


def create_sample_dataset() -> SequenceDataset:
    observations = [
        TimeStep(timestamp=i, value=100 + 3 * i + math.sin(i / 2) * 5)
        for i in range(40)
    ]

    return SequenceDataset(observations)


def demonstrate_seq2seq() -> None:
    source_tokens = [
        ["the", "sensor", "detects", "motion"],
        ["the", "system", "records", "events"],
        ["the", "model", "predicts", "sequences"]
    ]

    target_tokens = [
        ["motion", "detected"],
        ["events", "recorded"],
        ["sequences", "predicted"]
    ]

    vocabulary = Vocabulary()
    vocabulary.fit(source_tokens + target_tokens)

    model = Seq2SeqModel(
        vocabulary_size=len(vocabulary.tokens),
        embedding_size=8,
        hidden_size=12
    )

    source = vocabulary.encode(source_tokens[0])
    target = vocabulary.encode(target_tokens[0])

    predictions = model.teacher_forced_pass(source, target)

    generated = model.generate(source, maximum_length=5)

    print("\nSequence-to-sequence demonstration")
    print("Source:", vocabulary.decode(source))
    print("Teacher-forced prediction steps:", len(predictions))
    print("Untrained generated sequence:", vocabulary.decode(generated))


def main() -> None:
    print("=" * 65)
    print("SEQUENCE MODELING")
    print("=" * 65)

    dataset = create_sample_dataset()

    print("\n1. Sequential observations")
    for observation in dataset.observations[:5]:
        print(asdict(observation))

    print("\n2. Chronological partitioning")
    partitions = dataset.chronological_split()

    for split, records in partitions.items():
        print(f"{split.value}: {len(records)} observations")

    print("\n3. Sliding-window generation")
    windows = dataset.sliding_windows(
        window_size=5,
        horizon=2
    )

    for source, target in windows[:3]:
        print("Input:", [round(v, 2) for v in source])
        print("Target:", [round(v, 2) for v in target])

    print("\n4. Numerical normalization")

    scaler = MinMaxScaler()
    train_values = [
        item.value for item in partitions[SplitType.TRAIN]
    ]

    scaler.fit(train_values)

    normalized = scaler.transform(train_values[:5])
    restored = scaler.inverse_transform(normalized)

    print("Normalized:", normalized)
    print("Restored:", restored)

    print("\n5. Autoregressive forecasting")

    history = [
        item.value for item in dataset.observations[:30]
    ]

    forecast = autoregressive_forecast(
        history,
        steps=5,
        smoothing=0.4
    )

    print("Forecast:", [round(v, 2) for v in forecast])

    print("\n6. Evaluation")

    actual = [
        item.value for item in dataset.observations[30:35]
    ]

    result = [
        ForecastResult(
            actual=a,
            predicted=p,
            absolute_error=abs(a - p)
        )
        for a, p in zip(actual, forecast)
    ]

    print("MAE:", round(mean_absolute_error(
        actual, forecast
    ), 4))

    for item in result:
        print(asdict(item))

    demonstrate_seq2seq()

    print("\n7. Validation checks")

    try:
        dataset.sliding_windows(100, 1)
    except SequenceError as error:
        print("Expected validation error:", error)

    print("\n8. Persisting sequence observations")

    output_path = Path("sequence_observations.json")

    payload = [
        asdict(item) for item in dataset.observations
    ]

    output_path.write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8"
    )

    print(f"Saved {len(payload)} records to {output_path}")

    print("\nSequence modeling execution completed.")


if __name__ == "__main__":
    main()
