#!/usr/bin/env python3
"""
Attention Mechanism: Query, Key, Value, Attention Scores and Weighted
Representations.

Implements:
- Stable softmax.
- Scaled dot-product attention.
- Query, key and value projections.
- Padding and causal masks.
- Multi-head attention.
- Attention-weighted representations.
- Numerical validation and deterministic tests.

Uses only the Python standard library.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Optional


class AttentionError(ValueError):
    """Raised when attention inputs violate mathematical constraints."""


def validate_matrix(matrix: list[list[float]], name: str) -> tuple[int, int]:
    if not matrix:
        raise AttentionError(f"{name} cannot be empty.")

    if not matrix[0]:
        raise AttentionError(f"{name} cannot have empty rows.")

    width = len(matrix[0])

    for row in matrix:
        if len(row) != width:
            raise AttentionError(f"{name} must be rectangular.")

        for value in row:
            if not isinstance(value, (int, float)):
                raise AttentionError(f"{name} contains a non-numeric value.")
            if not math.isfinite(value):
                raise AttentionError(f"{name} contains a non-finite value.")

    return len(matrix), width


def validate_compatible(
    query: list[list[float]],
    key: list[list[float]],
    value: list[list[float]]
) -> None:
    _, query_dim = validate_matrix(query, "Query")
    _, key_dim = validate_matrix(key, "Key")
    _, value_dim = validate_matrix(value, "Value")

    if query_dim != key_dim:
        raise AttentionError("Query and key dimensions must match.")

    if len(key) != len(value):
        raise AttentionError("Key and value sequence lengths must match.")


def softmax(scores: list[float]) -> list[float]:
    """Numerically stable softmax using maximum subtraction."""
    if not scores:
        raise AttentionError("Softmax requires at least one score.")

    if not all(math.isfinite(x) for x in scores):
        raise AttentionError("Softmax scores must be finite.")

    maximum = max(scores)
    exponentials = [math.exp(x - maximum) for x in scores]
    denominator = math.fsum(exponentials)

    if denominator == 0 or not math.isfinite(denominator):
        raise AttentionError("Invalid softmax normalization.")

    return [x / denominator for x in exponentials]


def dot(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        raise AttentionError("Vector dimensions do not match.")
    return math.fsum(x * y for x, y in zip(a, b))


def transpose(matrix: list[list[float]]) -> list[list[float]]:
    validate_matrix(matrix, "Matrix")
    return [list(row) for row in zip(*matrix)]


def matrix_multiply(
    a: list[list[float]],
    b: list[list[float]]
) -> list[list[float]]:
    """Multiply two rectangular matrices."""
    rows_a, cols_a = validate_matrix(a, "Matrix A")
    rows_b, cols_b = validate_matrix(b, "Matrix B")

    if cols_a != rows_b:
        raise AttentionError("Matrix multiplication dimensions do not match.")

    bt = transpose(b)

    return [
        [dot(a[i], bt[j]) for j in range(cols_b)]
        for i in range(rows_a)
    ]


@dataclass
class AttentionResult:
    scores: list[list[float]]
    weights: list[list[float]]
    representations: list[list[float]]

    def display(self, title: str) -> None:
        print(f"\n{title}")
        print("Attention scores:")
        for row in self.scores:
            print(["%.4f" % x if math.isfinite(x) else "-INF" for x in row])

        print("Attention weights:")
        for row in self.weights:
            print([round(x, 4) for x in row])

        print("Weighted representations:")
        for row in self.representations:
            print([round(x, 4) for x in row])


class ScaledDotProductAttention:
    def __init__(self, temperature: Optional[float] = None):
        if temperature is not None:
            if not math.isfinite(temperature) or temperature <= 0:
                raise AttentionError("Temperature must be positive and finite.")

        self.temperature = temperature

    def compute(
        self,
        query: list[list[float]],
        key: list[list[float]],
        value: list[list[float]],
        mask: Optional[list[list[bool]]] = None
    ) -> AttentionResult:

        validate_compatible(query, key, value)

        query_length = len(query)
        key_length = len(key)
        key_dimension = len(key[0])

        scale = self.temperature or math.sqrt(key_dimension)

        raw_scores = matrix_multiply(query, transpose(key))
        scores = [
            [score / scale for score in row]
            for row in raw_scores
        ]

        if mask is not None:
            if len(mask) != query_length:
                raise AttentionError("Mask query dimension is invalid.")

            for row in mask:
                if len(row) != key_length:
                    raise AttentionError("Mask key dimension is invalid.")

        weights = []

        for i, score_row in enumerate(scores):
            permitted = [
                j for j in range(key_length)
                if mask is None or mask[i][j]
            ]

            if not permitted:
                raise AttentionError(
                    f"Query position {i} has no permitted keys."
                )

            selected = softmax([score_row[j] for j in permitted])
            weight_row = [0.0] * key_length

            for j, probability in zip(permitted, selected):
                weight_row[j] = probability

            weights.append(weight_row)

        representations = matrix_multiply(weights, value)

        return AttentionResult(
            scores=scores,
            weights=weights,
            representations=representations
        )


class AttentionMasks:

    @staticmethod
    def causal(length: int) -> list[list[bool]]:
        if length <= 0:
            raise AttentionError("Sequence length must be positive.")

        return [
            [j <= i for j in range(length)]
            for i in range(length)
        ]

    @staticmethod
    def padding(valid_positions: list[bool], query_length: int):
        if not valid_positions or query_length <= 0:
            raise AttentionError("Invalid padding mask dimensions.")

        return [
            list(valid_positions)
            for _ in range(query_length)
        ]

    @staticmethod
    def combine(*masks):
        if not masks:
            raise AttentionError("At least one mask is required.")

        rows = len(masks[0])
        columns = len(masks[0][0])

        for mask in masks:
            if len(mask) != rows:
                raise AttentionError("Mask dimensions differ.")
            if any(len(row) != columns for row in mask):
                raise AttentionError("Mask dimensions differ.")

        return [
            [
                all(mask[i][j] for mask in masks)
                for j in range(columns)
            ]
            for i in range(rows)
        ]


class MultiHeadAttention:
    """
    Educational multi-head attention implementation.

    Each head has independent Q, K and V projection matrices.
    Head outputs are concatenated and passed through an output projection.
    """

    def __init__(
        self,
        model_dimension: int,
        number_of_heads: int,
        seed: int = 42
    ):
        if model_dimension <= 0 or number_of_heads <= 0:
            raise AttentionError("Dimensions must be positive.")

        if model_dimension % number_of_heads != 0:
            raise AttentionError(
                "Model dimension must be divisible by head count."
            )

        self.model_dimension = model_dimension
        self.number_of_heads = number_of_heads
        self.head_dimension = model_dimension // number_of_heads

        rng = random.Random(seed)

        def initialize():
            limit = math.sqrt(6 / (model_dimension + model_dimension))
            return [
                [
                    rng.uniform(-limit, limit)
                    for _ in range(model_dimension)
                ]
                for _ in range(model_dimension)
            ]

        self.wq = [initialize() for _ in range(number_of_heads)]
        self.wk = [initialize() for _ in range(number_of_heads)]
        self.wv = [initialize() for _ in range(number_of_heads)]
        self.wo = initialize()

        self.attention = ScaledDotProductAttention()

    def forward(
        self,
        inputs: list[list[float]],
        mask: Optional[list[list[bool]]] = None
    ) -> tuple[list[list[float]], list[list[list[float]]]]:

        _, dimension = validate_matrix(inputs, "Input")

        if dimension != self.model_dimension:
            raise AttentionError("Input dimension does not match model.")

        head_outputs = []
        all_weights = []

        for head in range(self.number_of_heads):
            q = matrix_multiply(inputs, self.wq[head])
            k = matrix_multiply(inputs, self.wk[head])
            v = matrix_multiply(inputs, self.wv[head])

            # Split projected vectors into independent head dimensions.
            start = 0
            end = self.head_dimension

            q = [row[start:end] for row in q]
            k = [row[start:end] for row in k]
            v = [row[start:end] for row in v]

            result = self.attention.compute(q, k, v, mask)

            head_outputs.append(result.representations)
            all_weights.append(result.weights)

        concatenated = [
            [
                head_outputs[h][position][dimension]
                for h in range(self.number_of_heads)
                for dimension in range(self.head_dimension)
            ]
            for position in range(len(inputs))
        ]

        output = matrix_multiply(concatenated, self.wo)

        return output, all_weights


def print_vector(name, values):
    print(f"{name}:")
    for row in values:
        print("  ", [round(x, 4) for x in row])


def run_tests():
    attention = ScaledDotProductAttention()

    q = [
        [1.0, 0.0],
        [0.0, 1.0]
    ]

    k = [
        [1.0, 0.0],
        [0.0, 1.0],
        [1.0, 1.0]
    ]

    v = [
        [10.0, 0.0],
        [0.0, 10.0],
        [5.0, 5.0]
    ]

    result = attention.compute(q, k, v)

    assert len(result.weights) == 2
    assert len(result.representations) == 2

    for row in result.weights:
        assert abs(sum(row) - 1.0) < 1e-9

    for row in result.representations:
        assert all(math.isfinite(x) for x in row)

    # Causal attention prevents access to future positions.
    causal = AttentionMasks.causal(3)

    assert causal[0] == [True, False, False]
    assert causal[1] == [True, True, False]

    causal_result = attention.compute(
        q=[
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 1.0]
        ],
        key=[
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 1.0]
        ],
        value=[
            [10.0, 0.0],
            [0.0, 10.0],
            [5.0, 5.0]
        ],
        mask=causal
    )

    assert causal_result.weights[0][1] == 0.0
    assert causal_result.weights[0][2] == 0.0

    # Padding mask prevents attention to padded tokens.
    padding = AttentionMasks.padding(
        [True, True, False],
        query_length=2
    )

    padded = attention.compute(q, k, v, padding)

    assert padded.weights[0][2] == 0.0

    # Stable softmax must handle large values.
    probabilities = softmax([1000.0, 1001.0, 1002.0])
    assert abs(sum(probabilities) - 1.0) < 1e-9

    # Multi-head attention.
    multihead = MultiHeadAttention(
        model_dimension=4,
        number_of_heads=2
    )

    inputs = [
        [1.0, 0.0, 0.5, 0.2],
        [0.0, 1.0, 0.2, 0.7],
        [0.5, 0.5, 0.3, 0.4]
    ]

    output, head_weights = multihead.forward(inputs)

    assert len(output) == 3
    assert len(output[0]) == 4
    assert len(head_weights) == 2

    try:
        attention.compute(
            [[1.0, 2.0]],
            [[1.0, 2.0]],
            [[1.0, 2.0]],
            [[False]]
        )
        raise AssertionError("Expected empty attention row failure.")
    except AttentionError:
        pass

    try:
        MultiHeadAttention(5, 2)
        raise AssertionError("Expected incompatible head dimensions.")
    except AttentionError:
        pass

    print("All attention tests passed.")


def main():
    print("=" * 65)
    print("ATTENTION MECHANISM: QUERY, KEY AND VALUE")
    print("=" * 65)

    query = [
        [1.0, 0.0],
        [0.0, 1.0]
    ]

    key = [
        [1.0, 0.0],
        [0.0, 1.0],
        [1.0, 1.0]
    ]

    value = [
        [10.0, 0.0],
        [0.0, 10.0],
        [5.0, 5.0]
    ]

    attention = ScaledDotProductAttention()
    result = attention.compute(query, key, value)
    result.display("1. Scaled Dot-Product Attention")

    causal_mask = AttentionMasks.causal(3)

    causal_result = attention.compute(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 1.0]
        ],
        key,
        value,
        causal_mask
    )

    causal_result.display("2. Causal Attention")

    print("\n3. Multi-Head Attention")

    multihead = MultiHeadAttention(4, 2)

    inputs = [
        [1.0, 0.0, 0.5, 0.2],
        [0.0, 1.0, 0.2, 0.7],
        [0.5, 0.5, 0.3, 0.4]
    ]

    output, weights = multihead.forward(inputs)

    print_vector("Multi-head output", output)

    for index, head in enumerate(weights, start=1):
        print_vector(f"Head {index} attention weights", head)

    print("\n4. Validation and numerical tests")
    run_tests()

    print("\nExecution completed successfully.")


if __name__ == "__main__":
    main()
