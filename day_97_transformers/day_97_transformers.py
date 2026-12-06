#!/usr/bin/env python3
"""
Transformer Architecture: Self-Attention, Multi-Head Attention,
and Positional Encoding.

A self-contained educational implementation using only Python's
standard library. Demonstrates tensor operations, scaled dot-product
attention, multi-head attention, sinusoidal positional encoding,
residual connections, layer normalization, and a transformer encoder.
"""

from __future__ import annotations

import math
import random
import json
import logging
from dataclasses import dataclass
from typing import Sequence


logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)

Vector = list[float]
Matrix = list[Vector]


class TransformerError(Exception):
    """Base exception for transformer operations."""


class DimensionError(TransformerError):
    """Raised when tensor dimensions are incompatible."""


class ValidationError(TransformerError):
    """Raised when input values are invalid."""


def validate_matrix(matrix: Matrix, name: str = "matrix") -> tuple[int, int]:
    if not matrix:
        raise ValidationError(f"{name} cannot be empty")

    columns = len(matrix[0])

    if columns == 0:
        raise ValidationError(f"{name} cannot have empty rows")

    for row in matrix:
        if len(row) != columns:
            raise DimensionError(f"{name} must be rectangular")
        if not all(math.isfinite(x) for x in row):
            raise ValidationError(f"{name} contains non-finite values")

    return len(matrix), columns


def zeros(rows: int, columns: int) -> Matrix:
    if rows < 0 or columns < 0:
        raise ValidationError("Dimensions cannot be negative")
    return [[0.0] * columns for _ in range(rows)]


def transpose(matrix: Matrix) -> Matrix:
    validate_matrix(matrix)
    return [list(column) for column in zip(*matrix)]


def matmul(a: Matrix, b: Matrix) -> Matrix:
    rows_a, cols_a = validate_matrix(a, "left matrix")
    rows_b, cols_b = validate_matrix(b, "right matrix")

    if cols_a != rows_b:
        raise DimensionError("Matrix multiplication dimensions do not match")

    result = zeros(rows_a, cols_b)

    for i in range(rows_a):
        for k in range(cols_a):
            for j in range(cols_b):
                result[i][j] += a[i][k] * b[k][j]

    return result


def add(a: Matrix, b: Matrix) -> Matrix:
    ra, ca = validate_matrix(a)
    rb, cb = validate_matrix(b)

    if (ra, ca) != (rb, cb):
        raise DimensionError("Matrix addition dimensions do not match")

    return [
        [a[i][j] + b[i][j] for j in range(ca)]
        for i in range(ra)
    ]


def softmax(values: Sequence[float]) -> Vector:
    if not values:
        raise ValidationError("Softmax requires a non-empty sequence")

    if not all(math.isfinite(x) for x in values):
        raise ValidationError("Softmax input must be finite")

    # Subtracting the maximum prevents exponential overflow.
    maximum = max(values)
    exponentials = [math.exp(x - maximum) for x in values]
    total = sum(exponentials)

    return [x / total for x in exponentials]


def layer_norm(
    matrix: Matrix,
    epsilon: float = 1e-6
) -> Matrix:
    rows, columns = validate_matrix(matrix)

    if epsilon <= 0:
        raise ValidationError("Epsilon must be positive")

    result = []

    for row in matrix:
        mean = sum(row) / columns
        variance = sum((x - mean) ** 2 for x in row) / columns

        result.append([
            (x - mean) / math.sqrt(variance + epsilon)
            for x in row
        ])

    return result


@dataclass(frozen=True)
class TransformerConfig:
    d_model: int = 8
    num_heads: int = 2
    max_sequence_length: int = 128
    seed: int = 42

    def __post_init__(self):
        if self.d_model <= 0:
            raise ValidationError("d_model must be positive")
        if self.num_heads <= 0:
            raise ValidationError("num_heads must be positive")
        if self.d_model % self.num_heads != 0:
            raise ValidationError(
                "d_model must be divisible by num_heads"
            )
        if self.max_sequence_length <= 0:
            raise ValidationError("Maximum sequence length must be positive")


class SinusoidalPositionalEncoding:
    """Generate deterministic positional vectors."""

    def __init__(self, d_model: int, max_length: int):
        if d_model <= 0 or max_length <= 0:
            raise ValidationError("Invalid positional encoding dimensions")

        self.d_model = d_model
        self.max_length = max_length
        self.encoding = self._generate()

    def _generate(self) -> Matrix:
        encoding = zeros(self.max_length, self.d_model)

        for position in range(self.max_length):
            for dimension in range(self.d_model):
                exponent = 2 * (dimension // 2) / self.d_model
                angle = position / (10000 ** exponent)

                if dimension % 2 == 0:
                    encoding[position][dimension] = math.sin(angle)
                else:
                    encoding[position][dimension] = math.cos(angle)

        return encoding

    def encode(self, embeddings: Matrix) -> Matrix:
        rows, columns = validate_matrix(embeddings)

        if columns != self.d_model:
            raise DimensionError("Embedding dimension mismatch")

        if rows > self.max_length:
            raise ValidationError("Sequence exceeds maximum length")

        positions = self.encoding[:rows]
        return add(embeddings, positions)


class LinearProjection:
    """Dense linear transformation without an external library."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        rng: random.Random
    ):
        if input_dim <= 0 or output_dim <= 0:
            raise ValidationError("Projection dimensions must be positive")

        scale = math.sqrt(2.0 / (input_dim + output_dim))

        self.weights = [
            [rng.gauss(0, scale) for _ in range(output_dim)]
            for _ in range(input_dim)
        ]

        self.bias = [0.0] * output_dim

    def forward(self, inputs: Matrix) -> Matrix:
        output = matmul(inputs, self.weights)

        return [
            [value + self.bias[j] for j, value in enumerate(row)]
            for row in output
        ]


def scaled_dot_product_attention(
    query: Matrix,
    key: Matrix,
    value: Matrix,
    mask: Matrix | None = None
) -> tuple[Matrix, Matrix]:
    """
    Attention(Q,K,V) = softmax(QK^T / sqrt(d_k))V
    """

    query_rows, key_dimension = validate_matrix(query, "query")
    key_rows, key_dimension_k = validate_matrix(key, "key")
    value_rows, value_dimension = validate_matrix(value, "value")

    if key_dimension != key_dimension_k:
        raise DimensionError("Query and key dimensions differ")

    if key_rows != value_rows:
        raise DimensionError("Key and value sequence lengths differ")

    scores = matmul(query, transpose(key))
    scale = math.sqrt(key_dimension)

    for i in range(query_rows):
        for j in range(key_rows):
            scores[i][j] /= scale

    if mask is not None:
        mr, mc = validate_matrix(mask, "attention mask")

        if (mr, mc) != (query_rows, key_rows):
            raise DimensionError("Attention mask dimensions mismatch")

        for i in range(query_rows):
            for j in range(key_rows):
                if mask[i][j] == 0:
                    scores[i][j] = float("-inf")
                elif mask[i][j] != 1:
                    raise ValidationError("Mask values must be 0 or 1")

    weights = []

    for row in scores:
        if all(value == float("-inf") for value in row):
            raise ValidationError("Attention row cannot be fully masked")
        weights.append(softmax(row))

    output = matmul(weights, value)

    return output, weights


class MultiHeadAttention:
    """Independent attention projections followed by concatenation."""

    def __init__(self, config: TransformerConfig):
        self.config = config
        self.head_dimension = config.d_model // config.num_heads

        rng = random.Random(config.seed)

        self.query_projection = LinearProjection(
            config.d_model, config.d_model, rng
        )
        self.key_projection = LinearProjection(
            config.d_model, config.d_model, rng
        )
        self.value_projection = LinearProjection(
            config.d_model, config.d_model, rng
        )
        self.output_projection = LinearProjection(
            config.d_model, config.d_model, rng
        )

    def _split_heads(self, matrix: Matrix) -> list[Matrix]:
        rows, columns = validate_matrix(matrix)

        if columns != self.config.d_model:
            raise DimensionError("Projection dimension mismatch")

        heads = []

        for head in range(self.config.num_heads):
            start = head * self.head_dimension
            end = start + self.head_dimension

            heads.append([
                row[start:end] for row in matrix
            ])

        return heads

    @staticmethod
    def _combine_heads(heads: list[Matrix]) -> Matrix:
        if not heads:
            raise ValidationError("At least one head is required")

        rows, _ = validate_matrix(heads[0])

        for head in heads:
            if len(head) != rows:
                raise DimensionError("Head sequence lengths differ")

        return [
            [
                value
                for head in heads
                for value in head[position]
            ]
            for position in range(rows)
        ]

    def forward(
        self,
        inputs: Matrix,
        mask: Matrix | None = None
    ) -> tuple[Matrix, list[Matrix]]:
        query = self.query_projection.forward(inputs)
        key = self.key_projection.forward(inputs)
        value = self.value_projection.forward(inputs)

        query_heads = self._split_heads(query)
        key_heads = self._split_heads(key)
        value_heads = self._split_heads(value)

        outputs = []
        attention_weights = []

        for q, k, v in zip(query_heads, key_heads, value_heads):
            output, weights = scaled_dot_product_attention(
                q, k, v, mask
            )
            outputs.append(output)
            attention_weights.append(weights)

        combined = self._combine_heads(outputs)
        projected = self.output_projection.forward(combined)

        return projected, attention_weights


class FeedForwardNetwork:
    """Position-wise two-layer feed-forward network."""

    def __init__(
        self,
        d_model: int,
        hidden_dimension: int,
        seed: int
    ):
        rng = random.Random(seed)

        self.first = LinearProjection(
            d_model, hidden_dimension, rng
        )
        self.second = LinearProjection(
            hidden_dimension, d_model, rng
        )

    def forward(self, inputs: Matrix) -> Matrix:
        hidden = self.first.forward(inputs)

        # ReLU activation.
        activated = [
            [max(0.0, x) for x in row]
            for row in hidden
        ]

        return self.second.forward(activated)


class TransformerEncoderLayer:
    def __init__(self, config: TransformerConfig):
        self.attention = MultiHeadAttention(config)

        self.feed_forward = FeedForwardNetwork(
            config.d_model,
            config.d_model * 4,
            config.seed + 1
        )

    def forward(
        self,
        inputs: Matrix,
        mask: Matrix | None = None
    ) -> tuple[Matrix, list[Matrix]]:
        attention_output, weights = self.attention.forward(
            inputs, mask
        )

        # Residual connection followed by layer normalization.
        first_residual = layer_norm(add(inputs, attention_output))

        feed_forward_output = self.feed_forward.forward(
            first_residual
        )

        output = layer_norm(
            add(first_residual, feed_forward_output)
        )

        return output, weights


class TransformerEncoder:
    def __init__(self, config: TransformerConfig):
        self.config = config

        self.position_encoder = SinusoidalPositionalEncoding(
            config.d_model,
            config.max_sequence_length
        )

        self.layers = [
            TransformerEncoderLayer(config),
            TransformerEncoderLayer(
                TransformerConfig(
                    d_model=config.d_model,
                    num_heads=config.num_heads,
                    max_sequence_length=config.max_sequence_length,
                    seed=config.seed + 10
                )
            )
        ]

    def forward(self, embeddings: Matrix) -> dict:
        encoded = self.position_encoder.encode(embeddings)

        all_attention_weights = []

        for layer in self.layers:
            encoded, weights = layer.forward(encoded)
            all_attention_weights.append(weights)

        return {
            "output": encoded,
            "attention_weights": all_attention_weights
        }


def print_matrix(title: str, matrix: Matrix) -> None:
    print(f"\n{title}")

    for row in matrix:
        print("  " + " ".join(f"{x:9.5f}" for x in row))


def run_tests() -> None:
    assert softmax([0.0, 0.0]) == [0.5, 0.5]

    probabilities = softmax([1000.0, 1001.0])
    assert abs(sum(probabilities) - 1.0) < 1e-9

    encoding = SinusoidalPositionalEncoding(8, 10)
    assert len(encoding.encoding) == 10

    try:
        matmul([[1.0, 2.0]], [[1.0]])
    except DimensionError:
        pass
    else:
        raise AssertionError("Dimension validation failed")

    try:
        scaled_dot_product_attention(
            [[1.0]], [[1.0]], [[1.0]], [[0.0]]
        )
        # A single fully masked attention row must fail.
    except ValidationError:
        pass
    else:
        raise AssertionError("Mask validation failed")

    logging.info("All validation tests passed")


def main() -> None:
    run_tests()

    config = TransformerConfig(
        d_model=8,
        num_heads=2,
        max_sequence_length=32,
        seed=42
    )

    # Four token embeddings with eight features each.
    embeddings = [
        [0.2, 0.1, 0.4, 0.3, 0.5, 0.2, 0.1, 0.6],
        [0.4, 0.3, 0.2, 0.7, 0.1, 0.5, 0.3, 0.2],
        [0.6, 0.2, 0.5, 0.1, 0.4, 0.3, 0.7, 0.2],
        [0.1, 0.5, 0.3, 0.2, 0.6, 0.4, 0.2, 0.5]
    ]

    encoder = TransformerEncoder(config)

    positional = encoder.position_encoder.encode(embeddings)

    print_matrix("Input embeddings:", embeddings)
    print_matrix("Embeddings with positional encoding:", positional)

    # Demonstrate causal masking for autoregressive attention.
    causal_mask = [
        [1, 0, 0, 0],
        [1, 1, 0, 0],
        [1, 1, 1, 0],
        [1, 1, 1, 1]
    ]

    first_layer_output, attention_weights = (
        encoder.layers[0].attention.forward(
            positional, causal_mask
        )
    )

    print_matrix("First attention layer output:", first_layer_output)

    for index, weights in enumerate(attention_weights):
        print_matrix(f"Attention head {index + 1}:", weights)

    # The encoder itself uses unrestricted bidirectional attention.
    result = encoder.forward(embeddings)

    print_matrix("Final transformer encoder output:", result["output"])

    print("\nTransformer configuration:")
    print(json.dumps({
        "d_model": config.d_model,
        "num_heads": config.num_heads,
        "head_dimension": config.d_model // config.num_heads,
        "encoder_layers": len(encoder.layers),
        "sequence_length": len(embeddings)
    }, indent=2))

    print("\nExecution completed successfully.")


if __name__ == "__main__":
    main()
