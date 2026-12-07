#!/usr/bin/env python3
"""
Transformer Architecture: Encoder, Decoder, Residual Connections,
Layer Normalization, Multi-Head Attention, and Feed-Forward Networks.

Self-contained implementation using the Python standard library.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from enum import Enum
from typing import Sequence


class ArchitectureError(Exception):
    """Raised when transformer configuration or input is invalid."""


class LayerType(Enum):
    ENCODER = "encoder"
    DECODER = "decoder"


@dataclass(frozen=True)
class TransformerConfig:
    vocabulary_size: int = 12
    d_model: int = 8
    num_heads: int = 2
    d_ff: int = 16
    num_encoder_layers: int = 2
    num_decoder_layers: int = 2
    max_sequence_length: int = 32
    dropout: float = 0.0
    epsilon: float = 1e-5
    seed: int = 42

    def __post_init__(self):
        if self.vocabulary_size < 2:
            raise ArchitectureError("Vocabulary must contain at least two tokens.")
        if self.d_model <= 0 or self.num_heads <= 0:
            raise ArchitectureError("Model dimensions must be positive.")
        if self.d_model % self.num_heads != 0:
            raise ArchitectureError("d_model must be divisible by num_heads.")
        if self.d_ff < self.d_model:
            raise ArchitectureError("Feed-forward dimension must be at least d_model.")
        if self.num_encoder_layers < 1 or self.num_decoder_layers < 1:
            raise ArchitectureError("Both encoder and decoder need at least one layer.")
        if self.max_sequence_length < 1:
            raise ArchitectureError("Maximum sequence length must be positive.")
        if not 0.0 <= self.dropout < 1.0:
            raise ArchitectureError("Dropout must be in [0, 1).")
        if self.epsilon <= 0:
            raise ArchitectureError("Layer normalization epsilon must be positive.")


def zeros(rows: int, cols: int) -> list[list[float]]:
    return [[0.0] * cols for _ in range(rows)]


def matmul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    if not a or not b or len(a[0]) != len(b):
        raise ArchitectureError("Incompatible matrix dimensions.")

    result = zeros(len(a), len(b[0]))

    for i in range(len(a)):
        for k in range(len(b)):
            value = a[i][k]
            for j in range(len(b[0])):
                result[i][j] += value * b[k][j]

    return result


def transpose(matrix: list[list[float]]) -> list[list[float]]:
    if not matrix:
        raise ArchitectureError("Cannot transpose an empty matrix.")
    return [list(column) for column in zip(*matrix)]


def softmax(values: list[float]) -> list[float]:
    if not values:
        raise ArchitectureError("Softmax input cannot be empty.")

    maximum = max(values)
    exponentials = [math.exp(x - maximum) for x in values]
    total = sum(exponentials)

    return [x / total for x in exponentials]


def linear(
    x: list[list[float]],
    weights: list[list[float]],
    bias: list[float],
) -> list[list[float]]:
    result = matmul(x, weights)

    if len(result[0]) != len(bias):
        raise ArchitectureError("Linear layer bias dimension mismatch.")

    return [
        [value + bias[j] for j, value in enumerate(row)]
        for row in result
    ]


def layer_norm(
    x: list[list[float]],
    gamma: list[float],
    beta: list[float],
    epsilon: float,
) -> list[list[float]]:
    """Normalize each token independently across its feature dimension."""

    output = []

    for row in x:
        mean = sum(row) / len(row)
        variance = sum((value - mean) ** 2 for value in row) / len(row)
        inverse_std = 1.0 / math.sqrt(variance + epsilon)

        normalized = [
            (value - mean) * inverse_std
            for value in row
        ]

        output.append([
            normalized[j] * gamma[j] + beta[j]
            for j in range(len(row))
        ])

    return output


def add(
    a: list[list[float]],
    b: list[list[float]],
) -> list[list[float]]:
    if len(a) != len(b) or any(
        len(x) != len(y) for x, y in zip(a, b)
    ):
        raise ArchitectureError("Residual connection dimensions do not match.")

    return [
        [x + y for x, y in zip(row_a, row_b)]
        for row_a, row_b in zip(a, b)
    ]


def relu(x: list[list[float]]) -> list[list[float]]:
    return [[max(0.0, value) for value in row] for row in x]


class ParameterInitializer:
    """Deterministic Xavier-style parameter initialization."""

    def __init__(self, seed: int):
        self.random = random.Random(seed)

    def matrix(self, rows: int, cols: int) -> list[list[float]]:
        limit = math.sqrt(6.0 / (rows + cols))
        return [
            [
                self.random.uniform(-limit, limit)
                for _ in range(cols)
            ]
            for _ in range(rows)
        ]

    def vector(self, size: int, value: float = 0.0) -> list[float]:
        return [value] * size


class MultiHeadAttention:
    """Scaled dot-product multi-head attention."""

    def __init__(self, config: TransformerConfig, initializer):
        d = config.d_model
        self.heads = config.num_heads
        self.head_dim = d // self.heads
        self.scale = math.sqrt(self.head_dim)

        self.wq = initializer.matrix(d, d)
        self.wk = initializer.matrix(d, d)
        self.wv = initializer.matrix(d, d)
        self.wo = initializer.matrix(d, d)

        self.bq = initializer.vector(d)
        self.bk = initializer.vector(d)
        self.bv = initializer.vector(d)
        self.bo = initializer.vector(d)

    def split_heads(
        self,
        matrix: list[list[float]],
    ) -> list[list[list[float]]]:
        sequence_length = len(matrix)
        result = []

        for head in range(self.heads):
            start = head * self.head_dim
            end = start + self.head_dim

            result.append([
                row[start:end]
                for row in matrix
            ])

        return result

    def combine_heads(
        self,
        heads: list[list[list[float]]],
    ) -> list[list[float]]:
        sequence_length = len(heads[0])
        return [
            [
                value
                for head in heads
                for value in head[position]
            ]
            for position in range(sequence_length)
        ]

    def forward(
        self,
        query: list[list[float]],
        key: list[list[float]],
        value: list[list[float]],
        causal: bool = False,
        padding_mask: Sequence[bool] | None = None,
    ) -> list[list[float]]:

        q = self.split_heads(linear(query, self.wq, self.bq))
        k = self.split_heads(linear(key, self.wk, self.bk))
        v = self.split_heads(linear(value, self.wv, self.bv))

        if padding_mask is not None and len(padding_mask) != len(key):
            raise ArchitectureError("Padding mask length must match key sequence.")

        outputs = []

        for head_index in range(self.heads):
            head_output = []

            for query_index, query_vector in enumerate(q[head_index]):
                scores = []

                for key_index, key_vector in enumerate(k[head_index]):
                    score = sum(
                        x * y
                        for x, y in zip(query_vector, key_vector)
                    ) / self.scale

                    # Causal masking prevents access to future positions.
                    if causal and key_index > query_index:
                        score = -1e30

                    # Padding positions cannot contribute to attention.
                    if padding_mask is not None and not padding_mask[key_index]:
                        score = -1e30

                    scores.append(score)

                probabilities = softmax(scores)

                output_vector = [
                    sum(
                        probabilities[position] * v[head_index][position][dimension]
                        for position in range(len(v[head_index]))
                    )
                    for dimension in range(self.head_dim)
                ]

                head_output.append(output_vector)

            outputs.append(head_output)

        combined = self.combine_heads(outputs)
        return linear(combined, self.wo, self.bo)


class FeedForwardNetwork:
    """Position-wise two-layer feed-forward network."""

    def __init__(self, config: TransformerConfig, initializer):
        self.w1 = initializer.matrix(config.d_model, config.d_ff)
        self.w2 = initializer.matrix(config.d_ff, config.d_model)
        self.b1 = initializer.vector(config.d_ff)
        self.b2 = initializer.vector(config.d_model)

    def forward(self, x: list[list[float]]) -> list[list[float]]:
        hidden = linear(x, self.w1, self.b1)
        return linear(relu(hidden), self.w2, self.b2)


class EncoderBlock:
    """Post-layer-normalization encoder block."""

    def __init__(self, config: TransformerConfig, initializer):
        d = config.d_model
        self.attention = MultiHeadAttention(config, initializer)
        self.feed_forward = FeedForwardNetwork(config, initializer)

        self.gamma1 = initializer.vector(d, 1.0)
        self.beta1 = initializer.vector(d)
        self.gamma2 = initializer.vector(d, 1.0)
        self.beta2 = initializer.vector(d)

        self.epsilon = config.epsilon

    def forward(
        self,
        x: list[list[float]],
        padding_mask=None,
    ) -> list[list[float]]:

        attention_output = self.attention.forward(
            x, x, x, padding_mask=padding_mask
        )

        # Residual connection followed by layer normalization.
        x = layer_norm(
            add(x, attention_output),
            self.gamma1,
            self.beta1,
            self.epsilon,
        )

        feed_forward_output = self.feed_forward.forward(x)

        # Second residual connection.
        return layer_norm(
            add(x, feed_forward_output),
            self.gamma2,
            self.beta2,
            self.epsilon,
        )


class DecoderBlock:
    """Decoder block with masked self-attention and cross-attention."""

    def __init__(self, config: TransformerConfig, initializer):
        d = config.d_model

        self.self_attention = MultiHeadAttention(config, initializer)
        self.cross_attention = MultiHeadAttention(config, initializer)
        self.feed_forward = FeedForwardNetwork(config, initializer)

        self.gamma1 = initializer.vector(d, 1.0)
        self.beta1 = initializer.vector(d)
        self.gamma2 = initializer.vector(d, 1.0)
        self.beta2 = initializer.vector(d)
        self.gamma3 = initializer.vector(d, 1.0)
        self.beta3 = initializer.vector(d)

        self.epsilon = config.epsilon

    def forward(
        self,
        x: list[list[float]],
        encoder_output: list[list[float]],
        source_mask=None,
    ) -> list[list[float]]:

        # Decoder queries cannot attend to future target tokens.
        self_output = self.self_attention.forward(
            x, x, x, causal=True
        )

        x = layer_norm(
            add(x, self_output),
            self.gamma1,
            self.beta1,
            self.epsilon,
        )

        # Cross-attention uses decoder queries and encoder keys/values.
        cross_output = self.cross_attention.forward(
            x,
            encoder_output,
            encoder_output,
            padding_mask=source_mask,
        )

        x = layer_norm(
            add(x, cross_output),
            self.gamma2,
            self.beta2,
            self.epsilon,
        )

        feed_forward_output = self.feed_forward.forward(x)

        return layer_norm(
            add(x, feed_forward_output),
            self.gamma3,
            self.beta3,
            self.epsilon,
        )


class Transformer:
    """Complete encoder-decoder Transformer inference architecture."""

    def __init__(self, config: TransformerConfig):
        self.config = config
        initializer = ParameterInitializer(config.seed)

        d = config.d_model
        vocabulary = config.vocabulary_size

        self.embedding = initializer.matrix(vocabulary, d)

        self.encoder = [
            EncoderBlock(config, initializer)
            for _ in range(config.num_encoder_layers)
        ]

        self.decoder = [
            DecoderBlock(config, initializer)
            for _ in range(config.num_decoder_layers)
        ]

        self.output_weights = initializer.matrix(d, vocabulary)
        self.output_bias = initializer.vector(vocabulary)

    def positional_encoding(self, position: int, dimension: int) -> float:
        exponent = (2 * (dimension // 2)) / self.config.d_model
        angle = position / (10000 ** exponent)

        if dimension % 2 == 0:
            return math.sin(angle)

        return math.cos(angle)

    def embed(self, token_ids: Sequence[int]) -> list[list[float]]:
        if not token_ids:
            raise ArchitectureError("Token sequence cannot be empty.")

        if len(token_ids) > self.config.max_sequence_length:
            raise ArchitectureError("Sequence exceeds maximum length.")

        result = []

        for position, token_id in enumerate(token_ids):
            if not isinstance(token_id, int) or isinstance(token_id, bool):
                raise ArchitectureError("Token IDs must be integers.")

            if not 0 <= token_id < self.config.vocabulary_size:
                raise ArchitectureError(f"Invalid token ID: {token_id}")

            result.append([
                self.embedding[token_id][dimension]
                + self.positional_encoding(position, dimension)
                for dimension in range(self.config.d_model)
            ])

        return result

    def encode(
        self,
        source_tokens: Sequence[int],
        source_mask=None,
    ) -> list[list[float]]:

        x = self.embed(source_tokens)

        for block in self.encoder:
            x = block.forward(x, source_mask)

        return x

    def decode(
        self,
        target_tokens: Sequence[int],
        encoder_output: list[list[float]],
        source_mask=None,
    ) -> list[list[float]]:

        x = self.embed(target_tokens)

        for block in self.decoder:
            x = block.forward(x, encoder_output, source_mask)

        return x

    def forward(
        self,
        source_tokens: Sequence[int],
        target_tokens: Sequence[int],
        source_mask=None,
    ) -> list[list[float]]:

        encoder_output = self.encode(source_tokens, source_mask)

        decoder_output = self.decode(
            target_tokens,
            encoder_output,
            source_mask,
        )

        return linear(
            decoder_output,
            self.output_weights,
            self.output_bias,
        )

    def predict(
        self,
        source_tokens: Sequence[int],
        target_tokens: Sequence[int],
    ) -> list[int]:

        logits = self.forward(source_tokens, target_tokens)

        return [
            max(range(len(row)), key=lambda index: row[index])
            for row in logits
        ]


def cross_entropy(
    logits: list[list[float]],
    targets: Sequence[int],
) -> float:
    if len(logits) != len(targets) or not targets:
        raise ArchitectureError("Logits and targets must have equal nonzero lengths.")

    total_loss = 0.0

    for row, target in zip(logits, targets):
        if not 0 <= target < len(row):
            raise ArchitectureError("Target token outside vocabulary.")

        probabilities = softmax(row)
        total_loss -= math.log(max(probabilities[target], 1e-15))

    return total_loss / len(targets)


def run_tests():
    config = TransformerConfig()
    model = Transformer(config)

    source = [1, 2, 3, 4]
    target = [1, 5, 6]

    logits = model.forward(source, target)

    assert len(logits) == len(target)
    assert all(len(row) == config.vocabulary_size for row in logits)

    predictions = model.predict(source, target)

    assert len(predictions) == len(target)
    assert all(0 <= token < config.vocabulary_size for token in predictions)

    loss = cross_entropy(logits, [2, 3, 4])

    assert math.isfinite(loss)
    assert loss >= 0.0

    # Verify residual addition rejects incompatible shapes.
    try:
        add([[1.0, 2.0]], [[1.0]])
        raise AssertionError("Expected dimension validation failure.")
    except ArchitectureError:
        pass

    # Verify causal masking prevents future-token attention.
    attention = MultiHeadAttention(config, ParameterInitializer(100))
    sample = model.embed([1, 2, 3])

    original = attention.forward(sample, sample, sample, causal=True)
    modified = [row[:] for row in sample]
    modified[2] = [value + 100.0 for value in modified[2]]

    changed = attention.forward(modified, modified, modified, causal=True)

    # Earlier query outputs cannot depend on later key/value positions.
    assert all(
        abs(original[position][dimension] - changed[position][dimension]) < 1e-8
        for position in range(2)
        for dimension in range(config.d_model)
    )

    # Verify invalid configuration.
    try:
        TransformerConfig(d_model=7, num_heads=2)
        raise AssertionError("Expected configuration validation failure.")
    except ArchitectureError:
        pass

    print("All transformer tests passed.")
    print(f"Encoder layers: {len(model.encoder)}")
    print(f"Decoder layers: {len(model.decoder)}")
    print(f"Model dimension: {config.d_model}")
    print(f"Attention heads: {config.num_heads}")
    print(f"Feed-forward dimension: {config.d_ff}")
    print(f"Output predictions: {predictions}")
    print(f"Cross-entropy loss: {loss:.6f}")


if __name__ == "__main__":
    run_tests()
