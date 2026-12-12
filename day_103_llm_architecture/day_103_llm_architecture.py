#!/usr/bin/env python3
"""
LLM Architecture Simulator
Python 3 implementation of a miniature decoder-only Transformer.

Components:
1. Tokenization
2. Token embeddings and positional embeddings
3. Causal self-attention
4. Residual connections and layer normalization
5. MLP feed-forward network
6. Output logits and next-token prediction
"""

import math
import sys
from typing import List, Tuple

VOCAB = [
    "the", "model", "learns", "language",
    "data", "ai", "transformer", "token"
]

VOCAB_SIZE = len(VOCAB)
D_MODEL = 4
MAX_SEQUENCE_LENGTH = 32
EPSILON = 1e-5


def tokenize(text: str) -> List[int]:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Input text cannot be empty.")

    words = text.lower().split()

    if len(words) > MAX_SEQUENCE_LENGTH:
        raise ValueError("Input exceeds maximum sequence length.")

    token_ids = []

    for word in words:
        if word not in VOCAB:
            raise ValueError(f"Unknown token: {word}")
        token_ids.append(VOCAB.index(word))

    return token_ids


def embedding(token_id: int, position: int) -> List[float]:
    token_vector = [
        (((token_id + 1) * (d + 2)) % 7 - 3) * 0.1
        for d in range(D_MODEL)
    ]

    position_vector = [
        (((position + 2) * (d + 1)) % 5 - 2) * 0.05
        for d in range(D_MODEL)
    ]

    return [
        token_vector[d] + position_vector[d]
        for d in range(D_MODEL)
    ]


def dot(a: List[float], b: List[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def softmax(values: List[float]) -> List[float]:
    maximum = max(values)
    exponentials = [math.exp(x - maximum) for x in values]
    total = sum(exponentials)

    if total == 0 or not math.isfinite(total):
        raise ArithmeticError("Invalid softmax normalization.")

    return [x / total for x in exponentials]


def layer_norm(vector: List[float]) -> List[float]:
    mean = sum(vector) / len(vector)
    variance = sum((x - mean) ** 2 for x in vector) / len(vector)
    scale = math.sqrt(variance + EPSILON)

    return [(x - mean) / scale for x in vector]


def causal_attention(
    vectors: List[List[float]]
) -> List[List[float]]:
    sequence_length = len(vectors)
    output = []

    for i in range(sequence_length):
        scores = [
            dot(vectors[i], vectors[j]) / math.sqrt(D_MODEL)
            for j in range(i + 1)
        ]

        weights = softmax(scores)

        context = [
            sum(
                weights[j] * vectors[j][d]
                for j in range(i + 1)
            )
            for d in range(D_MODEL)
        ]

        output.append(context)

    return output


def mlp(vector: List[float]) -> List[float]:
    hidden = []

    # First fully connected layer followed by ReLU.
    for h in range(D_MODEL):
        value = sum(
            vector[d] * (
                ((d + 1) * (h + 2)) % 5 - 2
            ) * 0.1
            for d in range(D_MODEL)
        )
        hidden.append(max(0.0, value))

    # Second fully connected layer.
    output = []

    for d in range(D_MODEL):
        value = sum(
            hidden[h] * (
                ((h + 2) * (d + 1)) % 5 - 2
            ) * 0.1
            for h in range(D_MODEL)
        )
        output.append(value)

    return output


def transformer_block(
    vectors: List[List[float]]
) -> List[List[float]]:
    attention_outputs = causal_attention(vectors)

    # Attention residual connection and normalization.
    normalized = [
        layer_norm([
            vectors[i][d] + attention_outputs[i][d]
            for d in range(D_MODEL)
        ])
        for i in range(len(vectors))
    ]

    # MLP residual connection and normalization.
    outputs = [
        layer_norm([
            normalized[i][d] + mlp(normalized[i])[d]
            for d in range(D_MODEL)
        ])
        for i in range(len(normalized))
    ]

    return outputs


def calculate_logits(vector: List[float]) -> List[float]:
    logits = []

    for token_id in range(VOCAB_SIZE):
        token_vector = embedding(token_id, 0)

        logits.append(dot(vector, token_vector))

    return logits


def run_transformer(text: str) -> Tuple[List[int], List[float], str]:
    token_ids = tokenize(text)

    vectors = [
        embedding(token_id, position)
        for position, token_id in enumerate(token_ids)
    ]

    encoded = transformer_block(vectors)

    logits = calculate_logits(encoded[-1])

    predicted_id = max(
        range(VOCAB_SIZE),
        key=lambda index: logits[index]
    )

    return token_ids, logits, VOCAB[predicted_id]


def main() -> None:
    try:
        text = "the model learns language"

        if len(sys.argv) > 1:
            text = " ".join(sys.argv[1:])

        token_ids, logits, prediction = run_transformer(text)

        print("LLM ARCHITECTURE SIMULATOR")
        print("-" * 40)
        print("Input:", text)
        print("Token IDs:", token_ids)
        print("Embedding dimension:", D_MODEL)
        print("Transformer blocks:", 1)
        print("Attention heads:", 1)
        print("MLP hidden dimension:", D_MODEL)
        print("Causal attention: Enabled")
        print("Residual connections: Enabled")
        print("Layer normalization: Enabled")
        print("Output logits:", [round(x, 6) for x in logits])
        print("Predicted next token:", prediction)

    except (ValueError, ArithmeticError) as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
