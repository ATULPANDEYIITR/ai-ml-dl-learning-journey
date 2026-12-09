#!/usr/bin/env python3
"""Word embeddings: Word2Vec, CBOW, Skip-Gram, GloVe and contextual representations."""

from __future__ import annotations

import math
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from enum import Enum
from typing import Iterable


class EmbeddingMethod(Enum):
    CBOW = "cbow"
    SKIP_GRAM = "skip_gram"
    GLOVE = "glove"


@dataclass(frozen=True)
class TrainingConfig:
    dimension: int = 16
    window_size: int = 2
    learning_rate: float = 0.025
    epochs: int = 60
    min_count: int = 1
    seed: int = 42

    def __post_init__(self):
        if self.dimension < 2:
            raise ValueError("Dimension must be at least 2.")
        if self.window_size < 1:
            raise ValueError("Window size must be positive.")
        if self.learning_rate <= 0:
            raise ValueError("Learning rate must be positive.")
        if self.epochs < 1 or self.min_count < 1:
            raise ValueError("Epochs and min_count must be positive.")


class TextCorpus:
    """Normalize documents and construct a frequency-based vocabulary."""

    TOKEN_PATTERN = re.compile(r"[a-z]+(?:'[a-z]+)?")

    def __init__(self, documents: Iterable[str]):
        self.documents = list(documents)
        if not self.documents or not all(
            isinstance(document, str) for document in self.documents
        ):
            raise ValueError("Corpus must contain nonempty string documents.")

        self.sentences = [
            self.TOKEN_PATTERN.findall(document.lower())
            for document in self.documents
        ]
        self.sentences = [sentence for sentence in self.sentences if sentence]

        if not self.sentences:
            raise ValueError("Corpus contains no valid tokens.")

        self.frequencies = Counter(
            token for sentence in self.sentences for token in sentence
        )

    def build_vocabulary(self, min_count: int = 1):
        words = sorted(
            word for word, count in self.frequencies.items()
            if count >= min_count
        )
        self.word_to_id = {word: index for index, word in enumerate(words)}
        self.id_to_word = words
        self.encoded = [
            [self.word_to_id[word] for word in sentence if word in self.word_to_id]
            for sentence in self.sentences
        ]
        self.encoded = [sentence for sentence in self.encoded if sentence]
        return self.word_to_id

    def cooccurrence(self, window_size: int):
        matrix = defaultdict(float)

        for sentence in self.encoded:
            for i, center in enumerate(sentence):
                start = max(0, i - window_size)
                end = min(len(sentence), i + window_size + 1)

                for j in range(start, end):
                    if i != j:
                        matrix[(center, sentence[j])] += 1.0 / abs(i - j)

        return dict(matrix)


def sigmoid(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-min(value, 50)))
    exponential = math.exp(max(value, -50))
    return exponential / (1.0 + exponential)


def dot(first, second):
    return sum(a * b for a, b in zip(first, second))


class Word2Vec:
    """Full-softmax Word2Vec implementation for small educational corpora."""

    def __init__(self, vocabulary_size: int, config: TrainingConfig):
        self.config = config
        self.size = vocabulary_size
        rng = random.Random(config.seed)
        scale = 0.5 / config.dimension

        self.input_vectors = [
            [rng.uniform(-scale, scale) for _ in range(config.dimension)]
            for _ in range(vocabulary_size)
        ]
        self.output_vectors = [
            [0.0] * config.dimension for _ in range(vocabulary_size)
        ]

    def train_example(self, context, target, method: EmbeddingMethod):
        if not context:
            return

        dimension = self.config.dimension
        input_vector = [
            sum(self.input_vectors[index][d] for index in context)
            / len(context)
            for d in range(dimension)
        ]

        logits = [
            dot(input_vector, self.output_vectors[index])
            for index in range(self.size)
        ]

        maximum = max(logits)
        probabilities = [
            math.exp(value - maximum) for value in logits
        ]
        denominator = sum(probabilities)
        probabilities = [value / denominator for value in probabilities]

        errors = probabilities[:]
        errors[target] -= 1.0

        input_gradient = [0.0] * dimension
        for word_id, error in enumerate(errors):
            output = self.output_vectors[word_id]
            for d in range(dimension):
                input_gradient[d] += error * output[d]
                output[d] -= (
                    self.config.learning_rate * error * input_vector[d]
                )

        if method == EmbeddingMethod.CBOW:
            for word_id in context:
                for d in range(dimension):
                    self.input_vectors[word_id][d] -= (
                        self.config.learning_rate
                        * input_gradient[d] / len(context)
                    )
        elif method == EmbeddingMethod.SKIP_GRAM:
            for word_id in context:
                self.input_vectors[word_id] = [
                    value - self.config.learning_rate * gradient
                    for value, gradient in zip(
                        self.input_vectors[word_id], input_gradient
                    )
                ]
        else:
            raise ValueError("Unsupported Word2Vec method.")

    def fit(self, sentences, method: EmbeddingMethod):
        if method not in (EmbeddingMethod.CBOW, EmbeddingMethod.SKIP_GRAM):
            raise ValueError("Word2Vec requires CBOW or Skip-Gram.")

        examples = []

        for sentence in sentences:
            for position, target in enumerate(sentence):
                context = sentence[
                    max(0, position - self.config.window_size):
                    position + self.config.window_size + 1
                ]
                context = [
                    word for index, word in enumerate(context)
                    if index != min(
                        self.config.window_size,
                        position
                    )
                ]

                if not context:
                    continue

                if method == EmbeddingMethod.CBOW:
                    examples.append((context, target))
                else:
                    examples.extend(( [target], word) for word in context)

        if not examples:
            raise ValueError("No training examples were produced.")

        rng = random.Random(self.config.seed)
        for _ in range(self.config.epochs):
            rng.shuffle(examples)
            for context, target in examples:
                self.train_example(context, target, method)

        return self.input_vectors


class GloVe:
    """Global Vectors trained from weighted word co-occurrence statistics."""

    def __init__(self, vocabulary_size: int, config: TrainingConfig):
        self.config = config
        self.size = vocabulary_size
        rng = random.Random(config.seed)

        self.word_vectors = [
            [rng.uniform(-0.1, 0.1) for _ in range(config.dimension)]
            for _ in range(vocabulary_size)
        ]
        self.context_vectors = [
            [rng.uniform(-0.1, 0.1) for _ in range(config.dimension)]
            for _ in range(vocabulary_size)
        ]
        self.word_bias = [0.0] * vocabulary_size
        self.context_bias = [0.0] * vocabulary_size

    def fit(self, cooccurrence):
        config = self.config
        entries = [
            (i, j, count)
            for (i, j), count in cooccurrence.items()
            if count > 0
        ]

        if not entries:
            raise ValueError("Co-occurrence matrix is empty.")

        rng = random.Random(config.seed)

        for _ in range(config.epochs):
            rng.shuffle(entries)

            for i, j, count in entries:
                prediction = (
                    dot(self.word_vectors[i], self.context_vectors[j])
                    + self.word_bias[i]
                    + self.context_bias[j]
                )

                weight = min(1.0, (count / 100.0) ** 0.75)
                error = weight * (prediction - math.log(count))
                learning_rate = config.learning_rate

                for d in range(config.dimension):
                    first = self.word_vectors[i][d]
                    second = self.context_vectors[j][d]

                    self.word_vectors[i][d] -= (
                        learning_rate * error * second
                    )
                    self.context_vectors[j][d] -= (
                        learning_rate * error * first
                    )

                self.word_bias[i] -= learning_rate * error
                self.context_bias[j] -= learning_rate * error

        return [
            [
                self.word_vectors[i][d] + self.context_vectors[i][d]
                for d in range(config.dimension)
            ]
            for i in range(self.size)
        ]


class ContextualEncoder:
    """Single-head self-attention over token embeddings.

    The same token receives different representations in different contexts.
    This is an educational attention encoder, not a pretrained Transformer.
    """

    def __init__(self, embeddings):
        if not embeddings:
            raise ValueError("Embedding matrix cannot be empty.")

        self.embeddings = embeddings
        self.dimension = len(embeddings[0])

        if any(len(vector) != self.dimension for vector in embeddings):
            raise ValueError("Embedding dimensions must be consistent.")

    def encode(self, token_ids):
        if not token_ids:
            raise ValueError("Input sequence cannot be empty.")

        if any(
            not isinstance(index, int)
            or index < 0
            or index >= len(self.embeddings)
            for index in token_ids
        ):
            raise ValueError("Invalid token ID.")

        vectors = [self.embeddings[index] for index in token_ids]
        output = []

        for position, query in enumerate(vectors):
            scores = [
                dot(query, key) / math.sqrt(self.dimension)
                for key in vectors
            ]

            maximum = max(scores)
            weights = [math.exp(score - maximum) for score in scores]
            total = sum(weights)
            weights = [weight / total for weight in weights]

            contextual = [
                sum(weights[j] * vectors[j][d]
                    for j in range(len(vectors)))
                for d in range(self.dimension)
            ]

            output.append([
                vectors[position][d] + contextual[d]
                for d in range(self.dimension)
            ])

        return output


def cosine_similarity(first, second):
    numerator = dot(first, second)
    denominator = math.sqrt(dot(first, first) * dot(second, second))
    return numerator / denominator if denominator else 0.0


def nearest_words(word, embeddings, vocabulary, count=5):
    if word not in vocabulary:
        raise KeyError(f"Unknown word: {word}")

    word_id = vocabulary[word]
    scores = []

    for index, vector in enumerate(embeddings):
        if index != word_id:
            scores.append((
                vocabulary and list(vocabulary.keys())[index],
                cosine_similarity(embeddings[word_id], vector)
            ))

    return sorted(scores, key=lambda item: item[1], reverse=True)[:count]


def run_tests():
    config = TrainingConfig(
        dimension=12,
        window_size=2,
        learning_rate=0.025,
        epochs=50
    )

    documents = [
        "the king is a powerful man",
        "the queen is a powerful woman",
        "a king rules the kingdom",
        "a queen rules the kingdom",
        "the man works in the kingdom",
        "the woman works in the kingdom",
        "machine learning uses neural networks",
        "neural networks learn word representations",
        "word embeddings represent semantic relationships",
        "machine learning processes language data",
    ] * 3

    corpus = TextCorpus(documents)
    vocabulary = corpus.build_vocabulary(config.min_count)
    cooccurrence = corpus.cooccurrence(config.window_size)

    assert len(vocabulary) > 5
    assert len(cooccurrence) > 0

    cbow = Word2Vec(len(vocabulary), config)
    cbow_vectors = cbow.fit(corpus.encoded, EmbeddingMethod.CBOW)

    skipgram = Word2Vec(len(vocabulary), config)
    skipgram_vectors = skipgram.fit(
        corpus.encoded, EmbeddingMethod.SKIP_GRAM
    )

    glove = GloVe(len(vocabulary), config)
    glove_vectors = glove.fit(cooccurrence)

    encoder = ContextualEncoder(cbow_vectors)
    first_sentence = corpus.encoded[0]
    contextual = encoder.encode(first_sentence)

    assert len(contextual) == len(first_sentence)
    assert len(glove_vectors) == len(vocabulary)
    assert len(skipgram_vectors) == len(vocabulary)

    print("VOCABULARY SIZE:", len(vocabulary))
    print("CO-OCCURRENCE PAIRS:", len(cooccurrence))

    for method, vectors in (
        ("CBOW", cbow_vectors),
        ("SKIP-GRAM", skipgram_vectors),
        ("GLOVE", glove_vectors),
    ):
        print(f"\n{method} NEAREST WORDS")
        for word, score in nearest_words(
            "king", vectors, vocabulary, 3
        ):
            print(f"{word:15s} {score:.4f}")

    print("\nCONTEXTUAL REPRESENTATION")
    for token_id, vector in zip(first_sentence, contextual):
        print(corpus.id_to_word[token_id], [
            round(value, 4) for value in vector[:4]
        ])

    print("\nAll validation checks passed.")


if __name__ == "__main__":
    run_tests()
