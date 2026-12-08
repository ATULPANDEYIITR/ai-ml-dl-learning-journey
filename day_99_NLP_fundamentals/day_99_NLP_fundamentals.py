#!/usr/bin/env python3
"""NLP fundamentals: tokenization, vocabulary, embeddings and language modeling."""

from collections import Counter, defaultdict
from dataclasses import dataclass
import math
import re
import json
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class NLPConfig:
    lowercase: bool = True
    min_frequency: int = 1
    max_vocabulary: int = 1000
    embedding_dimension: int = 32
    random_seed: int = 42


class Tokenizer:
    """Word and sentence tokenization using standard-library expressions."""

    TOKEN_PATTERN = re.compile(
        r"[A-Za-z]+(?:'[A-Za-z]+)?|\d+(?:\.\d+)?|[^\w\s]",
        re.UNICODE
    )

    @classmethod
    def tokenize(cls, text: str, lowercase: bool = True) -> list[str]:
        if not isinstance(text, str):
            raise TypeError("Input must be a string.")

        if not text.strip():
            return []

        tokens = cls.TOKEN_PATTERN.findall(text)
        return [token.lower() for token in tokens] if lowercase else tokens

    @staticmethod
    def sentences(text: str) -> list[str]:
        if not isinstance(text, str):
            raise TypeError("Input must be a string.")

        return [
            sentence.strip()
            for sentence in re.split(r"(?<=[.!?])\s+", text.strip())
            if sentence.strip()
        ]


class Vocabulary:
    PAD = "<PAD>"
    UNK = "<UNK>"
    BOS = "<BOS>"
    EOS = "<EOS>"

    def __init__(self, max_size: int = 1000, min_frequency: int = 1):
        if max_size < 4 or min_frequency < 1:
            raise ValueError("Invalid vocabulary configuration.")

        self.max_size = max_size
        self.min_frequency = min_frequency
        self.token_to_id = {
            self.PAD: 0,
            self.UNK: 1,
            self.BOS: 2,
            self.EOS: 3
        }
        self.id_to_token = list(self.token_to_id)

    def fit(self, documents: list[list[str]]) -> None:
        frequencies = Counter(
            token for document in documents for token in document
        )

        ordered = sorted(
            (
                (token, count)
                for token, count in frequencies.items()
                if count >= self.min_frequency
                and token not in self.token_to_id
            ),
            key=lambda item: (-item[1], item[0])
        )

        for token, _ in ordered:
            if len(self.token_to_id) >= self.max_size:
                break

            self.token_to_id[token] = len(self.id_to_token)
            self.id_to_token.append(token)

    def encode(self, tokens: list[str]) -> list[int]:
        return [
            self.token_to_id.get(token, self.token_to_id[self.UNK])
            for token in tokens
        ]

    def decode(self, token_ids: list[int]) -> list[str]:
        result = []

        for token_id in token_ids:
            if not 0 <= token_id < len(self.id_to_token):
                raise ValueError(f"Invalid token ID: {token_id}")

            result.append(self.id_to_token[token_id])

        return result

    def save(self, filename: str) -> None:
        Path(filename).write_text(
            json.dumps(self.token_to_id, indent=2),
            encoding="utf-8"
        )

    @classmethod
    def load(cls, filename: str) -> "Vocabulary":
        mapping = json.loads(
            Path(filename).read_text(encoding="utf-8")
        )

        instance = cls(max_size=max(4, len(mapping)))
        instance.token_to_id = mapping
        instance.id_to_token = [
            token for token, _ in sorted(
                mapping.items(), key=lambda item: item[1]
            )
        ]

        if len(set(mapping.values())) != len(mapping):
            raise ValueError("Duplicate vocabulary IDs.")

        return instance

    def __len__(self) -> int:
        return len(self.token_to_id)


class EmbeddingSpace:
    """Deterministic hash-based embeddings for reproducible NLP demonstrations.

    These are feature representations, not pretrained semantic embeddings.
    """

    def __init__(self, dimension: int = 32, seed: int = 42):
        if dimension < 1:
            raise ValueError("Embedding dimension must be positive.")

        self.dimension = dimension
        self.seed = seed
        self.cache: dict[str, list[float]] = {}

    def get(self, token: str) -> list[float]:
        if token not in self.cache:
            import hashlib

            vector = []

            for index in range(self.dimension):
                digest = hashlib.sha256(
                    f"{self.seed}:{token}:{index}".encode()
                ).digest()

                value = int.from_bytes(digest[:4], "big") / (2**32 - 1)
                vector.append(2.0 * value - 1.0)

            norm = math.sqrt(sum(value * value for value in vector))

            self.cache[token] = [
                value / norm for value in vector
            ]

        return self.cache[token]

    @staticmethod
    def cosine_similarity(a: list[float], b: list[float]) -> float:
        if len(a) != len(b) or not a:
            raise ValueError("Vectors must have equal nonzero dimensions.")

        dot = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(y * y for y in b))

        if norm_a == 0 or norm_b == 0:
            return 0.0

        return dot / (norm_a * norm_b)


class NGramLanguageModel:
    """Additive-smoothed statistical bigram language model."""

    def __init__(self, vocabulary: Vocabulary, alpha: float = 0.1):
        if alpha <= 0:
            raise ValueError("Smoothing parameter must be positive.")

        self.vocabulary = vocabulary
        self.alpha = alpha
        self.unigrams = Counter()
        self.bigrams = defaultdict(Counter)
        self.total_tokens = 0

    def fit(self, documents: list[list[str]]) -> None:
        self.unigrams.clear()
        self.bigrams.clear()
        self.total_tokens = 0

        for document in documents:
            sequence = [
                Vocabulary.BOS,
                *[
                    token if token in self.vocabulary.token_to_id
                    else Vocabulary.UNK
                    for token in document
                ],
                Vocabulary.EOS
            ]

            for previous, current in zip(sequence, sequence[1:]):
                self.bigrams[previous][current] += 1
                self.unigrams[previous] += 1
                self.total_tokens += 1

    def probability(self, previous: str, current: str) -> float:
        previous = (
            previous if previous in self.vocabulary.token_to_id
            else Vocabulary.UNK
        )
        current = (
            current if current in self.vocabulary.token_to_id
            else Vocabulary.UNK
        )

        count = self.bigrams[previous][current]
        total = self.unigrams[previous]
        size = len(self.vocabulary)

        return (count + self.alpha) / (
            total + self.alpha * size
        )

    def sentence_probability(self, tokens: list[str]) -> float:
        sequence = [
            Vocabulary.BOS,
            *tokens,
            Vocabulary.EOS
        ]

        probability = 1.0

        for previous, current in zip(sequence, sequence[1:]):
            probability *= self.probability(previous, current)

        return probability

    def perplexity(self, documents: list[list[str]]) -> float:
        negative_log_likelihood = 0.0
        count = 0

        for document in documents:
            sequence = [
                Vocabulary.BOS,
                *document,
                Vocabulary.EOS
            ]

            for previous, current in zip(sequence, sequence[1:]):
                p = self.probability(previous, current)
                negative_log_likelihood -= math.log(p)
                count += 1

        if count == 0:
            raise ValueError("Cannot calculate perplexity on empty data.")

        return math.exp(negative_log_likelihood / count)

    def predict_next(self, previous: str, limit: int = 5) -> list[tuple[str, float]]:
        if limit < 1:
            raise ValueError("Prediction limit must be positive.")

        candidates = []

        for token in self.vocabulary.token_to_id:
            if token == Vocabulary.PAD:
                continue

            candidates.append((
                token,
                self.probability(previous, token)
            ))

        return sorted(
            candidates,
            key=lambda item: (-item[1], item[0])
        )[:limit]


class NLPProcessor:
    def __init__(self, config: Optional[NLPConfig] = None):
        self.config = config or NLPConfig()
        self.tokenizer = Tokenizer()
        self.vocabulary = Vocabulary(
            self.config.max_vocabulary,
            self.config.min_frequency
        )
        self.embeddings = EmbeddingSpace(
            self.config.embedding_dimension,
            self.config.random_seed
        )
        self.language_model = None

    def train(self, documents: list[str]) -> None:
        if not documents:
            raise ValueError("Training documents cannot be empty.")

        tokenized = [
            self.tokenizer.tokenize(
                document, self.config.lowercase
            )
            for document in documents
        ]

        if not any(tokenized):
            raise ValueError("No usable tokens found.")

        self.vocabulary.fit(tokenized)

        self.language_model = NGramLanguageModel(
            self.vocabulary
        )
        self.language_model.fit(tokenized)

    def analyze(self, text: str) -> dict:
        if self.language_model is None:
            raise RuntimeError("Train the processor first.")

        tokens = self.tokenizer.tokenize(
            text, self.config.lowercase
        )

        return {
            "tokens": tokens,
            "token_ids": self.vocabulary.encode(tokens),
            "embeddings": {
                token: self.embeddings.get(token)
                for token in set(tokens)
            },
            "sentence_probability":
                self.language_model.sentence_probability(tokens),
            "predictions": (
                self.language_model.predict_next(tokens[-1])
                if tokens else []
            )
        }


def main() -> None:
    documents = [
        "Natural language processing studies human language.",
        "Language models predict the next word.",
        "Tokenization converts text into tokens.",
        "Vocabulary maps tokens to numerical identifiers.",
        "Embeddings represent tokens as numerical vectors.",
        "Statistical language models learn word probabilities.",
        "Machine learning systems process natural language."
    ]

    processor = NLPProcessor()
    processor.train(documents)

    sample = "Language models process natural language."

    result = processor.analyze(sample)

    print("TOKENS")
    print(result["tokens"])

    print("\nTOKEN IDS")
    print(result["token_ids"])

    print("\nEMBEDDING DIMENSIONS")
    for token, vector in result["embeddings"].items():
        print(token, len(vector))

    print("\nSENTENCE PROBABILITY")
    print(result["sentence_probability"])

    print("\nNEXT TOKEN PREDICTIONS")
    for token, probability in result["predictions"]:
        print(f"{token}: {probability:.4f}")

    print("\nPERPLEXITY")
    tokenized = [
        processor.tokenizer.tokenize(document)
        for document in documents
    ]
    print(processor.language_model.perplexity(tokenized))

    assert processor.vocabulary.encode(["unknown"])[0] == 1
    assert len(processor.embeddings.get("language")) == 32
    assert 0 < result["sentence_probability"] <= 1

    processor.vocabulary.save("nlp_vocabulary.json")
    print("\nVocabulary saved successfully.")


if __name__ == "__main__":
    main()
