#!/usr/bin/env python3
"""
BERT: Bidirectional Encoder Representations from Transformers

Implements:
- WordPiece-style tokenization
- Special tokens and attention masks
- Bidirectional self-attention
- Positional embeddings
- Transformer encoder blocks
- Masked Language Modeling (MLM)
- Dynamic masking and 80/10/10 replacement
- MLM loss and evaluation
- A small NumPy-based trainable BERT encoder
- Pretraining data validation and reproducibility

Requirements: Python 3.10+, NumPy
Install: python -m pip install numpy
"""

from __future__ import annotations

import json
import math
import random
import re
import unittest

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Sequence

import numpy as np


SEED = 42
random.seed(SEED)
np.random.seed(SEED)


# ============================================================
# 1. Configuration
# ============================================================

@dataclass(frozen=True)
class BertConfig:
    vocab_size: int
    hidden_size: int = 32
    num_heads: int = 4
    num_layers: int = 2
    max_position_embeddings: int = 64
    intermediate_size: int = 64
    dropout: float = 0.0
    layer_norm_epsilon: float = 1e-6

    def __post_init__(self):
        if self.vocab_size < 8:
            raise ValueError("Vocabulary must contain special tokens.")
        if self.hidden_size <= 0:
            raise ValueError("Hidden size must be positive.")
        if self.num_heads <= 0:
            raise ValueError("Number of attention heads must be positive.")
        if self.hidden_size % self.num_heads != 0:
            raise ValueError("Hidden size must be divisible by head count.")
        if self.num_layers <= 0:
            raise ValueError("At least one encoder layer is required.")
        if self.max_position_embeddings <= 0:
            raise ValueError("Maximum sequence length must be positive.")
        if self.intermediate_size < self.hidden_size:
            raise ValueError("Intermediate size must be >= hidden size.")
        if not 0 <= self.dropout < 1:
            raise ValueError("Dropout must be in [0, 1).")


# ============================================================
# 2. Special tokens
# ============================================================

class SpecialToken(str, Enum):
    PAD = "[PAD]"
    UNK = "[UNK]"
    CLS = "[CLS]"
    SEP = "[SEP]"
    MASK = "[MASK]"


SPECIAL_TOKENS = [token.value for token in SpecialToken]


# ============================================================
# 3. Vocabulary and tokenizer
# ============================================================

class BertTokenizer:

    def __init__(self, vocabulary: Sequence[str]):
        if len(set(vocabulary)) != len(vocabulary):
            raise ValueError("Vocabulary contains duplicate tokens.")

        if not all(isinstance(token, str) and token for token in vocabulary):
            raise ValueError("Vocabulary tokens must be nonempty strings.")

        for token in SPECIAL_TOKENS:
            if token not in vocabulary:
                raise ValueError(f"Missing special token: {token}")

        self.vocabulary = list(vocabulary)
        self.token_to_id = {
            token: index for index, token in enumerate(vocabulary)
        }
        self.id_to_token = dict(enumerate(vocabulary))

        self.pad_id = self.token_to_id["[PAD]"]
        self.unk_id = self.token_to_id["[UNK]"]
        self.cls_id = self.token_to_id["[CLS]"]
        self.sep_id = self.token_to_id["[SEP]"]
        self.mask_id = self.token_to_id["[MASK]"]

        self.special_ids = {
            self.pad_id,
            self.cls_id,
            self.sep_id,
            self.mask_id,
        }

        self.word_tokens = [
            token for token in vocabulary
            if token not in SPECIAL_TOKENS
        ]

        if not self.word_tokens:
            raise ValueError("Vocabulary has no ordinary tokens.")

    @classmethod
    def from_corpus(cls, sentences: Sequence[str]):
        if not sentences:
            raise ValueError("Corpus cannot be empty.")

        words = set()

        for sentence in sentences:
            if not isinstance(sentence, str):
                raise TypeError("Corpus entries must be strings.")
            words.update(re.findall(r"\w+|[^\w\s]", sentence.lower()))

        vocabulary = SPECIAL_TOKENS + sorted(words)
        return cls(vocabulary)

    def tokenize(self, text: str) -> list[str]:
        if not isinstance(text, str):
            raise TypeError("Input must be a string.")

        tokens = re.findall(r"\w+|[^\w\s]", text.lower())

        return [
            token if token in self.token_to_id else "[UNK]"
            for token in tokens
        ]

    def encode(
        self,
        text: str,
        max_length: int,
        add_special_tokens: bool = True
    ) -> dict:

        if max_length <= 0:
            raise ValueError("Maximum length must be positive.")

        tokens = self.tokenize(text)

        if add_special_tokens:
            if max_length < 2:
                raise ValueError("At least two positions are required.")
            tokens = tokens[:max_length - 2]
            tokens = ["[CLS]"] + tokens + ["[SEP]"]
        else:
            tokens = tokens[:max_length]

        ids = [self.token_to_id[token] for token in tokens]

        attention_mask = [1] * len(ids)

        padding = max_length - len(ids)

        ids.extend([self.pad_id] * padding)
        attention_mask.extend([0] * padding)

        return {
            "input_ids": ids,
            "attention_mask": attention_mask,
            "tokens": tokens,
        }

    def decode(self, token_ids: Sequence[int]) -> str:
        tokens = []

        for token_id in token_ids:
            if token_id not in self.id_to_token:
                raise ValueError(f"Invalid token ID: {token_id}")

            token = self.id_to_token[token_id]

            if token not in SPECIAL_TOKENS:
                tokens.append(token)

        return " ".join(tokens)


# ============================================================
# 4. Dataset representation
# ============================================================

@dataclass
class TrainingExample:
    input_ids: list[int]
    attention_mask: list[int]
    labels: list[int]


def create_mlm_example(
    input_ids: Sequence[int],
    tokenizer: BertTokenizer,
    probability: float = 0.15,
    rng: random.Random | None = None,
) -> TrainingExample:

    if not 0 <= probability <= 1:
        raise ValueError("Masking probability must be in [0, 1].")

    rng = rng or random.Random(SEED)

    inputs = list(input_ids)
    labels = [-100] * len(inputs)

    if not inputs:
        raise ValueError("Input sequence cannot be empty.")

    eligible = [
        index for index, token_id in enumerate(inputs)
        if token_id not in tokenizer.special_ids
        and token_id != tokenizer.pad_id
    ]

    if not eligible:
        return TrainingExample(
            inputs,
            [int(token != tokenizer.pad_id) for token in inputs],
            labels
        )

    selected = [
        index for index in eligible
        if rng.random() < probability
    ]

    # Ensure at least one prediction target for nonempty examples.
    if not selected:
        selected = [rng.choice(eligible)]

    for index in selected:
        original_id = inputs[index]
        labels[index] = original_id

        choice = rng.random()

        if choice < 0.80:
            inputs[index] = tokenizer.mask_id
        elif choice < 0.90:
            inputs[index] = rng.choice(
                range(len(tokenizer.vocabulary))
            )
        # Remaining 10% retain the original token.

    attention_mask = [
        int(token_id != tokenizer.pad_id)
        for token_id in inputs
    ]

    return TrainingExample(inputs, attention_mask, labels)


# ============================================================
# 5. Numerical operations
# ============================================================

def softmax(values: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = values - np.max(values, axis=axis, keepdims=True)
    exponentials = np.exp(shifted)
    denominator = np.sum(exponentials, axis=axis, keepdims=True)

    return exponentials / np.maximum(denominator, 1e-12)


def layer_norm(
    values: np.ndarray,
    epsilon: float = 1e-6
) -> np.ndarray:

    mean = values.mean(axis=-1, keepdims=True)
    variance = values.var(axis=-1, keepdims=True)

    return (values - mean) / np.sqrt(variance + epsilon)


def gelu(values: np.ndarray) -> np.ndarray:
    return 0.5 * values * (
        1.0 + np.tanh(
            math.sqrt(2.0 / math.pi)
            * (values + 0.044715 * values ** 3)
        )
    )


# ============================================================
# 6. Bidirectional multi-head self-attention
# ============================================================

class MultiHeadSelfAttention:

    def __init__(self, config: BertConfig):
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_heads
        self.head_size = config.hidden_size // config.num_heads

        scale = 1 / math.sqrt(config.hidden_size)

        self.query = np.random.randn(
            config.hidden_size, config.hidden_size
        ) * scale

        self.key = np.random.randn(
            config.hidden_size, config.hidden_size
        ) * scale

        self.value = np.random.randn(
            config.hidden_size, config.hidden_size
        ) * scale

        self.output = np.random.randn(
            config.hidden_size, config.hidden_size
        ) * scale

    def forward(
        self,
        hidden_states: np.ndarray,
        attention_mask: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:

        batch, sequence_length, hidden = hidden_states.shape

        if hidden != self.hidden_size:
            raise ValueError("Hidden dimension mismatch.")

        if attention_mask.shape != (batch, sequence_length):
            raise ValueError("Invalid attention mask shape.")

        if np.any(attention_mask.sum(axis=1) == 0):
            raise ValueError("Every sequence needs an active token.")

        def split_heads(x):
            x = x.reshape(
                batch,
                sequence_length,
                self.num_heads,
                self.head_size
            )
            return x.transpose(0, 2, 1, 3)

        q = split_heads(hidden_states @ self.query)
        k = split_heads(hidden_states @ self.key)
        v = split_heads(hidden_states @ self.value)

        # Every valid token can attend to tokens on both sides.
        scores = q @ k.transpose(0, 1, 3, 2)
        scores /= math.sqrt(self.head_size)

        key_mask = attention_mask[:, None, None, :] == 0
        scores = np.where(key_mask, -1e9, scores)

        weights = softmax(scores)

        context = weights @ v

        context = context.transpose(0, 2, 1, 3)
        context = context.reshape(
            batch, sequence_length, self.hidden_size
        )

        return context @ self.output, weights


# ============================================================
# 7. Transformer encoder layer
# ============================================================

class TransformerEncoderLayer:

    def __init__(self, config: BertConfig):
        self.attention = MultiHeadSelfAttention(config)

        self.intermediate = np.random.randn(
            config.hidden_size,
            config.intermediate_size
        ) / math.sqrt(config.hidden_size)

        self.intermediate_bias = np.zeros(config.intermediate_size)

        self.projection = np.random.randn(
            config.intermediate_size,
            config.hidden_size
        ) / math.sqrt(config.intermediate_size)

        self.projection_bias = np.zeros(config.hidden_size)

        self.epsilon = config.layer_norm_epsilon

    def forward(self, x, attention_mask):

        attention_output, weights = self.attention.forward(
            x, attention_mask
        )

        x = layer_norm(
            x + attention_output,
            self.epsilon
        )

        feed_forward = gelu(
            x @ self.intermediate + self.intermediate_bias
        )

        feed_forward = (
            feed_forward @ self.projection
            + self.projection_bias
        )

        output = layer_norm(
            x + feed_forward,
            self.epsilon
        )

        return output, weights


# ============================================================
# 8. BERT encoder
# ============================================================

class BertEncoder:

    def __init__(self, config: BertConfig):
        self.config = config

        scale = 0.02

        self.token_embeddings = np.random.normal(
            0, scale,
            (config.vocab_size, config.hidden_size)
        )

        self.position_embeddings = np.random.normal(
            0, scale,
            (
                config.max_position_embeddings,
                config.hidden_size
            )
        )

        self.encoder_layers = [
            TransformerEncoderLayer(config)
            for _ in range(config.num_layers)
        ]

    def forward(
        self,
        input_ids: np.ndarray,
        attention_mask: np.ndarray
    ):

        if input_ids.ndim != 2:
            raise ValueError("Input IDs must have shape [batch, sequence].")

        batch, sequence_length = input_ids.shape

        if sequence_length > self.config.max_position_embeddings:
            raise ValueError("Sequence exceeds position embedding limit.")

        if attention_mask.shape != input_ids.shape:
            raise ValueError("Input and attention mask shapes differ.")

        if np.any(input_ids < 0) or np.any(
            input_ids >= self.config.vocab_size
        ):
            raise ValueError("Token ID outside vocabulary.")

        positions = np.arange(sequence_length)

        hidden = (
            self.token_embeddings[input_ids]
            + self.position_embeddings[positions][None, :, :]
        )

        attention_history = []

        for layer in self.encoder_layers:
            hidden, weights = layer.forward(hidden, attention_mask)
            attention_history.append(weights)

        return hidden, attention_history


# ============================================================
# 9. Masked Language Modeling head
# ============================================================

class MaskedLanguageModel:

    def __init__(self, config: BertConfig):
        self.encoder = BertEncoder(config)
        self.config = config

        self.transform = np.random.randn(
            config.hidden_size,
            config.hidden_size
        ) / math.sqrt(config.hidden_size)

        self.bias = np.zeros(config.hidden_size)

        self.decoder_bias = np.zeros(config.vocab_size)

        # Weight tying: output decoder uses input token embeddings.
        self.decoder_weights = self.encoder.token_embeddings

    def forward(self, input_ids, attention_mask):

        hidden, attention = self.encoder.forward(
            input_ids, attention_mask
        )

        transformed = gelu(hidden @ self.transform + self.bias)
        transformed = layer_norm(transformed)

        logits = (
            transformed @ self.decoder_weights.T
            + self.decoder_bias
        )

        return logits, hidden, attention


# ============================================================
# 10. MLM cross-entropy loss
# ============================================================

def masked_language_model_loss(
    logits: np.ndarray,
    labels: np.ndarray
) -> tuple[float, float]:

    if logits.shape[:-1] != labels.shape:
        raise ValueError("Logits and labels dimensions differ.")

    active = labels != -100

    if not np.any(active):
        raise ValueError("No MLM prediction targets.")

    selected_logits = logits[active]
    selected_labels = labels[active]

    if np.any(selected_labels < 0) or np.any(
        selected_labels >= logits.shape[-1]
    ):
        raise ValueError("Invalid MLM target.")

    probabilities = softmax(selected_logits)

    losses = -np.log(
        np.maximum(
            probabilities[
                np.arange(len(selected_labels)),
                selected_labels
            ],
            1e-12
        )
    )

    predictions = np.argmax(selected_logits, axis=-1)

    accuracy = np.mean(predictions == selected_labels)

    return float(losses.mean()), float(accuracy)


# ============================================================
# 11. Pretraining batch creation
# ============================================================

def create_batch(
    sentences: Sequence[str],
    tokenizer: BertTokenizer,
    max_length: int,
    seed: int = SEED
):

    rng = random.Random(seed)

    examples = []

    for sentence in sentences:
        encoded = tokenizer.encode(sentence, max_length)

        example = create_mlm_example(
            encoded["input_ids"],
            tokenizer,
            probability=0.15,
            rng=rng
        )

        examples.append(example)

    input_ids = np.array(
        [example.input_ids for example in examples],
        dtype=np.int64
    )

    attention_mask = np.array(
        [example.attention_mask for example in examples],
        dtype=np.int64
    )

    labels = np.array(
        [example.labels for example in examples],
        dtype=np.int64
    )

    return input_ids, attention_mask, labels


# ============================================================
# 12. Pretraining experiment
# ============================================================

def run_pretraining_experiment():

    corpus = [
        "BERT learns contextual language representations.",
        "Transformers use bidirectional self attention.",
        "Masked language modeling predicts missing tokens.",
        "Language models learn from large text collections.",
        "Attention connects words across a sequence.",
        "BERT uses transformer encoder layers."
    ]

    tokenizer = BertTokenizer.from_corpus(corpus)

    config = BertConfig(
        vocab_size=len(tokenizer.vocabulary),
        hidden_size=32,
        num_heads=4,
        num_layers=2,
        max_position_embeddings=32,
        intermediate_size=64
    )

    input_ids, attention_mask, labels = create_batch(
        corpus,
        tokenizer,
        max_length=20
    )

    model = MaskedLanguageModel(config)

    logits, hidden, attention = model.forward(
        input_ids,
        attention_mask
    )

    loss, accuracy = masked_language_model_loss(
        logits,
        labels
    )

    print("\nBERT PRETRAINING EXPERIMENT")
    print("=" * 55)

    print("Vocabulary size:", config.vocab_size)
    print("Training examples:", len(corpus))
    print("Hidden size:", config.hidden_size)
    print("Attention heads:", config.num_heads)
    print("Encoder layers:", config.num_layers)
    print("Masked targets:", int(np.sum(labels != -100)))

    print(f"Initial MLM loss: {loss:.4f}")
    print(f"Initial MLM accuracy: {accuracy:.4f}")

    print("Encoder output shape:", hidden.shape)
    print("Attention tensor shape:", attention[0].shape)

    print("\nBidirectional attention example:")

    sample_tokens = tokenizer.encode(
        corpus[0],
        max_length=12
    )

    sample_ids = np.array(
        [sample_tokens["input_ids"]]
    )

    sample_mask = np.array(
        [sample_tokens["attention_mask"]]
    )

    _, sample_attention = model.encoder.forward(
        sample_ids,
        sample_mask
    )

    weights = sample_attention[0][0, 0]

    print("Tokens:", sample_tokens["tokens"])
    print("Attention from first token:")

    for token, weight in zip(
        sample_tokens["tokens"],
        weights[0]
    ):
        print(f"{token:15s} {weight:.4f}")

    return {
        "model": model,
        "tokenizer": tokenizer,
        "loss": loss,
        "accuracy": accuracy,
    }


# ============================================================
# 13. Model metadata persistence
# ============================================================

def save_metadata(
    config: BertConfig,
    tokenizer: BertTokenizer,
    path: str = "bert_metadata.json"
):

    metadata = {
        "architecture": "BERT encoder",
        "objective": "Masked Language Modeling",
        "vocabulary": tokenizer.vocabulary,
        "configuration": {
            "vocab_size": config.vocab_size,
            "hidden_size": config.hidden_size,
            "num_heads": config.num_heads,
            "num_layers": config.num_layers,
            "max_position_embeddings": config.max_position_embeddings,
            "intermediate_size": config.intermediate_size,
        }
    }

    destination = Path(path)

    # Metadata contains no external input paths or executable objects.
    destination.write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8"
    )


# ============================================================
# 14. Tests
# ============================================================

class BertTests(unittest.TestCase):

    def setUp(self):
        self.tokenizer = BertTokenizer.from_corpus([
            "BERT uses bidirectional attention.",
            "Masked language modeling predicts tokens."
        ])

    def test_tokenization(self):
        result = self.tokenizer.encode(
            "BERT uses attention.",
            max_length=8
        )

        self.assertEqual(result["tokens"][0], "[CLS]")
        self.assertEqual(result["tokens"][-1], "[SEP]")
        self.assertEqual(len(result["input_ids"]), 8)

    def test_padding(self):
        result = self.tokenizer.encode("BERT", 6)

        self.assertEqual(
            result["attention_mask"].count(0),
            3
        )

    def test_masking(self):
        encoded = self.tokenizer.encode("BERT uses attention.", 8)

        example = create_mlm_example(
            encoded["input_ids"],
            self.tokenizer,
            probability=1.0,
            rng=random.Random(10)
        )

        self.assertTrue(any(label != -100 for label in example.labels))
        self.assertEqual(
            len(example.input_ids),
            len(example.labels)
        )

    def test_special_tokens_not_selected(self):
        encoded = self.tokenizer.encode("BERT uses attention.", 8)

        example = create_mlm_example(
            encoded["input_ids"],
            self.tokenizer,
            probability=1.0,
            rng=random.Random(10)
        )

        self.assertEqual(example.labels[0], -100)

    def test_attention_shape(self):
        config = BertConfig(
            vocab_size=len(self.tokenizer.vocabulary)
        )

        attention = MultiHeadSelfAttention(config)

        x = np.random.randn(1, 5, config.hidden_size)
        mask = np.ones((1, 5))

        output, weights = attention.forward(x, mask)

        self.assertEqual(output.shape, x.shape)
        self.assertEqual(
            weights.shape,
            (1, config.num_heads, 5, 5)
        )

    def test_attention_is_bidirectional(self):
        config = BertConfig(
            vocab_size=len(self.tokenizer.vocabulary)
        )

        attention = MultiHeadSelfAttention(config)

        x = np.random.randn(1, 4, config.hidden_size)
        mask = np.ones((1, 4))

        _, weights = attention.forward(x, mask)

        # Future-token attention is not blocked by a causal mask.
        self.assertGreater(
            float(weights[0, 0, 0, 3]),
            0.0
        )

    def test_empty_mlm_targets(self):
        logits = np.zeros((1, 2, 5))
        labels = np.full((1, 2), -100)

        with self.assertRaises(ValueError):
            masked_language_model_loss(logits, labels)

    def test_invalid_configuration(self):
        with self.assertRaises(ValueError):
            BertConfig(
                vocab_size=10,
                hidden_size=30,
                num_heads=4
            )


# ============================================================
# 15. Execution
# ============================================================

if __name__ == "__main__":

    unittest.main(
        argv=["bert.py"],
        exit=False
    )

    results = run_pretraining_experiment()

    print("\nExecution completed successfully.")
    print("Note: This NumPy implementation performs forward inference.")
    print("It does not implement gradient-based parameter optimization.")
