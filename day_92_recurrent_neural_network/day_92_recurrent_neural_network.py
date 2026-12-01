#!/usr/bin/env python3
"""
Recurrent Neural Networks (RNNs)
Fundamentals, hidden states, sequence processing, forward propagation,
Backpropagation Through Time (BPTT), gradient clipping, training,
evaluation, and sequence prediction.

Python 3.10+
Standard library only.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


# ============================================================
# 1. Configuration and validation
# ============================================================

@dataclass(frozen=True)
class RNNConfig:
    input_size: int
    hidden_size: int
    output_size: int
    learning_rate: float = 0.05
    gradient_clip: float = 5.0
    seed: int = 42

    def __post_init__(self):
        if min(self.input_size, self.hidden_size, self.output_size) <= 0:
            raise ValueError("Network dimensions must be positive.")
        if self.learning_rate <= 0:
            raise ValueError("Learning rate must be positive.")
        if self.gradient_clip <= 0:
            raise ValueError("Gradient clipping threshold must be positive.")


def sigmoid(value: float) -> float:
    value = max(-500.0, min(500.0, value))
    return 1.0 / (1.0 + math.exp(-value))


def binary_cross_entropy(prediction: float, target: float) -> float:
    epsilon = 1e-12
    prediction = min(1 - epsilon, max(epsilon, prediction))
    return -(
        target * math.log(prediction)
        + (1 - target) * math.log(1 - prediction)
    )


def validate_sequence(sequence, expected_size):
    if not sequence:
        raise ValueError("An RNN requires a nonempty sequence.")

    for timestep, vector in enumerate(sequence):
        if len(vector) != expected_size:
            raise ValueError(
                f"Invalid input dimension at timestep {timestep}."
            )
        if not all(math.isfinite(float(x)) for x in vector):
            raise ValueError("Input contains a non-finite value.")


# ============================================================
# 2. Recurrent Neural Network
# ============================================================

class VanillaRNN:
    """
    Vanilla Elman RNN.

    h_t = tanh(W_xh * x_t + W_hh * h_(t-1) + b_h)

    y_t = sigmoid(W_hy * h_t + b_y)

    Training uses Backpropagation Through Time.
    """

    def __init__(self, config: RNNConfig):
        self.config = config
        self.random = random.Random(config.seed)

        i = config.input_size
        h = config.hidden_size
        o = config.output_size

        def matrix(rows, cols, scale):
            return [
                [
                    self.random.uniform(-scale, scale)
                    for _ in range(cols)
                ]
                for _ in range(rows)
            ]

        self.Wxh = matrix(h, i, math.sqrt(1 / i))
        self.Whh = matrix(h, h, math.sqrt(1 / h))
        self.Why = matrix(o, h, math.sqrt(1 / h))

        self.bh = [0.0] * h
        self.by = [0.0] * o

    @staticmethod
    def dot(a, b):
        return sum(x * y for x, y in zip(a, b))

    @staticmethod
    def matvec(matrix, vector):
        return [sum(row[j] * vector[j] for j in range(len(vector)))
                for row in matrix]

    def initial_state(self):
        return [0.0] * self.config.hidden_size

    def step(self, input_vector, hidden_state):
        if len(input_vector) != self.config.input_size:
            raise ValueError("Incorrect input dimension.")

        if len(hidden_state) != self.config.hidden_size:
            raise ValueError("Incorrect hidden-state dimension.")

        input_part = self.matvec(self.Wxh, input_vector)
        recurrent_part = self.matvec(self.Whh, hidden_state)

        new_hidden = [
            math.tanh(input_part[j] + recurrent_part[j] + self.bh[j])
            for j in range(self.config.hidden_size)
        ]

        output_logits = self.matvec(self.Why, new_hidden)

        output = [
            sigmoid(output_logits[j] + self.by[j])
            for j in range(self.config.output_size)
        ]

        return new_hidden, output

    def forward(self, sequence, initial_state=None):
        validate_sequence(sequence, self.config.input_size)

        hidden = (
            list(initial_state)
            if initial_state is not None
            else self.initial_state()
        )

        if len(hidden) != self.config.hidden_size:
            raise ValueError("Invalid initial hidden state.")

        states = [hidden]
        outputs = []

        for vector in sequence:
            hidden, output = self.step(vector, hidden)
            states.append(hidden)
            outputs.append(output)

        return {
            "hidden_states": states,
            "outputs": outputs,
            "final_hidden_state": hidden
        }

    def train_sequence(self, sequence, target):
        """
        Sequence-level binary classification.

        The final timestep output is used for classification.
        Gradients propagate backwards through every timestep.
        """

        if len(target) != self.config.output_size:
            raise ValueError("Incorrect target dimension.")

        if any(x not in (0, 1) for x in target):
            raise ValueError("Targets must be binary.")

        result = self.forward(sequence)

        states = result["hidden_states"]
        prediction = result["outputs"][-1]

        loss = sum(
            binary_cross_entropy(prediction[j], target[j])
            for j in range(self.config.output_size)
        )

        # Initialize gradients.
        gWxh = [[0.0] * self.config.input_size
                for _ in range(self.config.hidden_size)]

        gWhh = [[0.0] * self.config.hidden_size
                for _ in range(self.config.hidden_size)]

        gWhy = [[0.0] * self.config.hidden_size
                for _ in range(self.config.output_size)]

        gbh = [0.0] * self.config.hidden_size
        gby = [0.0] * self.config.output_size

        # Binary cross-entropy with sigmoid derivative.
        output_gradient = [
            prediction[j] - target[j]
            for j in range(self.config.output_size)
        ]

        for j in range(self.config.output_size):
            gby[j] += output_gradient[j]

            for k in range(self.config.hidden_size):
                gWhy[j][k] += output_gradient[j] * states[-1][k]

        hidden_gradient = [
            sum(
                self.Why[j][k] * output_gradient[j]
                for j in range(self.config.output_size)
            )
            for k in range(self.config.hidden_size)
        ]

        # Backpropagation Through Time.
        for t in reversed(range(len(sequence))):
            current = states[t + 1]
            previous = states[t]

            activation_gradient = [
                hidden_gradient[j] * (1.0 - current[j] ** 2)
                for j in range(self.config.hidden_size)
            ]

            for j in range(self.config.hidden_size):
                gbh[j] += activation_gradient[j]

                for k in range(self.config.input_size):
                    gWxh[j][k] += (
                        activation_gradient[j] * sequence[t][k]
                    )

                for k in range(self.config.hidden_size):
                    gWhh[j][k] += (
                        activation_gradient[j] * previous[k]
                    )

            hidden_gradient = [
                sum(
                    self.Whh[j][k] * activation_gradient[j]
                    for j in range(self.config.hidden_size)
                )
                for k in range(self.config.hidden_size)
            ]

        # Global gradient clipping limits exploding gradients.
        all_gradients = (
            [x for row in gWxh for x in row]
            + [x for row in gWhh for x in row]
            + [x for row in gWhy for x in row]
            + gbh + gby
        )

        norm = math.sqrt(sum(x * x for x in all_gradients))
        scale = min(1.0, self.config.gradient_clip / max(norm, 1e-12))

        def update_matrix(weights, gradients):
            for i in range(len(weights)):
                for j in range(len(weights[i])):
                    weights[i][j] -= (
                        self.config.learning_rate
                        * gradients[i][j] * scale
                    )

        update_matrix(self.Wxh, gWxh)
        update_matrix(self.Whh, gWhh)
        update_matrix(self.Why, gWhy)

        for j in range(len(self.bh)):
            self.bh[j] -= self.config.learning_rate * gbh[j] * scale

        for j in range(len(self.by)):
            self.by[j] -= self.config.learning_rate * gby[j] * scale

        return {
            "loss": loss,
            "gradient_norm": norm,
            "prediction": prediction[0]
        }

    def predict(self, sequence):
        result = self.forward(sequence)
        return result["outputs"][-1]

    def save(self, filename):
        """Save model parameters without executing serialized code."""
        payload = {
            "config": {
                "input_size": self.config.input_size,
                "hidden_size": self.config.hidden_size,
                "output_size": self.config.output_size,
                "learning_rate": self.config.learning_rate,
                "gradient_clip": self.config.gradient_clip,
                "seed": self.config.seed
            },
            "Wxh": self.Wxh,
            "Whh": self.Whh,
            "Why": self.Why,
            "bh": self.bh,
            "by": self.by
        }

        Path(filename).write_text(
            json.dumps(payload, allow_nan=False),
            encoding="utf-8"
        )

    @classmethod
    def load(cls, filename):
        payload = json.loads(
            Path(filename).read_text(encoding="utf-8")
        )

        model = cls(RNNConfig(**payload["config"]))

        for name in ("Wxh", "Whh", "Why", "bh", "by"):
            setattr(model, name, payload[name])

        # Validate dimensions before accepting loaded parameters.
        expected = {
            "Wxh": (model.config.hidden_size, model.config.input_size),
            "Whh": (model.config.hidden_size, model.config.hidden_size),
            "Why": (model.config.output_size, model.config.hidden_size)
        }

        for name, (rows, cols) in expected.items():
            matrix = getattr(model, name)

            if len(matrix) != rows or any(
                len(row) != cols for row in matrix
            ):
                raise ValueError(f"Corrupted parameter matrix: {name}")

            if not all(
                math.isfinite(float(x))
                for row in matrix for x in row
            ):
                raise ValueError(f"Non-finite parameters: {name}")

        return model


# ============================================================
# 3. Sequence dataset
# ============================================================

def generate_parity_dataset(count=300, seed=17):
    """
    Predict whether a binary sequence contains an odd
    number of ones.

    This requires information from previous timesteps.
    """

    rng = random.Random(seed)
    dataset = []

    for _ in range(count):
        length = rng.randint(3, 8)
        sequence = [[float(rng.randint(0, 1))]
                    for _ in range(length)]

        target = [sum(int(x[0]) for x in sequence) % 2]

        dataset.append((sequence, target))

    return dataset


# ============================================================
# 4. Training and evaluation
# ============================================================

def train(model, dataset, epochs=100):
    if not dataset:
        raise ValueError("Training dataset cannot be empty.")

    for epoch in range(1, epochs + 1):
        shuffled = list(dataset)
        random.Random(epoch).shuffle(shuffled)

        total_loss = 0.0

        for sequence, target in shuffled:
            result = model.train_sequence(sequence, target)
            total_loss += result["loss"]

        if epoch == 1 or epoch % 20 == 0:
            print(
                f"Epoch {epoch:03d} | "
                f"Loss: {total_loss / len(dataset):.5f}"
            )


def evaluate(model, dataset):
    correct = 0

    for sequence, target in dataset:
        probability = model.predict(sequence)[0]
        predicted = int(probability >= 0.5)

        if predicted == target[0]:
            correct += 1

    return correct / len(dataset)


# ============================================================
# 5. Hidden-state inspection and demonstration
# ============================================================

def demonstrate():
    config = RNNConfig(
        input_size=1,
        hidden_size=8,
        output_size=1,
        learning_rate=0.03,
        gradient_clip=2.0
    )

    model = VanillaRNN(config)

    dataset = generate_parity_dataset(300)
    training_data = dataset[:250]
    test_data = dataset[250:]

    print("\nRNN TRAINING")
    train(model, training_data, epochs=120)

    print("\nEVALUATION")
    print(f"Accuracy: {evaluate(model, test_data):.2%}")

    example = [[1.0], [0.0], [1.0], [1.0], [0.0]]

    result = model.forward(example)

    print("\nSEQUENCE PROCESSING")
    for index, (vector, hidden, output) in enumerate(
        zip(
            example,
            result["hidden_states"][1:],
            result["outputs"]
        )
    ):
        print(
            f"t={index + 1}, input={vector}, "
            f"hidden={['%.3f' % x for x in hidden]}, "
            f"output={output}"
        )

    print("\nFINAL PREDICTION")
    print(f"Probability of odd parity: {model.predict(example)[0]:.4f}")

    model.save("rnn_model.json")
    restored = VanillaRNN.load("rnn_model.json")

    assert abs(
        restored.predict(example)[0] - model.predict(example)[0]
    ) < 1e-12

    print("Model serialization test passed.")

    # Empty sequences and invalid dimensions must fail.
    try:
        model.forward([])
    except ValueError as error:
        print("Validation test:", error)

    try:
        model.forward([[1.0, 2.0]])
    except ValueError as error:
        print("Dimension test:", error)


if __name__ == "__main__":
    demonstrate()
