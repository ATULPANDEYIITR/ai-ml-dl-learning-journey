#!/usr/bin/env python3
"""
Vanishing Gradients, Exploding Gradients, and RNN Limitations.

A self-contained experiment covering:
- Recurrent neural network forward propagation.
- Backpropagation through time (BPTT).
- Vanishing and exploding gradient analysis.
- Gradient clipping.
- Numerical stability.
- Training diagnostics.
- Comparison of recurrent weight configurations.

Requires Python 3.10+.
Uses only the Python standard library.
"""

from __future__ import annotations

import json
import logging
import math
import random
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import Sequence


logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)
logger = logging.getLogger("rnn_stability")


class GradientCondition(Enum):
    VANISHING = "vanishing"
    STABLE = "stable"
    EXPLODING = "exploding"


class NumericalError(Exception):
    """Raised when a numerical operation becomes invalid."""


@dataclass
class RNNConfig:
    recurrent_weight: float = 0.8
    input_weight: float = 0.5
    bias: float = 0.0
    learning_rate: float = 0.01
    gradient_clip: float = 1.0
    vanishing_threshold: float = 1e-5
    exploding_threshold: float = 10.0

    def validate(self) -> None:
        values = (
            self.recurrent_weight,
            self.input_weight,
            self.bias,
            self.learning_rate,
            self.gradient_clip,
            self.vanishing_threshold,
            self.exploding_threshold,
        )
        if not all(math.isfinite(x) for x in values):
            raise ValueError("Configuration contains non-finite values.")

        if self.learning_rate <= 0:
            raise ValueError("Learning rate must be positive.")
        if self.gradient_clip <= 0:
            raise ValueError("Gradient clipping threshold must be positive.")
        if self.vanishing_threshold <= 0:
            raise ValueError("Vanishing threshold must be positive.")
        if self.exploding_threshold <= self.vanishing_threshold:
            raise ValueError("Invalid gradient thresholds.")


@dataclass
class ForwardStep:
    input_value: float
    previous_state: float
    state: float
    derivative: float


@dataclass
class GradientReport:
    recurrent_gradient: float
    input_gradient: float
    bias_gradient: float
    global_norm: float
    condition: GradientCondition
    clipped: bool


def finite(value: float) -> float:
    if not math.isfinite(value):
        raise NumericalError("Non-finite numerical value detected.")
    return value


def tanh_derivative(state: float) -> float:
    return 1.0 - state * state


class SimpleRNN:
    """Scalar recurrent neural network with explicit BPTT."""

    def __init__(self, config: RNNConfig):
        config.validate()
        self.config = config
        self.recurrent_weight = config.recurrent_weight
        self.input_weight = config.input_weight
        self.bias = config.bias
        self.last_steps: list[ForwardStep] = []

    def forward(self, inputs: Sequence[float]) -> float:
        if not inputs:
            raise ValueError("Input sequence cannot be empty.")

        state = 0.0
        self.last_steps = []

        for x in inputs:
            finite(x)
            previous = state

            # h(t) = tanh(Wx*x(t) + Wh*h(t-1) + b)
            state = math.tanh(
                self.input_weight * x
                + self.recurrent_weight * previous
                + self.bias
            )

            derivative = tanh_derivative(state)

            self.last_steps.append(
                ForwardStep(x, previous, state, derivative)
            )

        return state

    def backward(self, target: float) -> GradientReport:
        if not self.last_steps:
            raise RuntimeError("Run forward propagation first.")

        finite(target)

        final_state = self.last_steps[-1].state

        # Derivative of one-half squared error.
        delta = final_state - target

        grad_recurrent = 0.0
        grad_input = 0.0
        grad_bias = 0.0

        for step in reversed(self.last_steps):
            delta *= step.derivative

            grad_recurrent += delta * step.previous_state
            grad_input += delta * step.input_value
            grad_bias += delta

            delta *= self.recurrent_weight

            finite(grad_recurrent)
            finite(grad_input)
            finite(grad_bias)
            finite(delta)

        norm = math.sqrt(
            grad_recurrent ** 2
            + grad_input ** 2
            + grad_bias ** 2
        )
        finite(norm)

        if norm < self.config.vanishing_threshold:
            condition = GradientCondition.VANISHING
        elif norm > self.config.exploding_threshold:
            condition = GradientCondition.EXPLODING
        else:
            condition = GradientCondition.STABLE

        # Global norm clipping preserves the gradient direction.
        clipped = norm > self.config.gradient_clip

        if clipped:
            scale = self.config.gradient_clip / norm
            grad_recurrent *= scale
            grad_input *= scale
            grad_bias *= scale

        return GradientReport(
            recurrent_gradient=grad_recurrent,
            input_gradient=grad_input,
            bias_gradient=grad_bias,
            global_norm=norm,
            condition=condition,
            clipped=clipped,
        )

    def update(self, report: GradientReport) -> None:
        lr = self.config.learning_rate

        self.recurrent_weight -= lr * report.recurrent_gradient
        self.input_weight -= lr * report.input_gradient
        self.bias -= lr * report.bias_gradient

        finite(self.recurrent_weight)
        finite(self.input_weight)
        finite(self.bias)

    def train_step(
        self,
        inputs: Sequence[float],
        target: float
    ) -> tuple[float, GradientReport]:
        prediction = self.forward(inputs)
        loss = 0.5 * (prediction - target) ** 2
        report = self.backward(target)
        self.update(report)
        return loss, report


def recurrent_gradient_product(
    weight: float,
    sequence_length: int,
    activation_derivative: float = 1.0
) -> float:
    """
    Approximate recurrent gradient propagation.

    For a linearized recurrent network:
    gradient magnitude approximately follows
    |Wh * f'(h)|^T.
    """
    if sequence_length < 0:
        raise ValueError("Sequence length cannot be negative.")

    if not math.isfinite(weight):
        raise ValueError("Weight must be finite.")

    if not 0 <= activation_derivative <= 1:
        raise ValueError("Activation derivative must be in [0, 1].")

    factor = abs(weight * activation_derivative)

    if factor == 0 and sequence_length > 0:
        return 0.0

    try:
        return factor ** sequence_length
    except OverflowError:
        return math.inf


def classify_gradient(
    magnitude: float,
    vanishing_threshold: float = 1e-5,
    exploding_threshold: float = 10.0
) -> GradientCondition:
    if not math.isfinite(magnitude):
        return GradientCondition.EXPLODING

    if magnitude < vanishing_threshold:
        return GradientCondition.VANISHING

    if magnitude > exploding_threshold:
        return GradientCondition.EXPLODING

    return GradientCondition.STABLE


def analyze_recurrent_weights(
    weights: Sequence[float],
    sequence_lengths: Sequence[int]
) -> list[dict]:
    results = []

    for weight in weights:
        for length in sequence_lengths:
            magnitude = recurrent_gradient_product(weight, length)

            results.append({
                "recurrent_weight": weight,
                "sequence_length": length,
                "gradient_magnitude": magnitude,
                "condition": classify_gradient(magnitude).value,
            })

    return results


def demonstrate_activation_saturation() -> list[dict]:
    results = []

    for activation_input in (0.0, 1.0, 2.0, 5.0, 10.0):
        output = math.tanh(activation_input)
        derivative = tanh_derivative(output)

        results.append({
            "input": activation_input,
            "output": output,
            "derivative": derivative,
        })

    return results


def run_training_experiment() -> list[dict]:
    random.seed(42)

    config = RNNConfig(
        recurrent_weight=0.85,
        input_weight=0.4,
        learning_rate=0.01,
        gradient_clip=0.5,
    )

    model = SimpleRNN(config)

    sequence = [
        random.uniform(-0.5, 0.5)
        for _ in range(20)
    ]

    history = []

    for epoch in range(1, 11):
        target = 0.5 if epoch % 2 else -0.5

        loss, report = model.train_step(sequence, target)

        record = {
            "epoch": epoch,
            "loss": loss,
            "gradient_norm": report.global_norm,
            "gradient_condition": report.condition.value,
            "clipped": report.clipped,
            "recurrent_weight": model.recurrent_weight,
        }

        history.append(record)

        logger.info(
            "Epoch %d | Loss %.6f | Gradient %.6e | %s",
            epoch,
            loss,
            report.global_norm,
            report.condition.value,
        )

    return history


def save_report(
    filename: str,
    data: dict
) -> None:
    path = Path(filename)

    # Avoid writing outside the current working directory.
    if path.name != filename or path.suffix != ".json":
        raise ValueError("Use a simple JSON filename in the current directory.")

    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, allow_nan=False)


def run_assertions() -> None:
    assert recurrent_gradient_product(0.5, 10) < 1e-3
    assert recurrent_gradient_product(1.5, 10) > 10
    assert recurrent_gradient_product(1.0, 10) == 1.0

    assert classify_gradient(1e-10) == GradientCondition.VANISHING
    assert classify_gradient(100.0) == GradientCondition.EXPLODING
    assert classify_gradient(0.5) == GradientCondition.STABLE

    model = SimpleRNN(RNNConfig(gradient_clip=0.1))
    prediction = model.forward([0.2, 0.4, 0.1])
    assert math.isfinite(prediction)

    report = model.backward(0.8)
    assert report.clipped

    try:
        RNNConfig(learning_rate=-1).validate()
    except ValueError:
        pass
    else:
        raise AssertionError("Invalid learning rate was accepted.")


def main() -> None:
    run_assertions()

    weights = [0.5, 0.9, 1.0, 1.1, 1.5]
    lengths = [5, 10, 20, 50, 100]

    gradient_analysis = analyze_recurrent_weights(
        weights,
        lengths
    )

    activation_analysis = demonstrate_activation_saturation()
    training_history = run_training_experiment()

    report = {
        "topic": "Vanishing and Exploding Gradients in RNNs",
        "gradient_analysis": gradient_analysis,
        "activation_saturation": activation_analysis,
        "training_history": training_history,
    }

    save_report("rnn_stability_report.json", report)

    print("\nRecurrent gradient analysis")
    print("-" * 75)

    for item in gradient_analysis:
        print(
            f"Weight={item['recurrent_weight']:.2f} "
            f"Length={item['sequence_length']:3d} "
            f"Gradient={item['gradient_magnitude']:.6e} "
            f"Condition={item['condition']}"
        )

    print("\nActivation saturation")
    for item in activation_analysis:
        print(
            f"Input={item['input']:5.1f} "
            f"Output={item['output']:.6f} "
            f"Derivative={item['derivative']:.6e}"
        )

    print("\nTraining experiment completed.")
    print("Report: rnn_stability_report.json")


if __name__ == "__main__":
    main()
