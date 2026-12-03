"""
LSTM Cell State and Gate Mechanisms
------------------------------------
A self-contained Long Short-Term Memory implementation.

Demonstrates:
- Cell state and hidden state
- Forget, input, and output gates
- Sigmoid and tanh activation functions
- LSTM forward propagation
- Sequential information processing
- Gate-level diagnostics
- Numerical validation
- Sequence classification
- Deterministic parameter initialization
- Edge-case handling

Requires Python 3.10+.
Uses only the Python standard library.
"""

from dataclasses import dataclass
from typing import Sequence
import math
import random


# ---------------------------------------------------------
# 1. Activation functions
# ---------------------------------------------------------

def sigmoid(value: float) -> float:
    """Numerically stable sigmoid activation."""
    if value >= 0:
        z = math.exp(-min(value, 709))
        return 1.0 / (1.0 + z)

    z = math.exp(max(value, -709))
    return z / (1.0 + z)


def tanh(value: float) -> float:
    return math.tanh(value)


def validate_vector(values: Sequence[float], expected: int) -> None:
    if len(values) != expected:
        raise ValueError(
            f"Expected vector length {expected}, got {len(values)}"
        )

    if not all(math.isfinite(float(x)) for x in values):
        raise ValueError("Input contains non-finite values")


def dot(weights: Sequence[Sequence[float]],
        inputs: Sequence[float],
        bias: Sequence[float]) -> list[float]:

    result = []

    for row, b in zip(weights, bias):
        result.append(
            sum(w * x for w, x in zip(row, inputs)) + b
        )

    return result


# ---------------------------------------------------------
# 2. LSTM configuration
# ---------------------------------------------------------

@dataclass(frozen=True)
class LSTMConfig:
    input_size: int
    hidden_size: int

    def __post_init__(self):
        if self.input_size <= 0 or self.hidden_size <= 0:
            raise ValueError("Layer dimensions must be positive")


@dataclass
class LSTMState:
    hidden: list[float]
    cell: list[float]


@dataclass
class GateSnapshot:
    forget_gate: list[float]
    input_gate: list[float]
    candidate: list[float]
    output_gate: list[float]
    previous_cell: list[float]
    current_cell: list[float]
    current_hidden: list[float]


# ---------------------------------------------------------
# 3. LSTM cell
# ---------------------------------------------------------

class LSTMCell:

    def __init__(self, config: LSTMConfig, seed: int = 42):
        self.config = config
        self.rng = random.Random(seed)

        input_size = config.input_size
        hidden_size = config.hidden_size

        combined_size = input_size + hidden_size

        # Each gate receives the concatenated input and
        # previous hidden state.
        scale = math.sqrt(2.0 / (combined_size + hidden_size))

        def initialize_matrix():
            return [
                [
                    self.rng.uniform(-scale, scale)
                    for _ in range(combined_size)
                ]
                for _ in range(hidden_size)
            ]

        def initialize_bias():
            return [0.0] * hidden_size

        self.Wf = initialize_matrix()
        self.Wi = initialize_matrix()
        self.Wc = initialize_matrix()
        self.Wo = initialize_matrix()

        self.bf = initialize_bias()
        self.bi = initialize_bias()
        self.bc = initialize_bias()
        self.bo = initialize_bias()

        # A positive forget-gate bias encourages initial
        # retention of information.
        self.bf = [1.0] * hidden_size

    def initial_state(self) -> LSTMState:
        size = self.config.hidden_size

        return LSTMState(
            hidden=[0.0] * size,
            cell=[0.0] * size
        )

    def forward(
        self,
        inputs: Sequence[float],
        state: LSTMState
    ) -> tuple[LSTMState, GateSnapshot]:

        validate_vector(inputs, self.config.input_size)
        validate_vector(state.hidden, self.config.hidden_size)
        validate_vector(state.cell, self.config.hidden_size)

        combined = list(inputs) + list(state.hidden)

        # Forget gate:
        # Determines how much previous cell information remains.
        forget = [
            sigmoid(x)
            for x in dot(self.Wf, combined, self.bf)
        ]

        # Input gate:
        # Determines how much new information is written.
        input_gate = [
            sigmoid(x)
            for x in dot(self.Wi, combined, self.bi)
        ]

        # Candidate cell:
        # Creates proposed new information.
        candidate = [
            tanh(x)
            for x in dot(self.Wc, combined, self.bc)
        ]

        # Cell-state update:
        # C(t) = f(t) * C(t-1) + i(t) * C_candidate(t)
        new_cell = [
            f * previous + i * candidate_value
            for f, previous, i, candidate_value
            in zip(
                forget,
                state.cell,
                input_gate,
                candidate
            )
        ]

        # Output gate:
        # Determines how much cell information becomes visible.
        output_gate = [
            sigmoid(x)
            for x in dot(self.Wo, combined, self.bo)
        ]

        # Hidden state:
        # h(t) = o(t) * tanh(C(t))
        new_hidden = [
            o * tanh(c)
            for o, c in zip(output_gate, new_cell)
        ]

        new_state = LSTMState(
            hidden=new_hidden,
            cell=new_cell
        )

        snapshot = GateSnapshot(
            forget_gate=forget,
            input_gate=input_gate,
            candidate=candidate,
            output_gate=output_gate,
            previous_cell=list(state.cell),
            current_cell=new_cell.copy(),
            current_hidden=new_hidden.copy()
        )

        return new_state, snapshot


# ---------------------------------------------------------
# 4. Sequential LSTM network
# ---------------------------------------------------------

class LSTMNetwork:

    def __init__(self, input_size: int, hidden_size: int):
        self.cell = LSTMCell(
            LSTMConfig(input_size, hidden_size)
        )

    def process(
        self,
        sequence: Sequence[Sequence[float]]
    ) -> tuple[LSTMState, list[GateSnapshot]]:

        if not sequence:
            raise ValueError("Sequence cannot be empty")

        state = self.cell.initial_state()
        history = []

        for timestep, inputs in enumerate(sequence):
            try:
                state, snapshot = self.cell.forward(inputs, state)
            except ValueError as error:
                raise ValueError(
                    f"Invalid input at timestep {timestep}: {error}"
                ) from error

            history.append(snapshot)

        return state, history


# ---------------------------------------------------------
# 5. Sequence classification
# ---------------------------------------------------------

class SequenceClassifier:

    def __init__(self, hidden_size: int, seed: int = 100):
        self.rng = random.Random(seed)

        self.weights = [
            self.rng.uniform(-0.5, 0.5)
            for _ in range(hidden_size)
        ]

        self.bias = 0.0

    def predict(self, hidden_state: Sequence[float]) -> float:
        validate_vector(hidden_state, len(self.weights))

        score = sum(
            w * h
            for w, h in zip(self.weights, hidden_state)
        ) + self.bias

        return sigmoid(score)


# ---------------------------------------------------------
# 6. Gate diagnostics
# ---------------------------------------------------------

def describe_gate(name: str, values: Sequence[float]) -> None:
    average = sum(values) / len(values)

    print(
        f"{name:15} "
        f"values={[round(v, 4) for v in values]} "
        f"average={average:.4f}"
    )


def inspect_history(history: Sequence[GateSnapshot]) -> None:
    for timestep, snapshot in enumerate(history):
        print(f"\nTime step {timestep + 1}")

        describe_gate("Forget gate", snapshot.forget_gate)
        describe_gate("Input gate", snapshot.input_gate)
        describe_gate("Candidate", snapshot.candidate)
        describe_gate("Output gate", snapshot.output_gate)

        print(
            "Cell state:    ",
            [round(v, 4) for v in snapshot.current_cell]
        )

        print(
            "Hidden state:  ",
            [round(v, 4) for v in snapshot.current_hidden]
        )


# ---------------------------------------------------------
# 7. Independent gate behavior checks
# ---------------------------------------------------------

def test_activation_functions():
    assert abs(sigmoid(0) - 0.5) < 1e-9
    assert abs(tanh(0)) < 1e-9
    assert sigmoid(1000) > 0.999
    assert sigmoid(-1000) < 0.001


def test_lstm():
    network = LSTMNetwork(2, 3)

    sequence = [
        [0.2, 0.4],
        [0.5, 0.1],
        [-0.3, 0.8]
    ]

    state, history = network.process(sequence)

    assert len(history) == 3
    assert len(state.cell) == 3
    assert len(state.hidden) == 3

    for snapshot in history:
        for gate in (
            snapshot.forget_gate,
            snapshot.input_gate,
            snapshot.output_gate
        ):
            assert all(0.0 <= x <= 1.0 for x in gate)

        assert all(
            -1.0 <= x <= 1.0
            for x in snapshot.candidate
        )

        assert all(
            math.isfinite(x)
            for x in snapshot.current_cell
        )


# ---------------------------------------------------------
# 8. Execution
# ---------------------------------------------------------

def main():
    print("=" * 65)
    print("LONG SHORT-TERM MEMORY: GATE AND CELL-STATE SIMULATION")
    print("=" * 65)

    test_activation_functions()
    test_lstm()

    network = LSTMNetwork(
        input_size=2,
        hidden_size=4
    )

    sequence = [
        [0.2, 0.8],
        [0.4, 0.6],
        [0.7, 0.3],
        [0.9, 0.1],
        [0.5, 0.5]
    ]

    final_state, history = network.process(sequence)

    print("\nSEQUENTIAL PROCESSING")
    inspect_history(history)

    classifier = SequenceClassifier(hidden_size=4)

    probability = classifier.predict(final_state.hidden)

    print("\nCLASSIFICATION")
    print(f"Positive-class probability: {probability:.4f}")
    print(
        "Predicted class:",
        int(probability >= 0.5)
    )

    print("\nFINAL STATE")
    print("Cell state:", final_state.cell)
    print("Hidden state:", final_state.hidden)

    print("\nVALIDATION")
    print("Activation tests: PASSED")
    print("LSTM state tests: PASSED")
    print("Sequence processing: PASSED")


if __name__ == "__main__":
    main()
