"""
GRU: Update Gate, Reset Gate, and Comparison with LSTM
Framework: PyTorch

Demonstrates:
1. Recurrent neural network fundamentals.
2. GRU update and reset gates.
3. GRU mathematical operations.
4. Manual GRU cell implementation.
5. PyTorch nn.GRU implementation.
6. LSTM implementation and comparison.
7. Sequence classification.
8. Training, evaluation, validation, and reproducibility.
9. Parameter counts and performance measurements.
"""

from __future__ import annotations

import argparse
import random
import time
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


# ============================================================
# 1. Reproducibility and configuration
# ============================================================

@dataclass
class Config:
    input_size: int = 1
    hidden_size: int = 32
    num_layers: int = 1
    epochs: int = 8
    batch_size: int = 64
    learning_rate: float = 0.003
    sequence_length: int = 20
    training_samples: int = 1200
    testing_samples: int = 300
    seed: int = 42


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# 2. Synthetic sequential dataset
# ============================================================

def create_dataset(
    samples: int,
    sequence_length: int,
    seed: int
) -> TensorDataset:

    generator = torch.Generator().manual_seed(seed)

    sequences = torch.randint(
        0,
        2,
        (samples, sequence_length, 1),
        generator=generator
    ).float()

    # Classification target:
    # 1 when the number of ones exceeds half the sequence length.
    labels = (
        sequences.sum(dim=1).squeeze(-1)
        > sequence_length / 2
    ).long()

    return TensorDataset(sequences, labels)


# ============================================================
# 3. GRU gate mathematics
# ============================================================

def sigmoid(value: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(value)


def calculate_gru_gates(
    x: torch.Tensor,
    previous_hidden: torch.Tensor,
    input_weights: dict,
    recurrent_weights: dict
) -> dict:

    """
    GRU equations:

    Reset gate:
        r_t = sigmoid(W_ir*x_t + b_ir
                      + W_hr*h_(t-1) + b_hr)

    Update gate:
        z_t = sigmoid(W_iz*x_t + b_iz
                      + W_hz*h_(t-1) + b_hz)

    Candidate hidden state:
        n_t = tanh(W_in*x_t + b_in
                   + r_t * (W_hn*h_(t-1) + b_hn))

    New hidden state:
        h_t = (1-z_t)*n_t + z_t*h_(t-1)
    """

    reset_gate = sigmoid(
        input_weights["reset"](x)
        + recurrent_weights["reset"](previous_hidden)
    )

    update_gate = sigmoid(
        input_weights["update"](x)
        + recurrent_weights["update"](previous_hidden)
    )

    candidate = torch.tanh(
        input_weights["candidate"](x)
        + reset_gate * recurrent_weights["candidate"](previous_hidden)
    )

    hidden = (
        (1.0 - update_gate) * candidate
        + update_gate * previous_hidden
    )

    return {
        "reset_gate": reset_gate,
        "update_gate": update_gate,
        "candidate": candidate,
        "hidden": hidden
    }


class ManualGRUCell(nn.Module):
    """A GRU cell implemented using PyTorch linear layers."""

    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()

        self.input_layers = nn.ModuleDict({
            "reset": nn.Linear(input_size, hidden_size),
            "update": nn.Linear(input_size, hidden_size),
            "candidate": nn.Linear(input_size, hidden_size)
        })

        self.recurrent_layers = nn.ModuleDict({
            "reset": nn.Linear(hidden_size, hidden_size, bias=False),
            "update": nn.Linear(hidden_size, hidden_size, bias=False),
            "candidate": nn.Linear(hidden_size, hidden_size, bias=False)
        })

    def forward(
        self,
        x: torch.Tensor,
        hidden: torch.Tensor
    ) -> tuple[torch.Tensor, dict]:

        gates = calculate_gru_gates(
            x,
            hidden,
            self.input_layers,
            self.recurrent_layers
        )

        return gates["hidden"], gates


# ============================================================
# 4. Manual GRU sequence model
# ============================================================

class ManualGRUClassifier(nn.Module):

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        output_size: int = 2
    ):
        super().__init__()

        self.hidden_size = hidden_size
        self.cell = ManualGRUCell(input_size, hidden_size)
        self.output_layer = nn.Linear(hidden_size, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        batch_size, sequence_length, _ = x.shape

        hidden = torch.zeros(
            batch_size,
            self.hidden_size,
            device=x.device,
            dtype=x.dtype
        )

        for step in range(sequence_length):
            hidden, _ = self.cell(x[:, step, :], hidden)

        return self.output_layer(hidden)


# ============================================================
# 5. PyTorch built-in GRU classifier
# ============================================================

class GRUClassifier(nn.Module):

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int = 1,
        output_size: int = 2
    ):
        super().__init__()

        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True
        )

        self.classifier = nn.Linear(hidden_size, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        _, hidden = self.gru(x)

        return self.classifier(hidden[-1])


# ============================================================
# 6. PyTorch LSTM classifier
# ============================================================

class LSTMClassifier(nn.Module):

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int = 1,
        output_size: int = 2
    ):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True
        )

        self.classifier = nn.Linear(hidden_size, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        _, (hidden, cell_state) = self.lstm(x)

        return self.classifier(hidden[-1])


# ============================================================
# 7. Model utilities
# ============================================================

def count_parameters(model: nn.Module) -> int:
    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )


def validate_model_output(
    output: torch.Tensor,
    batch_size: int,
    number_of_classes: int = 2
) -> None:

    if output.shape != (batch_size, number_of_classes):
        raise ValueError(
            f"Unexpected output shape: {output.shape}"
        )

    if not torch.isfinite(output).all():
        raise FloatingPointError("Model produced non-finite values.")


# ============================================================
# 8. Training and evaluation
# ============================================================

def train_model(
    model: nn.Module,
    loader: DataLoader,
    config: Config,
    device: torch.device,
    model_name: str
) -> list[float]:

    model.to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.learning_rate
    )

    criterion = nn.CrossEntropyLoss()
    history = []

    print(f"\nTraining {model_name}")

    for epoch in range(config.epochs):

        model.train()

        total_loss = 0.0
        total_samples = 0

        for sequences, labels in loader:

            sequences = sequences.to(device)
            labels = labels.to(device)

            optimizer.zero_grad(set_to_none=True)

            predictions = model(sequences)

            validate_model_output(
                predictions,
                sequences.size(0)
            )

            loss = criterion(predictions, labels)

            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"Non-finite loss in {model_name}"
                )

            loss.backward()

            # Prevent excessively large gradients.
            nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            optimizer.step()

            total_loss += loss.item() * labels.size(0)
            total_samples += labels.size(0)

        average_loss = total_loss / total_samples
        history.append(average_loss)

        print(
            f"Epoch {epoch + 1:02d}/{config.epochs} "
            f"| Loss: {average_loss:.4f}"
        )

    return history


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device
) -> dict:

    model.eval()

    correct = 0
    total = 0
    total_loss = 0.0

    criterion = nn.CrossEntropyLoss()

    for sequences, labels in loader:

        sequences = sequences.to(device)
        labels = labels.to(device)

        predictions = model(sequences)

        loss = criterion(predictions, labels)

        predicted_classes = predictions.argmax(dim=1)

        correct += (
            predicted_classes == labels
        ).sum().item()

        total += labels.size(0)
        total_loss += loss.item() * labels.size(0)

    if total == 0:
        raise ValueError("Evaluation dataset is empty.")

    return {
        "accuracy": correct / total,
        "loss": total_loss / total
    }


# ============================================================
# 9. Gate inspection
# ============================================================

def demonstrate_gates(config: Config) -> None:

    print("\nGRU Gate Demonstration")

    cell = ManualGRUCell(
        config.input_size,
        config.hidden_size
    )

    x = torch.tensor([[1.0]])
    previous_hidden = torch.zeros(1, config.hidden_size)

    new_hidden, gates = cell(x, previous_hidden)

    print(
        "Reset gate mean:",
        round(gates["reset_gate"].mean().item(), 4)
    )

    print(
        "Update gate mean:",
        round(gates["update_gate"].mean().item(), 4)
    )

    print(
        "Candidate state mean:",
        round(gates["candidate"].mean().item(), 4)
    )

    print(
        "New hidden state shape:",
        tuple(new_hidden.shape)
    )


# ============================================================
# 10. Experimental comparison
# ============================================================

def run_experiment(config: Config) -> None:

    set_seed(config.seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("PyTorch version:", torch.__version__)
    print("Execution device:", device)

    training_data = create_dataset(
        config.training_samples,
        config.sequence_length,
        config.seed
    )

    testing_data = create_dataset(
        config.testing_samples,
        config.sequence_length,
        config.seed + 1
    )

    train_loader = DataLoader(
        training_data,
        batch_size=config.batch_size,
        shuffle=True
    )

    test_loader = DataLoader(
        testing_data,
        batch_size=config.batch_size,
        shuffle=False
    )

    models = {
        "Manual GRU": ManualGRUClassifier(
            config.input_size,
            config.hidden_size
        ),
        "PyTorch GRU": GRUClassifier(
            config.input_size,
            config.hidden_size,
            config.num_layers
        ),
        "PyTorch LSTM": LSTMClassifier(
            config.input_size,
            config.hidden_size,
            config.num_layers
        )
    }

    results = {}

    for name, model in models.items():

        start = time.perf_counter()

        history = train_model(
            model,
            train_loader,
            config,
            device,
            name
        )

        training_time = time.perf_counter() - start

        evaluation = evaluate_model(
            model,
            test_loader,
            device
        )

        results[name] = {
            "parameters": count_parameters(model),
            "accuracy": evaluation["accuracy"],
            "loss": evaluation["loss"],
            "training_time": training_time,
            "final_training_loss": history[-1]
        }

    print("\nMODEL COMPARISON")
    print("-" * 85)

    print(
        f"{'Model':<18} {'Parameters':>12} "
        f"{'Accuracy':>12} {'Test Loss':>12} {'Time (s)':>12}"
    )

    print("-" * 85)

    for name, result in results.items():

        print(
            f"{name:<18} "
            f"{result['parameters']:>12} "
            f"{result['accuracy']:>11.2%} "
            f"{result['loss']:>12.4f} "
            f"{result['training_time']:>12.3f}"
        )

    print("-" * 85)

    best_model = max(
        results,
        key=lambda name: results[name]["accuracy"]
    )

    print("Highest observed test accuracy:", best_model)

    # Save only model state dictionaries.
    # Load checkpoints only from trusted sources.
    checkpoint = {
        name: model.state_dict()
        for name, model in models.items()
    }

    torch.save(checkpoint, "gru_lstm_comparison.pt")

    print("\nCheckpoint saved: gru_lstm_comparison.pt")


# ============================================================
# 11. Command-line execution
# ============================================================

def main() -> None:

    parser = argparse.ArgumentParser(
        description="GRU and LSTM comparison using PyTorch."
    )

    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--hidden-size", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=64)

    args = parser.parse_args()

    if args.epochs <= 0:
        parser.error("Epochs must be positive.")

    if args.hidden_size <= 0:
        parser.error("Hidden size must be positive.")

    if args.batch_size <= 0:
        parser.error("Batch size must be positive.")

    config = Config(
        epochs=args.epochs,
        hidden_size=args.hidden_size,
        batch_size=args.batch_size
    )

    demonstrate_gates(config)
    run_experiment(config)


if __name__ == "__main__":
    main()
