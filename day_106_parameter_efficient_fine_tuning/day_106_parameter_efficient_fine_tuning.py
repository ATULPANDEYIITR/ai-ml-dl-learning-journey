#!/usr/bin/env python3
"""
Parameter-Efficient Fine-Tuning (PEFT) Resource Estimator

Supports:
1. Full Fine-Tuning
2. LoRA (Low-Rank Adaptation)
3. Adapter-Based Fine-Tuning
4. QLoRA (Quantized LoRA)

Calculates trainable parameters, frozen parameters,
memory consumption, and parameter reduction.
Compatible with Python 3.
"""

from dataclasses import dataclass
import argparse
import sys


@dataclass(frozen=True)
class ModelConfig:
    input_dim: int
    output_dim: int
    rank: int
    adapter_dim: int

    def validate(self):
        for name, value in (
            ("input_dim", self.input_dim),
            ("output_dim", self.output_dim),
            ("rank", self.rank),
            ("adapter_dim", self.adapter_dim),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")

        if self.rank > min(self.input_dim, self.output_dim):
            raise ValueError("LoRA rank cannot exceed the smaller model dimension.")

        if self.adapter_dim > self.output_dim:
            raise ValueError("Adapter dimension cannot exceed output dimension.")


@dataclass
class PEFTResult:
    method: str
    total_parameters: int
    trainable_parameters: int
    frozen_parameters: int
    base_precision_bits: int
    trainable_precision_bits: int
    base_memory_bytes: int
    trainable_memory_bytes: int
    gradient_memory_bytes: int
    optimizer_memory_bytes: int
    total_memory_bytes: int

    @property
    def reduction_percentage(self):
        if self.total_parameters == 0:
            return 0.0

        return (
            1 - self.trainable_parameters / self.total_parameters
        ) * 100


class PEFTEstimator:

    def __init__(self, config: ModelConfig):
        config.validate()
        self.config = config

    def estimate(self, method: str) -> PEFTResult:
        method = method.lower()

        input_dim = self.config.input_dim
        output_dim = self.config.output_dim

        base_parameters = input_dim * output_dim

        if method == "full":
            trainable = base_parameters
            base_precision = 32

        elif method == "lora":
            trainable = self.config.rank * (input_dim + output_dim)
            base_precision = 32

        elif method == "adapter":
            bottleneck = self.config.adapter_dim

            # Down projection + up projection + biases.
            trainable = (
                input_dim * bottleneck
                + bottleneck * output_dim
                + bottleneck
                + output_dim
            )
            base_precision = 32

        elif method == "qlora":
            trainable = self.config.rank * (input_dim + output_dim)
            base_precision = 4

        else:
            raise ValueError(
                "Unsupported method. Choose full, lora, adapter, or qlora."
            )

        if trainable > base_parameters:
            raise ValueError(
                f"{method} requires {trainable} trainable parameters, "
                f"exceeding the base layer's {base_parameters} parameters."
            )

        frozen = base_parameters - trainable

        # Full fine-tuning updates the complete base model.
        # Other methods retain the original base weights as frozen weights.
        base_memory = (
            frozen * base_precision // 8
        )

        trainable_memory = trainable * 4
        gradient_memory = trainable * 4

        # Adam optimizer: two FP32 state values per trainable parameter.
        optimizer_memory = trainable * 8

        total_memory = (
            base_memory
            + trainable_memory
            + gradient_memory
            + optimizer_memory
        )

        return PEFTResult(
            method=method.upper(),
            total_parameters=base_parameters,
            trainable_parameters=trainable,
            frozen_parameters=frozen,
            base_precision_bits=base_precision,
            trainable_precision_bits=32,
            base_memory_bytes=base_memory,
            trainable_memory_bytes=trainable_memory,
            gradient_memory_bytes=gradient_memory,
            optimizer_memory_bytes=optimizer_memory,
            total_memory_bytes=total_memory,
        )

    def compare(self):
        methods = ["full", "lora", "adapter", "qlora"]
        results = []

        for method in methods:
            try:
                results.append(self.estimate(method))
            except ValueError as error:
                print(f"Skipping {method.upper()}: {error}")

        return results


def format_bytes(value: int) -> str:
    units = ["B", "KB", "MB", "GB", "TB"]
    size = float(value)

    for unit in units:
        if size < 1024 or unit == "TB":
            return f"{size:.2f} {unit}"
        size /= 1024

    return f"{size:.2f} TB"


def display_results(results):
    if not results:
        print("No valid configurations available.")
        return

    headers = (
        "METHOD",
        "TRAINABLE",
        "FROZEN",
        "REDUCTION",
        "EST. MEMORY",
    )

    print("\n" + "=" * 95)
    print("PARAMETER-EFFICIENT FINE-TUNING COMPARISON")
    print("=" * 95)

    print(
        f"{headers[0]:<12}"
        f"{headers[1]:>15}"
        f"{headers[2]:>15}"
        f"{headers[3]:>14}"
        f"{headers[4]:>20}"
    )

    print("-" * 95)

    for result in results:
        print(
            f"{result.method:<12}"
            f"{result.trainable_parameters:>15,}"
            f"{result.frozen_parameters:>15,}"
            f"{result.reduction_percentage:>13.2f}%"
            f"{format_bytes(result.total_memory_bytes):>20}"
        )

    print("=" * 95)

    print("\nDETAILED MEMORY BREAKDOWN")

    for result in results:
        print(f"\n{result.method}")
        print(f"  Base weights:       {format_bytes(result.base_memory_bytes)}")
        print(f"  Trainable weights:  {format_bytes(result.trainable_memory_bytes)}")
        print(f"  Gradients:          {format_bytes(result.gradient_memory_bytes)}")
        print(f"  Adam states:        {format_bytes(result.optimizer_memory_bytes)}")
        print(f"  Total estimate:     {format_bytes(result.total_memory_bytes)}")


def main():
    parser = argparse.ArgumentParser(
        description="Compare parameter-efficient fine-tuning strategies."
    )

    parser.add_argument("--input-dim", type=int, default=4096)
    parser.add_argument("--output-dim", type=int, default=4096)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--adapter-dim", type=int, default=64)

    args = parser.parse_args()

    try:
        config = ModelConfig(
            input_dim=args.input_dim,
            output_dim=args.output_dim,
            rank=args.rank,
            adapter_dim=args.adapter_dim,
        )

        estimator = PEFTEstimator(config)
        results = estimator.compare()

        display_results(results)

        if not results:
            return 1

        return 0

    except (ValueError, OverflowError) as error:
        print(f"Configuration error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
