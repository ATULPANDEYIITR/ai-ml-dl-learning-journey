#!/usr/bin/env python3
"""
LLM Pretraining Compute Estimator

Estimates:
- Dataset training tokens
- Next-token prediction targets
- Training sequences
- Optimization steps
- Approximate training FLOPs
- GPU compute time
- Total GPU-hours
- Dataset processing requirements

Compatible with Python 3.10+.
"""

import argparse
import math
import sys
from dataclasses import dataclass


@dataclass(frozen=True)
class TrainingConfig:
    dataset_tokens: int
    model_parameters: int
    sequence_length: int
    batch_sequences: int
    epochs: int
    peak_gpu_tflops: float
    utilization: float
    gpu_count: int


@dataclass
class TrainingEstimate:
    training_tokens: int
    sequences_per_epoch: int
    total_sequences: int
    next_token_targets: int
    optimization_steps: int
    estimated_flops: float
    wall_clock_seconds: float
    wall_clock_hours: float
    total_gpu_hours: float


def validate_config(config: TrainingConfig) -> None:
    positive_integers = {
        "dataset_tokens": config.dataset_tokens,
        "model_parameters": config.model_parameters,
        "sequence_length": config.sequence_length,
        "batch_sequences": config.batch_sequences,
        "epochs": config.epochs,
        "gpu_count": config.gpu_count,
    }

    for name, value in positive_integers.items():
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{name} must be an integer.")
        if value <= 0:
            raise ValueError(f"{name} must be positive.")

    if not math.isfinite(config.peak_gpu_tflops):
        raise ValueError("GPU TFLOPS must be finite.")

    if config.peak_gpu_tflops <= 0:
        raise ValueError("GPU TFLOPS must be positive.")

    if not math.isfinite(config.utilization):
        raise ValueError("GPU utilization must be finite.")

    if not 0 < config.utilization <= 1:
        raise ValueError("GPU utilization must be between 0 and 1.")

    if config.dataset_tokens < config.sequence_length:
        raise ValueError(
            "Dataset must contain at least one complete sequence."
        )


def estimate_pretraining(config: TrainingConfig) -> TrainingEstimate:
    validate_config(config)

    sequences_per_epoch = (
        config.dataset_tokens + config.sequence_length - 1
    ) // config.sequence_length

    total_sequences = sequences_per_epoch * config.epochs

    # Each independent sequence loses one position as a next-token target.
    next_token_targets = (
        config.dataset_tokens
        - sequences_per_epoch
    ) * config.epochs

    training_tokens = config.dataset_tokens * config.epochs

    optimization_steps = (
        total_sequences + config.batch_sequences - 1
    ) // config.batch_sequences

    # Approximate dense-transformer training cost:
    # Forward + backward passes ≈ 6 * parameters * training tokens.
    estimated_flops = (
        6.0 * config.model_parameters * training_tokens
    )

    effective_cluster_flops = (
        config.peak_gpu_tflops
        * 1e12
        * config.utilization
        * config.gpu_count
    )

    wall_clock_seconds = (
        estimated_flops / effective_cluster_flops
    )

    wall_clock_hours = wall_clock_seconds / 3600

    total_gpu_hours = wall_clock_hours * config.gpu_count

    return TrainingEstimate(
        training_tokens=training_tokens,
        sequences_per_epoch=sequences_per_epoch,
        total_sequences=total_sequences,
        next_token_targets=next_token_targets,
        optimization_steps=optimization_steps,
        estimated_flops=estimated_flops,
        wall_clock_seconds=wall_clock_seconds,
        wall_clock_hours=wall_clock_hours,
        total_gpu_hours=total_gpu_hours,
    )


def format_number(value: float) -> str:
    return f"{value:,.4f}"


def display_report(
    config: TrainingConfig,
    estimate: TrainingEstimate
) -> None:
    print("\n" + "=" * 65)
    print("             LLM PRETRAINING COMPUTE REPORT")
    print("=" * 65)

    print("\nMODEL CONFIGURATION")
    print(f"Model parameters       : {config.model_parameters:,}")
    print(f"Dataset tokens         : {config.dataset_tokens:,}")
    print(f"Sequence length        : {config.sequence_length:,}")
    print(f"Sequences per batch    : {config.batch_sequences:,}")
    print(f"Training epochs        : {config.epochs}")
    print(f"GPU count              : {config.gpu_count}")
    print(f"Peak GPU TFLOPS        : {config.peak_gpu_tflops:,.2f}")
    print(f"GPU utilization        : {config.utilization * 100:.2f}%")

    print("\nDATASET AND TRAINING")
    print(f"Total training tokens  : {estimate.training_tokens:,}")
    print(f"Sequences per epoch    : {estimate.sequences_per_epoch:,}")
    print(f"Total sequences        : {estimate.total_sequences:,}")
    print(f"Next-token targets     : {estimate.next_token_targets:,}")
    print(f"Optimization steps     : {estimate.optimization_steps:,}")

    print("\nCOMPUTE REQUIREMENTS")
    print(f"Estimated FLOPs        : {estimate.estimated_flops:.4e}")
    print(f"Wall-clock seconds     : {format_number(estimate.wall_clock_seconds)}")
    print(f"Wall-clock hours       : {format_number(estimate.wall_clock_hours)}")
    print(f"Total GPU-hours        : {format_number(estimate.total_gpu_hours)}")

    print("\nASSUMPTIONS")
    print("- Dense-transformer approximation: 6 * parameters * tokens.")
    print("- GPU utilization represents effective hardware utilization.")
    print("- Sequences are independently padded or truncated.")
    print("- Communication, checkpointing and data-loading overhead")
    print("  are not included.")
    print("=" * 65)


def parse_arguments() -> TrainingConfig:
    parser = argparse.ArgumentParser(
        description="Estimate LLM pretraining compute requirements."
    )

    parser.add_argument(
        "--dataset-tokens",
        type=int,
        default=1_000_000_000,
    )
    parser.add_argument(
        "--parameters",
        type=int,
        default=7_000_000_000,
    )
    parser.add_argument(
        "--sequence-length",
        type=int,
        default=2048,
    )
    parser.add_argument(
        "--batch-sequences",
        type=int,
        default=512,
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--gpu-tflops",
        type=float,
        default=312.0,
    )
    parser.add_argument(
        "--utilization",
        type=float,
        default=0.45,
    )
    parser.add_argument(
        "--gpus",
        type=int,
        default=8,
    )

    args = parser.parse_args()

    return TrainingConfig(
        dataset_tokens=args.dataset_tokens,
        model_parameters=args.parameters,
        sequence_length=args.sequence_length,
        batch_sequences=args.batch_sequences,
        epochs=args.epochs,
        peak_gpu_tflops=args.gpu_tflops,
        utilization=args.utilization,
        gpu_count=args.gpus,
    )


def main() -> int:
    try:
        config = parse_arguments()
        estimate = estimate_pretraining(config)
        display_report(config, estimate)
        return 0

    except (ValueError, OverflowError) as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1

    except KeyboardInterrupt:
        print("\nExecution interrupted.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
