#!/usr/bin/env python3
"""
LLM Fine-Tuning Readiness Analyzer
Supports full fine-tuning, instruction tuning, and supervised fine-tuning (SFT).

Input: UTF-8 TSV file with columns:
instruction    input    output

Python 3.9+, standard library only.
"""

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path
from collections import Counter


MODES = {"full", "instruction", "sft"}


def validate_record(record, line_number):
    errors = []

    instruction = record.get("instruction", "").strip()
    input_text = record.get("input", "").strip()
    output = record.get("output", "").strip()

    if not instruction:
        errors.append("missing instruction")

    if not output:
        errors.append("missing output")

    if len(instruction) > 100_000:
        errors.append("instruction exceeds 100000 characters")

    if len(input_text) > 100_000:
        errors.append("input exceeds 100000 characters")

    if len(output) > 100_000:
        errors.append("output exceeds 100000 characters")

    return errors


def estimate_tokens(text):
    """Conservative approximate token count."""
    return max(1, math.ceil(len(text.encode("utf-8")) / 4))


def record_hash(record):
    canonical = json.dumps(
        record,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":")
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def analyze_dataset(path, mode, parameters, epochs,
                    batch_size, validation_percent, sequence_length):

    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")

    if path.stat().st_size > 500 * 1024 * 1024:
        raise ValueError("Dataset exceeds the 500 MB safety limit.")

    valid_records = []
    rejected = []
    seen = set()
    duplicates = 0
    token_counts = Counter()

    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, delimiter="\t")

        required = {"instruction", "input", "output"}

        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(
                "TSV header must contain instruction, input, output."
            )

        for line_number, record in enumerate(reader, start=2):
            if None in record:
                rejected.append({
                    "line": line_number,
                    "errors": ["unexpected extra TSV columns"]
                })
                continue

            record = {
                key: (value or "").strip()
                for key, value in record.items()
                if key in required
            }

            errors = validate_record(record, line_number)

            if errors:
                rejected.append({
                    "line": line_number,
                    "errors": errors
                })
                continue

            fingerprint = record_hash(record)

            if fingerprint in seen:
                duplicates += 1
                continue

            seen.add(fingerprint)

            prompt = record["instruction"]

            if record["input"]:
                prompt += "\n" + record["input"]

            if mode == "instruction":
                text = prompt
            else:
                text = prompt + "\n" + record["output"]

            tokens = estimate_tokens(text)

            if tokens > sequence_length:
                rejected.append({
                    "line": line_number,
                    "errors": [
                        f"estimated sequence length {tokens} exceeds "
                        f"limit {sequence_length}"
                    ]
                })
                continue

            valid_records.append({
                "tokens": tokens,
                "instruction_tokens": estimate_tokens(
                    record["instruction"]
                ),
                "output_tokens": estimate_tokens(record["output"])
            })

            token_counts["total"] += tokens
            token_counts["instruction"] += estimate_tokens(
                record["instruction"]
            )
            token_counts["output"] += estimate_tokens(record["output"])

    total = len(valid_records)

    if total < 2:
        raise ValueError(
            "At least two unique valid records are required."
        )

    validation_count = max(
        1,
        round(total * validation_percent / 100)
    )

    if validation_count >= total:
        raise ValueError("Validation split leaves no training records.")

    training_count = total - validation_count

    steps_per_epoch = math.ceil(training_count / batch_size)
    total_steps = steps_per_epoch * epochs

    # Adam-style memory estimate:
    # FP32 weights + FP32 gradients + two FP32 optimizer states.
    parameter_bytes = parameters * 4
    estimated_training_memory = parameters * 16

    report = {
        "project": "LLM Fine-Tuning Readiness Analyzer",
        "mode": mode,
        "dataset": str(path),
        "results": {
            "unique_valid_records": total,
            "training_records": training_count,
            "validation_records": validation_count,
            "rejected_records": len(rejected),
            "duplicate_records": duplicates,
            "rejection_details": rejected
        },
        "tokens": {
            "estimated_total_tokens": token_counts["total"],
            "estimated_instruction_tokens": token_counts["instruction"],
            "estimated_output_tokens": token_counts["output"],
            "average_tokens_per_record": round(
                token_counts["total"] / total, 2
            )
        },
        "training": {
            "epochs": epochs,
            "batch_size": batch_size,
            "sequence_length": sequence_length,
            "steps_per_epoch": steps_per_epoch,
            "total_optimizer_steps": total_steps,
            "parameters": parameters,
            "parameter_storage_gb": round(
                parameter_bytes / 1e9, 3
            ),
            "estimated_training_memory_gb": round(
                estimated_training_memory / 1e9, 3
            ),
            "memory_note": (
                "Approximation for FP32 Adam states, gradients and weights. "
                "Excludes activations, temporary buffers and framework "
                "overhead. Actual requirements depend on implementation."
            )
        },
        "recommendations": [
            "Use instruction tuning for instruction-following behavior.",
            "Use SFT for labeled input-output demonstrations.",
            "Full fine-tuning updates all model parameters.",
            "Consider LoRA or QLoRA when full fine-tuning exceeds GPU memory.",
            "Check training and validation loss for overfitting.",
            "Keep validation data separate from training data."
        ]
    }

    return report


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("Value must be positive.")
    return number


def main():
    parser = argparse.ArgumentParser(
        description="Analyze an LLM fine-tuning dataset and training plan."
    )

    parser.add_argument("dataset", type=Path)
    parser.add_argument(
        "--mode", choices=sorted(MODES), default="sft"
    )
    parser.add_argument(
        "--parameters",
        type=positive_int,
        default=7_000_000_000
    )
    parser.add_argument("--epochs", type=positive_int, default=3)
    parser.add_argument("--batch-size", type=positive_int, default=4)
    parser.add_argument(
        "--sequence-length", type=positive_int, default=2048
    )
    parser.add_argument(
        "--validation-percent", type=float, default=20.0
    )
    parser.add_argument("--report", type=Path)

    args = parser.parse_args()

    if not 1 <= args.validation_percent <= 49:
        parser.error("--validation-percent must be between 1 and 49.")

    try:
        report = analyze_dataset(
            args.dataset,
            args.mode,
            args.parameters,
            args.epochs,
            args.batch_size,
            args.validation_percent,
            args.sequence_length
        )

        output = json.dumps(
            report,
            indent=2,
            ensure_ascii=False
        )

        if args.report:
            args.report.write_text(
                output + "\n",
                encoding="utf-8"
            )

        print(output)

    except (OSError, UnicodeError, ValueError, csv.Error) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
