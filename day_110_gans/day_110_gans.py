#!/usr/bin/env python3
"""
Day 110: GANs
Understand generative adversarial networks through the generator-discriminator game, adversarial objectives, training alternation and mode-collapse diagnostics.

This standalone learning lab implements the core idea with deterministic sample data.
It uses only the Python standard library. It is an educational reference, not a replacement
for PyTorch, FAISS, Gymnasium, MLflow or a production inference platform.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import random
import statistics
import sys
from typing import Iterable, Sequence

DAY = 110
TOPIC = "GANs"

def sigmoid(value: float) -> float:
    """Numerically stable logistic function."""
    if value >= 0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)

def normalize(vector: Sequence[float]) -> list[float]:
    """Return an L2-normalized copy; a zero vector remains zero."""
    magnitude = math.sqrt(sum(x*x for x in vector))
    return [x/magnitude for x in vector] if magnitude else [0.0 for _ in vector]

def cosine(first: Sequence[float], second: Sequence[float]) -> float:
    """Cosine similarity with dimension and zero-vector checks."""
    if len(first) != len(second):
        raise ValueError("Vectors must have equal dimensions.")
    denominator = math.sqrt(sum(x*x for x in first) * sum(y*y for y in second))
    return sum(x*y for x,y in zip(first,second))/denominator if denominator else 0.0

def softmax(logits: Sequence[float]) -> list[float]:
    """Stable softmax using a max-logit shift."""
    if not logits:
        raise ValueError("Softmax requires at least one logit.")
    maximum = max(logits)
    exponents = [math.exp(x-maximum) for x in logits]
    total = sum(exponents)
    return [x/total for x in exponents]

def run_demo() -> None:
    """Execute the day-specific algorithmic example."""
    real_samples = [0.8, 1.0, 1.2]
    noise = [-0.7, 0.2, 0.9]
    generator_scale, discriminator_weight, discriminator_bias = 0.25, 0.40, 0.0
    lr_d, lr_g = 0.08, 0.04
    for step in range(1, 7):
        fake = [generator_scale * z for z in noise]
        d_real = [sigmoid(discriminator_weight*x + discriminator_bias) for x in real_samples]
        d_fake = [sigmoid(discriminator_weight*x + discriminator_bias) for x in fake]
        grad_w = sum((p-1)*x for p,x in zip(d_real, real_samples)) / len(real_samples) + sum(p*x for p,x in zip(d_fake, fake)) / len(fake)
        grad_b = sum(p-1 for p in d_real)/len(d_real) + sum(d_fake)/len(d_fake)
        discriminator_weight -= lr_d * grad_w
        discriminator_bias -= lr_d * grad_b
        # Non-saturating generator objective: maximize log D(G(z)).
        fake = [generator_scale*z for z in noise]
        d_fake = [sigmoid(discriminator_weight*x + discriminator_bias) for x in fake]
        grad_g = sum((p-1)*discriminator_weight*z for p,z in zip(d_fake, noise))/len(noise)
        generator_scale -= lr_g * grad_g
        d_loss = -sum(math.log(max(p,1e-9)) for p in d_real)/len(d_real) - sum(math.log(max(1-p,1e-9)) for p in d_fake)/len(d_fake)
        g_loss = -sum(math.log(max(p,1e-9)) for p in d_fake)/len(d_fake)
        print(f"step={step} D_loss={d_loss:.4f} G_loss={g_loss:.4f} G_scale={generator_scale:.4f} D(w,b)=({discriminator_weight:.3f},{discriminator_bias:.3f})")
    print("Monitor diversity as well as loss: a generator that emits one repeated sample can suffer mode collapse.")

def main() -> int:
    parser = argparse.ArgumentParser(description=f"Day {DAY}: {TOPIC}")
    parser.add_argument("--json", action="store_true", help="Emit a small machine-readable run summary.")
    args = parser.parse_args()
    try:
        print(f"AI / ML / DL LEARNING LAB | DAY {DAY}: {TOPIC}")
        print("=" * 78)
        run_demo()
        if args.json:
            print(json.dumps({"day": DAY, "topic": TOPIC, "status": "completed", "note": "Sample demonstration completed."}, indent=2))
        return 0
    except (ValueError, TypeError, ArithmeticError) as error:
        print(f"Input or calculation error: {error}", file=sys.stderr)
        return 2

if __name__ == "__main__":
    raise SystemExit(main())
