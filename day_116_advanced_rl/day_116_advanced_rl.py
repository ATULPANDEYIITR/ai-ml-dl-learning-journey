#!/usr/bin/env python3
"""
Day 116: Advanced RL
Understand policy-gradient reinforcement learning, Actor-Critic methods, Proximal Policy Optimization and the exploration-exploitation balance.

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

DAY = 116
TOPIC = "Advanced RL"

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
    logits = [0.0,0.0]
    critic_value, actor_lr, critic_lr, clip_epsilon = 0.35, 0.15, 0.10, 0.20
    rollout = [(0,1.0),(1,0.2),(0,0.9),(0,1.0)]
    for step,(action,reward) in enumerate(rollout,1):
        old_probs = softmax(logits)
        old_probability = old_probs[action]
        advantage = reward-critic_value
        # Score-function gradient of log pi(a|s) for categorical logits.
        for index in range(2):
            gradient = (1.0 if index == action else 0.0)-old_probs[index]
            logits[index] += actor_lr*advantage*gradient
        critic_value += critic_lr*advantage
        new_probability = softmax(logits)[action]
        ratio = new_probability/max(old_probability,1e-12)
        clipped_ratio = min(1+clip_epsilon,max(1-clip_epsilon,ratio))
        clipped_objective = min(ratio*advantage,clipped_ratio*advantage)
        print(f"step={step} reward={reward:.2f} advantage={advantage:.3f} ratio={ratio:.3f} clipped_objective={clipped_objective:.4f} policy={ [round(p,3) for p in softmax(logits)] }")
    print("The critic estimates value; PPO clipping limits incentives for overly large policy updates.")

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
