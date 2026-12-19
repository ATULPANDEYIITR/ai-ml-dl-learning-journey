#!/usr/bin/env python3
"""
Day 114: RL Fundamentals
Understand Markov decision processes, transition probabilities, rewards, value functions, policies and Bellman equations.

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

DAY = 114
TOPIC = "RL Fundamentals"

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
    gamma = 0.90
    terminal = 2
    # state -> action -> list of (probability, next_state, immediate_reward)
    mdp = {
      0: {"safe":[(1.0,1,0.20)], "fast":[(1.0,2,1.00)]},
      1: {"advance":[(1.0,2,0.80)], "wait":[(1.0,1,0.10)]},
      2: {}
    }
    values = {0:0.0,1:0.0,2:0.0}
    for iteration in range(1,51):
        updated = values.copy()
        for state, choices in mdp.items():
            if state == terminal: continue
            updated[state] = max(sum(p*(reward + gamma*values[next_state]) for p,next_state,reward in outcomes) for outcomes in choices.values())
        delta = max(abs(updated[s]-values[s]) for s in values)
        values = updated
        if delta < 1e-10: break
    print(f"Value iteration converged after {iteration} sweeps (delta={delta:.2e})")
    for state, value in values.items(): print(f"V*(state {state}) = {value:.5f}")
    for state, choices in mdp.items():
        if choices:
            action_values = {a:sum(p*(r+gamma*values[ns]) for p,ns,r in outcomes) for a,outcomes in choices.items()}
            print(f"state {state} action values={{{', '.join(f'{a}: {v:.4f}' for a,v in action_values.items())}}}; best={max(action_values,key=action_values.get)}")
    print("The Bellman backup takes an expectation over transition probabilities; this toy model has deterministic transitions.")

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
