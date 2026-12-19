#!/usr/bin/env python3
"""
Day 113: Reinforcement Learning
Understand the reinforcement-learning loop involving agents, environments, states, actions, rewards and policies, and implement a small tabular Q-learning agent.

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

DAY = 113
TOPIC = "Reinforcement Learning"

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
    random.seed(7)
    states, actions = 5, 2  # actions: 0=left, 1=right; state 4 is terminal
    q = [[0.0,0.0] for _ in range(states)]
    alpha, gamma, epsilon = 0.25, 0.95, 0.20
    def transition(state, action):
        next_state = max(0, state-1) if action == 0 else min(4, state+1)
        reward = 1.0 if next_state == 4 else -0.02
        return next_state, reward, next_state == 4
    for episode in range(80):
        state = 0
        for _ in range(12):
            action = random.randrange(2) if random.random() < epsilon else max(range(2), key=lambda a:q[state][a])
            next_state, reward, done = transition(state, action)
            target = reward if done else reward + gamma*max(q[next_state])
            q[state][action] += alpha*(target-q[state][action])
            state = next_state
            if done: break
        epsilon = max(0.03, epsilon*0.97)
    print("Learned Q table (left, right):")
    for state, values in enumerate(q): print(f"state={state}: {[round(v,3) for v in values]}")
    state, route = 0, [0]
    for _ in range(8):
        if state == 4: break
        action = max(range(2), key=lambda a:q[state][a])
        state, _, _ = transition(state, action)
        route.append(state)
    print("Greedy route:", " -> ".join(map(str,route)))
    print("Exploration is required to discover actions; evaluation should use a separate, fixed policy and multiple seeds.")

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
