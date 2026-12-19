#!/usr/bin/env python3
"""
Day 115: Deep Reinforcement Learning
Understand deep reinforcement learning with Q-learning, Deep Q-Networks, replay buffers and target networks.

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

DAY = 115
TOPIC = "Deep Reinforcement Learning"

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
    # Linear Q approximation keeps the target-network and replay mechanics visible.
    def q_value(weights, state, action): return weights[action][0] + weights[action][1]*state
    transitions = [(0,1,0.0,1,False),(1,1,0.0,2,False),(2,1,1.0,3,True),(2,0,-0.1,1,False),(1,0,-0.1,0,False)]
    online = [[0.05,0.01],[0.02,0.03]]
    target = [row[:] for row in online]
    replay = []
    gamma, learning_rate = 0.95, 0.03
    for item in transitions: replay.append(item)
    for update in range(1,31):
        state, action, reward, next_state, done = replay[(update-1) % len(replay)]
        target_value = reward if done else reward + gamma*max(q_value(target,next_state,a) for a in range(2))
        prediction = q_value(online,state,action)
        td_error = target_value-prediction
        online[action][0] += learning_rate*td_error
        online[action][1] += learning_rate*td_error*state
        if update % 5 == 0: target = [row[:] for row in online]
        if update % 10 == 0: print(f"update={update} TD_error={td_error:.4f} online={online} target_synced={update%5==0}")
    print("Replay buffer transitions:", len(replay), "| final Q(s=2):", [round(q_value(online,2,a),4) for a in range(2)])
    print("A full DQN replaces this linear approximator with a neural network and uses minibatch gradient descent.")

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
