# Day 113: Reinforcement Learning

## 1. Learning objective

Understand the reinforcement-learning loop involving agents, environments, states, actions, rewards and policies, and implement a small tabular Q-learning agent.

## 2. Why this topic matters

An RL agent learns by taking actions in an environment and observing rewards and next states. A policy selects actions. Q-learning estimates long-term action values and uses exploration to discover useful behavior.

## 3. Detailed learning coverage

1. **Agent-environment interaction loop.** Understand the concept, identify the assumptions it makes and explain how its behavior can be measured.
2. **States, action spaces and transition dynamics.** Understand the concept, identify the assumptions it makes and explain how its behavior can be measured.
3. **Reward signals and delayed outcomes.** Understand the concept, identify the assumptions it makes and explain how its behavior can be measured.
4. **Policy and exploration versus exploitation.** Understand the concept, identify the assumptions it makes and explain how its behavior can be measured.
5. **Discounted cumulative return.** Understand the concept, identify the assumptions it makes and explain how its behavior can be measured.
6. **Q-learning temporal-difference update.** Understand the concept, identify the assumptions it makes and explain how its behavior can be measured.

## 4. Core equation or operating principle

```text
Q(s,a) ← Q(s,a) + α[r + γ maxa' Q(s',a') - Q(s,a)]
```

The equation is a compact representation of the central mechanism. The implementations below use small, inspectable examples so that intermediate values and update rules can be followed without a large dataset or expensive hardware.

## 5. Practical experiment

**Scenario:** Train an agent in a small line environment and inspect the action-value table and greedy route.

The examples are deterministic or use a fixed random seed where sampling is required. This helps make results reproducible and suitable for code review.

## 6. Files and implementations

| File | Purpose |
|---|---|
| `day_113_reinforcement_learning.py` | Python 3 implementation with named helper functions, validation and explanatory comments. |
| `day_113_reinforcement_learning.js` | Independent Node.js implementation using built-in language features. |
| `day_113_reinforcement_learning.cpp` | Independent C++17 implementation using standard-library containers and explicit error handling. |
| `day_113_reinforcement_learning.java` | Independent Java implementation with typed data structures and validation. |
| `day_113_reinforcement_learning.sql` | PostgreSQL schema, topic-specific sample records, constraints, views or analytical queries. |
| `README.md` | Theory, equations, execution steps, experiment guidance and limitations. |

## 7. Requirements

PostgreSQL 14+ for the SQL implementation. The other four versions use standard libraries only.

Python: Python 3.10 or newer.  
JavaScript: Node.js 18 or newer.  
C++: a compiler with C++17 support, such as GCC or Clang.  
Java: JDK 17 or newer.

The standalone program examples do not require PyTorch, FAISS, Chroma, Gymnasium, MLflow, FastAPI or Kubernetes. Those tools are listed in the roadmap because they are the natural next step for scaling the exercise into a framework-based implementation.

## 8. How to execute

Python:
```bash
python day_113_reinforcement_learning.py
```

JavaScript:
```bash
node day_113_reinforcement_learning.js
```

C++17:
```bash
g++ -std=c++17 -O2 -Wall -Wextra -pedantic day_113_reinforcement_learning.cpp -o day_lab
./day_lab
```

Java 17:
```bash
javac day_113_reinforcement_learning.java
java Day113Lab
```

PostgreSQL:
```bash
psql -v ON_ERROR_STOP=1 -d YOUR_DATABASE -f day_113_reinforcement_learning.sql
```

Replace `YOUR_DATABASE` with a development database that you control. The SQL creates a dedicated schema named `day_113_reinforcement_learning`; it does not drop existing schemas or tables.

## 9. Suggested experiments

- Change the reward for reaching the terminal state and observe the learned route.
- Increase or decrease epsilon to compare exploration behavior.
- Change gamma and explain how future reward is weighted.
- Run different random seeds and summarize the variation in learned values.
- Separate training return from evaluation return.

## 10. Interpretation and limitations

The line-world environment is deliberately small and tabular. Large or continuous environments usually need function approximation, carefully designed rewards and statistically sound evaluation.

The numerical results are pedagogical. They are not claims about benchmark performance or a production system. For meaningful experiments, record the dataset version, preprocessing, random seed, model configuration, hardware, metric definition, number of trials and uncertainty. Prevent data leakage, report negative results and compare with a credible baseline.

## 11. Completion checklist

- [ ] Explain the key terms and equation without relying on the code.
- [ ] Run all available language implementations.
- [ ] Change at least one parameter and explain the output change.
- [ ] Reproduce the SQL query results in PostgreSQL.
- [ ] Record one observation, one limitation and one possible research extension.

## 12. Learning outcome

After Day 113, you should be able to explain the central ideas behind Reinforcement Learning, inspect a working example in five languages, evaluate its assumptions, and identify the next experiment needed to progress from a small learning exercise toward a framework-based or research-grade implementation.
