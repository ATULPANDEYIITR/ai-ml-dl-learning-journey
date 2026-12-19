# Day 114: RL Fundamentals

## 1. Learning objective

Understand Markov decision processes, transition probabilities, rewards, value functions, policies and Bellman equations.

## 2. Why this topic matters

An MDP models sequential decisions where the next state depends on the current state and action. Bellman equations express a value as immediate reward plus discounted future value. Value iteration repeatedly applies the Bellman optimality backup.

## 3. Detailed learning coverage

1. **MDP tuple: states, actions, transitions, rewards and discount.** Understand the concept, identify the assumptions it makes and explain how its behavior can be measured.
2. **Markov property and episodic versus continuing tasks.** Understand the concept, identify the assumptions it makes and explain how its behavior can be measured.
3. **State-value and action-value functions.** Understand the concept, identify the assumptions it makes and explain how its behavior can be measured.
4. **Bellman expectation and optimality equations.** Understand the concept, identify the assumptions it makes and explain how its behavior can be measured.
5. **Policy evaluation and value iteration.** Understand the concept, identify the assumptions it makes and explain how its behavior can be measured.
6. **Discount factor and convergence.** Understand the concept, identify the assumptions it makes and explain how its behavior can be measured.

## 4. Core equation or operating principle

```text
V*(s) = maxa Σs' P(s'|s,a)[R(s,a,s') + γV*(s')]
```

The equation is a compact representation of the central mechanism. The implementations below use small, inspectable examples so that intermediate values and update rules can be followed without a large dataset or expensive hardware.

## 5. Practical experiment

**Scenario:** Run Bellman optimality backups until the value estimates converge for a small decision process.

The examples are deterministic or use a fixed random seed where sampling is required. This helps make results reproducible and suitable for code review.

## 6. Files and implementations

| File | Purpose |
|---|---|
| `day_114_rl_fundamentals.py` | Python 3 implementation with named helper functions, validation and explanatory comments. |
| `day_114_rl_fundamentals.js` | Independent Node.js implementation using built-in language features. |
| `day_114_rl_fundamentals.cpp` | Independent C++17 implementation using standard-library containers and explicit error handling. |
| `day_114_rl_fundamentals.java` | Independent Java implementation with typed data structures and validation. |
| `day_114_rl_fundamentals.sql` | PostgreSQL schema, topic-specific sample records, constraints, views or analytical queries. |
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
python day_114_rl_fundamentals.py
```

JavaScript:
```bash
node day_114_rl_fundamentals.js
```

C++17:
```bash
g++ -std=c++17 -O2 -Wall -Wextra -pedantic day_114_rl_fundamentals.cpp -o day_lab
./day_lab
```

Java 17:
```bash
javac day_114_rl_fundamentals.java
java Day114Lab
```

PostgreSQL:
```bash
psql -v ON_ERROR_STOP=1 -d YOUR_DATABASE -f day_114_rl_fundamentals.sql
```

Replace `YOUR_DATABASE` with a development database that you control. The SQL creates a dedicated schema named `day_114_rl_fundamentals`; it does not drop existing schemas or tables.

## 9. Suggested experiments

- Change gamma and inspect how future rewards influence state values.
- Add a stochastic transition with two possible next states and probabilities summing to one.
- Compare two policies using policy evaluation.
- Set a terminal state's value to zero and explain the boundary condition.
- Stop value iteration using a chosen convergence tolerance.

## 10. Interpretation and limitations

The example uses a tiny deterministic transition model to make the Bellman backup auditable. Probabilistic MDPs use an expectation across possible next states.

The numerical results are pedagogical. They are not claims about benchmark performance or a production system. For meaningful experiments, record the dataset version, preprocessing, random seed, model configuration, hardware, metric definition, number of trials and uncertainty. Prevent data leakage, report negative results and compare with a credible baseline.

## 11. Completion checklist

- [ ] Explain the key terms and equation without relying on the code.
- [ ] Run all available language implementations.
- [ ] Change at least one parameter and explain the output change.
- [ ] Reproduce the SQL query results in PostgreSQL.
- [ ] Record one observation, one limitation and one possible research extension.

## 12. Learning outcome

After Day 114, you should be able to explain the central ideas behind RL Fundamentals, inspect a working example in five languages, evaluate its assumptions, and identify the next experiment needed to progress from a small learning exercise toward a framework-based or research-grade implementation.
