# Day 118: Production AI

## 1. Learning objective

Understand how AI models are exposed through APIs and production serving systems, and how monitoring covers drift, latency, errors and scalability.

## 2. Why this topic matters

Production AI combines a model with a reliable service around it. Requests need validation, predictable responses, observability and capacity planning. Data drift can signal that live inputs differ from the training distribution; it does not alone prove model degradation.

## 3. Detailed learning coverage

1. **Model serving and API request lifecycle.** Understand the concept, identify the assumptions it makes and explain how its behavior can be measured.
2. **Input validation and response contracts.** Understand the concept, identify the assumptions it makes and explain how its behavior can be measured.
3. **Latency percentiles and throughput.** Understand the concept, identify the assumptions it makes and explain how its behavior can be measured.
4. **Prediction quality and data/concept drift.** Understand the concept, identify the assumptions it makes and explain how its behavior can be measured.
5. **Health checks, autoscaling and capacity.** Understand the concept, identify the assumptions it makes and explain how its behavior can be measured.
6. **Canary rollout, monitoring and rollback.** Understand the concept, identify the assumptions it makes and explain how its behavior can be measured.

## 4. Core equation or operating principle

```text
p95 latency = 95th percentile of request durations; drift = change in input distribution
```

The equation is a compact representation of the central mechanism. The implementations below use small, inspectable examples so that intermediate values and update rules can be followed without a large dataset or expensive hardware.

## 5. Practical experiment

**Scenario:** Serve deterministic sample requests and inspect latency, prediction errors and a drift signal.

The examples are deterministic or use a fixed random seed where sampling is required. This helps make results reproducible and suitable for code review.

## 6. Files and implementations

| File | Purpose |
|---|---|
| `day_118_production_ai.py` | Python 3 implementation with named helper functions, validation and explanatory comments. |
| `day_118_production_ai.js` | Independent Node.js implementation using built-in language features. |
| `day_118_production_ai.cpp` | Independent C++17 implementation using standard-library containers and explicit error handling. |
| `day_118_production_ai.java` | Independent Java implementation with typed data structures and validation. |
| `day_118_production_ai.sql` | PostgreSQL schema, topic-specific sample records, constraints, views or analytical queries. |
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
python day_118_production_ai.py
```

JavaScript:
```bash
node day_118_production_ai.js
```

C++17:
```bash
g++ -std=c++17 -O2 -Wall -Wextra -pedantic day_118_production_ai.cpp -o day_lab
./day_lab
```

Java 17:
```bash
javac day_118_production_ai.java
java Day118Lab
```

PostgreSQL:
```bash
psql -v ON_ERROR_STOP=1 -d YOUR_DATABASE -f day_118_production_ai.sql
```

Replace `YOUR_DATABASE` with a development database that you control. The SQL creates a dedicated schema named `day_118_production_ai`; it does not drop existing schemas or tables.

## 9. Suggested experiments

- Increase one request latency and recalculate p95.
- Increase the drift score and determine which alert threshold is crossed.
- Simulate an invalid request and define a safe API error response.
- Add a canary release and compare its metrics with the stable model.
- Discuss why prediction drift needs labelled outcome monitoring.

## 10. Interpretation and limitations

The demo simulates requests and serving telemetry. It does not start an HTTP server, deploy a container or connect to Kubernetes.

The numerical results are pedagogical. They are not claims about benchmark performance or a production system. For meaningful experiments, record the dataset version, preprocessing, random seed, model configuration, hardware, metric definition, number of trials and uncertainty. Prevent data leakage, report negative results and compare with a credible baseline.

## 11. Completion checklist

- [ ] Explain the key terms and equation without relying on the code.
- [ ] Run all available language implementations.
- [ ] Change at least one parameter and explain the output change.
- [ ] Reproduce the SQL query results in PostgreSQL.
- [ ] Record one observation, one limitation and one possible research extension.

## 12. Learning outcome

After Day 118, you should be able to explain the central ideas behind Production AI, inspect a working example in five languages, evaluate its assumptions, and identify the next experiment needed to progress from a small learning exercise toward a framework-based or research-grade implementation.
