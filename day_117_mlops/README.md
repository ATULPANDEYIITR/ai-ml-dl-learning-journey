# Day 117: MLOps

## 1. Learning objective

Understand operational practices for model versioning, experiment tracking, reproducibility, model registries and controlled deployment.

## 2. Why this topic matters

MLOps applies software-engineering discipline to machine-learning lifecycles. Tracking binds parameters, metrics and artifacts to a run; a registry manages model versions and stages; deployment gates ensure only approved, traceable candidates reach production.

## 3. Detailed learning coverage

1. **Dataset and code version identifiers.** Understand the concept, identify the assumptions it makes and explain how its behavior can be measured.
2. **Experiment parameters and metric tracking.** Understand the concept, identify the assumptions it makes and explain how its behavior can be measured.
3. **Reproducible runs and artifact hashes.** Understand the concept, identify the assumptions it makes and explain how its behavior can be measured.
4. **Model registry versions and lifecycle stages.** Understand the concept, identify the assumptions it makes and explain how its behavior can be measured.
5. **Quality gates and deployment approvals.** Understand the concept, identify the assumptions it makes and explain how its behavior can be measured.
6. **Monitoring and rollback traceability.** Understand the concept, identify the assumptions it makes and explain how its behavior can be measured.

## 4. Core equation or operating principle

```text
Promotion gate = quality threshold ∧ reproducible artifact ∧ approved lineage
```

The equation is a compact representation of the central mechanism. The implementations below use small, inspectable examples so that intermediate values and update rules can be followed without a large dataset or expensive hardware.

## 5. Practical experiment

**Scenario:** Compare experiment runs using explicit model-quality, latency and lineage gates before promoting a registry version.

The examples are deterministic or use a fixed random seed where sampling is required. This helps make results reproducible and suitable for code review.

## 6. Files and implementations

| File | Purpose |
|---|---|
| `day_117_mlops.py` | Python 3 implementation with named helper functions, validation and explanatory comments. |
| `day_117_mlops.js` | Independent Node.js implementation using built-in language features. |
| `day_117_mlops.cpp` | Independent C++17 implementation using standard-library containers and explicit error handling. |
| `day_117_mlops.java` | Independent Java implementation with typed data structures and validation. |
| `day_117_mlops.sql` | PostgreSQL schema, topic-specific sample records, constraints, views or analytical queries. |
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
python day_117_mlops.py
```

JavaScript:
```bash
node day_117_mlops.js
```

C++17:
```bash
g++ -std=c++17 -O2 -Wall -Wextra -pedantic day_117_mlops.cpp -o day_lab
./day_lab
```

Java 17:
```bash
javac day_117_mlops.java
java Day117Lab
```

PostgreSQL:
```bash
psql -v ON_ERROR_STOP=1 -d YOUR_DATABASE -f day_117_mlops.sql
```

Replace `YOUR_DATABASE` with a development database that you control. The SQL creates a dedicated schema named `day_117_mlops`; it does not drop existing schemas or tables.

## 9. Suggested experiments

- Make one candidate fail the accuracy threshold and confirm it is not promoted.
- Change the dataset version and explain why the run must remain traceable.
- Add a model stage transition such as Candidate → Staging → Production.
- Record an artifact hash and explain how integrity checks are used.
- Design a rollback policy that identifies the previous approved version.

## 10. Interpretation and limitations

The program uses a local in-memory registry model. MLflow provides persistent tracking and registry APIs, while real deployments require identity, access controls, artifact storage and approval workflows.

The numerical results are pedagogical. They are not claims about benchmark performance or a production system. For meaningful experiments, record the dataset version, preprocessing, random seed, model configuration, hardware, metric definition, number of trials and uncertainty. Prevent data leakage, report negative results and compare with a credible baseline.

## 11. Completion checklist

- [ ] Explain the key terms and equation without relying on the code.
- [ ] Run all available language implementations.
- [ ] Change at least one parameter and explain the output change.
- [ ] Reproduce the SQL query results in PostgreSQL.
- [ ] Record one observation, one limitation and one possible research extension.

## 12. Learning outcome

After Day 117, you should be able to explain the central ideas behind MLOps, inspect a working example in five languages, evaluate its assumptions, and identify the next experiment needed to progress from a small learning exercise toward a framework-based or research-grade implementation.
