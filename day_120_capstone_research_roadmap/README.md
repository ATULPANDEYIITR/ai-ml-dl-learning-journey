# Day 120: Capstone + Research Roadmap

## 1. Learning objective

Build an end-to-end AI system covering data preparation, training, evaluation, deployment, monitoring and a structured research specialization roadmap.

## 2. Why this topic matters

The capstone joins the earlier topics into a disciplined model lifecycle. A credible research path starts with a precise question and baseline, uses data splits that prevent leakage, records experiments, evaluates honestly and documents limitations before deployment.

## 3. Detailed learning coverage

1. **Define problem, target and evaluation protocol.** Understand the concept, identify the assumptions it makes and explain how its behavior can be measured.
2. **Prepare and split a reproducible dataset.** Understand the concept, identify the assumptions it makes and explain how its behavior can be measured.
3. **Train a baseline and track parameters.** Understand the concept, identify the assumptions it makes and explain how its behavior can be measured.
4. **Evaluate on held-out data and inspect errors.** Understand the concept, identify the assumptions it makes and explain how its behavior can be measured.
5. **Package and register the model artifact.** Understand the concept, identify the assumptions it makes and explain how its behavior can be measured.
6. **Deploy behind an API and monitor drift.** Understand the concept, identify the assumptions it makes and explain how its behavior can be measured.
7. **Read papers, reproduce benchmarks and select a research direction.** Understand the concept, identify the assumptions it makes and explain how its behavior can be measured.

## 4. Core equation or operating principle

```text
Research cycle = question → baseline → controlled experiment → evaluation → reproduction → communication
```

The equation is a compact representation of the central mechanism. The implementations below use small, inspectable examples so that intermediate values and update rules can be followed without a large dataset or expensive hardware.

## 5. Practical experiment

**Scenario:** Build a reproducible miniature AI lifecycle, from synthetic data to a tested model decision and a written research plan.

The examples are deterministic or use a fixed random seed where sampling is required. This helps make results reproducible and suitable for code review.

## 6. Files and implementations

| File | Purpose |
|---|---|
| `day_120_capstone_research_roadmap.py` | Python 3 implementation with named helper functions, validation and explanatory comments. |
| `day_120_capstone_research_roadmap.js` | Independent Node.js implementation using built-in language features. |
| `day_120_capstone_research_roadmap.cpp` | Independent C++17 implementation using standard-library containers and explicit error handling. |
| `day_120_capstone_research_roadmap.java` | Independent Java implementation with typed data structures and validation. |
| `day_120_capstone_research_roadmap.sql` | PostgreSQL schema, topic-specific sample records, constraints, views or analytical queries. |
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
python day_120_capstone_research_roadmap.py
```

JavaScript:
```bash
node day_120_capstone_research_roadmap.js
```

C++17:
```bash
g++ -std=c++17 -O2 -Wall -Wextra -pedantic day_120_capstone_research_roadmap.cpp -o day_lab
./day_lab
```

Java 17:
```bash
javac day_120_capstone_research_roadmap.java
java Day120Lab
```

PostgreSQL:
```bash
psql -v ON_ERROR_STOP=1 -d YOUR_DATABASE -f day_120_capstone_research_roadmap.sql
```

Replace `YOUR_DATABASE` with a development database that you control. The SQL creates a dedicated schema named `day_120_capstone_research_roadmap`; it does not drop existing schemas or tables.

## 9. Suggested experiments

- Change the training/validation/test split and explain why test data must remain untouched during model selection.
- Compare the trained model with a constant-mean baseline.
- Change the learning rate and plot convergence.
- Add an artifact checksum and record dataset/code versions.
- Write a research question, primary baseline, metric, reproducibility protocol and limitations.

## 10. Interpretation and limitations

The capstone uses a small synthetic regression dataset and a linear model so every stage is inspectable. It is an end-to-end learning skeleton, not a publishable benchmark or production deployment.

The numerical results are pedagogical. They are not claims about benchmark performance or a production system. For meaningful experiments, record the dataset version, preprocessing, random seed, model configuration, hardware, metric definition, number of trials and uncertainty. Prevent data leakage, report negative results and compare with a credible baseline.

## 11. Completion checklist

- [ ] Explain the key terms and equation without relying on the code.
- [ ] Run all available language implementations.
- [ ] Change at least one parameter and explain the output change.
- [ ] Reproduce the SQL query results in PostgreSQL.
- [ ] Record one observation, one limitation and one possible research extension.

## 12. Learning outcome

After Day 120, you should be able to explain the central ideas behind Capstone + Research Roadmap, inspect a working example in five languages, evaluate its assumptions, and identify the next experiment needed to progress from a small learning exercise toward a framework-based or research-grade implementation.
