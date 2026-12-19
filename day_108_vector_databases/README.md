# Day 108: Vector Databases

## 1. Learning objective

Understand vector databases as storage and retrieval systems for dense embeddings, including similarity measures, approximate-nearest-neighbour indexes and metadata filters.

## 2. Why this topic matters

A vector database stores numeric representations alongside identifiers and metadata. Search ranks candidates by vector distance, then applies metadata and access constraints. FAISS is an indexing library; Chroma is a database-oriented vector store; pgvector adds vector operations to PostgreSQL.

## 3. Detailed learning coverage

1. **Embedding representation and vector dimensions.** Understand the concept, identify the assumptions it makes and explain how its behavior can be measured.
2. **Cosine similarity, dot product and Euclidean distance.** Understand the concept, identify the assumptions it makes and explain how its behavior can be measured.
3. **Exact nearest-neighbour retrieval versus approximate search.** Understand the concept, identify the assumptions it makes and explain how its behavior can be measured.
4. **Metadata filtering and tenant boundaries.** Understand the concept, identify the assumptions it makes and explain how its behavior can be measured.
5. **Index trade-offs: recall, latency, memory and build time.** Understand the concept, identify the assumptions it makes and explain how its behavior can be measured.
6. **Vector database lifecycle: insert, update, delete and query.** Understand the concept, identify the assumptions it makes and explain how its behavior can be measured.

## 4. Core equation or operating principle

```text
cosine(q, x) = (q · x) / (||q|| ||x||)
```

The equation is a compact representation of the central mechanism. The implementations below use small, inspectable examples so that intermediate values and update rules can be followed without a large dataset or expensive hardware.

## 5. Practical experiment

**Scenario:** Rank short example documents by embedding similarity and apply a metadata filter before returning the top results.

The examples are deterministic or use a fixed random seed where sampling is required. This helps make results reproducible and suitable for code review.

## 6. Files and implementations

| File | Purpose |
|---|---|
| `day_108_vector_databases.py` | Python 3 implementation with named helper functions, validation and explanatory comments. |
| `day_108_vector_databases.js` | Independent Node.js implementation using built-in language features. |
| `day_108_vector_databases.cpp` | Independent C++17 implementation using standard-library containers and explicit error handling. |
| `day_108_vector_databases.java` | Independent Java implementation with typed data structures and validation. |
| `day_108_vector_databases.sql` | PostgreSQL schema, topic-specific sample records, constraints, views or analytical queries. |
| `README.md` | Theory, equations, execution steps, experiment guidance and limitations. |

## 7. Requirements

PostgreSQL with pgvector extension for the SQL vector query; install the extension before execution.

Python: Python 3.10 or newer.  
JavaScript: Node.js 18 or newer.  
C++: a compiler with C++17 support, such as GCC or Clang.  
Java: JDK 17 or newer.

The standalone program examples do not require PyTorch, FAISS, Chroma, Gymnasium, MLflow, FastAPI or Kubernetes. Those tools are listed in the roadmap because they are the natural next step for scaling the exercise into a framework-based implementation.

## 8. How to execute

Python:
```bash
python day_108_vector_databases.py
```

JavaScript:
```bash
node day_108_vector_databases.js
```

C++17:
```bash
g++ -std=c++17 -O2 -Wall -Wextra -pedantic day_108_vector_databases.cpp -o day_lab
./day_lab
```

Java 17:
```bash
javac day_108_vector_databases.java
java Day108Lab
```

PostgreSQL:
```bash
psql -v ON_ERROR_STOP=1 -d YOUR_DATABASE -f day_108_vector_databases.sql
```

Replace `YOUR_DATABASE` with a development database that you control. The SQL creates a dedicated schema named `day_108_vector_databases`; it does not drop existing schemas or tables.

## 9. Suggested experiments

- Change the query vector and compare the new ranking.
- Change the metadata filter and verify that disallowed categories are excluded before ranking.
- Compare cosine similarity with Euclidean distance on normalized and unnormalized vectors.
- Add duplicate document identifiers and test the database key constraint.
- Discuss when exact search is too expensive and how HNSW or IVF indexes affect recall and latency.

## 10. Interpretation and limitations

The four-dimensional vectors in this exercise are hand-authored teaching data, not embeddings from a trained model. Exact search is easy to inspect but does not scale like an ANN index.

The numerical results are pedagogical. They are not claims about benchmark performance or a production system. For meaningful experiments, record the dataset version, preprocessing, random seed, model configuration, hardware, metric definition, number of trials and uncertainty. Prevent data leakage, report negative results and compare with a credible baseline.

## 11. Completion checklist

- [ ] Explain the key terms and equation without relying on the code.
- [ ] Run all available language implementations.
- [ ] Change at least one parameter and explain the output change.
- [ ] Reproduce the SQL query results in PostgreSQL.
- [ ] Record one observation, one limitation and one possible research extension.

## 12. Learning outcome

After Day 108, you should be able to explain the central ideas behind Vector Databases, inspect a working example in five languages, evaluate its assumptions, and identify the next experiment needed to progress from a small learning exercise toward a framework-based or research-grade implementation.
