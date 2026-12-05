# Attention Mechanism: Query, Key, Value and Weighted Representations

## 1. Technical Overview

Attention is a computational mechanism that allows a representation to incorporate information from other representations according to their relevance.

Instead of assigning equal importance to every input position, attention calculates compatibility scores between queries and keys. These scores are converted into normalized weights and applied to value vectors.

The central operation is scaled dot-product attention:

Attention(Q, K, V) = softmax(QKᵀ / √dₖ)V

The operation has three major stages:

1. Calculate query-key compatibility scores.
2. Normalize the scores into attention probabilities.
3. Compute weighted combinations of value vectors.

The five implementations examine this mechanism through numerical computation, event-driven processing, systems programming, enterprise domain modeling, and relational data processing.

## 2. Mathematical Foundations

### 2.1 Query

A query represents the information requirement of a particular input position.

It determines which other positions should contribute information to the current representation.

For example, when processing a sentence, a query associated with a particular word can assign different relevance to other words depending on their contextual relationship.

### 2.2 Key

A key represents the characteristics against which a query is compared.

Each input position has an associated key. The similarity between a query and a key determines how strongly that position participates in the attention calculation.

### 2.3 Value

A value contains the information that can be incorporated into the output representation.

The key determines relevance, while the value supplies the information being aggregated.

This distinction is fundamental:

| Component | Mathematical role | Function |
|---|---|---|
| Query (Q) | Query representation | Expresses information requirements |
| Key (K) | Key representation | Provides compatibility information |
| Value (V) | Value representation | Supplies information for aggregation |
| Score | Q and K compatibility | Measures relevance before normalization |
| Weight | Softmax probability | Determines contribution strength |
| Representation | Weighted value sum | Produces contextual information |

### 2.4 Attention Scores

For query vector \(q_i\) and key vector \(k_j\), the dot-product score is:

\[
s_{ij}=q_i\cdot k_j
\]

For scaled dot-product attention:

\[
s_{ij}=\frac{q_i\cdot k_j}{\sqrt{d_k}}
\]

Here, \(d_k\) is the key-vector dimension.

Scaling prevents dot products from becoming excessively large as vector dimensions increase. Large scores can make softmax distributions extremely concentrated, reducing useful gradient information during training.

### 2.5 Softmax Normalization

The softmax function converts scores into probabilities:

\[
\alpha_{ij}=
\frac{\exp(s_{ij})}
{\sum_{t=1}^{n}\exp(s_{it})}
\]

For every query position:

\[
\sum_{j=1}^{n}\alpha_{ij}=1
\]

The resulting attention weights are non-negative and sum to one across permitted key positions.

A numerically stable implementation subtracts the maximum score before exponentiation:

\[
\operatorname{softmax}(s_i)=
\frac{\exp(s_{ij}-m)}
{\sum_t\exp(s_{it}-m)}
\]

where \(m=\max(s_i)\).

This avoids unnecessary numerical overflow.

### 2.6 Weighted Representations

The output representation is:

\[
z_i=\sum_{j=1}^{n}\alpha_{ij}v_j
\]

Each value vector contributes according to its corresponding attention weight.

The output dimension equals the value-vector dimension.

The output is therefore a context-dependent representation rather than a simple copy of the original input.

## 3. Numerical Example

Consider three key vectors and three corresponding value vectors:

| Position | Key | Value |
|---|---|---|
| A | [1, 0] | [10, 0] |
| B | [0, 1] | [0, 10] |
| C | [1, 1] | [5, 5] |

For the query:

\[
q=[1,0]
\]

The unscaled dot-product scores are:

\[
s=[1,0,1]
\]

The key dimension is two, so the scaled scores are:

\[
s_{\text{scaled}}=
\left[
\frac{1}{\sqrt{2}},
0,
\frac{1}{\sqrt{2}}
\right]
\]

The normalized probabilities are approximately:

| Position | Attention weight |
|---|---:|
| A | 0.4011 |
| B | 0.1978 |
| C | 0.4011 |

The weighted representation becomes:

\[
z=0.4011[10,0]
+0.1978[0,10]
+0.4011[5,5]
\]

Therefore:

\[
z\approx[6.0165,3.9835]
\]

The output combines information from all three positions while assigning different contributions to each one.

## 4. Computational Workflow

The implementations follow this processing sequence:

Input representations
        |
        v
Query, Key and Value vectors
        |
        v
Query-Key dot products
        |
        v
Scaling by square root of key dimension
        |
        v
Attention masking
        |
        v
Softmax normalization
        |
        v
Attention weights
        |
        v
Weighted aggregation of values
        |
        v
Contextual representations

The workflow separates score calculation from value aggregation. This makes it possible to inspect intermediate results and validate each computational stage independently.

## 5. Attention Masks

Attention masks control which key positions can contribute to an output.

### 5.1 Causal Masking

Causal attention prevents a position from accessing future positions.

For a sequence of length three, the permitted positions are:

| Query position | Key 1 | Key 2 | Key 3 |
|---|---|---|---|
| 1 | Yes | No | No |
| 2 | Yes | Yes | No |
| 3 | Yes | Yes | Yes |

This is important in autoregressive sequence generation.

### 5.2 Padding Masking

Padding masks prevent artificial sequence-padding positions from contributing to attention.

For example, a batch may contain sequences of different lengths. Shorter sequences are padded to a common length, but those added positions should not influence the calculated representation.

### 5.3 Combined Masks

Causal and padding masks can be combined using logical conjunction.

A position is permitted only when it satisfies both conditions.

An important edge case occurs when every key is masked for a particular query. Softmax must not be applied to an entirely invalid row. The Python, JavaScript, C++ and Java implementations reject this condition.

## 6. Multi-Head Attention

Multi-head attention calculates attention through multiple independent heads.

Each head processes projected query, key and value representations.

For head \(h\):

\[
head_h =
Attention(QW_h^Q,KW_h^K,VW_h^V)
\]

The outputs are concatenated:

\[
MultiHead(Q,K,V)=
Concat(head_1,\ldots,head_H)W^O
\]

Where:

- \(H\) is the number of attention heads.
- \(W_h^Q\) is the query projection matrix.
- \(W_h^K\) is the key projection matrix.
- \(W_h^V\) is the value projection matrix.
- \(W^O\) is the output projection matrix.

Different heads can learn different relationships among input positions.

For example, different heads may learn relationships involving grammatical structure, positional relationships, or contextual dependencies.

The Python implementation includes independent Q, K and V projection matrices and an output projection.

The JavaScript implementation uses deterministic projection objects and separates projection management from the attention engine.

The C++ implementation focuses on head partitioning and numerical computation.

The Java implementation demonstrates explicit head configuration and feature partitioning. Its multi-head implementation is an educational partition-based model rather than a fully trainable transformer projection layer.

## 7. Python Implementation

**File:** `attention_mechanism.py`

The Python implementation provides a numerical simulation of attention processing.

### Main components

| Component | Responsibility |
|---|---|
| `validate_matrix()` | Checks dimensions and numerical values |
| `softmax()` | Performs stable probability normalization |
| `matrix_multiply()` | Performs matrix multiplication |
| `AttentionResult` | Stores scores, weights and outputs |
| `ScaledDotProductAttention` | Implements scaled attention |
| `AttentionMasks` | Creates and combines masks |
| `MultiHeadAttention` | Implements independent attention heads |

The implementation uses lists and standard-library mathematical operations.

The `AttentionResult` dataclass keeps the three important intermediate outputs separate.

This allows the scores, normalized weights and weighted representations to be examined independently.

### Validation

The Python program tests:

- Query and key dimension compatibility.
- Key and value sequence-length compatibility.
- Rectangular matrix structure.
- Finite numerical values.
- Probability normalization.
- Causal masking.
- Padding masking.
- Invalid multi-head configurations.
- Empty attention rows.
- Numerical stability.

The implementation uses deterministic initialization so that repeated executions produce reproducible results.

## 8. JavaScript Implementation

**File:** `attention_mechanism.js`

The JavaScript implementation emphasizes event-driven execution and separation of computational responsibilities.

### Main components

| Component | Responsibility |
|---|---|
| `AttentionMask` | Generates and combines masks |
| `LinearProjection` | Projects input representations |
| `ScaledDotProductAttention` | Calculates attention |
| `MultiHeadAttention` | Aggregates multiple heads |
| `AttentionService` | Manages computation requests |
| `EventEmitter` | Publishes execution events |

The attention service emits two events:

- `attention:completed`
- `attention:failed`

These events separate computational results from operational monitoring.

The service also maintains successful and failed request counts.

### Asynchronous execution

The implementation uses Promises and `async`/`await` to demonstrate asynchronous request processing.

Independent requests can be processed using `Promise.all()`.

The mathematical computation remains synchronous within each request. The asynchronous interface demonstrates service orchestration rather than parallel numerical execution.

### Failure handling

Invalid dimensions, non-finite numbers, incompatible masks and empty attention rows raise explicit exceptions.

Errors are emitted as operational events and propagated to callers.

The implementation avoids external npm dependencies.

## 9. C++17 Implementation

**File:** `attention_mechanism.cpp`

The C++ implementation emphasizes numerical computation, explicit memory structures and predictable execution.

### Main components

| Component | Responsibility |
|---|---|
| `Matrix` | Two-dimensional numerical storage |
| `AttentionResult` | Computational result structure |
| `AttentionMask` | Creates attention restrictions |
| `ScaledDotProductAttention` | Computes attention |
| `MultiHeadAttention` | Processes multiple heads |
| `softmax()` | Performs stable normalization |

The implementation uses STL containers and standard algorithms.

`std::vector` stores matrix rows and numerical values. The matrix multiplication implementation performs explicit dimension validation before computation.

### Computational complexity

For query length \(n\), key length \(m\), query/key dimension \(d_k\), and value dimension \(d_v\):

| Operation | Time complexity |
|---|---|
| Query-key multiplication | \(O(nmd_k)\) |
| Softmax normalization | \(O(nm)\) |
| Weighted value aggregation | \(O(nmd_v)\) |
| Attention storage | \(O(nm)\) |

For self-attention, where query and key lengths are equal to \(n\), the principal computation is quadratic in sequence length.

The implementation favors transparent numerical operations rather than optimized hardware-specific kernels.

### Engineering considerations

The program:

- Validates matrix dimensions before multiplication.
- Rejects non-finite input values.
- Uses maximum-subtraction softmax.
- Checks probability normalization.
- Separates attention calculation from mask generation.
- Handles exceptions through a custom exception type.

The educational implementation uses ordinary CPU-based matrix operations.

## 10. Java 17 Implementation

**File:** `AttentionMechanism.java`

The Java implementation uses an enterprise-oriented domain model.

### Domain types

| Type | Purpose |
|---|---|
| `Vector` | Immutable numerical vector |
| `Sequence` | Collection of equal-dimensional vectors |
| `AttentionRequest` | Validated computation request |
| `AttentionResult` | Immutable computation output |
| `AttentionMask` | Attention access restrictions |
| `HeadConfiguration` | Multi-head configuration |
| `AttentionEngine` | Computational interface |
| `AttentionService` | Execution and operational metrics |

Java records provide compact data types with explicit validation.

The `Sequence` record enforces consistent vector dimensions. The `AttentionRequest` record verifies compatibility between query, key, value and mask structures.

### Service architecture

The `AttentionEngine` interface separates the computation contract from its implementation.

`ScaledDotProductEngine` implements that contract.

`AttentionService` manages execution and maintains successful and failed request metrics.

This separation supports the introduction of alternative attention engines without changing the service interface.

### Multi-head modeling

The Java implementation uses `HeadConfiguration` to ensure that the model dimension is divisible by the number of heads.

It partitions input features and computes independent attention results for each partition.

This is a simplified feature-partitioning demonstration. It does not implement trainable projection matrices or the complete transformer multi-head architecture.

## 11. PostgreSQL Implementation

**File:** `attention_mechanism.sql`

The PostgreSQL implementation models an attention experiment as a relational workflow.

The database stores input vectors, attention scores, normalized weights and final representations separately.

### Relational architecture

Experiments
    |
    +---- Sequence positions
    |         |
    |         +---- Query vectors
    |         +---- Key vectors
    |         +---- Value vectors
    |
    +---- Attention masks
    |
    +---- Attention scores
    |         |
    |         +---- Attention weights
    |
    +---- Weighted representations
    |
    +---- Experiment events

### Database objects

| Object | Responsibility |
|---|---|
| `experiments` | Stores experiment configuration |
| `sequence_positions` | Stores token positions |
| `embedding_vectors` | Stores Q, K and V vectors |
| `attention_masks` | Stores permitted query-key relationships |
| `attention_scores` | Stores raw and scaled scores |
| `attention_weights` | Stores normalized probabilities |
| `weighted_representations` | Stores output vectors |
| `experiment_events` | Stores execution history |

### Integrity controls

Primary keys uniquely identify records.

Foreign keys preserve experiment and sequence relationships.

Unique constraints prevent duplicate vectors for the same position and role.

Check constraints enforce positive dimensions, valid head counts and valid probabilities.

Triggers validate vector dimensions and scaled attention scores.

Indexes support retrieval by experiment, sequence position, vector role and attention relationship.

### Database functions

`stable_softmax()` performs numerically stable normalization.

`calculate_attention_scores()` calculates query-key dot products and applies the configured scale.

`normalize_attention_weights()` calculates probabilities independently for each query position.

`calculate_weighted_representations()` aggregates value vectors using stored attention weights.

`execute_attention_experiment()` coordinates the complete computational workflow.

### Reporting

The SQL script provides:

- Attention score retrieval.
- Attention probability retrieval.
- Weighted representation reporting.
- Probability normalization validation.
- Attention relationship ranking.
- Experiment-level aggregation.
- Execution history.
- Query execution inspection.

The workflow is designed for small educational experiments. A production numerical engine would normally use optimized tensor operations rather than row-by-row PL/pgSQL loops.

## 12. Important Distinctions

### Attention scores versus attention weights

Attention scores are compatibility measurements calculated before normalization.

Attention weights are normalized probabilities derived from those scores.

Scores can be negative, positive or zero. Valid normalized weights lie between zero and one and sum to one across permitted positions.

### Keys versus values

Keys determine how relevant an input position is to a query.

Values contain the information aggregated according to that relevance.

Although keys and values are associated with the same input positions, they have different computational purposes.

### Attention weights versus representations

Attention weights describe how information is distributed across key positions.

Weighted representations contain the resulting numerical combination of value vectors.

A weight matrix is not itself the final contextual representation.

### Single-head versus multi-head attention

Single-head attention uses one query-key compatibility calculation and one weighted aggregation.

Multi-head attention performs several independent attention calculations and combines their outputs.

## 13. Edge Cases and Failure Conditions

| Condition | Required behavior |
|---|---|
| Empty query matrix | Reject input |
| Empty key matrix | Reject input |
| Unequal query/key dimensions | Reject input |
| Unequal key/value lengths | Reject input |
| Ragged matrix | Reject input |
| NaN or infinite values | Reject input |
| All keys masked | Reject the affected query |
| Invalid head configuration | Reject configuration |
| Invalid padding dimensions | Reject mask |
| Extreme attention scores | Use stable softmax |
| Invalid vector dimensions | Reject before computation |
| Missing database vectors | Prevent experiment execution |

An implementation should not silently replace invalid values with zero. Doing so can conceal input corruption and produce misleading outputs.

## 14. Security and Production Considerations

Attention computation may operate on sensitive textual, financial, medical or operational information.

The numerical mechanism does not itself provide data confidentiality or access control.

A production implementation should consider:

- Authentication and authorization for experiment access.
- Encryption of stored representations.
- Validation of externally supplied vectors.
- Input sequence-length limits.
- Memory allocation limits.
- Protection against resource-exhaustion requests.
- Audit logging of experiment execution.
- Access restrictions on intermediate attention scores.
- Controlled retention of sensitive embeddings.
- Separation of model parameters and user-provided inputs.

Attention scores can expose information about relationships among input positions. Their accessibility should be governed by the same data-protection policies as the underlying representations.

## 15. Performance and Scalability

For self-attention over a sequence of length \(n\), the score matrix contains \(n^2\) entries.

This creates quadratic memory growth:

\[
Memory=O(n^2)
\]

The main computational cost is:

\[
Time=O(n^2d)
\]

where \(d\) is the relevant feature dimension, assuming comparable query, key and value dimensions.

Practical optimization techniques include:

- Batched matrix multiplication.
- Optimized CPU and GPU kernels.
- Reduced-precision arithmetic where appropriate.
- Memory-efficient attention algorithms.
- Sequence-length management.
- Padding reduction.
- Appropriate batch sizes.
- Efficient storage of model parameters.

The Python, JavaScript, C++ and Java implementations prioritize readability and numerical inspection. The PostgreSQL implementation prioritizes relational traceability and integrity.

None of these educational implementations should be interpreted as a replacement for optimized production transformer kernels.

## 16. Execution Instructions

### Python

Save the first implementation as `attention_mechanism.py`.

Execute:

`python attention_mechanism.py`

The program prints attention scores, probabilities, weighted representations, causal attention and multi-head results. It also executes numerical assertions.

### JavaScript

Save the second implementation as `attention_mechanism.js`.

Execute:

`node attention_mechanism.js`

The program demonstrates event-driven execution, asynchronous requests, multi-head attention and failure metrics.

### C++17

Save the third implementation as `attention_mechanism.cpp`.

Compile:

`g++ -std=c++17 -O2 -Wall -Wextra -pedantic attention_mechanism.cpp -o attention_mechanism`

Execute:

`./attention_mechanism`

On Windows PowerShell, execute:

`.\attention_mechanism.exe`

### Java 17

Save the fourth implementation as `AttentionMechanism.java`.

Compile:

`javac AttentionMechanism.java`

Execute:

`java AttentionMechanism`

### PostgreSQL

Save the fifth implementation as `attention_mechanism.sql`.

Execute using PostgreSQL:

`psql -U postgres -d postgres -f attention_mechanism.sql`

The SQL script creates the `attention_lab` schema and its related database objects. It includes sample data, computation functions, a stored procedure, reporting views and validation queries.

The database account requires permission to create schemas, types, tables, functions and procedures.

## 17. Educational Outcomes

The implementations establish the following technical relationships:

| Concept | Practical understanding |
|---|---|
| Query | Represents information requirements |
| Key | Represents compatibility characteristics |
| Value | Supplies information for aggregation |
| Dot product | Measures query-key compatibility |
| Scaling | Controls score magnitude |
| Softmax | Produces normalized attention probabilities |
| Attention mask | Restricts permitted information flow |
| Weighted sum | Produces contextual representations |
| Multi-head attention | Combines multiple attention computations |
| Numerical validation | Protects computational correctness |
| Event-driven execution | Separates processing from operational monitoring |
| Relational modeling | Preserves computational inputs and intermediate results |

The central mathematical relationship remains:

\[
\boxed{
Attention(Q,K,V)=
softmax\left(\frac{QK^T}{\sqrt{d_k}}\right)V
}
\]

This equation connects query-key compatibility, probability normalization and value aggregation into a single computational mechanism.
