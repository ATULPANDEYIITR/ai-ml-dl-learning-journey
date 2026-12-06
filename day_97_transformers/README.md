# Transformer Architecture: Self-Attention, Multi-Head Attention and Positional Encoding

## 1. Technical scope

A Transformer is a neural network architecture that processes sequences through attention mechanisms and position-wise transformations.

Unlike recurrent neural networks, Transformers do not require sequential hidden-state updates between tokens. They can calculate relationships between multiple positions through matrix operations.

This implementation covers three central mechanisms:

- Self-attention: determines how each token relates to other tokens.
- Multi-head attention: calculates several attention representations in parallel.
- Positional encoding: introduces information about token order.

The five implementations provide complementary perspectives: mathematical simulation, event-driven inference, computational engineering, enterprise service design and relational data management.

## 2. Transformer architecture

A simplified Transformer encoder follows this structure:

Input token sequence
    |
    v
Token embeddings
    |
    v
Positional encoding
    |
    v
Multi-head self-attention
    |
    v
Residual connection
    |
    v
Layer normalization
    |
    v
Feed-forward network
    |
    v
Residual connection
    |
    v
Layer normalization
    |
    v
Contextual token representations

An encoder can contain several consecutive encoder layers.

Each layer transforms the representation of every token using information from other positions.

## 3. Token embeddings

A token embedding represents a token as a numerical vector.

For a model dimension of 8, an embedding might contain:

`[0.2, 0.1, 0.4, 0.3, 0.5, 0.2, 0.1, 0.6]`

A sequence containing four tokens therefore produces a matrix with four rows and eight columns.

Let:

- \(n\) represent the number of tokens.
- \(d_{\text{model}}\) represent the embedding dimension.

The input matrix has dimensions:

\[
X \in \mathbb{R}^{n \times d_{\text{model}}}
\]

Embeddings provide the numerical input required by attention operations.

The example values in the implementations are illustrative. They are not trained vocabulary embeddings.

## 4. Self-attention

### 4.1 Definition

Self-attention allows each token to calculate its relationship with every other accessible token in the same sequence.

For example, consider:

`Transformers use attention mechanisms`

When processing the word `attention`, the mechanism calculates relationships with the other available tokens.

The resulting representation combines information from those tokens according to their attention weights.

### 4.2 Query, Key and Value

Self-attention generates three representations from the input embeddings.

- Query (Q): represents the information a token is seeking.
- Key (K): represents the information a token makes available for comparison.
- Value (V): represents the information contributed when a token receives attention.

They are calculated through learned linear projections:

\[
Q=XW_Q
\]

\[
K=XW_K
\]

\[
V=XW_V
\]

The matrices \(W_Q\), \(W_K\) and \(W_V\) are learned model parameters.

Each projection produces a representation used by the attention mechanism.

### 4.3 Scaled dot-product attention

The central attention equation is:

\[
Attention(Q,K,V)=
softmax\left(
\frac{QK^T}{\sqrt{d_k}}
\right)V
\]

The calculation has four stages:

1. Multiply queries by transposed keys.
2. Scale the resulting scores by the square root of the key dimension.
3. Apply softmax to convert scores into probabilities.
4. Multiply the probabilities by the value matrix.

The output contains contextualized token representations.

### 4.4 Why scaling is necessary

The dot product can increase in magnitude as the key dimension grows.

Large scores can cause softmax probabilities to become extremely concentrated.

Scaling by \(\sqrt{d_k}\) helps maintain numerically manageable score magnitudes.

### 4.5 Softmax

For a vector of scores:

\[
softmax(x_i)=
\frac{e^{x_i}}{\sum_j e^{x_j}}
\]

The resulting probabilities sum to one.

The implementations subtract the maximum score before calculating exponentials.

This numerical adjustment prevents unnecessary exponential overflow without changing the mathematical result.

## 5. Multi-head attention

### 5.1 Concept

A single attention operation produces one attention representation.

Multi-head attention uses several independent query, key and value projections.

Each head processes a different learned representation of the input.

The individual outputs are concatenated and passed through another linear projection.

The mathematical definition is:

\[
MultiHead(Q,K,V)=
Concat(head_1,\ldots,head_h)W_O
\]

Each head is calculated as:

\[
head_i=Attention(QW_i^Q,KW_i^K,VW_i^V)
\]

Here:

- \(h\) is the number of attention heads.
- \(W_i^Q\) is the query projection for head \(i\).
- \(W_i^K\) is the key projection for head \(i\).
- \(W_i^V\) is the value projection for head \(i\).
- \(W_O\) is the output projection.

### 5.2 Head dimensions

The model dimension must be divisible by the number of heads.

\[
d_k=\frac{d_{\text{model}}}{h}
\]

For the implemented configuration:

| Parameter | Value |
|---|---:|
| Model dimension | 8 |
| Attention heads | 2 |
| Dimension per head | 4 |
| Input sequence length | 4 |
| Encoder layers | 2 |

Each head receives four-dimensional query, key and value representations.

Its output is four-dimensional.

Concatenating two outputs restores the original eight-dimensional representation before the output projection.

### 5.3 Why multiple heads are useful

Different heads can learn different relationships between sequence positions.

Potential relationships include:

- Syntactic dependencies.
- Relationships between distant tokens.
- Contextual associations.
- Local token relationships.
- Semantic dependencies.

These are learned representations rather than manually assigned rules.

The number of heads alone does not guarantee that each head learns a distinct linguistic function.

## 6. Positional encoding

### 6.1 Why position matters

Self-attention calculates relationships between tokens using their representations.

Without positional information, a self-attention operation has no direct representation of token order.

Consider:

- `The system protects information.`
- `Information protects the system.`

These sequences contain similar tokens but express different relationships.

Positional encoding introduces information about where each token occurs.

### 6.2 Sinusoidal positional encoding

The implementations use sinusoidal positional encoding.

For position \(pos\) and dimension \(i\):

\[
PE(pos,2i)=
\sin\left(
\frac{pos}{10000^{2i/d_{\text{model}}}}
\right)
\]

\[
PE(pos,2i+1)=
\cos\left(
\frac{pos}{10000^{2i/d_{\text{model}}}}
\right)
\]

The positional representation is added to the token embedding:

\[
X_{\text{encoded}}=X+PE
\]

This creates an input representation containing both token and position information.

### 6.3 Sinusoidal encoding characteristics

- Different positions receive different numerical patterns.
- Different dimensions use different frequencies.
- The encoding is deterministic.
- It does not require learned positional parameters.
- It can be calculated for positions without storing trained positional weights.

Learned positional embeddings are another design choice. They are not implemented in these five files.

## 7. Attention masking

Attention masks restrict which positions a token can access.

Two important modes are implemented.

### 7.1 Bidirectional attention

In bidirectional attention, a token can attend to all positions in the sequence.

This is commonly used in Transformer encoder architectures.

For a four-token sequence, the attention mask is:

| Query | Key 0 | Key 1 | Key 2 | Key 3 |
|---|---:|---:|---:|---:|
| 0 | 1 | 1 | 1 | 1 |
| 1 | 1 | 1 | 1 | 1 |
| 2 | 1 | 1 | 1 | 1 |
| 3 | 1 | 1 | 1 | 1 |

### 7.2 Causal attention

Causal attention prevents a token from accessing future positions.

It is commonly used in autoregressive decoder architectures.

The causal mask is lower triangular:

| Query | Key 0 | Key 1 | Key 2 | Key 3 |
|---|---:|---:|---:|---:|
| 0 | 1 | 0 | 0 | 0 |
| 1 | 1 | 1 | 0 | 0 |
| 2 | 1 | 1 | 1 | 0 |
| 3 | 1 | 1 | 1 | 1 |

A masked score is excluded before softmax.

A fully masked query row is rejected because it cannot produce a valid probability distribution.

Padding masks are another important production requirement. They prevent artificial padding tokens from contributing to attention calculations.

## 8. Residual connections and layer normalization

### 8.1 Residual connections

Residual connections preserve the original input while adding the output of a transformation.

For attention:

\[
R_1=LayerNorm(X+Attention(X))
\]

For the feed-forward network:

\[
R_2=LayerNorm(R_1+FFN(R_1))
\]

Residual connections help preserve information across layers and support the optimization of deeper networks.

### 8.2 Layer normalization

Layer normalization normalizes values within each token representation.

For a vector \(x\):

\[
LayerNorm(x)=
\frac{x-\mu}{\sqrt{\sigma^2+\epsilon}}
\]

Where:

- \(\mu\) is the mean.
- \(\sigma^2\) is the variance.
- \(\epsilon\) is a small numerical constant.

The implementations use a small positive epsilon to avoid division by zero.

### 8.3 Feed-forward network

The encoder includes a position-wise feed-forward network:

\[
FFN(x)=W_2 ReLU(W_1x+b_1)+b_2
\]

The hidden dimension is four times the model dimension in the Python, JavaScript and C++ implementations.

The Java implementation also supports GELU.

The feed-forward network processes each token representation independently after attention has incorporated contextual information.

## 9. Python implementation

The Python file provides a complete numerical simulation.

### Implemented components

| Component | Responsibility |
|---|---|
| `TransformerConfig` | Model configuration and validation |
| `LinearProjection` | Learned-style linear projections |
| `SinusoidalPositionalEncoding` | Position-dependent representations |
| `scaled_dot_product_attention` | Query-key-value calculation |
| `MultiHeadAttention` | Attention head separation and concatenation |
| `FeedForwardNetwork` | Position-wise nonlinear transformation |
| `TransformerEncoderLayer` | Attention, residual and normalization |
| `TransformerEncoder` | Multi-layer encoder execution |

### Design decisions

The implementation uses nested Python lists to represent matrices.

The matrix multiplication function validates dimensions before executing the operation.

Dataclasses provide immutable configuration values.

Custom exceptions distinguish dimension errors from invalid numerical inputs.

The tests cover:

- Stable softmax calculations.
- Matrix dimension mismatches.
- Positional encoding dimensions.
- Fully masked attention rows.

The main function displays embeddings, positional encodings, attention weights and final encoder representations.

### Limitations

The implementation performs forward inference only.

It does not implement:

- Backpropagation.
- Gradient descent.
- Training datasets.
- Tokenization.
- Vocabulary management.
- Checkpoint loading.
- GPU acceleration.

The model uses deterministic initialization for reproducible demonstrations.

## 10. JavaScript implementation

The JavaScript implementation emphasizes asynchronous request handling and event-driven inference.

### Main components

| Component | Responsibility |
|---|---|
| `Projection` | Dense numerical transformations |
| `MultiHeadAttention` | Parallel attention-head processing |
| `TransformerEncoderLayer` | Encoder computation |
| `TransformerModel` | Complete model execution |
| `InferenceCoordinator` | Request management and result caching |

### Event-driven inference

The inference coordinator extends Node.js `EventEmitter`.

It exposes three events:

- `requestAccepted`
- `inferenceCompleted`
- `inferenceFailed`

Inference requests are scheduled through `setImmediate`.

This separates request submission from the execution callback.

The implementation also provides:

- A bounded pending-request count.
- A bounded least-recently-used result cache.
- SHA-256 cache keys.
- Request metrics.
- Structured error reporting.

The cache uses immutable-by-convention model outputs and defensive copies when returning cached results.

### Operational considerations

The example uses the event loop for request scheduling.

The numerical matrix calculations themselves remain synchronous JavaScript operations. They are not moved to worker threads.

For larger production models, CPU-intensive numerical work should use optimized native libraries, worker threads or accelerator-backed inference services.

## 11. C++17 implementation

The C++ implementation focuses on domain modeling, numerical validation and structured matrix computation.

### Main components

| Component | Responsibility |
|---|---|
| `ModelConfig` | Validates model dimensions |
| `TensorOperations` | Matrix operations and normalization |
| `LinearProjection` | Projection matrices |
| `AttentionEngine` | Scaled attention calculations |
| `PositionalEncoding` | Sinusoidal encoding |
| `MultiHeadAttention` | Head partitioning and concatenation |
| `TransformerEncoderLayer` | Complete encoder layer |
| `TransformerEncoder` | Multi-layer execution |

### Engineering decisions

STL vectors represent matrices and vectors.

Custom exceptions separate validation failures from dimension failures.

The multiplication routine uses an `i-k-j` iteration order to reuse left-hand matrix values.

Attention heads are stored separately and combined into a single output matrix.

The implementation uses standard C++ random-number facilities for deterministic initialization.

### Performance considerations

For sequence length \(n\), model dimension \(d\) and a fixed number of heads, the principal self-attention calculation has approximately:

\[
O(n^2d)
\]

computational complexity.

The attention score matrix requires:

\[
O(n^2)
\]

memory per head.

The implementation prioritizes transparency and correctness rather than high-throughput numerical execution.

A production implementation would normally use optimized matrix multiplication, contiguous tensor storage, memory-efficient attention and parallel computation.

## 12. Java 17 enterprise implementation

The Java implementation models transformer inference as an enterprise service.

### Domain types

The program uses:

- `ModelConfig` records.
- `InferenceRequest` records.
- `InferenceResult` records.
- `Activation` enumeration.
- `AttentionMode` enumeration.
- `ModelStatus` enumeration.
- `InferenceListener` interface.

Records provide immutable request and configuration objects.

The request constructor makes defensive copies of embedding data.

### Service architecture

The execution path is:

Inference request
    |
    v
Request validation
    |
    v
Model configuration verification
    |
    v
Positional encoding
    |
    v
Multi-head attention
    |
    v
Encoder layers
    |
    v
Inference result
    |
    v
Metrics and event notification

### Asynchronous execution

`InferenceService` uses `ExecutorService` and `CompletableFuture`.

The service supports:

- Concurrent request submission.
- Configurable worker count.
- Completion notifications.
- Failure notifications.
- Execution-time measurement.
- Graceful shutdown.
- Explicit service states.

### Failure handling

Invalid dimensions are rejected before model execution.

Invalid requests produce domain-specific exceptions.

The service distinguishes successful execution from failed execution.

The lifecycle transitions include:

`INITIALIZING → READY → DRAINING → STOPPED`

A shutdown timeout triggers forced executor termination.

### Limitations

The service demonstrates inference orchestration rather than distributed model serving.

It does not implement:

- Distributed request queues.
- GPU scheduling.
- Model checkpoint management.
- Authentication.
- Authorization.
- Persistent inference storage.
- Training or gradient computation.

The numerical operations are intended for small demonstrations rather than enterprise-scale inference throughput.

## 13. PostgreSQL implementation

The SQL file models transformer configurations and inference records as relational entities.

### Relational architecture

| Table | Purpose |
|---|---|
| `transformer_models` | Model configuration |
| `model_layers` | Encoder and decoder layer definitions |
| `attention_heads` | Individual attention heads |
| `token_sequences` | Input sequences |
| `tokens` | Token positions and vocabulary identifiers |
| `token_embeddings` | Numerical token representations |
| `positional_encodings` | Sinusoidal position values |
| `inference_requests` | Inference lifecycle |
| `attention_scores` | Raw and scaled attention scores |
| `attention_probabilities` | Normalized attention distributions |
| `attention_outputs` | Head-specific output representations |

### Database relationships

A model contains multiple layers.

Each layer contains multiple attention heads.

A model processes token sequences.

Each sequence contains ordered tokens.

Each token has a collection of embedding dimensions.

An inference request references one model and one compatible sequence.

Attention scores and probabilities reference inference requests and attention heads.

### Database integrity

The schema uses:

- Primary keys.
- Foreign keys.
- Unique constraints.
- Check constraints.
- Enumerated types.
- Indexes.
- Triggers.
- Views.
- Stored functions.
- Stored procedures.

The model validation trigger checks the relationship between the model dimension and the number of heads.

The token validation trigger prevents positions beyond the configured sequence length.

The embedding validation trigger prevents dimensions outside the model's configured embedding space.

The inference transition trigger prevents modification of terminal execution states.

### Positional encoding

The `sinusoidal_encoding` function implements the mathematical positional encoding formula.

The `generate_positional_encodings` procedure calculates and stores encoding values for every supported position and dimension.

The unique constraint on model, position and dimension prevents duplicate encoding entries.

### Attention calculations

The `scaled_attention_score` function calculates the scaled dot product between query and key vectors.

The `attention_softmax` function converts a vector of scores into a normalized probability distribution.

The `causal_attention_allowed` function evaluates whether a key position is accessible to a query position.

### Reporting

The database provides reports for:

- Registered model architectures.
- Token embedding completeness.
- Positional encoding coverage.
- Attention score retrieval.
- Probability normalization.
- Attention distributions.
- Inference execution performance.
- Sequence-level token statistics.

The sample data contains illustrative values rather than actual trained model outputs.

## 14. Important technical distinctions

| Concept | Technical responsibility |
|---|---|
| Token embedding | Represents token identity numerically |
| Positional encoding | Introduces sequence-position information |
| Query | Represents the information being sought |
| Key | Represents information used for comparison |
| Value | Represents information contributed to the output |
| Self-attention | Calculates relationships within a sequence |
| Scaled dot-product attention | Computes normalized query-key-value attention |
| Multi-head attention | Combines multiple independently projected attention operations |
| Attention mask | Restricts accessible sequence positions |
| Residual connection | Adds a transformation output to its input |
| Layer normalization | Normalizes each token representation |
| Feed-forward network | Applies position-wise nonlinear transformations |

These components have separate responsibilities and should not be treated as interchangeable.

## 15. Numerical and operational validation

The implementations include validation for:

- Empty matrices.
- Non-rectangular matrices.
- Incompatible dimensions.
- Non-finite numerical values.
- Invalid attention head counts.
- Invalid sequence lengths.
- Fully masked attention rows.
- Invalid softmax inputs.
- Invalid model configurations.
- Invalid inference states.

Stable softmax calculations subtract the maximum score before exponentiation.

Positional encoding is deterministic for a given position and model dimension.

The numerical implementations use floating-point arithmetic, so minor differences can occur between programming languages.

## 16. Computational complexity

Let:

- \(n\) be sequence length.
- \(d\) be model dimension.
- \(h\) be the number of heads.
- \(d_k=d/h\) be the dimension of each head.
- \(f\) be the feed-forward hidden dimension.

| Operation | Approximate complexity |
|---|---|
| Positional encoding | \(O(nd)\) |
| Query, key and value projections | \(O(nd^2)\) |
| Attention score calculation | \(O(n^2d)\) |
| Attention-value multiplication | \(O(n^2d)\) |
| Head concatenation | \(O(nd)\) |
| Feed-forward network | \(O(ndf)\) |
| Attention score storage | \(O(n^2)\) per head |

The quadratic sequence-length cost is an important consideration for long-context applications.

Increasing the number of attention heads while keeping the model dimension constant does not necessarily increase the theoretical leading-order attention computation by the same factor, because the dimension of each head decreases correspondingly.

The actual performance depends on implementation, memory access, kernel efficiency and hardware.

## 17. Security and production considerations

A production Transformer service requires controls beyond numerical correctness.

Important considerations include:

- Validate sequence dimensions before allocating large matrices.
- Enforce maximum input lengths.
- Limit concurrent inference requests.
- Apply request timeouts.
- Protect model parameters and checkpoints.
- Restrict access to inference endpoints.
- Avoid storing sensitive input tokens unnecessarily.
- Apply access controls to database records.
- Monitor failed requests and execution latency.
- Validate numerical values before persistence.
- Use appropriate numerical precision.
- Protect inference results from unauthorized modification.

The PostgreSQL implementation demonstrates structural constraints but does not independently provide complete application-level access control.

The JavaScript and Java services demonstrate bounded request execution and lifecycle management, not a complete authentication or authorization system.

## 18. Execution and verification

| File | Runtime | Execution |
|---|---|---|
| Python | Python 3.10+ | `python transformer.py` |
| JavaScript | Node.js 18+ | `node transformer.js` |
| C++17 | C++17 compiler | `g++ -std=c++17 -O2 transformer.cpp -o transformer` followed by `./transformer` |
| Java | Java 17 | `javac TransformerEnterprise.java` followed by `java TransformerEnterprise` |
| PostgreSQL | PostgreSQL 15+ | Execute the SQL file using `psql` |

The four programming implementations run independently.

The PostgreSQL script creates its own schema and sample records.

The implementations share the same mathematical foundations but use different software structures, execution models and engineering decisions.

## 19. Interpretation of the results

The output matrices represent contextualized numerical token representations.

Attention probability matrices indicate how strongly each query position attends to accessible key positions within an individual head.

A higher probability indicates a larger contribution from the corresponding value representation, subject to the learned projections and other attention probabilities.

Attention weights should not automatically be interpreted as explanations of model reasoning or as definitive measures of semantic importance.

The example implementations use randomly initialized projection parameters. Consequently, their numerical outputs demonstrate the mechanics of Transformer computation rather than the predictive quality of a trained language model.
