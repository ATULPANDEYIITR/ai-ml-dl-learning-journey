# Transformer Architecture: Encoder, Decoder, Residual Connections and Layer Normalization

## 1. Architecture Overview

The Transformer is a neural network architecture that processes sequences using attention mechanisms rather than relying on recurrent connections. It represents relationships between sequence positions through learned query, key and value projections.

The encoder-decoder Transformer contains two principal processing systems:

- **Encoder:** Builds contextual representations of the input sequence.
- **Decoder:** Generates output representations using previously generated target tokens and information from the encoder.

Four architectural concepts are central to this implementation:

| Concept | Technical responsibility |
|---|---|
| Encoder | Contextualizes input tokens |
| Decoder | Processes target tokens and encoder information |
| Residual connections | Preserve and combine earlier representations |
| Layer normalization | Stabilizes feature distributions |

The implementation also includes token embeddings, positional encoding, multi-head attention and position-wise feed-forward networks.

The five executable technical files provide different perspectives on these mechanisms. The numerical implementations are educational inference engines rather than production-trained language models.

## 2. Transformer Processing Pipeline

The encoder-decoder architecture follows this structure:

Input tokens
→ Token embeddings
→ Positional encoding
→ Encoder layers
→ Encoder representations

Target tokens
→ Token embeddings
→ Positional encoding
→ Masked self-attention
→ Encoder-decoder cross-attention
→ Feed-forward processing
→ Output projection
→ Vocabulary logits

The encoder and decoder operate on vectors with the same model dimension, allowing the decoder to consume encoder representations through cross-attention.

### Token embeddings

Each token ID identifies a learnable vector in an embedding matrix.

For vocabulary size \(V\) and model dimension \(d_{\text{model}}\), the embedding matrix has dimensions:

\[
E \in \mathbb{R}^{V \times d_{\text{model}}}
\]

The embedding operation converts discrete token identifiers into continuous numerical representations.

### Positional encoding

Attention alone does not establish sequence order. Positional encoding supplies information about token positions.

The implementations use sinusoidal positional encoding:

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

The positional vector is added to the corresponding token embedding.

This gives the attention mechanism access to token identity and position information.

## 3. Encoder Architecture

The encoder transforms an input sequence into contextual representations.

An encoder layer contains:

1. Multi-head self-attention.
2. A residual connection.
3. Layer normalization.
4. A position-wise feed-forward network.
5. Another residual connection.
6. Another layer normalization.

The implemented post-normalization structure is:

\[
A = \operatorname{MHA}(X,X,X)
\]

\[
H = \operatorname{LayerNorm}(X+A)
\]

\[
F = \operatorname{FFN}(H)
\]

\[
Y = \operatorname{LayerNorm}(H+F)
\]

Here, \(X\) represents the input sequence, \(A\) represents the attention output, and \(F\) represents the feed-forward output.

### Multi-head self-attention

Self-attention allows every valid input position to attend to other valid input positions.

For each input representation, three learned projections are calculated:

\[
Q=XW_Q
\]

\[
K=XW_K
\]

\[
V=XW_V
\]

Scaled dot-product attention is:

\[
\operatorname{Attention}(Q,K,V)
=
\operatorname{softmax}
\left(
\frac{QK^T}{\sqrt{d_k}}
\right)V
\]

The scaling factor reduces excessively large attention scores and helps maintain stable softmax distributions.

### Multi-head processing

Instead of calculating attention using one representation space, the Transformer divides the model dimension into multiple heads.

\[
\operatorname{MHA}(Q,K,V)
=
\operatorname{Concat}(head_1,\ldots,head_h)W_O
\]

Each head has its own query, key and value projections.

For example:

| Parameter | Value |
|---|---:|
| Model dimension | 512 |
| Number of heads | 8 |
| Dimension per head | 64 |

The head dimension is:

\[
d_k=\frac{d_{\text{model}}}{h}
\]

The model dimension must be divisible by the number of heads.

### Padding masks

Padding masks prevent attention from using padded input positions.

A masked attention score is assigned a sufficiently negative value before softmax.

This makes the corresponding attention probability effectively zero.

The Python and JavaScript implementations support source padding masks in encoder attention and decoder cross-attention. The C++ and Java implementations provide equivalent mask handling.

## 4. Decoder Architecture

The decoder generates target representations while using information from the encoder.

Each decoder layer contains three major sublayers:

1. Masked multi-head self-attention.
2. Encoder-decoder cross-attention.
3. Position-wise feed-forward processing.

Each sublayer has its own residual connection and normalization operation.

The processing equations are:

\[
H_1 =
\operatorname{LayerNorm}
\left(
X+\operatorname{MaskedMHA}(X,X,X)
\right)
\]

\[
H_2 =
\operatorname{LayerNorm}
\left(
H_1+\operatorname{CrossAttention}
(H_1,E,E)
\right)
\]

\[
Y =
\operatorname{LayerNorm}
\left(
H_2+\operatorname{FFN}(H_2)
\right)
\]

Here, \(E\) represents the encoder output.

### Masked self-attention

Decoder self-attention uses a causal mask.

A target position cannot attend to future target positions.

For a sequence of four positions, the allowed attention structure is:

| Query position | Position 1 | Position 2 | Position 3 | Position 4 |
|---|---|---|---|---|
| 1 | Allowed | Blocked | Blocked | Blocked |
| 2 | Allowed | Allowed | Blocked | Blocked |
| 3 | Allowed | Allowed | Allowed | Blocked |
| 4 | Allowed | Allowed | Allowed | Allowed |

The causal constraint prevents information leakage during autoregressive generation.

The Python implementation includes an explicit test that modifies a future token and checks that earlier causal attention outputs remain unchanged.

### Cross-attention

Cross-attention connects the decoder to the encoder.

Its query comes from the decoder, while keys and values come from the encoder:

\[
Q=H_1W_Q
\]

\[
K=EW_K
\]

\[
V=EW_V
\]

This allows each decoder position to select relevant information from the encoded input sequence.

Self-attention and cross-attention therefore perform different operations.

| Mechanism | Query source | Key and value source |
|---|---|---|
| Encoder self-attention | Encoder | Encoder |
| Decoder self-attention | Decoder | Decoder |
| Decoder cross-attention | Decoder | Encoder |

## 5. Residual Connections

Residual connections combine the original representation with the output of a sublayer.

Their general form is:

\[
Y=X+F(X)
\]

Here, \(F(X)\) represents a transformation such as attention or feed-forward processing.

Residual connections preserve access to earlier representations while allowing subsequent layers to learn additional transformations.

### Why residual connections matter

Deep neural networks can experience optimization difficulties when information and gradients pass through many transformations.

Residual paths provide shorter information pathways between layers.

They also allow a sublayer to learn an incremental transformation instead of reconstructing the entire input representation.

### Dimension requirements

A residual addition requires compatible tensor dimensions.

For example:

\[
X\in\mathbb{R}^{n\times d}
\]

\[
F(X)\in\mathbb{R}^{n\times d}
\]

Therefore:

\[
X+F(X)\in\mathbb{R}^{n\times d}
\]

The Python, JavaScript, C++ and Java implementations explicitly validate residual dimensions.

The PostgreSQL implementation records residual connections and checks that their source and destination component dimensions match.

## 6. Layer Normalization

Layer normalization normalizes feature values independently for each token position.

For a feature vector \(x\) containing \(d\) values:

\[
\mu =
\frac{1}{d}\sum_{i=1}^{d}x_i
\]

\[
\sigma^2 =
\frac{1}{d}
\sum_{i=1}^{d}(x_i-\mu)^2
\]

The normalized representation is:

\[
\hat{x}_i =
\frac{x_i-\mu}
{\sqrt{\sigma^2+\epsilon}}
\]

Learnable scale and bias parameters produce:

\[
y_i=\gamma_i\hat{x}_i+\beta_i
\]

The parameter \(\epsilon\) prevents division by zero when the variance is very small.

### Layer normalization versus batch normalization

| Property | Layer normalization | Batch normalization |
|---|---|---|
| Normalization basis | Features within an example | Batch statistics |
| Dependence on batch size | No | Yes |
| Sequence-model suitability | Strong | Depends on architecture |
| Typical Transformer usage | Standard | Not the standard choice |

Layer normalization is especially useful for sequence models because its calculation does not depend on the number of examples in a batch.

### Pre-normalization and post-normalization

Two common arrangements are used in Transformer implementations.

**Post-normalization:**

\[
Y=\operatorname{LayerNorm}(X+F(X))
\]

**Pre-normalization:**

\[
Y=X+F(\operatorname{LayerNorm}(X))
\]

The five implementations use post-normalization.

The PostgreSQL schema records the normalization placement explicitly, making it possible to distinguish the two configurations in architecture metadata.

## 7. Position-Wise Feed-Forward Network

The feed-forward network applies the same learned transformation independently to each sequence position.

Its general structure is:

\[
FFN(x)=
W_2\operatorname{ReLU}(W_1x+b_1)+b_2
\]

The first projection expands the feature dimension:

\[
d_{\text{model}}\rightarrow d_{ff}
\]

The second projection restores the original dimension:

\[
d_{ff}\rightarrow d_{\text{model}}
\]

For a model dimension of 512 and feed-forward dimension of 2048:

\[
512\rightarrow2048\rightarrow512
\]

Attention combines information across positions. The feed-forward network transforms the resulting representation at each position.

The implementations use ReLU. The PostgreSQL metadata also supports GELU and SiLU as architectural activation choices.

## 8. Distinction Between Architectural Components

The components have related but different responsibilities.

| Component | Input | Operation | Output |
|---|---|---|---|
| Token embedding | Token ID | Lookup | Feature vector |
| Positional encoding | Position | Sinusoidal calculation | Position vector |
| Self-attention | Q, K, V from one sequence | Contextual information exchange | Attention representation |
| Causal attention | Target Q, K, V | Future-position restriction | Autoregressive representation |
| Cross-attention | Decoder Q, encoder K and V | Source-target interaction | Context-aware decoder representation |
| Residual connection | Original and transformed representations | Element-wise addition | Combined representation |
| Layer normalization | Combined features | Feature normalization | Normalized representation |
| Feed-forward network | Token representation | Two linear projections and activation | Transformed features |
| Output projection | Decoder representation | Vocabulary projection | Token logits |

A residual connection does not replace attention. Layer normalization does not perform token selection. Cross-attention does not replace decoder self-attention.

These mechanisms cooperate within each Transformer layer.

## 9. Python Implementation

**File:** `transformer_architecture.py`

The Python program provides a complete numerical inference model using only the standard library.

Its main components are:

| Class | Responsibility |
|---|---|
| `TransformerConfig` | Architecture parameters and validation |
| `ParameterInitializer` | Deterministic parameter initialization |
| `MultiHeadAttention` | Attention projection, head splitting and aggregation |
| `FeedForwardNetwork` | Position-wise feature transformation |
| `EncoderBlock` | Encoder attention and feed-forward processing |
| `DecoderBlock` | Masked attention and cross-attention |
| `Transformer` | Full encoder-decoder execution |

The implementation uses lists as matrix and vector representations.

Matrix multiplication is implemented directly. Softmax uses maximum subtraction to improve numerical stability.

The test suite checks:

- Encoder and decoder output dimensions.
- Vocabulary projection.
- Prediction generation.
- Cross-entropy calculation.
- Invalid configuration handling.
- Residual dimension validation.
- Causal attention behavior.

The cross-entropy function evaluates the output logits against target token identifiers.

The model parameters are initialized deterministically, but the program does not implement gradient calculation, backpropagation, optimizer updates or model training.

## 10. JavaScript Implementation

**File:** `transformer_architecture.js`

The JavaScript implementation provides an event-driven execution perspective.

It uses Node.js standard-library facilities rather than third-party numerical packages.

Its main engineering features include:

- `EventEmitter` for execution events.
- `Promise` and asynchronous inference.
- `Map`-independent array-based tensor operations.
- Explicit matrix validation.
- Layer-level event reporting.
- Exception propagation.
- Runtime execution measurements.

The `TransformerEngine` emits the following events:

| Event | Purpose |
|---|---|
| `inferenceStarted` | Reports the beginning of execution |
| `layer` | Reports encoder or decoder layer completion |
| `inferenceCompleted` | Reports successful inference |
| `inferenceFailed` | Reports execution failure |

The event system separates execution monitoring from numerical computation.

The implementation uses `setImmediate` to yield to the Node.js event loop before running inference. The matrix calculations themselves remain synchronous and CPU-bound.

The asynchronous interface should not be interpreted as parallel numerical computation.

The program verifies the result structure, finite output values and invalid input rejection.

## 11. C++17 Implementation

**File:** `transformer_architecture.cpp`

The C++ implementation emphasizes numerical operations, typed structures and explicit memory ownership.

Its primary components include:

- `Config` for architecture configuration.
- `MathEngine` for matrix operations.
- `Initializer` for deterministic parameter initialization.
- `DenseLayer` for learned projections.
- `MultiHeadAttention` for head-level processing.
- `EncoderBlock` and `DecoderBlock` for architectural composition.
- `Transformer` for complete inference.

The implementation uses `std::vector` for matrix and vector storage.

The attention implementation separates head splitting, attention calculation and head merging.

`AttentionType` distinguishes ordinary self-attention, causal self-attention and cross-attention.

Exceptions reject invalid tensor dimensions, incompatible residual connections and invalid token identifiers.

The program also tests invalid inputs and non-finite outputs.

This implementation uses ordinary double-precision arithmetic. It does not include SIMD kernels, GPU execution, distributed inference or specialized tensor memory layouts.

## 12. Java 17 Implementation

**File:** `TransformerArchitecture.java`

The Java implementation emphasizes enterprise-oriented separation of responsibilities.

Its domain types include:

- `ModelConfig`
- `InferenceResult`
- `Matrix`
- `ParameterInitializer`
- `LinearLayer`
- `LayerNormalization`
- `MultiHeadAttention`
- `FeedForwardNetwork`
- `EncoderLayer`
- `DecoderLayer`
- `TransformerService`

The `ModelConfig` record is immutable and validates architecture dimensions during construction.

`InferenceResult` provides immutable output collections.

The `Matrix` class encapsulates numerical storage and checks dimensions before matrix operations.

The `TransformerService` coordinates embedding, encoding, decoding and vocabulary projection.

The implementation separates architecture configuration, numerical operations and inference orchestration.

This structure is appropriate for studying how a Transformer can be represented as an enterprise software service.

It does not provide persistence, distributed execution, access control or a production model-serving API.

## 13. PostgreSQL Implementation

**File:** `transformer_architecture.sql`

The PostgreSQL implementation manages Transformer architecture definitions, experiment records and execution metadata.

It does not attempt to implement numerical tensor multiplication inside the database.

### Relational model

The principal relationships are:

| Table | Responsibility |
|---|---|
| `model_configurations` | Stores architecture dimensions |
| `architecture_layers` | Stores encoder and decoder layers |
| `architecture_components` | Stores individual layer components |
| `attention_configurations` | Stores attention settings |
| `residual_connections` | Records residual relationships |
| `normalization_configurations` | Stores normalization policies |
| `feed_forward_configurations` | Stores feed-forward dimensions |
| `experiments` | Tracks architecture experiments |
| `architecture_validations` | Stores validation decisions |
| `execution_runs` | Records inference and training executions |
| `execution_metrics` | Stores execution measurements |
| `model_checkpoints` | Tracks model checkpoint metadata |

### Database integrity

The schema uses primary keys, foreign keys, unique constraints and check constraints.

The model configuration table validates that the model dimension is divisible by the number of attention heads.

Residual connections must reference components belonging to the same layer and must have compatible dimensions.

Normalization dimensions must match the corresponding layer output dimension.

The experiment trigger enforces permitted experiment state transitions.

### Stored procedure

`validate_architecture` checks whether the registered encoder and decoder layer counts match the model configuration.

Validation results are stored separately from model configuration records.

This allows architecture definitions and validation outcomes to be examined independently.

### Reporting

The SQL script includes:

- Architecture overview.
- Layer and component retrieval.
- Configuration validation.
- Attention aggregation.
- Residual and normalization coverage.
- Experiment performance reporting.
- CTE-based identification of incomplete architectures.

The schema uses JSONB for extensible component metadata while retaining frequently queried architectural properties as typed relational columns.

Database roles and permissions must be configured separately in a production environment.

## 14. Numerical and Computational Considerations

Transformer computation becomes expensive as sequence length increases.

Let:

- \(n\) represent sequence length.
- \(d\) represent model dimension.
- \(h\) represent the number of attention heads.
- \(d_{ff}\) represent feed-forward dimension.

For a standard attention layer, the principal computational costs include:

| Operation | Approximate complexity |
|---|---|
| Query, key and value projections | \(O(nd^2)\) |
| Attention score calculation | \(O(n^2d)\) |
| Attention-weighted values | \(O(n^2d)\) |
| Feed-forward network | \(O(ndd_{ff})\) |

The attention score matrix requires:

\[
O(n^2)
\]

memory per head and per attention sequence.

For encoder self-attention, both queries and keys come from the source sequence.

For decoder self-attention, the target sequence is processed with a causal mask.

For cross-attention, the attention score dimensions depend on both source and target lengths.

### Practical optimization considerations

Production implementations commonly use:

- Batched matrix multiplication.
- GPU acceleration.
- Mixed-precision computation.
- Optimized attention kernels.
- Memory-efficient attention algorithms.
- Key-value caching during autoregressive inference.
- Efficient tensor allocation.
- Padding-aware batching.

These optimizations are outside the scope of the standard-library numerical engines.

## 15. Limitations of the Implementations

The programs demonstrate the forward computation of Transformer architectures.

They are not complete training frameworks.

The following capabilities are not implemented:

| Capability | Status |
|---|---|
| Token embedding lookup | Implemented |
| Sinusoidal positional encoding | Implemented |
| Multi-head attention | Implemented |
| Causal masking | Implemented |
| Encoder-decoder cross-attention | Implemented |
| Residual connections | Implemented |
| Layer normalization | Implemented |
| Feed-forward networks | Implemented |
| Vocabulary logits | Implemented |
| Basic output prediction | Implemented |
| Numerical validation | Implemented |
| Gradient backpropagation | Not implemented |
| Optimizer algorithms | Not implemented |
| Dataset training pipeline | Not implemented |
| Autoregressive generation loop | Not implemented |
| Beam search | Not implemented |
| GPU execution | Not implemented |
| Distributed training | Not implemented |
| Production checkpoint serialization | Not implemented |

The JavaScript and Java implementations use ordinary in-memory numerical structures. The C++ and Python implementations also use straightforward matrix operations.

The SQL checkpoint table stores metadata and storage references rather than the actual numerical tensor contents.

## 16. Execution Instructions

All five implementations are independent.

### Python

Save the first source file as `transformer_architecture.py`.

Run:

`python transformer_architecture.py`

No external Python packages are required.

### JavaScript

Save the second source file as `transformer_architecture.js`.

Run:

`node transformer_architecture.js`

Node.js 18 or later is required.

### C++17

Save the third source file as `transformer_architecture.cpp`.

Compile:

`g++ -std=c++17 -O2 -Wall -Wextra -pedantic transformer_architecture.cpp -o transformer_architecture`

Run:

`./transformer_architecture`

On Windows PowerShell, run:

`.\transformer_architecture.exe`

### Java 17

Save the fourth source file as `TransformerArchitecture.java`.

Compile:

`javac TransformerArchitecture.java`

Run:

`java TransformerArchitecture`

### PostgreSQL

Save the fifth source file as `transformer_architecture.sql`.

Execute:

`psql -U postgres -d postgres -f transformer_architecture.sql`

The database account requires permission to create the schema and database objects.

The script creates a dedicated `transformer_lab` schema and uses a transaction for database setup.

## 17. Educational Relationships

The central architectural relationship can be expressed as:

**Attention determines how sequence positions exchange information.**

**The encoder creates contextual source representations.**

**The decoder combines target-side information with encoder representations.**

**Residual connections preserve access to previous representations.**

**Layer normalization stabilizes feature values after architectural transformations.**

**Feed-forward networks transform each position's feature representation.**

Together, these mechanisms form the computational structure of the encoder-decoder Transformer.
