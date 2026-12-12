# LLM Architecture Simulator

## 1. Project Overview

This project implements a miniature decoder-only Large Language Model (LLM) architecture using five independent programming implementations:

1. Python 3
2. JavaScript (Node.js)
3. C++17
4. Java 17
5. PostgreSQL

The objective is to demonstrate the fundamental components of Transformer-based language models and their interaction during a forward pass.

The implementations use the same vocabulary, dimensions, deterministic weights, mathematical operations, and prediction procedure.

This is an educational Transformer simulator, not a pretrained language model.

## 2. Problem Statement

Large Language Models process text by converting it into numerical representations and passing these representations through multiple neural network layers.

The architecture contains several important components:

- Tokens represent discrete units of text.
- Embeddings convert token IDs into numerical vectors.
- Positional embeddings represent token positions.
- Attention identifies relationships between tokens.
- Transformer blocks combine attention and feed-forward computation.
- MLP layers transform contextual representations.
- Output logits represent scores for possible next tokens.

The project implements these operations using a small vocabulary and a four-dimensional embedding space.

## 3. Architecture

The simulator follows this processing pipeline:

Input Text
→ Tokenization
→ Token IDs
→ Token Embeddings
→ Positional Embeddings
→ Causal Self-Attention
→ Residual Connection
→ Layer Normalization
→ MLP Feed-Forward Network
→ Residual Connection
→ Layer Normalization
→ Output Projection
→ Logits
→ Next-Token Prediction

### 3.1 Tokenization

Tokenization converts text into numerical token identifiers.

The simulator uses this vocabulary:

| Token ID | Token |
|---:|---|
| 0 | the |
| 1 | model |
| 2 | learns |
| 3 | language |
| 4 | data |
| 5 | ai |
| 6 | transformer |
| 7 | token |

For example:

Input:

the model learns language

Output:

[0, 1, 2, 3]

Unknown tokens are rejected rather than silently assigned an incorrect identifier.

### 3.2 Token Embeddings

An embedding converts each discrete token identifier into a continuous numerical vector.

The embedding dimension is four.

The token embedding is generated using a deterministic mathematical formula:

E(t,d) = 0.1 × (((t+1)(d+2) mod 7) - 3)

Where:

- t represents the token ID.
- d represents the embedding dimension.

This provides reproducible numerical representations without downloading a pretrained embedding model.

### 3.3 Positional Embeddings

Transformers require positional information because attention alone does not inherently encode token order.

The simulator adds positional information to each token embedding.

P(p,d) = 0.05 × (((p+2)(d+1) mod 5) - 2)

Where:

- p represents the token position.
- d represents the embedding dimension.

The final input representation is:

X = E + P

### 3.4 Transformer Blocks

A Transformer block combines two major operations:

1. Multi-token attention processing.
2. Feed-forward neural network processing.

This project implements one simplified Transformer block.

The implementation uses one attention head and four-dimensional vectors.

### 3.5 Self-Attention

Self-attention allows tokens to obtain contextual information from other tokens.

The standard scaled dot-product attention equation is:

Attention(Q,K,V) = softmax(QKᵀ / √dₖ)V

Where:

- Q represents queries.
- K represents keys.
- V represents values.
- dₖ represents the key dimension.

For simplicity, this educational implementation uses the input vectors directly as Q, K, and V. The learned projection matrices normally used to generate Q, K, and V are omitted.

#### Causal Attention Masking

The simulator implements causal attention.

A token can attend to:

- Itself.
- Previous tokens.

A token cannot attend to future tokens.

This is essential for autoregressive next-token prediction.

For a sequence containing four tokens, the permitted attention structure is:

| Query position | Accessible positions |
|---|---|
| 1 | 1 |
| 2 | 1, 2 |
| 3 | 1, 2, 3 |
| 4 | 1, 2, 3, 4 |

The implementation avoids calculating attention scores for future positions.

### 3.6 Residual Connections

Residual connections preserve information from earlier representations.

The attention sublayer uses:

Y = LayerNorm(X + Attention(X))

The MLP sublayer uses:

Z = LayerNorm(Y + MLP(Y))

These connections help maintain information flow through deeper Transformer architectures.

### 3.7 Layer Normalization

Layer normalization standardizes the values within each token representation.

The equations are:

Mean = Sum(X) / d

Variance = Sum((X - Mean)²) / d

Normalized = (X - Mean) / √(Variance + ε)

The implementation uses:

ε = 0.00001

The simulator uses unit scaling and zero bias for normalization.

### 3.8 MLP Feed-Forward Network

The MLP transforms each token representation independently.

It contains:

1. First linear transformation.
2. ReLU activation.
3. Second linear transformation.

The mathematical structure is:

MLP(X) = ReLU(XW₁)W₂

The hidden dimension is four.

The weights are generated deterministically using identical formulas in all five implementations.

### 3.9 Output Logits

After the Transformer block processes the input, the final token representation is projected onto the vocabulary.

The simulator uses the token embedding vectors as the output projection weights.

Logit(t) = Z · E(t,0)

The resulting eight logits represent scores for all vocabulary tokens.

The highest-scoring token is selected using greedy decoding.

This prediction is a mathematical output of the demonstration model, not a claim about natural-language correctness.

## 4. Implementation Details

### Python

File: `llm_architecture.py`

Technical characteristics:

- Python 3 compatible.
- Uses standard-library mathematical operations.
- Uses lists for vector and sequence representations.
- Uses functions for individual architecture components.
- Includes exception handling.
- Uses stable softmax computation.

Execution:

python llm_architecture.py

Custom input:

python llm_architecture.py the model learns language

### JavaScript

File: `llm_architecture.js`

Technical characteristics:

- Native JavaScript.
- Runs using Node.js.
- Uses arrays for vector representations.
- Uses modular functions for Transformer operations.
- Includes input validation.
- Exports reusable architecture functions.

Execution:

node llm_architecture.js

Custom input:

node llm_architecture.js the model learns language

### C++17

File: `llm_architecture.cpp`

Technical characteristics:

- Uses C++17.
- Uses `std::array` for fixed-size vectors.
- Uses `std::vector` for token sequences.
- Uses `std::unordered_map` for vocabulary lookup.
- Uses standard mathematical functions.
- Includes exception handling.

Compilation:

g++ -std=c++17 -O2 -Wall -Wextra -pedantic llm_architecture.cpp -o llm_architecture

Execution:

./llm_architecture

Custom input:

./llm_architecture the model learns language

On Windows:

g++ -std=c++17 -O2 -Wall -Wextra -pedantic llm_architecture.cpp -o llm_architecture.exe

.\llm_architecture.exe the model learns language

### Java 17

File: `Main.java`

Technical characteristics:

- Uses Java 17.
- Uses primitive double arrays.
- Uses ArrayList for sequence processing.
- Uses standard Java mathematical functions.
- Uses Locale.ROOT for consistent token normalization.
- Includes validation and exception handling.

Compilation:

javac Main.java

Execution:

java Main

Custom input:

java Main the model learns language

### PostgreSQL

File: `llm_architecture.sql`

Technical characteristics:

- Compatible with PostgreSQL 14 and later.
- Uses a dedicated database schema.
- Uses relational vocabulary storage.
- Implements vector operations using PostgreSQL arrays.
- Uses PL/pgSQL functions for numerical computation.
- Uses deterministic mathematical formulas.
- Includes input validation and database constraints.
- Uses a transaction for schema and function setup.

Execution:

psql -U postgres -d your_database -f llm_architecture.sql

Run the model:

SELECT *
FROM llm_simulator.forward('the model learns language');

The database implementation returns:

- Token IDs.
- Output logits.
- Predicted token.

## 5. Input Validation and Error Handling

All implementations apply consistent validation rules.

| Validation | Expected behavior |
|---|---|
| Empty input | Reject |
| Unknown vocabulary token | Reject |
| More than 32 tokens | Reject |
| Invalid token ID | Reject |
| Invalid embedding position | Reject |
| Empty softmax input | Reject |
| Invalid softmax normalization | Reject |
| Incorrect vector dimension | Reject |

Additional considerations:

- Text is normalized to lowercase.
- Token boundaries are determined by whitespace.
- Vocabulary lookups are restricted to predefined tokens.
- Numerical softmax computation subtracts the maximum score to improve stability.
- No external input is evaluated as executable code.

## 6. Complexity Analysis

Let:

- n = number of input tokens.
- d = embedding dimension.
- h = MLP hidden dimension.
- V = vocabulary size.

### Tokenization

Each token requires a vocabulary lookup.

With a hash-based vocabulary:

Expected time complexity: O(n)

### Embedding Generation

Each token requires d embedding operations.

Time complexity: O(nd)

### Self-Attention

Each token attends to itself and preceding tokens.

The number of attention scores is:

n(n+1)/2

Computing dot products requires O(d) operations per score.

Time complexity: O(n²d)

Attention storage: O(n²) if the complete attention matrix is retained.

The implementation avoids retaining the complete attention matrix.

### MLP

Each token passes through two linear transformations.

Time complexity:

O(n(dh + hd))

For h = d:

O(nd²)

### Output Projection

The final representation is compared with all vocabulary embeddings.

Time complexity:

O(Vd)

### Overall Time Complexity

The complete simplified implementation has:

O(n²d + ndh + Vd)

For the configured small dimensions, causal attention is the main sequence-dependent computational component.

### Space Complexity

The implementation stores:

- Token IDs.
- Input embeddings.
- Attention outputs.
- Normalized representations.
- Encoded representations.

Space complexity:

O(nd + n²)

The O(n²) term represents the potential storage of attention weights. The current implementation computes attention one position at a time, so it does not retain a complete attention matrix.

## 7. Cross-Language Consistency

All five implementations use the same:

- Eight-token vocabulary.
- Four-dimensional embeddings.
- Positional embedding formula.
- One causal attention head.
- Attention scaling factor.
- Softmax calculation.
- Layer normalization epsilon.
- MLP dimensions.
- ReLU activation.
- Deterministic weight-generation formulas.
- Residual connection structure.
- Output projection.
- Greedy prediction method.

Small floating-point differences may occur because programming languages and database engines can use different numerical evaluation details.

The predicted token should remain consistent for ordinary test inputs unless numerical scores are extremely close.

## 8. Testing

### Test 1: Standard Input

Input:

the model learns language

Expected token IDs:

[0, 1, 2, 3]

Expected behavior:

- Successful tokenization.
- Four embedding vectors.
- Causal attention execution.
- MLP execution.
- Eight output logits.
- One predicted token.

### Test 2: Short Input

Input:

ai

Expected token IDs:

[5]

Expected behavior:

- Single-token causal attention.
- Valid output representation.
- Eight output logits.

### Test 3: Different Vocabulary

Input:

data transformer token

Expected token IDs:

[4, 6, 7]

Expected behavior:

Successful forward pass.

### Test 4: Invalid Vocabulary

Input:

the computer learns

Expected behavior:

An unknown-token validation error.

### Test 5: Empty Input

Input:

An empty string.

Expected behavior:

An input validation error.

### Test 6: Maximum Sequence Length

Input:

A sequence containing 32 valid vocabulary tokens.

Expected behavior:

Successful processing.

A sequence containing 33 valid tokens must be rejected.

## 9. Technical Limitations

This project intentionally implements a small educational architecture.

It does not implement:

- A pretrained language model.
- Learned model parameters.
- Learned query, key, and value projection matrices.
- Multiple attention heads.
- Multiple Transformer blocks.
- A tokenizer such as BPE or WordPiece.
- Dropout.
- Training and backpropagation.
- Gradient descent.
- GPU acceleration.
- KV caching.
- Beam search.
- Sampling-based decoding.
- Real-world language understanding.

The vocabulary and weights are deliberately small and deterministic.

The simulator demonstrates the mathematical flow of Transformer inference rather than the capabilities of production LLMs.

## 10. Security and Engineering Considerations

The implementations follow basic software engineering practices:

1. Validate inputs before numerical processing.
2. Restrict token IDs to valid vocabulary entries.
3. Enforce a maximum sequence length.
4. Avoid arbitrary code execution.
5. Use stable softmax calculations.
6. Use explicit numerical dimensions.
7. Separate architecture operations into reusable functions.
8. Handle invalid input through controlled exceptions.
9. Use PostgreSQL constraints and schema isolation.
10. Avoid external runtime dependencies.

The SQL script should be executed using a database account with appropriate schema and function creation permissions.

## 11. Learning Outcomes

After completing this project, learners should be able to explain:

1. How text becomes tokens.
2. How token IDs become embedding vectors.
3. Why positional information is required.
4. How query, key, and value representations are used conceptually.
5. How scaled dot-product attention works.
6. Why causal masking is necessary for autoregressive generation.
7. How residual connections preserve information.
8. How layer normalization operates.
9. How MLP layers transform token representations.
10. How output logits support next-token prediction.
11. How the same neural-network computation can be implemented in different programming languages.
12. How relational databases can represent and execute small numerical models.

## 12. Conclusion

This project provides five independent implementations of a common miniature Transformer inference pipeline.

It connects the fundamental concepts of LLM architecture with practical programming, mathematical operations, database functions, input validation, and computational complexity.

The resulting implementations provide a foundation for studying larger architectures such as GPT-style decoder-only Transformers, multi-head attention systems, and production-scale language models.
