# Word Embeddings: Word2Vec, CBOW, Skip-Gram, GloVe and Contextual Representations

## 1. Introduction

Word embeddings are numerical representations of words in a continuous vector space. They convert discrete linguistic units into dense numerical vectors that can be processed by machine learning algorithms.

Traditional text processing represents words using symbolic identifiers or sparse representations such as one-hot encoding. These approaches do not directly express semantic similarity.

Word embeddings address this limitation by learning vector representations from patterns of word occurrence and contextual relationships.

For example, words such as `king`, `queen`, `royal` and `kingdom` may acquire related vector representations because they frequently appear in similar linguistic environments.

The implementations cover four major representation approaches:

| Approach | Main mechanism | Information captured |
|---|---|---|
| CBOW | Predict a center word from surrounding words | Local contextual relationships |
| Skip-Gram | Predict surrounding words from a center word | Word-to-context relationships |
| GloVe | Factorize weighted global co-occurrence statistics | Global statistical relationships |
| Contextual representations | Self-attention over token representations | Meaning dependent on surrounding tokens |

The five implementations use different engineering perspectives while maintaining consistent terminology.

## 2. Mathematical Foundations

### 2.1 One-hot representation

A vocabulary containing \(V\) words can represent each word using a vector of length \(V\).

For a vocabulary of five words:

\[
V = \{king, queen, man, woman, kingdom\}
\]

A one-hot vector for `king` could be:

\[
[1,0,0,0,0]
\]

Every word receives a unique position.

The main limitations are:

- High dimensionality.
- Sparse representations.
- No inherent semantic similarity.
- Increasing storage requirements with vocabulary size.

### 2.2 Dense word vectors

An embedding maps a vocabulary item to a vector of dimension \(d\).

\[
E: V \rightarrow \mathbb{R}^{d}
\]

For example:

\[
E(king) = [0.12,0.23,0.31,\ldots]
\]

Usually:

\[
d \ll |V|
\]

A 300-dimensional representation can describe a vocabulary containing hundreds of thousands of words without assigning each word a vocabulary-sized vector.

The embedding dimension is a model hyperparameter. Larger dimensions increase representational capacity, memory consumption and computational cost.

### 2.3 Distributional hypothesis

The distributional hypothesis states that words occurring in similar linguistic contexts tend to have related meanings.

For example:

- The king rules the kingdom.
- The queen rules the kingdom.
- The king holds power.
- The queen holds power.

The words `king` and `queen` share contextual patterns.

Embedding algorithms exploit these patterns to construct vector spaces in which related words can become geometrically close.

## 3. Word2Vec

Word2Vec is a family of predictive neural embedding methods introduced for learning distributed word representations.

Its two principal architectures are Continuous Bag of Words and Skip-Gram.

### 3.1 Continuous Bag of Words

CBOW predicts a target word using its surrounding context.

Consider:

`the king rules the kingdom`

For a target word such as `rules`, the surrounding context may be:

`king`, `the`, `kingdom`

The architecture combines context representations and predicts the center word.

Conceptually:

\[
h =
\frac{1}{C}
\sum_{i=1}^{C}v_{w_i}
\]

Where:

- \(C\) is the number of context words.
- \(v_{w_i}\) is an input embedding.
- \(h\) is the aggregated context representation.

The output layer estimates the probability of each vocabulary word:

\[
P(w_t \mid context)
=
\frac{\exp(u_{w_t}^{T}h)}
{\sum_{j=1}^{V}\exp(u_j^{T}h)}
\]

The objective is to maximize the probability of the correct target.

**Implementation**

- Python implements full-softmax CBOW training.
- JavaScript generates CBOW training examples.
- C++ generates a compact CBOW training dataset.
- Java provides typed CBOW training records.
- PostgreSQL stores target words and context identifiers.

CBOW generally provides efficient training because multiple context words contribute to one prediction.

### 3.2 Skip-Gram

Skip-Gram reverses the prediction direction.

It uses a center word to predict surrounding words.

For example:

`king → the, rules, kingdom`

Its objective is:

\[
\max \sum_{t=1}^{T}
\sum_{\substack{-c \leq j \leq c\\j\neq0}}
\log P(w_{t+j}\mid w_t)
\]

Where:

- \(T\) represents the number of token positions.
- \(c\) represents the context window.
- \(w_t\) represents the center word.
- \(w_{t+j}\) represents a context word.

Skip-Gram generates multiple prediction examples from a single center word.

**CBOW versus Skip-Gram**

| Property | CBOW | Skip-Gram |
|---|---|---|
| Input | Surrounding words | Center word |
| Prediction | Center word | Surrounding words |
| Training examples | One per usable position | Multiple per position |
| Context treatment | Aggregated | Individual predictions |
| Typical application | Efficient training | Learning detailed word-context relationships |

Both architectures use predictive objectives, but their training examples and information flow differ.

### 3.3 Softmax and negative sampling

The full-softmax probability distribution requires calculations across the vocabulary.

For a vocabulary of size \(V\), each prediction evaluates \(V\) output scores.

This becomes expensive for large vocabularies.

Negative sampling provides an alternative by training the model to distinguish observed word-context pairs from sampled negative pairs.

A common objective is:

\[
\log \sigma(v_w^T u_c)
+
\sum_{i=1}^{k}
\mathbb{E}_{n_i}
[
\log \sigma(-v_w^T u_{n_i})
]
\]

Where:

- \(k\) is the number of negative samples.
- \(\sigma\) is the sigmoid function.
- \(u_c\) is a positive context vector.
- \(u_{n_i}\) represents a negative context vector.

Negative sampling reduces the amount of output computation required per training example.

The supplied Python implementation uses full softmax for transparent mathematical behavior. It does not implement negative sampling.

## 4. GloVe: Global Vectors

GloVe is an unsupervised word representation method based on global word co-occurrence statistics.

Unlike predictive Word2Vec training, GloVe directly constructs and learns from a co-occurrence matrix.

### 4.1 Co-occurrence matrix

Let:

\[
X_{ij}
\]

represent the number of times context word \(j\) appears near center word \(i\).

A context window determines which neighboring tokens contribute to the matrix.

The implementations use inverse-distance weighting:

\[
X_{ij}
=
\sum_{k}
\frac{1}{|i-j|}
\]

for valid token positions within the selected window.

A neighboring token at distance one contributes more than a token at distance two.

The matrix can be represented as:

- A dense matrix for small vocabularies.
- A sparse matrix for larger vocabularies.
- A database relation containing only observed word pairs.

The supplied implementations use sparse representations.

### 4.2 GloVe objective

GloVe models the logarithm of co-occurrence counts using word vectors, context vectors and bias terms.

\[
J =
\sum_{i,j}
f(X_{ij})
\left(
w_i^T\tilde{w}_j+b_i+\tilde{b}_j
-\log X_{ij}
\right)^2
\]

Where:

- \(w_i\) is the center-word vector.
- \(\tilde{w}_j\) is the context vector.
- \(b_i\) and \(\tilde b_j\) are bias terms.
- \(X_{ij}\) is the co-occurrence count.
- \(f(X_{ij})\) is a weighting function.

The weighting function is commonly defined as:

\[
f(x)=
\begin{cases}
(x/x_{\max})^\alpha & x < x_{\max}\\
1 & x \geq x_{\max}
\end{cases}
\]

The supplied implementations use:

\[
x_{\max}=100,\quad \alpha=0.75
\]

These are configurable training parameters.

### 4.3 Optimization

The GloVe implementations perform stochastic gradient updates.

The prediction error is:

\[
e_{ij} =
f(X_{ij})
\left(
w_i^T\tilde{w}_j+b_i+\tilde b_j
-\log X_{ij}
\right)
\]

The word and context vectors are updated using the corresponding gradients.

The final word representation combines the learned center and context vectors:

\[
v_i=w_i+\tilde w_i
\]

This produces a single vector per vocabulary item.

### 4.4 Word2Vec and GloVe distinction

| Dimension | Word2Vec | GloVe |
|---|---|---|
| Learning approach | Predictive | Count-based objective |
| Primary training data | Word-context examples | Global co-occurrence statistics |
| Objective | Predict target or context | Reconstruct log co-occurrence |
| Context information | Local prediction examples | Aggregated global statistics |
| Main optimization | Predictive neural objective | Weighted least squares |
| Output | Dense word vectors | Dense word vectors |

Both methods produce static word embeddings. Neither inherently creates a different representation for every occurrence of the same word.

## 5. Contextual Representations

### 5.1 Static versus contextual embeddings

A static embedding assigns one vector to a vocabulary word.

For example:

\[
E(bank)=v
\]

The representation remains the same whether the word refers to a financial institution or the side of a river.

Contextual representations address this limitation.

Consider:

- She deposited money at the bank.
- They sat beside the river bank.

The word `bank` has different meanings in these sentences.

A contextual model uses surrounding tokens to produce occurrence-specific representations.

\[
h_t=f(w_1,w_2,\ldots,w_T)
\]

The output for a token depends on its sequence context.

### 5.2 Self-attention

Self-attention calculates relationships between token representations.

The standard scaled dot-product attention mechanism is:

\[
Attention(Q,K,V)
=
softmax\left(
\frac{QK^T}{\sqrt{d_k}}
\right)V
\]

Where:

- \(Q\) represents queries.
- \(K\) represents keys.
- \(V\) represents values.
- \(d_k\) is the key dimension.

Each token evaluates its relationship with other tokens and computes a weighted representation.

The implementation uses the original embeddings as queries, keys and values for an educational single-head attention mechanism.

### 5.3 Residual connections

The contextual encoder combines the attention output with the original token vector:

\[
h_t^{contextual}
=
e_t+Attention(e_t,E,E)
\]

This preserves the original token signal while incorporating surrounding information.

### 5.4 Transformer distinction

The contextual implementations demonstrate self-attention, not a complete pretrained Transformer.

A production Transformer generally includes:

- Learned query, key and value projections.
- Multiple attention heads.
- Positional representations.
- Feed-forward neural networks.
- Layer normalization.
- Residual connections.
- Multiple stacked encoder or decoder layers.
- Large-scale model training.

The implementations do not claim pretrained language-model performance.

## 6. Implementation Architecture

### 6.1 Python implementation

The Python implementation provides the primary mathematical learning model.

| Component | Responsibility |
|---|---|
| `TrainingConfig` | Validates hyperparameters |
| `TextCorpus` | Tokenization, vocabulary and encoding |
| `Word2Vec` | CBOW and Skip-Gram optimization |
| `GloVe` | Weighted co-occurrence factorization |
| `ContextualEncoder` | Single-head contextual attention |
| `nearest_words` | Cosine similarity retrieval |
| `run_tests` | End-to-end validation |

Important implementation decisions:

- Standard-library-only execution.
- Deterministic random initialization.
- Dictionary-based sparse co-occurrence storage.
- Full-softmax Word2Vec.
- Stochastic GloVe optimization.
- Residual contextual representations.

The Python implementation trains CBOW and Skip-Gram independently and evaluates GloVe vectors.

The full-softmax implementation is intended for small learning corpora. Its computational cost is unsuitable for very large vocabularies.

### 6.2 JavaScript implementation

The JavaScript implementation emphasizes event-driven and asynchronous processing.

| Component | Responsibility |
|---|---|
| `Vocabulary` | Frequency-based vocabulary construction |
| `CooccurrenceMatrix` | Sparse global statistics |
| `RandomGenerator` | Reproducible random operations |
| `EmbeddingModel` | GloVe optimization and Word2Vec examples |
| `ContextualEncoder` | Context-dependent representations |
| `processCorpus` | Asynchronous document processing |

The `EventEmitter` publishes training epoch information.

This separates optimization from monitoring.

The asynchronous corpus processor uses an async generator, allowing consumers to process documents incrementally.

This is useful when a corpus cannot be loaded entirely into memory.

The JavaScript implementation trains GloVe vectors and generates CBOW and Skip-Gram examples. It does not independently optimize the Word2Vec examples.

### 6.3 C++17 implementation

The C++ implementation emphasizes efficient domain modeling and numerical computation.

| Component | Responsibility |
|---|---|
| `Configuration` | Hyperparameter validation |
| `Corpus` | Tokenization and indexed vocabulary |
| `CooccurrenceBuilder` | Sparse co-occurrence construction |
| `Word2VecDataset` | CBOW and Skip-Gram example generation |
| `GloveModel` | GloVe training |
| `ContextualAttention` | Contextual vector calculation |

Implementation characteristics:

- `unordered_map` for vocabulary lookup.
- `map` for ordered sparse co-occurrence accumulation.
- `vector` for dense numerical representations.
- `mt19937` for reproducible randomization.
- STL algorithms for sorting and aggregation.
- Exceptions for invalid data and training failures.

The implementation uses C++ value semantics to preserve original vectors during simultaneous gradient updates.

This prevents one vector update from incorrectly affecting the gradient calculation for the other vector.

### 6.4 Java 17 implementation

The Java implementation models an enterprise embedding pipeline.

| Component | Responsibility |
|---|---|
| `TrainingPolicy` | Immutable training configuration |
| `CorpusService` | Corpus and vocabulary management |
| `CooccurrenceService` | Statistical feature construction |
| `GloveService` | Numerical optimization |
| `ContextualService` | Contextual attention |
| `EvaluationService` | Similarity-based evaluation |
| `EmbeddingPipeline` | Pipeline state management |

Java records provide immutable domain structures.

The pipeline has explicit states:

`CREATED → VALIDATED → VOCABULARY_BUILT → TRAINING → COMPLETED`

Failures move the pipeline to `FAILED`.

Invalid state transitions raise exceptions.

This approach is useful in enterprise processing systems where data validation, model execution and operational monitoring must remain separate.

### 6.5 PostgreSQL implementation

The PostgreSQL implementation models persistent storage and analytical operations.

Its relational architecture separates the corpus, vocabulary, training process and learned representations.

| Table | Purpose |
|---|---|
| `corpora` | Corpus metadata |
| `documents` | Original text documents |
| `vocabulary` | Token identifiers and frequencies |
| `token_occurrences` | Token positions |
| `embedding_models` | Model configurations and status |
| `training_examples` | CBOW and Skip-Gram examples |
| `cooccurrence_counts` | Sparse GloVe statistics |
| `embedding_vectors` | Learned numerical vectors |
| `training_metrics` | Epoch-level measurements |
| `model_evaluations` | Evaluation results |

The database also implements:

- Primary and foreign keys.
- Unique constraints.
- Frequency and dimension checks.
- Indexes for retrieval.
- Triggers for embedding dimension validation.
- Model lifecycle validation.
- A reusable co-occurrence function.
- A GloVe weighting function.
- A co-occurrence refresh procedure.
- Analytical reporting views.

The SQL demonstration inserts illustrative embedding values to verify storage and dimensional integrity. These values are not claimed to be the result of model training.

The SQL schema stores vectors using PostgreSQL `REAL[]`. It does not implement the numerical gradient optimization performed by the application programs.

## 7. Vocabulary and Preprocessing

Vocabulary construction is a foundational step in all embedding methods.

A typical processing sequence is:

Corpus documents
→ Text normalization
→ Tokenization
→ Frequency counting
→ Minimum-frequency filtering
→ Vocabulary indexing
→ Integer encoding
→ Context-window generation

### 7.1 Tokenization

Tokenization converts text into individual linguistic units.

Example:

`Machine learning uses neural networks`

Becomes:

`machine`, `learning`, `uses`, `neural`, `networks`

The implementations use lowercase alphabetic tokenization.

This is deliberately simple and does not include:

- Lemmatization.
- Stemming.
- Subword segmentation.
- Language-specific morphological analysis.
- Advanced punctuation handling.

### 7.2 Vocabulary indexing

Each retained token receives a unique integer identifier.

For example:

| Token | Identifier |
|---|---:|
| embeddings | 0 |
| king | 1 |
| kingdom | 2 |
| learning | 3 |
| neural | 4 |

The identifiers provide compact access to embedding matrices.

A vocabulary of size \(V\) and embedding dimension \(d\) requires approximately:

\[
V \times d
\]

floating-point values for one embedding matrix.

### 7.3 Minimum frequency

Rare words can introduce noisy or unreliable statistics.

A minimum-frequency threshold removes tokens that occur too infrequently.

The threshold must be selected carefully because aggressive filtering can remove important technical terms, names and domain-specific vocabulary.

### 7.4 Context window

A context window defines the number of surrounding positions considered during training.

For:

`the king rules the kingdom`

A window size of two allows each token to use neighboring tokens up to two positions away.

Small windows emphasize local relationships.

Larger windows capture broader contextual associations but increase the number of training pairs and co-occurrence entries.

## 8. Similarity and Evaluation

### 8.1 Cosine similarity

Cosine similarity measures the angular relationship between two vectors.

\[
cos(A,B)=
\frac{A\cdot B}{\|A\|\|B\|}
\]

Its typical range for finite nonzero vectors is:

\[
-1 \leq cos(A,B) \leq 1
\]

Interpretation:

- Values near 1 indicate similar vector directions.
- Values near 0 indicate weak directional similarity.
- Values near -1 indicate opposing directions.

The implementations use cosine similarity to retrieve nearest vocabulary words.

### 8.2 Nearest-neighbor retrieval

Given a query word, the evaluation process:

1. Retrieves its vocabulary identifier.
2. Retrieves its embedding vector.
3. Calculates cosine similarity against other vocabulary vectors.
4. Excludes the query word itself.
5. Sorts the candidates.
6. Returns the highest-scoring words.

For small vocabularies, direct comparison is practical.

For large vocabularies, approximate nearest-neighbor indexing can reduce search cost.

### 8.3 Evaluation limitations

High cosine similarity does not necessarily imply correct semantic understanding.

Word embeddings can encode:

- Frequency effects.
- Syntactic similarity.
- Semantic associations.
- Domain-specific relationships.
- Social and historical biases present in training data.

More complete evaluation may include:

- Word similarity benchmarks.
- Word analogy tasks.
- Semantic relatedness datasets.
- Intrinsic embedding evaluation.
- Downstream classification.
- Named entity recognition.
- Information retrieval.
- Human evaluation.

The supplied examples demonstrate similarity computation rather than claiming benchmark performance.

## 9. Static and Contextual Representation Comparison

| Property | Word2Vec | GloVe | Contextual attention |
|---|---|---|---|
| Representation | Static | Static | Context-dependent |
| Training information | Prediction examples | Co-occurrence counts | Sequence relationships |
| Repeated word representation | Same learned vector | Same learned vector | May differ by occurrence |
| Context sensitivity | During training | Through global statistics | During representation |
| Vocabulary dependency | Explicit vocabulary | Explicit vocabulary | Tokenizer and model dependent |
| Typical architecture | Shallow predictive network | Weighted factorization | Attention-based neural network |

Static embeddings are computationally simpler and often useful for lightweight NLP systems.

Contextual representations offer greater flexibility for ambiguous language because token meaning is conditioned on its surrounding sequence.

## 10. Complexity and Performance

Let:

- \(N\) = total number of tokens.
- \(V\) = vocabulary size.
- \(d\) = embedding dimension.
- \(c\) = context-window size.
- \(E\) = number of observed co-occurrence pairs.
- \(T\) = number of training epochs.

| Operation | Approximate computational complexity |
|---|---|
| Tokenization | \(O(N)\) |
| Vocabulary construction | \(O(N + V\log V)\) |
| Co-occurrence generation | \(O(Nc)\) |
| CBOW example generation | \(O(Nc)\) |
| Skip-Gram example generation | \(O(Nc)\) |
| Full-softmax prediction | \(O(Vd)\) per example |
| GloVe training | \(O(TEd)\) |
| Cosine comparison against vocabulary | \(O(Vd)\) per query |
| Single-head contextual attention | \(O(L^2d)\) |

Here, \(L\) represents the input sequence length.

### Memory requirements

The principal embedding matrix requires:

\[
O(Vd)
\]

The full co-occurrence matrix can require:

\[
O(V^2)
\]

if stored densely.

A sparse representation requires memory proportional to the number of observed pairs:

\[
O(E)
\]

The supplied implementations use sparse co-occurrence storage.

Contextual attention requires an attention-score matrix with:

\[
O(L^2)
\]

elements.

This becomes expensive for long sequences.

## 11. Validation and Failure Handling

The implementations include checks for:

- Empty corpora.
- Empty documents.
- Invalid dimensions.
- Invalid context windows.
- Invalid learning rates.
- Unknown tokens.
- Empty co-occurrence matrices.
- Invalid vector dimensions.
- Invalid token identifiers.
- Invalid training configurations.
- Missing evaluation targets.

Additional production safeguards should include:

- Input document size limits.
- Maximum vocabulary limits.
- Memory budgets.
- Training timeouts.
- Model checkpointing.
- Dataset versioning.
- Training-data access controls.
- Numerical stability monitoring.
- Reproducible model configuration.
- Validation on independent datasets.

A production embedding service should not silently substitute invalid or missing vectors.

## 12. Database Integrity and Data Governance

The PostgreSQL design separates raw documents from derived training information.

This separation allows a corpus to be independently audited and reprocessed.

The database enforces:

**Referential integrity**

Every token occurrence refers to an existing document and vocabulary entry.

**Vector integrity**

Every stored vector must match its registered model dimension.

**Training lifecycle integrity**

Completed and failed model states cannot be silently reopened.

**Uniqueness**

A vocabulary token has one identifier per corpus. A model cannot contain duplicate representations for the same token and context key.

**Performance**

Indexes support vocabulary lookup, document retrieval, training reports and co-occurrence queries.

For large-scale production systems, additional controls should address:

- Encryption at rest.
- Access permissions.
- Dataset provenance.
- Personally identifiable information.
- Data retention.
- Model versioning.
- Training-data licensing.
- Audit logging.
- Backup and recovery.

## 13. Practical Applications

Word embeddings are applicable to several natural language processing tasks.

| Application | Role of embeddings |
|---|---|
| Semantic search | Retrieve documents with related meaning |
| Text classification | Convert words into numerical features |
| Recommendation systems | Represent descriptions and user interests |
| Information retrieval | Compare query and document representations |
| Sentiment analysis | Provide linguistic feature representations |
| Question answering | Support contextual language representations |
| Document clustering | Group semantically related documents |
| Named entity processing | Supply learned linguistic features |

Word2Vec and GloVe are useful when a compact static representation is sufficient.

Contextual representations are more suitable when word meaning depends strongly on sentence structure and surrounding language.

## 14. Implementation Limitations

The five implementations are educational reference systems rather than production-scale pretrained embedding services.

| Implementation | Important limitation |
|---|---|
| Python | Full-softmax Word2Vec and simplified optimization |
| JavaScript | Generates Word2Vec examples but trains GloVe |
| C++17 | Trains GloVe and generates Word2Vec datasets |
| Java 17 | Provides enterprise pipeline structure and GloVe training |
| PostgreSQL | Stores training data and model artifacts but does not train neural embeddings |

The contextual encoders use a simplified single-head attention calculation.

They do not include learned projection matrices, positional encodings or Transformer training.

The corpora are small demonstration datasets. Their learned vectors should not be interpreted as reliable representations of natural language.

The database's illustrative vector record exists to demonstrate storage validation, not model accuracy.

## 15. Key Technical Distinctions

The four approaches solve related but different representation problems.

**Word2Vec** learns vectors through predictive relationships between words and their contexts.

**CBOW** predicts a center word from surrounding words.

**Skip-Gram** predicts surrounding words from a center word.

**GloVe** learns vectors by reconstructing global co-occurrence statistics through a weighted objective.

**Contextual representations** calculate token representations using the surrounding sequence, allowing the same word to receive different representations in different contexts.

These mechanisms should not be treated as interchangeable. Their objectives, data structures, optimization procedures and representation properties differ.

The implementations make these distinctions explicit through independent training components, domain models, numerical procedures and persistent database structures.
