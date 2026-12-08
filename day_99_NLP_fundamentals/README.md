# NLP Fundamentals

## Technical Scope

This project implements four foundational Natural Language Processing components:

1. Tokenization
2. Vocabulary construction and token indexing
3. Numerical embedding representations
4. Statistical language modeling

The implementations use Python, JavaScript, C++17, Java 17, and PostgreSQL. Each implementation provides an independent representation of the NLP workflow.

## NLP Processing Architecture

The processing pipeline follows this sequence:

Raw Text
    |
    v
Tokenization
    |
    v
Token Sequence
    |
    v
Vocabulary Construction
    |
    v
Integer Token Identifiers
    |
    v
Embedding Representation
    |
    v
Language Model
    |
    v
Probability Estimation
    |
    v
Next-Token Prediction and Evaluation

Each component has a distinct responsibility.

## Tokenization

Tokenization divides text into smaller units called tokens.

A token may represent:

- A complete word
- A number
- A punctuation mark
- A subword unit
- A special sequence marker

For example, the sentence:

Natural language processing is useful.

Produces the token sequence:

natural
language
processing
is
useful
.

### Tokenization mechanisms

The implementations use regular expressions or character scanning to identify tokens.

The Python and JavaScript implementations recognize alphabetic sequences, contractions, decimal numbers, and punctuation.

The C++ implementation uses character classification and sequential scanning.

The Java implementation uses Unicode-aware regular expressions.

The PostgreSQL implementation uses regular-expression matching and stores token positions in a relational table.

### Token positions

A token position identifies the token's location within a document.

Positions are important because language modeling depends on token order.

A document containing the tokens:

natural, language, processing

must preserve that sequence rather than treating the tokens as an unordered collection.

### Tokenization limitations

The demonstration tokenizers are word-oriented. They do not implement a complete linguistic tokenizer.

They do not fully address:

- Complex multilingual segmentation
- Unicode normalization
- Context-sensitive contractions
- Subword segmentation
- Language-specific morphology
- Specialized scientific notation

Production NLP systems may use sentence-piece, byte-pair encoding, or WordPiece tokenization.

## Vocabulary Construction

A vocabulary is a controlled collection of recognized tokens.

It maps token strings to integer identifiers.

Example:

| Token | Identifier |
|---|---:|
| `<PAD>` | 0 |
| `<UNK>` | 1 |
| `<BOS>` | 2 |
| `<EOS>` | 3 |
| language | 4 |
| processing | 5 |
| tokenization | 6 |

### Special tokens

| Token | Purpose |
|---|---|
| `<PAD>` | Fills unused positions in fixed-length sequences |
| `<UNK>` | Represents tokens outside the vocabulary |
| `<BOS>` | Marks the beginning of a sequence |
| `<EOS>` | Marks the end of a sequence |

Special tokens allow models to distinguish ordinary text from structural information.

### Frequency-based vocabulary construction

Vocabulary construction follows these operations:

1. Count token occurrences.
2. Apply a minimum-frequency threshold.
3. Sort tokens by frequency.
4. Apply a maximum vocabulary size.
5. Assign integer identifiers.
6. Map unrecognized tokens to `<UNK>`.

The implementations use hash maps, dictionaries, and relational indexes for efficient token lookup.

Frequency ordering provides deterministic tie-breaking through alphabetical ordering in the Python, JavaScript, C++, and Java implementations.

### Vocabulary trade-offs

A larger vocabulary reduces the number of unknown tokens but increases memory requirements.

A smaller vocabulary reduces storage and model complexity but may discard useful distinctions.

The minimum-frequency threshold controls whether rare tokens are retained.

The maximum vocabulary size limits memory consumption and downstream model dimensions.

## Numerical Token Representations

Machine learning models operate on numerical representations rather than raw strings.

Vocabulary identifiers provide discrete numerical labels.

For example:

language -> 4
processing -> 5
tokenization -> 6

These identifiers do not represent semantic similarity.

The numerical distance between identifiers 4 and 5 has no linguistic meaning.

### Embeddings

An embedding maps a token to a numerical vector.

For a dimension of 32, each token receives a vector containing 32 floating-point values.

Example representation:

language -> [0.12, -0.31, 0.08, ...]

The implementations use deterministic SHA-256-based projections to demonstrate:

- Vector generation
- Dimension management
- Vector normalization
- Embedding caching
- Cosine similarity

These vectors are demonstration representations. They are not trained semantic embeddings.

### Cosine similarity

Cosine similarity measures the angular relationship between two vectors.

The mathematical expression is:

cosine(A, B) = (A · B) / (||A|| × ||B||)

Interpretation:

| Value | Interpretation |
|---|---|
| 1 | Same direction |
| 0 | Orthogonal vectors |
| -1 | Opposite directions |

The implementations validate vector dimensions and handle zero-length vectors.

### Actual semantic embeddings

Production semantic embeddings generally require learned parameters.

Common approaches include:

- Word2Vec
- GloVe
- FastText
- Transformer-based contextual embeddings

Word2Vec learns word representations using surrounding linguistic context.

GloVe learns representations from global word co-occurrence statistics.

FastText incorporates character-level subword information.

Transformer models produce contextual representations in which a token's representation can depend on its surrounding sequence.

A deterministic hash projection cannot reproduce these learned semantic relationships.

## Language Modeling

A language model estimates the probability of a sequence of tokens.

It can also estimate which token is likely to follow a given context.

The implementations use a statistical bigram language model.

A bigram represents two consecutive tokens.

For example:

natural language
language processing
processing models

Each pair contributes to a conditional probability estimate.

### Conditional probability

The bigram model estimates:

P(current | previous)

The maximum-likelihood estimate is:

P(current | previous) =
count(previous, current) / count(previous)

The demonstration implementations use additive smoothing.

The smoothed probability is:

P(current | previous) =
(count(previous, current) + alpha) /
(count(previous) + alpha × V)

Where:

- `alpha` is the smoothing parameter.
- `V` is the vocabulary size.
- `count(previous, current)` is the observed bigram frequency.
- `count(previous)` is the number of transitions from the preceding token.

Smoothing assigns nonzero probabilities to unseen token transitions.

The special boundary tokens allow the model to represent sentence beginnings and endings.

### Next-token prediction

Next-token prediction evaluates candidate vocabulary tokens using their conditional probabilities.

Candidates are sorted by descending probability.

The implementations return the highest-probability candidates.

This is statistical prediction rather than grammatical reasoning.

### Sentence probability

A sentence probability is calculated by multiplying the conditional probabilities of its successive token transitions.

To avoid numerical underflow, production systems generally work with log probabilities.

### Perplexity

Perplexity measures how well a language model predicts a sequence.

The formula is:

PP = exp(-1/N × Σ log P(wᵢ | contextᵢ))

Where:

- `N` is the number of evaluated transitions.
- `wᵢ` is the target token.
- `contextᵢ` represents the preceding context.

Lower perplexity generally indicates better predictive performance on the same evaluation dataset and tokenization scheme.

Perplexity values should not be compared directly across incompatible tokenizers, vocabularies, or datasets.

## Python Implementation

The Python implementation provides an integrated NLP processing pipeline.

| Component | Responsibility |
|---|---|
| `NLPConfig` | Processing configuration |
| `Tokenizer` | Text tokenization |
| `Vocabulary` | Token-to-ID mapping |
| `EmbeddingSpace` | Vector generation and similarity |
| `NGramLanguageModel` | Statistical bigram modeling |
| `NLPProcessor` | Pipeline orchestration |

Python-specific mechanisms include:

- Dataclasses for configuration
- Counter for token frequency
- Dictionaries for probability tables
- Sets for unique-token processing
- Exceptions for invalid operations
- JSON serialization for vocabulary persistence
- Assertions for basic verification

The vocabulary is saved as `nlp_vocabulary.json`.

## JavaScript Implementation

The JavaScript implementation uses an event-oriented application structure and asynchronous training interface.

| Component | Responsibility |
|---|---|
| `TextTokenizer` | Token extraction |
| `VocabularyIndex` | Indexed vocabulary management |
| `VectorEncoder` | Cached vector generation |
| `BigramModel` | Conditional probability calculation |
| `NLPApplication` | Application orchestration |

JavaScript-specific mechanisms include:

- Maps for indexed token storage
- Promises for asynchronous processing
- SHA-256 hashing through Node.js
- Immutable prediction objects
- Structured application errors
- JSON vocabulary persistence

The vocabulary is saved as `nlp_vocabulary_js.json`.

The implementation uses explicit error handling at the asynchronous application boundary.

## C++17 Implementation

The C++ implementation emphasizes efficient data structures and explicit memory management.

| Component | Responsibility |
|---|---|
| `Tokenizer` | Character-based token extraction |
| `Vocabulary` | Token indexing |
| `EmbeddingEngine` | Numerical vector generation |
| `LanguageModel` | Statistical probability estimation |
| `NLPSystem` | Pipeline orchestration |

The implementation uses:

- `unordered_map` for vocabulary lookup
- `vector` for token sequences and embeddings
- `map` for deterministic probability tables
- `mt19937` for reproducible vector generation
- STL algorithms for sorting and aggregation
- Smart pointers for language-model ownership
- Exceptions for invalid input and execution failures

The hash-based random seed provides reproducible vectors within a compatible implementation environment.

Standard-library hash values are not guaranteed to remain identical across different C++ implementations or runtime versions.

## Java 17 Implementation

The Java implementation uses explicit domain types and service boundaries.

| Component | Responsibility |
|---|---|
| `Token` | Token value and position |
| `Prediction` | Predicted token and probability |
| `ModelMetrics` | Evaluation results |
| `Tokenizer` | Unicode-aware token extraction |
| `Vocabulary` | Token indexing |
| `EmbeddingService` | Vector generation |
| `LanguageModel` | Language-model contract |
| `BigramLanguageModel` | Statistical implementation |
| `NLPService` | Enterprise-oriented orchestration |

Java-specific mechanisms include:

- Records for immutable result objects
- Interfaces for model abstraction
- Streams for transformation and ranking
- Collections for vocabulary and probability storage
- MessageDigest for SHA-256 hashing
- Immutable collection views
- Custom exceptions for application errors

The language-model interface separates the model contract from its statistical implementation.

## PostgreSQL Data Model

The PostgreSQL implementation models the NLP processing pipeline relationally.

### Entity relationships

Corpora
  |
  v
Documents
  |
  v
Document Tokens
  |
  +------> Tokens
  |
  v
Vocabularies
  |
  v
Vocabulary Entries
  |
  +------> Embedding Models
  |             |
  |             v
  |         Embeddings
  |
  +------> Language Models
                |
                v
            N-gram Counts
                |
                v
          Model Evaluations

### Database tables

| Table | Purpose |
|---|---|
| `corpora` | Dataset collections |
| `documents` | Raw text and dataset partitions |
| `tokens` | Unique token records |
| `document_tokens` | Token positions within documents |
| `vocabularies` | Vocabulary configurations |
| `vocabulary_entries` | Token identifiers and frequencies |
| `embedding_models` | Embedding model metadata |
| `embeddings` | Numerical vector storage |
| `language_models` | Language-model configuration |
| `ngram_counts` | Conditional token frequencies |
| `model_evaluations` | Evaluation measurements |

### Referential integrity

Primary keys uniquely identify database records.

Foreign keys maintain relationships between corpora, documents, tokens, vocabularies, and models.

Check constraints prevent invalid configuration values.

Unique constraints prevent duplicate token identifiers within a vocabulary.

Indexes support common retrieval operations involving:

- Corpus and document partitions
- Token identifiers
- Vocabulary frequency
- Language-model context tokens

### Database functions

`tokenize_document` extracts tokens and stores their positions.

`build_vocabulary` calculates training-token frequencies and assigns vocabulary indexes.

`build_bigram_counts` creates adjacent-token frequency records.

`bigram_probability` calculates smoothed conditional probabilities.

The embedding validation trigger checks vector dimensions and rejects non-finite values.

The `corpus_statistics` view provides document and token aggregation.

### Training and evaluation separation

Documents have three supported partitions:

| Partition | Purpose |
|---|---|
| Train | Vocabulary construction and model training |
| Validation | Model selection and parameter evaluation |
| Test | Final independent evaluation |

Vocabulary construction and bigram counting use training documents only.

This prevents validation and test documents from influencing the training vocabulary or model counts.

The database records evaluation metadata separately from training records.

## Computational Complexity

Let:

- `N` represent the total number of tokens.
- `V` represent vocabulary size.
- `D` represent embedding dimensions.
- `B` represent the number of observed bigram types.

| Operation | Typical complexity |
|---|---|
| Tokenization | O(N) |
| Frequency counting | O(N) expected |
| Vocabulary sorting | O(V log V) |
| Hash-based token lookup | O(1) expected |
| Embedding generation | O(D) per token |
| Cosine similarity | O(D) |
| Bigram counting | O(N) expected |
| Bigram probability lookup | O(1) expected with hash indexing |
| Prediction ranking | O(V log V) |
| Perplexity evaluation | O(N) expected |

Actual performance depends on vocabulary size, memory layout, hashing behavior, database indexes, and the number of distinct contexts.

## Validation and Failure Handling

The implementations address the following conditions:

- Null or invalid text inputs
- Empty training corpora
- Documents without usable tokens
- Unknown vocabulary entries
- Invalid token identifiers
- Invalid embedding dimensions
- Zero-length vectors
- Invalid smoothing parameters
- Invalid prediction limits
- Empty perplexity evaluation datasets
- File-reading and file-writing failures
- Invalid database references
- Duplicate vocabulary entries
- Negative frequencies and positions
- Embedding dimension mismatches
- Non-finite embedding values

Unknown tokens are mapped to `<UNK>` rather than causing vocabulary lookup failures.

## Security and Data Management

Text-processing systems can process sensitive documents.

Practical controls include:

- Restricting access to source corpora
- Limiting document sizes
- Validating input types
- Avoiding untrusted dynamic SQL
- Applying database role permissions
- Encrypting sensitive stored data
- Protecting exported vocabulary files
- Separating training and evaluation datasets
- Avoiding unnecessary retention of raw documents
- Monitoring unusual document volumes

The demonstration scripts do not implement authentication, encryption, or production access control.

The PostgreSQL schema provides relational integrity, not a complete security architecture.

## Limitations

The project implements foundational statistical NLP mechanisms rather than a complete modern NLP training system.

The principal limitations are:

1. Tokenization is primarily word-oriented.
2. Vocabulary construction is frequency-based.
3. Embeddings are deterministic demonstration vectors, not learned semantic representations.
4. The language model uses bigram context rather than long-range contextual information.
5. Additive smoothing does not replace advanced language-model estimation methods.
6. The examples do not implement neural-network training.
7. The SQL embedding table stores vectors but does not implement vector-index-based similarity search.
8. The SQL evaluation table stores metrics but does not calculate a complete evaluation pipeline.

The implementations provide a concrete foundation for understanding how text becomes tokens, how tokens become indexed representations, how vectors represent tokens numerically, and how language models estimate sequences of linguistic units.
