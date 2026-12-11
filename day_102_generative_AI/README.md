# Generative AI: Generative vs Discriminative Models, Foundation Models and LLMs

## 1. Technical scope

This project implements a practical model-management and inference environment covering three connected areas:

1. Generative and discriminative machine learning.
2. Foundation models and their adaptation to downstream tasks.
3. Large language models (LLMs), inference, token management and governance.

The implementations use different engineering perspectives:

| File | Primary engineering perspective |
|---|---|
| Python | Statistical model training, text generation and experimentation |
| JavaScript | Event-driven inference and asynchronous execution |
| C++17 | Model registry and inference governance |
| Java 17 | Enterprise model deployment and policy evaluation |
| PostgreSQL | Persistent model registry, inference records and evaluation data |

The implementations use local statistical models and deterministic inference backends. They demonstrate actual algorithms and model-management behavior without claiming to reproduce the computational capabilities of a production-scale transformer.

## 2. Generative and discriminative models

### 2.1 Discriminative models

A discriminative model learns the relationship between observed input and an associated target.

Its conditional probability objective is:

\[
P(y\mid x)
\]

Where:

- \(x\) represents an input.
- \(y\) represents a target label.
- \(P(y\mid x)\) represents the probability of a label given an input.

For example, a sentiment classifier receives a product review and predicts whether it is positive or negative.

Common applications include:

- Spam detection.
- Sentiment classification.
- Fraud detection.
- Image classification.
- Medical image classification.
- Customer churn prediction.

The Python implementation uses Multinomial Naive Bayes. It estimates class priors and word likelihoods using additive smoothing.

The JavaScript implementation uses a Bernoulli Naive Bayes classifier. It considers whether vocabulary terms are present or absent in a document.

The C++17 and Java 17 implementations use keyword-based classifiers to demonstrate the inference interface and the distinction between classification and generation.

### 2.2 Generative models

Generative models learn a probability distribution over data or sequences.

A general formulation is:

\[
P(x)
\]

For conditional generation:

\[
P(x\mid c)
\]

Where \(c\) represents conditioning information.

Generative models can produce new outputs rather than selecting only from predefined labels.

Applications include:

- Text generation.
- Image synthesis.
- Speech generation.
- Music generation.
- Synthetic data generation.
- Code generation.
- Machine translation.

The Python implementation uses a statistical bigram language model.

The model estimates:

\[
P(w_t\mid w_{t-1})
\]

Where:

- \(w_t\) is the current token.
- \(w_{t-1}\) is the preceding token.

The model learns transition frequencies from training documents and samples subsequent tokens using additive smoothing.

The JavaScript, C++17 and Java implementations provide complementary sequence-generation engines.

### 2.3 Fundamental distinction

| Property | Discriminative model | Generative model |
|---|---|---|
| Primary objective | Predict a target | Learn a data distribution |
| Typical probability | \(P(y\mid x)\) | \(P(x)\) or \(P(x\mid c)\) |
| Main output | Classification or prediction | New generated samples |
| Example | Naive Bayes classifier | Language model |
| Training objective | Conditional prediction | Distribution or sequence modeling |
| Typical application | Spam detection | Text generation |

The distinction concerns the learning objective, not simply whether a model produces text.

An encoder-based pretrained model can be used for discriminative downstream tasks. A decoder-based language model can perform generative tasks.

A foundation model is not automatically equivalent to an LLM.

## 3. Foundation models

### 3.1 Definition

A foundation model is a model trained on broad data that can support multiple downstream applications.

Its capabilities can be adapted through different techniques, including:

- Fine-tuning.
- Instruction tuning.
- Supervised adaptation.
- Parameter-efficient fine-tuning.
- Retrieval-augmented generation.
- Prompt-based task specification.

A foundation model may serve as the starting point for specialized applications without requiring a separate model to be trained from scratch for every task.

### 3.2 Foundation model characteristics

| Characteristic | Technical meaning |
|---|---|
| Pretraining | Learning from a broad training corpus |
| Transfer learning | Reusing learned representations for another task |
| Fine-tuning | Updating model parameters using task-specific data |
| Instruction tuning | Training models to follow task instructions |
| Model adaptation | Adjusting a pretrained model for a specific use case |
| Model registry | Maintaining model identity, versions and metadata |
| Deployment | Making a model available through an inference environment |

### 3.3 Architecture examples

| Architecture | Main characteristics | Common applications |
|---|---|---|
| Encoder-only | Bidirectional contextual representations | Classification and embeddings |
| Decoder-only | Autoregressive next-token prediction | Text generation and conversational systems |
| Encoder-decoder | Input-to-output sequence transformation | Translation and summarization |
| Diffusion | Iterative denoising | Image and other media generation |

The PostgreSQL implementation stores the architecture family separately from the generative/discriminative paradigm.

This distinction matters because architecture and learning objective are related but not interchangeable.

For example, an encoder-based foundation model can support classification, while a decoder-based foundation model can support text generation.

## 4. Large language models

### 4.1 Definition

A large language model is a language model with a large learned parameter space, commonly implemented using transformer architectures.

Many modern LLMs use autoregressive generation.

Their next-token prediction objective can be expressed as:

\[
P(w_1,w_2,\ldots,w_n)
=
\prod_{t=1}^{n}
P(w_t\mid w_1,\ldots,w_{t-1})
\]

The model predicts subsequent tokens based on preceding context.

### 4.2 Transformer architecture

The transformer architecture uses attention mechanisms to process relationships between tokens.

Scaled dot-product attention is:

\[
Attention(Q,K,V)
=
softmax\left(
\frac{QK^T}{\sqrt{d_k}}
\right)V
\]

Where:

- \(Q\): Query matrix.
- \(K\): Key matrix.
- \(V\): Value matrix.
- \(d_k\): Key-vector dimension.

Attention allows a model to represent relationships between different positions in a sequence.

Transformer implementations commonly include:

- Token embeddings.
- Positional information.
- Multi-head attention.
- Feed-forward layers.
- Residual connections.
- Normalization.
- Output projection.

The statistical bigram implementations in this project illustrate next-token prediction but do not implement transformer attention.

### 4.3 Tokenization

LLMs process tokens rather than directly processing unrestricted natural-language strings.

A token may represent:

- A complete word.
- A word fragment.
- A punctuation mark.
- A number.
- A special control token.

Tokenization is important for:

- Context-window management.
- Input-cost calculation.
- Output limits.
- Request validation.
- Model capacity planning.

The source files use transparent lexical token estimators for educational purposes.

These estimators are not substitutes for model-specific tokenizers such as byte-pair encoding or other subword tokenization algorithms.

### 4.4 Context windows

A context window defines the maximum number of tokens a model can process in a single inference operation.

The general constraint is:

\[
T_{input}+T_{output}\leq T_{context}
\]

Where:

- \(T_{input}\) is the input token count.
- \(T_{output}\) is the requested output budget.
- \(T_{context}\) is the model context capacity.

The implementations enforce this constraint before inference.

A request that exceeds the context window is rejected rather than silently accepted.

### 4.5 Inference parameters

Important generation parameters include:

| Parameter | Function |
|---|---|
| Temperature | Controls sampling randomness |
| Top-p | Restricts sampling to a probability mass |
| Maximum output tokens | Limits generated sequence length |
| Context window | Limits combined input and output |
| Seed | Supports reproducible sampling in compatible implementations |

The Java, JavaScript and PostgreSQL implementations store relevant configuration fields.

## 5. Language model training and generation

### 5.1 Bigram language model

The bigram model learns relationships between consecutive tokens.

For a sequence:

`generative models learn patterns`

The model records transitions such as:

- generative → models
- models → learn
- learn → patterns

The conditional distribution is:

\[
P(w_t\mid w_{t-1})
=
\frac{C(w_{t-1},w_t)}
{C(w_{t-1})}
\]

The implementations apply additive smoothing:

\[
P(w_t\mid w_{t-1})
=
\frac{C(w_{t-1},w_t)+\alpha}
{C(w_{t-1})+\alpha |V|}
\]

Where:

- \(C\) is the observed transition count.
- \(\alpha\) is the smoothing parameter.
- \(V\) is the vocabulary.

Smoothing allows previously unseen transitions to receive a nonzero probability.

### 5.2 Sequence generation

The generation process follows this workflow:

1. Tokenize the initial text.
2. Identify the previous token.
3. Retrieve possible next tokens.
4. Calculate transition weights.
5. Sample the next token.
6. Continue until an end token or output limit is reached.

The model is useful for demonstrating the statistical foundations of language generation.

It does not provide the long-range contextual understanding of a transformer-based LLM.

### 5.3 Perplexity

Perplexity measures how well a language model predicts a sequence.

For a sequence containing \(N\) tokens:

\[
PP(W)=
\exp\left(
-\frac{1}{N}
\sum_{i=1}^{N}
\log P(w_i\mid w_{<i})
\right)
\]

Lower perplexity generally indicates better predictive performance on the evaluated distribution.

Perplexity must be interpreted against the same tokenizer, evaluation corpus and preprocessing conditions.

A lower perplexity does not establish factual accuracy, safety or general reasoning ability.

The Python implementation calculates bigram sequence perplexity.

## 6. Model evaluation

Generative and discriminative systems require different evaluation approaches.

### 6.1 Classification evaluation

The following metrics are implemented or represented:

**Accuracy**

\[
Accuracy=\frac{TP+TN}{TP+TN+FP+FN}
\]

**Precision**

\[
Precision=\frac{TP}{TP+FP}
\]

**Recall**

\[
Recall=\frac{TP}{TP+FN}
\]

**F1 score**

\[
F1=2\frac{Precision\times Recall}
{Precision+Recall}
\]

These metrics measure classification performance.

They should be interpreted alongside class distribution, decision thresholds and error costs.

### 6.2 Generative model evaluation

Generative systems require broader evaluation.

| Metric or approach | Evaluation purpose |
|---|---|
| Perplexity | Predictive quality of language models |
| BLEU | N-gram overlap in translation evaluation |
| ROUGE | Reference-based text summarization evaluation |
| Human evaluation | Relevance, coherence and usefulness |
| Hallucination rate | Unsupported factual output |
| Toxicity rate | Harmful or undesirable generated content |
| Latency | Response time |
| Token usage | Computational and operational consumption |

No single metric establishes the complete quality of a generative model.

## 7. Inference architecture

The implementations distinguish the model from the service that manages requests.

The architecture follows:

    Client
      |
      v
    Inference Request
      |
      v
    Request Validation
      |
      v
    Model Registry
      |
      v
    Capability Verification
      |
      v
    Safety Policy Evaluation
      |
      v
    Model Backend
      |
      v
    Generated or Predicted Output
      |
      v
    Output Validation
      |
      v
    Usage Accounting and Audit

### 7.1 Model registry

The registry stores:

- Model identifier.
- Model name.
- Model family.
- Learning paradigm.
- Foundation-model designation.
- Supported tasks.
- Context window.
- Maximum output tokens.
- Parameter count.
- Model implementation or deployment reference.

This separates model discovery from inference execution.

### 7.2 Model selection

Model selection considers task compatibility.

For example:

| Requested task | Suitable model |
|---|---|
| Sentiment classification | Discriminative classifier |
| Text generation | Generative language model |
| Question answering | Compatible foundation LLM |
| Summarization | Compatible sequence-to-sequence or LLM model |
| Embeddings | Embedding model |
| Image generation | Diffusion model |

A model should not be selected solely because it has a large parameter count.

Task compatibility, deployment availability, context limits, quality and operational constraints also matter.

### 7.3 Inference states

The implementations use explicit request states.

    RECEIVED
       |
       v
    VALIDATING
       |
       +------> REJECTED
       |
       v
    ACCEPTED
       |
       v
    RUNNING
       |
       +------> FAILED
       |
       v
    COMPLETED

The JavaScript and Java services model asynchronous execution.

The PostgreSQL implementation enforces valid state transitions through a database trigger.

## 8. Safety and inference governance

Generative AI systems require controls beyond model selection.

The implementations include basic request validation and prompt-injection screening.

### 8.1 Input validation

The inference gateway checks:

- Empty prompts.
- Invalid model identifiers.
- Unsupported tasks.
- Excessive input length.
- Invalid output limits.
- Context-window violations.
- Duplicate request identifiers.

### 8.2 Prompt injection

Prompt injection occurs when untrusted input attempts to manipulate the instructions or intended behavior of an application using a language model.

The implementations include illustrative detection patterns for suspicious instructions.

Examples include attempts to:

- Override previous instructions.
- Reveal protected system instructions.
- Bypass safety controls.
- Exfiltrate secrets.

These patterns demonstrate a basic screening mechanism.

They do not constitute a complete defense against prompt injection. Production systems require stronger instruction separation, least-privilege tool access, output validation, data-access controls and adversarial testing.

### 8.3 Output validation

Generated output should be checked against:

- Maximum output-token limits.
- Expected response formats.
- Application-specific constraints.
- Data leakage policies.
- Safety requirements.

The source implementations enforce output-size limits.

A production deployment must also validate semantic correctness and application-specific behavior.

## 9. Python implementation

### Statistical experimentation

The Python file provides the most direct statistical treatment.

It includes:

- `ModelMetadata` dataclass.
- Model and task enumerations.
- Multinomial Naive Bayes.
- Bigram language-model training.
- Additive smoothing.
- Token estimation.
- Perplexity calculation.
- Classification evaluation.
- Model registry.
- Inference gateway.
- Request-state tracking.
- Prompt screening.
- Atomic JSON report persistence.
- Assertions.

### Engineering decisions

The Naive Bayes classifier uses logarithmic probabilities to avoid numerical underflow.

The language model stores transitions in dictionaries of counters, making observed transition lookup efficient.

The model registry uses a dictionary indexed by normalized model names.

The report is written through a temporary file before replacement, reducing the risk of partially written reports.

### Execution

Run:

`python generative_ai.py`

The program prints the experiment results and creates `generative_ai_report.json`.

No external Python packages are required.

## 10. JavaScript implementation

### Event-driven inference

The JavaScript implementation focuses on asynchronous service execution.

Its principal components are:

| Component | Responsibility |
|---|---|
| `ModelRegistry` | Stores and discovers model definitions |
| `BernoulliClassifier` | Discriminative text classification |
| `BigramGenerator` | Statistical text generation |
| `InferencePolicy` | Evaluates request constraints |
| `ModelBackend` | Defines backend execution |
| `FoundationModelBackend` | Provides deterministic foundation-model simulation |
| `InferenceService` | Manages asynchronous requests |

### Event lifecycle

The inference service extends Node.js `EventEmitter`.

It emits events for:

- `request.received`
- `request.started`
- `request.completed`
- `request.rejected`
- `request.failed`

The service uses `Promise`-based execution and `async`/`await`.

Independent requests are submitted through `Promise.all`.

### Execution

Run:

`node generative_ai.js`

The program creates `generative_ai_js_report.json`.

The implementation requires Node.js 18 or later and no third-party npm packages.

## 11. C++17 implementation

### Model governance engine

The C++ implementation emphasizes domain modeling, memory management and explicit inference control.

Its principal structures are:

| Component | Responsibility |
|---|---|
| `ModelMetadata` | Stores model characteristics |
| `Model` | Abstract inference interface |
| `KeywordClassifier` | Discriminative classification |
| `BigramModel` | Generative sequence modeling |
| `FoundationModel` | Foundation-model task simulation |
| `ModelRegistry` | Model registration and selection |
| `GovernancePolicy` | Request validation |
| `InferenceEngine` | Request execution and state management |

### Engineering decisions

The implementation uses:

- `std::set` for unique supported tasks.
- `std::unordered_map` for model lookup.
- `std::map` for deterministic token ordering.
- `std::shared_ptr` for shared model ownership.
- Virtual methods for interchangeable backends.
- STL algorithms for token normalization.
- Exceptions for invalid domain operations.

The registry separates metadata from model implementation.

This allows a model to be discovered and validated before its backend executes.

### Execution

Compile:

`g++ -std=c++17 -O2 -Wall -Wextra -pedantic generative_ai.cpp -o generative_ai`

Run:

`./generative_ai`

The program uses only standard C++17 libraries.

## 12. Java 17 implementation

### Enterprise model-management architecture

The Java implementation focuses on enterprise deployment and service boundaries.

It uses records for immutable data transfer and domain metadata.

Its major components include:

| Component | Responsibility |
|---|---|
| `ModelMetadata` | Immutable model definition |
| `ModelDeployment` | Deployment environment and lifecycle |
| `ModelRegistry` | Model registration and deployment |
| `InferenceRule` | Reusable policy interface |
| `InferencePolicy` | Aggregates validation rules |
| `ContextWindowRule` | Checks token capacity |
| `TaskCompatibilityRule` | Checks task compatibility |
| `PromptSecurityRule` | Detects selected suspicious patterns |
| `AuditService` | Records request events |
| `UsageAccount` | Tracks token consumption |
| `InferenceService` | Executes asynchronous requests |

### Deployment distinction

A model may exist in the registry without being available in production.

The Java implementation separates:

- Model registration.
- Model implementation.
- Model deployment.
- Deployment environment.
- Deployment status.

Only models with an active production deployment are accepted by the production inference service.

### Concurrency

The service uses `CompletableFuture` and a fixed-size executor.

The registry uses concurrent collections for safe shared access.

Usage accounting uses synchronized methods to maintain consistent counters.

The executor is closed through `AutoCloseable`, ensuring orderly shutdown.

### Execution

Compile:

`javac GenerativeAIEnterprise.java`

Run:

`java GenerativeAIEnterprise`

The program requires Java 17 and no third-party dependencies.

## 13. PostgreSQL implementation

### Relational data model

The PostgreSQL implementation stores model information and inference activity in a normalized relational structure.

| Table | Purpose |
|---|---|
| `organizations` | Organizational ownership |
| `platform_users` | Requesting users |
| `models` | Model registry |
| `model_versions` | Version and artifact metadata |
| `model_capabilities` | Supported model tasks |
| `model_deployments` | Deployment state |
| `safety_policies` | Inference policy configuration |
| `organization_model_policies` | Organization-specific policy assignments |
| `inference_requests` | Inference request lifecycle |
| `inference_contents` | Prompt and response content |
| `safety_events` | Safety evaluation outcomes |
| `evaluation_runs` | Evaluation execution records |
| `evaluation_metrics` | Quantitative model metrics |
| `audit_events` | Operational audit records |

### Relational relationships

    Organizations
       |
       +---- Platform Users
       |
       +---- Organization Model Policies
                    |
                    v
              Safety Policies

    Models
       |
       +---- Model Capabilities
       |
       +---- Model Versions
                    |
                    +---- Model Deployments
                    |
                    +---- Evaluation Runs
                               |
                               +---- Evaluation Metrics

    Models
       |
       +---- Inference Requests
                    |
                    +---- Inference Contents
                    |
                    +---- Safety Events
                    |
                    +---- Audit Events

### Integrity mechanisms

The database uses:

- Primary keys.
- Foreign keys.
- Unique constraints.
- Check constraints.
- Partial indexes.
- JSONB metadata.
- Enumerated types.
- Views.
- Common table expressions.
- Functions.
- Procedures.
- Triggers.
- Transactions.

The request-validation trigger verifies task compatibility and model output limits.

The state-transition trigger prevents invalid inference lifecycle transitions.

The content-protection trigger prevents updates to completed inference content.

### Eligibility determination

The `check_inference_eligibility` function checks:

1. Model existence.
2. Output-token limits.
3. Task compatibility.
4. Active organization policy.
5. Organization-specific output restrictions.

The `register_inference` procedure also checks prompt length, estimated input tokens, production deployment and selected prompt-injection patterns.

### Reporting

The script includes:

- Model catalog reporting.
- Inference usage aggregation.
- Evaluation comparison.
- Failure analysis.
- Deployment availability.
- Model eligibility.
- Token usage ranking.

The database records operational data. Actual neural-network inference remains the responsibility of an external model-serving application.

## 14. Important technical distinctions

### Foundation model versus LLM

| Foundation model | Large language model |
|---|---|
| Broad pretrained model concept | Language-focused model category |
| May support different modalities | Primarily processes language tokens |
| Can be encoder, decoder or encoder-decoder based | Commonly transformer based |
| Can support many downstream tasks | Supports language understanding and generation tasks |
| Not necessarily an LLM | Can itself be a foundation model |

### Generative model versus foundation model

A generative model is characterized by its learning and generation objective.

A foundation model is characterized by broad pretraining and downstream adaptability.

A generative foundation model can therefore satisfy both descriptions.

### LLM versus complete AI application

An LLM is a model component.

An enterprise application built around an LLM may also require:

- Inference APIs.
- Prompt management.
- Retrieval systems.
- Tool execution.
- Authentication.
- Authorization.
- Model routing.
- Monitoring.
- Evaluation.
- Cost management.
- Audit logging.
- Safety controls.

The model alone does not provide all these application capabilities.

## 15. Complexity and performance

### Algorithmic considerations

| Operation | Typical complexity |
|---|---|
| Tokenization | \(O(n)\) |
| Hash-based model lookup | Expected \(O(1)\) |
| Naive Bayes prediction | \(O(kv)\) for a vocabulary-scoring implementation |
| Bigram transition lookup | Expected \(O(1)\) with hash maps |
| Bigram training | \(O(n)\) expected with hash-based transition storage |
| Model selection | \(O(m)\) before indexing |
| Evaluation | \(O(d \cdot p)\), depending on prediction implementation |

Where:

- \(n\) is input length.
- \(k\) is the number of classes.
- \(v\) is vocabulary size.
- \(m\) is the number of registered models.
- \(d\) is evaluation dataset size.
- \(p\) is prediction cost per sample.

### Production-scale considerations

Large transformer inference has additional computational costs involving:

- Model parameter memory.
- Attention computation.
- Key-value caching.
- Batch scheduling.
- GPU or accelerator utilization.
- Sequence length.
- Concurrent requests.
- Model quantization.
- Network transfer.
- Storage and retrieval.

The educational implementations do not simulate accelerator utilization or distributed transformer serving.

The PostgreSQL indexes are designed around common model discovery, request-status and reporting operations.

## 16. Security and operational limitations

The examples intentionally use simplified inference backends.

They are suitable for understanding algorithms, domain models, request validation and governance structures.

A production environment requires stronger controls.

| Area | Production consideration |
|---|---|
| Identity | Strong authentication |
| Authorization | Organization and model-level permissions |
| Data security | Encryption in transit and at rest |
| Prompt handling | Data classification and injection defenses |
| Output handling | Content validation and sensitive-data controls |
| Model artifacts | Checksum verification and controlled storage |
| Deployment | Versioned releases and rollback |
| Observability | Latency, errors, throughput and token usage |
| Cost | Per-model and per-organization accounting |
| Evaluation | Independent benchmark and human assessment |
| Reliability | Retries, timeouts, circuit breakers and idempotency |
| Governance | Retention, auditability and access review |

A lexical prompt-injection detector cannot establish that an input is safe. Likewise, a successful inference request does not establish that its generated response is factually correct.

The distinction between model capability, application behavior and operational governance is essential when designing reliable generative AI systems.
