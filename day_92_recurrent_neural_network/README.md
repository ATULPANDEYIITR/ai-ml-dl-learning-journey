# Recurrent Neural Networks: Hidden States and Sequence Processing

## 1. Technical Scope

A Recurrent Neural Network (RNN) is a neural network architecture designed to process ordered data. Unlike a conventional feedforward neural network, an RNN maintains an internal state that carries information from earlier elements of a sequence into subsequent computations.

This property makes recurrent architectures applicable to:

- Natural language processing.
- Time-series forecasting.
- Speech recognition.
- Sequential classification.
- Sensor-data analysis.
- Event-stream processing.
- Temporal pattern recognition.

The implementation set develops a common recurrent-network model across Python, JavaScript, C++17, Java 17, and PostgreSQL.

The implementations distinguish mathematical computation, sequence-state management, enterprise inference, and persistent data management.

## 2. Mathematical Foundation

### 2.1 Sequential data representation

A sequence consists of an ordered collection of observations:

\[
X = (x_1,x_2,\ldots,x_T)
\]

where:

- \(T\) represents sequence length.
- \(x_t\) represents the input at timestep \(t\).
- Each input is represented by a numerical vector.
- The order of observations is significant.

For an input dimension of \(d\):

\[
x_t \in \mathbb{R}^{d}
\]

A sequence can have a different length from another sequence while maintaining the same input dimension.

### 2.2 Recurrent hidden state

The hidden state is the internal representation maintained by the network.

For a vanilla RNN:

\[
h_t = \tanh(W_{xh}x_t + W_{hh}h_{t-1}+b_h)
\]

Where:

| Symbol | Meaning |
|---|---|
| \(x_t\) | Input at timestep \(t\) |
| \(h_t\) | Current hidden state |
| \(h_{t-1}\) | Previous hidden state |
| \(W_{xh}\) | Input-to-hidden weights |
| \(W_{hh}\) | Hidden-to-hidden recurrent weights |
| \(b_h\) | Hidden-layer bias |
| \(\tanh\) | Hyperbolic tangent activation |

The previous hidden state participates directly in calculating the next hidden state.

This creates a recurrent dependency across timesteps.

### 2.3 Output computation

For binary classification, the output layer can use sigmoid activation:

\[
y_t = \sigma(W_{hy}h_t+b_y)
\]

The sigmoid function is:

\[
\sigma(z)=\frac{1}{1+e^{-z}}
\]

Its output lies between zero and one.

The network can produce an output at every timestep or use the final hidden state for sequence-level classification.

These are different prediction strategies.

**Sequence-to-one processing** produces one prediction for an entire sequence.

**Sequence-to-sequence processing** produces an output corresponding to each timestep.

**Many-to-one processing** is appropriate for classifying a complete sequence using its accumulated temporal representation.

## 3. Hidden-State Management

A hidden state is not equivalent to the original input or the final prediction.

It is a learned internal representation that combines current information with information carried from previous timesteps.

The recurrent computation follows:

\[
h_0 \rightarrow h_1 \rightarrow h_2
\rightarrow \cdots \rightarrow h_T
\]

For each timestep:

\[
h_t=f(x_t,h_{t-1})
\]

The initial hidden state is commonly initialized to zero:

\[
h_0=\mathbf{0}
\]

The initial state can also be learned or supplied from another computation.

### State independence

Independent sequences normally require independent initial states.

For example, two sensor streams should not automatically share hidden states:

| Stream | State |
|---|---|
| Sensor A | \(h_t^A\) |
| Sensor B | \(h_t^B\) |

Sharing hidden states between unrelated sequences can introduce information leakage and incorrect predictions.

### State reset

A reset operation restores the initial hidden state.

It is appropriate when:

- A new independent sequence begins.
- A session is restarted.
- An earlier stream must be isolated from a new stream.
- A sequence-processing failure requires controlled recovery.

The Python, JavaScript, C++17, and Java implementations explicitly model state initialization and reset behavior.

## 4. RNN Training and Backpropagation Through Time

### 4.1 Parameter learning

A recurrent network learns its parameters by minimizing a loss function.

For binary classification, binary cross-entropy is:

\[
L=-[y\log(p)+(1-y)\log(1-p)]
\]

Where:

- \(y\) is the expected target.
- \(p\) is the predicted probability.

The model updates its parameters to reduce prediction error.

### 4.2 Backpropagation Through Time

Backpropagation Through Time (BPTT) is the gradient-computation procedure used to train recurrent networks.

It expands recurrent dependencies across sequence timesteps and propagates gradients backwards.

The computational sequence is:

1. Process the sequence from the first timestep to the last.
2. Store the intermediate hidden states.
3. Calculate the prediction and loss.
4. Calculate output-layer gradients.
5. Propagate gradients through the recurrent transitions.
6. Accumulate parameter gradients.
7. Update the network parameters.

The hidden-state derivative for the vanilla RNN involves:

\[
\frac{\partial h_t}{\partial h_{t-1}}
=
\operatorname{diag}(1-h_t^2)W_{hh}
\]

Repeated multiplication of these derivatives contributes to gradient instability.

### 4.3 Vanishing gradients

A vanishing gradient occurs when gradients become extremely small during backward propagation.

As a result, earlier timesteps receive weak learning signals.

The network may struggle to learn long-range temporal dependencies.

### 4.4 Exploding gradients

An exploding gradient occurs when gradients increase excessively during backward propagation.

This can cause unstable parameter updates and numerical divergence.

Gradient clipping limits the magnitude of the gradient vector.

The Python implementation uses global norm clipping:

\[
g' =
g\min\left(1,\frac{\tau}{\|g\|}\right)
\]

Where:

- \(g\) is the original gradient.
- \(\tau\) is the clipping threshold.
- \(g'\) is the clipped gradient.

Gradient clipping reduces instability but does not eliminate the vanishing-gradient problem.

### 4.5 Truncated BPTT

For long sequences, propagating gradients through every timestep can be computationally expensive.

Truncated BPTT divides long sequences into smaller processing windows.

This reduces memory requirements and gradient propagation depth, at the cost of limiting direct learning across distant timesteps.

The Python implementation demonstrates full-sequence BPTT rather than truncated BPTT.

## 5. Python Implementation

**File:** `rnn.py`

The Python implementation provides the mathematical and training foundation.

### Implemented components

| Component | Function |
|---|---|
| `RNNConfig` | Network configuration and validation |
| `VanillaRNN` | Recurrent network implementation |
| `forward()` | Complete sequence processing |
| `step()` | Individual recurrent transition |
| `train_sequence()` | BPTT and parameter updates |
| `predict()` | Sequence-level inference |
| `generate_parity_dataset()` | Synthetic sequence generation |
| `evaluate()` | Classification accuracy |
| `save()` | Model parameter serialization |
| `load()` | Model restoration |

### Training experiment

The dataset uses binary sequences and predicts whether the sequence contains an odd number of ones.

For example:

| Input sequence | Number of ones | Target |
|---|---:|---:|
| 1, 0, 1 | 2 | 0 |
| 1, 1, 1 | 3 | 1 |
| 0, 0, 1 | 1 | 1 |
| 1, 0, 0, 1 | 2 | 0 |

This is a temporal classification problem because the prediction depends on information accumulated across the sequence.

The model uses:

- Eight hidden units.
- One input feature.
- One binary output.
- Sigmoid output activation.
- Tanh recurrent activation.
- Stochastic gradient descent.
- Gradient clipping.

The experiment uses 250 training sequences and 50 evaluation sequences.

The dataset is synthetic, so evaluation accuracy measures performance on this experiment rather than generalization to real-world temporal data.

### Parameter persistence

The model stores its configuration, weight matrices, and bias vectors in JSON.

The restoration procedure validates parameter dimensions and numerical values.

Serialized parameters should still be treated as untrusted input. Production deployments should use authenticated model artifacts, integrity checks, access restrictions, and version control.

## 6. JavaScript Implementation

**File:** `rnn.js`

The JavaScript implementation emphasizes event-driven streaming inference rather than duplicating the Python training workflow.

### Streaming architecture

The system contains three major components:

- `RecurrentModel`
- `SequenceSession`
- `RNNInferenceService`

A session maintains its own hidden state and timestep counter.

The inference service manages multiple independent sessions using a `Map`.

The model uses `Float64Array` for numerical state representation.

### Event-driven processing

The service emits operational events:

| Event | Purpose |
|---|---|
| `sessionCreated` | Reports session creation |
| `timestepProcessed` | Reports successful inference |
| `processingError` | Reports processing failures |
| `sessionReset` | Reports state reset |
| `sessionRemoved` | Reports session removal |
| `shutdown` | Reports service termination |

### Asynchronous processing

The inference service serializes operations through a Promise queue.

This provides deterministic ordering within the service.

A failed operation does not permanently reject the queue.

This implementation is suitable as a single-process sequencing model, not as a complete distributed inference platform.

For high-throughput deployments, queue partitioning by session identifier can permit independent streams to execute concurrently while preserving ordering within each stream.

### Failure isolation

The service validates:

- Model dimensions.
- Input vector dimensions.
- Numerical input values.
- Session identifiers.
- Session capacity.
- Sequence length.
- Session lifecycle.

The state changes only after a successful recurrent computation.

The session shutdown process clears the stored hidden state.

## 7. C++17 Implementation

**File:** `rnn.cpp`

The C++17 implementation emphasizes numerical computation, explicit domain modeling, and efficient inference.

### Architecture

| Component | Responsibility |
|---|---|
| `RNNConfig` | Network configuration |
| `Math` | Numerical operations |
| `RecurrentNeuralNetwork` | Forward computation |
| `InferenceSession` | Stateful sequence processing |
| `InferenceEngine` | Session registry |
| `StepResult` | Individual timestep result |
| `SequenceResult` | Complete sequence result |

### Numerical operations

The implementation uses:

- `std::vector` for numerical vectors.
- Nested vectors for matrices.
- `std::inner_product` for dot products.
- `std::sqrt` for numerical norms.
- `std::tanh` for hidden-state activation.
- `std::exp` for sigmoid computation.
- `std::unordered_map` for session lookup.

The model validates dimensions before matrix-vector multiplication.

### Complexity

Let:

- \(T\) = sequence length.
- \(d\) = input dimension.
- \(h\) = hidden dimension.
- \(o\) = output dimension.

The forward computation per timestep has approximate complexity:

\[
O(hd+h^2+oh)
\]

For a complete sequence:

\[
O(T(hd+h^2+oh))
\]

The dominant recurrent operation is generally the hidden-to-hidden matrix multiplication:

\[
O(Th^2)
\]

The hidden-state storage requirement for a single sequence is:

\[
O(Th)
\]

when every intermediate state is retained.

Streaming inference requires approximately:

\[
O(h)
\]

hidden-state memory per session, excluding model parameters and operational metadata.

### Engineering tradeoffs

The implementation uses dynamic vectors for readable and flexible dimensional modeling.

For large production models, optimized contiguous matrix storage and hardware-accelerated numerical libraries would generally provide better performance.

The implementation is an inference engine. It does not perform BPTT or train model parameters.

## 8. Java 17 Implementation

**File:** `RNNEnterpriseSystem.java`

The Java implementation models recurrent inference as an enterprise service.

Its main design emphasis is explicit domain types, encapsulation, validation, and controlled state transitions.

### Domain structure

The implementation defines:

- `RNNConfig`
- `RNNParameters`
- `RNNModel`
- `InferenceSession`
- `InferenceRegistry`
- `ProcessingEvent`
- `SequenceOutput`

Java records represent configuration and inference results.

The parameter class copies supplied matrices and vectors to prevent callers from directly modifying its internal numerical data.

### Session lifecycle

The lifecycle is represented using:

- `ACTIVE`
- `RESET`
- `CLOSED`

The session rejects processing after closure.

A reset initializes a new hidden-state sequence.

The inference registry manages independent sessions and imposes a maximum session count.

### Concurrency considerations

The session processing method uses synchronization and an atomic processing guard.

This prevents concurrent mutation of the same session state.

The registry uses `ConcurrentHashMap` for session lookup and synchronized lifecycle operations for creation and removal.

A production multi-node system would require distributed session ownership or another mechanism to prevent different service instances from processing the same logical stream concurrently.

### Enterprise limitations

The Java implementation does not include:

- Distributed session replication.
- Model training.
- GPU execution.
- Persistent session recovery.
- Authentication and authorization.
- Model artifact signing.

These responsibilities require integration with the deployment and security infrastructure.

## 9. PostgreSQL Implementation

**File:** `rnn_database.sql`

The PostgreSQL implementation provides persistent relational management of recurrent models, sequences, training records, and inference sessions.

The numerical forward pass is intentionally performed outside the database.

PostgreSQL stores the relevant metadata, inputs, state snapshots, predictions, and operational records.

### Relational model

The main relationship is:

\[
\text{Model}
\rightarrow
\text{Model Version}
\rightarrow
\text{Inference Session}
\]

Sequence processing follows:

\[
\text{Dataset}
\rightarrow
\text{Sequence}
\rightarrow
\text{Sequence Steps}
\]

Inference state follows:

\[
\text{Session}
\rightarrow
\text{Hidden State Snapshots}
\rightarrow
\text{Predictions}
\]

Training and evaluation are independently recorded through `training_runs` and `model_evaluations`.

### Database entities

| Table | Responsibility |
|---|---|
| `rnn_models` | Network architecture and configuration |
| `model_versions` | Versioned model metadata |
| `model_parameters` | Model tensor parameters |
| `sequence_datasets` | Dataset definitions |
| `sequences` | Individual ordered sequences |
| `sequence_steps` | Timestep input vectors |
| `inference_sessions` | Stateful processing sessions |
| `hidden_state_snapshots` | Recurrent state history |
| `sequence_predictions` | Model prediction records |
| `training_runs` | Training execution metadata |
| `model_evaluations` | Model evaluation metrics |
| `rnn_events` | Operational event records |

### Integrity enforcement

The database applies:

- Primary-key constraints.
- Foreign-key constraints.
- Unique constraints.
- Positive-dimension checks.
- Numerical range validation.
- JSON type checks.
- Session lifecycle restrictions.
- Sequence timestep uniqueness.

The `validate_sequence_step()` trigger verifies that the incoming vector has the expected input dimension.

The `validate_sequence_readiness()` function checks that timesteps are contiguous and that the declared sequence length is satisfied.

### Hidden-state persistence

The `advance_inference_session()` function performs a transactional database operation.

It:

1. Locks the session row.
2. Checks the session lifecycle.
3. Checks the maximum sequence length.
4. Validates the hidden-state dimension.
5. Inserts the new hidden-state snapshot.
6. Advances the session timestep.
7. Records an operational event.

This provides consistent persistence of the session state and its corresponding processing event.

The database does not calculate the hidden-state vector. The application supplies the numerical result.

### Performance considerations

Indexes support:

- Dataset-based sequence retrieval.
- Ordered timestep retrieval.
- Session-state inspection.
- Prediction reporting.
- Training-run monitoring.
- Event-history analysis.

For large sequence datasets, partitioning `sequence_steps` and `hidden_state_snapshots` by time or dataset may become appropriate.

Storing every hidden state can create substantial storage requirements. Production systems should establish retention policies and distinguish operational snapshots from permanent audit records.

## 10. Important Architectural Distinctions

### Feedforward networks versus recurrent networks

| Property | Feedforward network | RNN |
|---|---|---|
| Input processing | Independent layers | Ordered timesteps |
| Previous state | Not required | Reused |
| Temporal dependencies | Not inherent | Explicitly modeled |
| Parameter sharing across time | Not inherent | Yes |
| Sequence handling | Requires additional design | Native capability |
| Hidden state | Layer activations | Recurrent temporal representation |

### RNN versus LSTM versus GRU

A vanilla RNN uses a recurrent hidden state and an activation function such as tanh.

Long Short-Term Memory (LSTM) networks introduce a cell state and gates that regulate information flow.

Gated Recurrent Units (GRUs) use update and reset gates to control state transitions.

| Architecture | Main mechanism | Typical consideration |
|---|---|---|
| Vanilla RNN | Recurrent hidden state | Simple but limited long-range learning |
| LSTM | Cell state and multiple gates | More complex state management |
| GRU | Update and reset gates | Fewer gates than LSTM |
| Bidirectional RNN | Forward and backward processing | Requires access to the complete sequence |

The implementations primarily use a vanilla RNN. The PostgreSQL schema also identifies other recurrent architecture categories for model metadata.

## 11. Edge Cases and Failure Conditions

| Condition | Expected behavior |
|---|---|
| Empty sequence | Reject processing |
| Incorrect input dimension | Reject input |
| Non-finite input | Reject input |
| Incorrect hidden-state dimension | Reject transition |
| Missing initial state | Use zero initialization |
| Duplicate session identifier | Reject creation |
| Closed session | Reject further processing |
| Maximum sequence length reached | Reject additional timestep |
| Incorrect model parameters | Reject model initialization |
| Missing sequence timesteps | Reject sequence readiness |
| Non-contiguous timestep indexes | Reject sequence readiness |
| Invalid prediction dimensions | Reject prediction completion |
| Failed database transaction | Roll back affected changes |

## 12. Security and Reliability

Recurrent models process potentially sensitive sequential information.

A production implementation should consider:

**Input security**

- Validate vector dimensions before numerical computation.
- Reject non-finite values.
- Restrict sequence length.
- Apply input-size and request-rate limits.
- Validate serialized model artifacts.

**Session security**

- Use unpredictable session identifiers.
- Authenticate session ownership.
- Prevent unauthorized hidden-state access.
- Isolate independent users and streams.
- Apply retention limits to sensitive state snapshots.

**Model security**

- Verify model artifact integrity.
- Restrict parameter modification.
- Record model versions.
- Separate training permissions from inference permissions.
- Monitor unexpected prediction changes.

**Operational reliability**

- Monitor inference latency.
- Track failed sequence processing.
- Detect hidden-state numerical instability.
- Monitor memory consumption.
- Record model and dataset versions.
- Maintain consistent state recovery procedures.

## 13. Implementation Comparison

| Capability | Python | JavaScript | C++17 | Java 17 | PostgreSQL |
|---|---|---|---|---|---|
| Forward propagation | Yes | Yes | Yes | Yes | No |
| Hidden-state management | Yes | Yes | Yes | Yes | Persistent snapshots |
| Sequence processing | Yes | Yes | Yes | Yes | Stored sequence data |
| BPTT training | Yes | No | No | No | No |
| Gradient clipping | Yes | No | Configuration | Configuration | Metadata |
| Streaming inference | Demonstration | Yes | Yes | Yes | Session records |
| Independent sessions | No | Yes | Yes | Yes | Yes |
| Model persistence | JSON | JSON | No | No | Yes |
| Model evaluation | Yes | No | No | No | Yes |
| Database constraints | No | No | No | No | Yes |

## 14. Educational and Computational Considerations

The implementations represent different engineering layers of recurrent neural network systems.

Python demonstrates how recurrent parameters are learned through BPTT.

JavaScript demonstrates how hidden states can be maintained in asynchronous streaming applications.

C++17 demonstrates numerical inference and explicit state ownership.

Java 17 demonstrates enterprise-oriented session management and domain validation.

PostgreSQL demonstrates how model versions, sequence observations, hidden-state snapshots, and inference results can be managed persistently.

The distinction between the mathematical model and its execution environment is important.

An RNN is defined by its recurrent computation and learned parameters. Session management, asynchronous processing, persistence, monitoring, and access control are supporting system responsibilities rather than additional neural-network layers.
