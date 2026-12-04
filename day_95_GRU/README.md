# GRU and LSTM: Gated Recurrent Neural Networks Using PyTorch

## 1. Research and Technical Context

Gated Recurrent Units (GRUs) and Long Short-Term Memory networks (LSTMs) are recurrent neural network architectures designed to process sequential information.

Traditional recurrent neural networks maintain a hidden state that is updated as each element of a sequence is processed. Their ability to retain information over long sequences can be limited by vanishing and exploding gradients.

GRU and LSTM introduce gating mechanisms that regulate information flow through recurrent computations.

Both architectures are used in:

- Time-series forecasting
- Natural language processing
- Sequence classification
- Speech recognition
- Sensor-data analysis
- Sequential anomaly detection
- Predictive maintenance

The central distinction is their internal state-management mechanism.

A GRU maintains a hidden state and uses two principal gates. An LSTM maintains a hidden state and a separate cell state, using three gates and a candidate cell-state transformation.

## 2. Recurrent Neural Network Fundamentals

A recurrent neural network processes an input sequence:

\[
X=(x_1,x_2,\ldots,x_T)
\]

At each time step, the model receives the current input and the previous hidden state.

A conventional recurrent transformation is:

\[
h_t=\tanh(W_xx_t+W_hh_{t-1}+b)
\]

Where:

- \(x_t\): Input at time step \(t\).
- \(h_t\): Current hidden state.
- \(h_{t-1}\): Previous hidden state.
- \(W_x\): Input weight matrix.
- \(W_h\): Recurrent weight matrix.
- \(b\): Bias vector.

The hidden state provides a representation of information processed from the sequence.

A conventional RNN has limited control over how much previous information should be retained or replaced. Gated architectures address this limitation.

## 3. Gated Recurrent Unit

A GRU controls information flow through two gates:

1. Reset gate.
2. Update gate.

It also calculates a candidate hidden state.

Unlike LSTM, GRU does not maintain a separate cell state.

<escape>### 3.1</escape> Reset Gate

The reset gate determines how much previous hidden-state information contributes to the candidate state.

Its mathematical expression is:

\[
r_t=\sigma(W_{ir}x_t+b_{ir}
+W_{hr}h_{t-1}+b_{hr})
\]

Where:

- \(r_t\): Reset gate.
- \(\sigma\): Sigmoid activation.
- \(W_{ir}\): Input-to-reset weights.
- \(W_{hr}\): Hidden-to-reset weights.
- \(b_{ir},b_{hr}\): Bias terms.

The sigmoid function produces values between zero and one.

\[
0\leq r_t\leq1
\]

Interpretation:

| Reset gate value | Interpretation |
|---|---|
| Near 0 | Suppresses previous-state contribution to the candidate |
| Near 0.5 | Allows partial contribution |
| Near 1 | Allows substantial previous-state contribution |

The reset gate does not directly erase the stored hidden state. It controls the recurrent contribution used to calculate the candidate representation.

<escape>### 3.2</escape> Update Gate

The update gate controls the interpolation between the previous hidden state and the candidate hidden state.

\[
z_t=\sigma(W_{iz}x_t+b_{iz}
+W_{hz}h_{t-1}+b_{hz})
\]

Where:

- \(z_t\): Update gate.
- \(W_{iz}\): Input-to-update weights.
- \(W_{hz}\): Hidden-to-update weights.

The update gate determines how much information is retained from the previous hidden state.

<escape>### 3.3</escape> Candidate Hidden State

The candidate state is calculated using the current input and the reset-modulated recurrent contribution.

\[
n_t=\tanh(
W_{in}x_t+b_{in}
+r_t\odot(W_{hn}h_{t-1}+b_{hn})
)
\]

Where:

- \(n_t\): Candidate hidden state.
- \(\odot\): Element-wise multiplication.
- \(\tanh\): Hyperbolic tangent activation.

The reset gate regulates the previous hidden-state contribution before the candidate is calculated.

<escape>### 3.4</escape> Final Hidden-State Update

The new hidden state is:

\[
h_t=(1-z_t)\odot n_t+z_t\odot h_{t-1}
\]

This equation combines the previous state with newly calculated information.

| Update gate | Effect |
|---|---|
| Near 0 | Candidate state receives greater weight |
| Near 0.5 | Both states contribute substantially |
| Near 1 | Previous hidden state receives greater weight |

The update gate therefore controls the retention of previous information and the incorporation of new information.

The interpretation depends on the gate convention. PyTorch uses the equation shown above.

## 4. GRU Architecture and Information Flow

The GRU computation can be represented as:

    Current Input x_t
          |
          +-----------------------+
          |                       |
          v                       v
      Reset Gate r_t          Update Gate z_t
          |                       |
          v                       |
    Previous State h_(t-1)        |
          |                       |
          v                       |
    Candidate State n_t           |
          |                       |
          +-----------+-----------+
                      |
                      v
             Hidden-State Update
                      |
                      v
                   h_t

The reset gate influences candidate-state computation.

The update gate determines how the candidate and previous state are combined.

This arrangement provides a relatively compact recurrent architecture.

## 5. Long Short-Term Memory Network

LSTM uses a separate cell state to maintain information across sequence positions.

Its main components are:

- Forget gate.
- Input gate.
- Output gate.
- Candidate cell-state representation.
- Cell state.
- Hidden state.

### 5.1 Forget Gate

The forget gate controls the proportion of previous cell-state information retained.

\[
f_t=\sigma(W_f[x_t,h_{t-1}]+b_f)
\]

Values near zero suppress previous cell-state information. Values near one retain it.

### 5.2 Input Gate

The input gate controls how much candidate information enters the cell state.

\[
i_t=\sigma(W_i[x_t,h_{t-1}]+b_i)
\]

### 5.3 Candidate Cell State

The candidate representation is:

\[
\tilde{C}_t=\tanh(W_C[x_t,h_{t-1}]+b_C)
\]

### 5.4 Cell-State Update

The new cell state is:

\[
C_t=f_t\odot C_{t-1}
+i_t\odot\tilde{C}_t
\]

The cell state provides a separate information pathway that supports long-term information retention.

### 5.5 Output Gate

The output gate determines which information from the updated cell state becomes visible through the hidden state.

\[
o_t=\sigma(W_o[x_t,h_{t-1}]+b_o)
\]

The final hidden state is:

\[
h_t=o_t\odot\tanh(C_t)
\]

## 6. GRU and LSTM Comparison

| Property | GRU | LSTM |
|---|---|---|
| Main gates | Reset and update | Forget, input, output |
| Candidate representation | Candidate hidden state | Candidate cell state |
| Hidden state | Yes | Yes |
| Separate cell state | No | Yes |
| Gate count | 2 | 3 |
| Candidate transformation | Yes | Yes |
| State-management complexity | Lower | Higher |
| Typical parameter count | Lower | Higher |
| Computational requirements | Often lower | Often higher |
| Long-term information pathway | Hidden state | Separate cell state |

The gate count includes the principal gating mechanisms, not the candidate transformation.

### 6.1 Parameter Count

For a single-layer, unidirectional recurrent network with input dimension \(D\) and hidden dimension \(H\), the standard PyTorch parameter counts are:

GRU:

\[
P_{GRU}=3H(D+H+2)
\]

LSTM:

\[
P_{LSTM}=4H(D+H+2)
\]

These expressions account for the input weights, recurrent weights, and two bias vectors per gate.

The approximate parameter ratio is:

\[
\frac{P_{LSTM}}{P_{GRU}}=\frac{4}{3}
\]

This comparison assumes equal input and hidden dimensions and excludes additional classification layers.

Actual model size also depends on layers, directions, projections, and other architectural settings.

### 6.2 Selecting Between GRU and LSTM

GRU can be suitable when:

- Model size is important.
- Computational resources are constrained.
- Training and inference efficiency matter.
- A compact recurrent architecture is desirable.

LSTM can be suitable when:

- Explicit cell-state management is useful.
- Long-range information retention is important.
- The additional gating structure is justified.
- Experimental results support its use.

Neither architecture is universally superior. Performance depends on sequence characteristics, dataset size, preprocessing, optimization, and evaluation methodology.

## 7. PyTorch Implementation

The Python implementation contains three independent model classes:

| Class | Purpose |
|---|---|
| `ManualGRUCell` | Implements individual GRU gate operations |
| `GRUClassifier` | Uses PyTorch `nn.GRU` |
| `LSTMClassifier` | Uses PyTorch `nn.LSTM` |

### 7.1 PyTorch GRU

The built-in recurrent layer is configured with:

- `input_size`: Number of input features.
- `hidden_size`: Number of hidden units.
- `num_layers`: Number of stacked recurrent layers.
- `batch_first=True`: Uses batch, sequence, and feature dimensions.

The input shape is:

\[
(B,T,D)
\]

Where:

- \(B\): Batch size.
- \(T\): Sequence length.
- \(D\): Input feature dimension.

The GRU returns an output sequence and the final hidden states.

For sequence classification, the final hidden state can be passed to a fully connected classification layer.

### 7.2 PyTorch LSTM

PyTorch LSTM returns:

- Output sequence.
- Final hidden state.
- Final cell state.

The final hidden state is used for classification in the supplied implementation.

### 7.3 Manual GRU Implementation

The manual implementation separates input and recurrent transformations.

It explicitly computes:

1. Reset gate.
2. Update gate.
3. Candidate hidden state.
4. New hidden state.

This provides a direct connection between the mathematical equations and executable tensor operations.

The implementation uses PyTorch autograd, so gradients are calculated automatically.

It is designed for educational comparison rather than optimized production inference.

## 8. Training and Evaluation Workflow

The Python program performs a complete sequence-classification experiment.

The synthetic dataset contains binary sequences. The target class is determined by whether the number of ones exceeds half the sequence length.

The workflow is:

    Dataset Creation
          |
          v
    Training and Testing Split
          |
          v
    Model Initialization
          |
          v
    Forward Propagation
          |
          v
    Cross-Entropy Loss
          |
          v
    Backpropagation
          |
          v
    Gradient Clipping
          |
          v
    Adam Optimization
          |
          v
    Evaluation
          |
          v
    Model Comparison
          |
          v
    Checkpoint Storage

### 8.1 Loss Function

The implementation uses cross-entropy loss:

\[
L=-\sum_{i=1}^{N}y_i\log(\hat{y}_i)
\]

For multiclass classification, the actual implementation uses the corresponding categorical cross-entropy calculation with logits.

### 8.2 Optimization

Adam adjusts trainable parameters using estimated first and second moments of the gradients.

Gradient clipping restricts the gradient norm to reduce the risk of unstable updates.

### 8.3 Evaluation Metrics

The implementation reports:

- Training loss.
- Test loss.
- Test accuracy.
- Trainable parameter count.
- Training duration.

Accuracy is:

\[
Accuracy=\frac{Correct\ Predictions}{Total\ Predictions}
\]

The experiment uses a separate synthetic test dataset.

A fixed random seed improves reproducibility, although execution details and accelerator hardware can still produce numerical differences.

## 9. JavaScript Event-Driven Implementation

The JavaScript implementation takes a different engineering approach.

Instead of training neural networks, it provides a numerical recurrent-cell simulator with event-driven sequence processing.

Its main components are:

| Component | Responsibility |
|---|---|
| `GRUCell` | Calculates reset, update, candidate, and hidden states |
| `LSTMCell` | Calculates forget, input, output, candidate, cell, and hidden states |
| `SequenceProcessor` | Processes a sequence one element at a time |
| `EventEmitter` | Publishes step, completion, and failure events |
| Numerical utilities | Perform vector and matrix operations |

The event-driven design separates numerical calculations from sequence execution and monitoring.

The processor publishes intermediate gate values, allowing external listeners to inspect the computation.

Asynchronous execution yields control to the Node.js event loop between sequence steps.

This is useful for monitoring and simulation. It is not a replacement for an optimized tensor-training framework.

The implementation uses deterministic example parameters to make its behavior repeatable.

## 10. C++17 Numerical Engine

The C++ implementation focuses on explicit numerical computation and domain separation.

Its main classes and structures are:

- `GRUCell`
- `LSTMCell`
- `GRUParameters`
- `LSTMParameters`
- `GateParameters`
- `GRUResult`
- `LSTMResult`

The numerical layer implements:

- Stable sigmoid evaluation.
- Hyperbolic tangent.
- Vector addition.
- Element-wise multiplication.
- Matrix-vector multiplication.
- Dimension validation.

The GRU and LSTM classes independently calculate their respective recurrent transformations.

The implementation uses `std::vector` for dynamic tensor-like storage.

Its explicit numerical operations make it possible to examine computational dependencies and intermediate state transitions.

The program performs inference only. It does not implement backpropagation or parameter optimization.

### 10.1 Computational Complexity

For one recurrent step with input dimension \(D\) and hidden dimension \(H\), the dominant matrix operations require approximately:

\[
O(H D+H^2)
\]

The approximate cost for a sequence of length \(T\) is:

\[
O(T(H D+H^2))
\]

The constants differ between GRU and LSTM because of their respective numbers of gate transformations.

The implementation uses ordinary nested vectors. Production implementations generally benefit from contiguous tensor storage, optimized matrix multiplication, and hardware acceleration.

## 11. Java 17 Enterprise Experiment Management

The Java implementation models the lifecycle of recurrent-model research experiments.

It separates architecture configuration, gate metadata, experiment state, metrics, and management services.

### 11.1 Domain Types

The principal domain types include:

| Type | Purpose |
|---|---|
| `Architecture` | Distinguishes GRU and LSTM |
| `GateType` | Identifies recurrent gates |
| `ExperimentStatus` | Defines lifecycle states |
| `ModelConfiguration` | Stores model hyperparameters |
| `ExperimentMetrics` | Validates evaluation results |
| `Experiment` | Represents an individual experiment |
| `ExperimentService` | Manages experiment registration and retrieval |

### 11.2 Lifecycle

The experiment state machine is:

    CREATED
       |
       v
    VALIDATED
       |
       v
    RUNNING
       |
       v
    COMPLETED
       |
       v
    APPROVED

Failure transitions are supported from CREATED, VALIDATED, RUNNING, and COMPLETED.

APPROVED and FAILED are terminal states in this implementation.

Invalid transitions raise exceptions.

### 11.3 Metric Validation

The model checks:

- Accuracy between zero and one.
- Precision between zero and one.
- Recall between zero and one.
- F1 score between zero and one.
- Finite, non-negative loss.

An experiment cannot be approved if its accuracy or loss fails the defined acceptance thresholds.

These thresholds are demonstration policies rather than universal scientific standards.

### 11.4 Enterprise Implications

Separating model execution from experiment management supports:

- Experiment traceability.
- Consistent configuration validation.
- Lifecycle monitoring.
- Reproducibility records.
- Metric governance.
- Comparison across architectures.
- Controlled result approval.

The Java program simulates experiment outcomes. It does not execute neural-network training.

## 12. PostgreSQL Experiment Tracking

The PostgreSQL implementation provides persistent storage for recurrent-model experiments.

The relational structure separates architecture metadata, datasets, experiments, training runs, metrics, and approvals.

### 12.1 Entity Relationships

    Research Users
          |
          v
    Experiments
          |
          +--------------------+
          |                    |
          v                    v
    Architectures           Datasets
          |
          v
    Gate Definitions

    Experiments
          |
          v
    Training Runs
          |
          +-------------------+
          |                   |
          v                   v
    Evaluation Metrics   Model Checkpoints

    Experiments
          |
          v
    Approval Policies
          |
          v
    Experiment Approvals

    Experiments
          |
          v
    Experiment Events

### 12.2 Main Tables

| Table | Purpose |
|---|---|
| `research_users` | Researcher and reviewer identities |
| `datasets` | Dataset metadata and integrity information |
| `architectures` | GRU and LSTM definitions |
| `gate_definitions` | Architecture-specific gate information |
| `experiments` | Model configurations and lifecycle states |
| `experiment_events` | Status-change audit history |
| `training_runs` | Individual training executions |
| `evaluation_metrics` | Training, validation, and test results |
| `model_checkpoints` | Checkpoint metadata |
| `approval_policies` | Result acceptance conditions |
| `experiment_approvals` | Reviewer decisions |

### 12.3 Database Integrity

The database uses:

- Primary keys.
- Foreign keys.
- Unique constraints.
- Check constraints.
- Enumerated types.
- Indexes.
- Triggers.
- Stored functions.
- Stored procedures.
- Transactions.

The experiment transition trigger restricts invalid lifecycle changes.

The training-run trigger validates timestamps and failure information.

The configuration trigger ensures that the model input dimension matches the registered dataset feature count.

### 12.4 Approval Evaluation

The approval function evaluates:

1. Whether an active policy exists.
2. Whether the experiment exists.
3. Whether a completed training run exists.
4. Whether required test metrics are available.
5. Whether accuracy meets the minimum threshold.
6. Whether loss satisfies the maximum threshold.

The approval procedure additionally verifies that the reviewer has an appropriate role.

The procedure performs the approval decision and experiment-state update within the surrounding transaction.

The database records metadata and decisions. Actual checkpoint access, model execution, and storage authorization must be enforced by the application and infrastructure.

## 13. Gate-Level Mathematical Comparison

The principal difference between the two architectures can be expressed through their state transitions.

### GRU

\[
r_t=\sigma(W_r x_t+U_r h_{t-1}+b_r)
\]

\[
z_t=\sigma(W_z x_t+U_z h_{t-1}+b_z)
\]

\[
n_t=\tanh(W_n x_t+U_n(r_t\odot h_{t-1})+b_n)
\]

\[
h_t=(1-z_t)\odot n_t+z_t\odot h_{t-1}
\]

The equations above use a compact notation. The PyTorch implementation uses separate input and recurrent biases and applies the reset gate to the recurrent candidate contribution.

### LSTM

\[
f_t=\sigma(W_f x_t+U_f h_{t-1}+b_f)
\]

\[
i_t=\sigma(W_i x_t+U_i h_{t-1}+b_i)
\]

\[
o_t=\sigma(W_o x_t+U_o h_{t-1}+b_o)
\]

\[
\tilde{C}_t=\tanh(W_Cx_t+U_Ch_{t-1}+b_C)
\]

\[
C_t=f_t\odot C_{t-1}+i_t\odot\tilde{C}_t
\]

\[
h_t=o_t\odot\tanh(C_t)
\]

The LSTM maintains two state representations, whereas the GRU combines its information into one hidden-state pathway.

## 14. Practical Limitations

The five implementations have different responsibilities.

| Implementation | Primary responsibility | Limitation |
|---|---|---|
| Python | Training and evaluating actual GRU and LSTM models | Uses a small synthetic dataset |
| JavaScript | Numerical simulation and event-driven inspection | Does not train model parameters |
| C++17 | Explicit recurrent inference calculations | Does not implement automatic differentiation |
| Java 17 | Enterprise experiment lifecycle and governance | Simulates experiment results |
| PostgreSQL | Persistent experiment metadata and approval records | Does not execute tensor operations |

The JavaScript and C++ examples use illustrative deterministic weights. Their results should not be interpreted as trained-model performance.

The Java enterprise model uses predefined metrics to demonstrate lifecycle and approval behavior.

The SQL script assumes a PostgreSQL database with permission to create schemas, types, functions, procedures, and tables.

## 15. Execution and Validation

### Python

The Python implementation requires PyTorch.

Run the script with:

`python gru_lstm.py`

To specify training settings:

`python gru_lstm.py --epochs 12 --hidden-size 64 --batch-size 32`

The script trains three models:

- Manual GRU.
- PyTorch GRU.
- PyTorch LSTM.

It prints training loss and test performance and stores the model state dictionaries in `gru_lstm_comparison.pt`.

### JavaScript

Run:

`node gru_lstm.js`

The program processes a sample sequence through both recurrent architectures and prints gate values, hidden states, and validation errors.

### C++17

Compile:

`g++ -std=c++17 -O2 -Wall -Wextra -pedantic gru_lstm.cpp -o gru_lstm`

Execute:

`./gru_lstm`

The executable performs GRU and LSTM sequence inference and displays parameter counts.

### Java 17

Compile:

`javac GRULSTMEnterprise.java`

Execute:

`java GRULSTMEnterprise`

The application registers experiments, validates configurations, processes lifecycle transitions, compares metrics, and demonstrates invalid operations.

### PostgreSQL

Execute the SQL script using a PostgreSQL client with the required privileges.

The script creates the `recurrent_lab` schema, inserts sample data, evaluates experiment eligibility, processes approvals, and generates reports.

## 16. Performance, Security, and Reproducibility

### Performance

Important performance factors include:

- Input sequence length.
- Hidden-state dimension.
- Number of recurrent layers.
- Batch size.
- Parameter count.
- Memory consumption.
- Hardware acceleration.
- Training and inference workloads.

GRU often requires fewer gate computations and parameters than LSTM at equivalent dimensions. Actual runtime must be measured rather than inferred solely from parameter counts.

### Numerical Stability

Training recurrent networks can produce unstable gradients.

Useful controls include:

- Gradient clipping.
- Appropriate initialization.
- Learning-rate selection.
- Input normalization.
- Finite-value validation.
- Training-loss monitoring.

### Security

Model development environments should protect:

- Training datasets.
- Model checkpoints.
- Experiment credentials.
- Storage locations.
- Database accounts.
- Research metadata.

Checkpoint files should be loaded only from trusted sources. Access to database approval procedures should follow least-privilege principles.

### Reproducibility

Experiments should record:

- Random seed.
- Dataset version.
- Dataset checksum.
- Model architecture.
- Hidden dimension.
- Layer count.
- Optimizer.
- Learning rate.
- Batch size.
- Training duration.
- Evaluation metrics.
- Checkpoint checksum.

A reproducible experiment requires consistent data, preprocessing, configuration, software versions, and evaluation procedures.

## 17. Technical Distinctions

The main concepts covered by these implementations have distinct responsibilities:

| Concept | Technical responsibility |
|---|---|
| Recurrent state | Represents information carried across sequence positions |
| Reset gate | Controls previous-state contribution to the GRU candidate |
| Update gate | Controls the GRU hidden-state interpolation |
| GRU candidate | Represents newly calculated hidden information |
| LSTM forget gate | Controls retained cell-state information |
| LSTM input gate | Controls information entering the cell state |
| LSTM output gate | Controls information exposed through the hidden state |
| Hidden state | Represents the recurrent output |
| Cell state | Provides LSTM's separate information pathway |
| Backpropagation through time | Calculates gradients across sequence steps |
| Optimizer | Updates trainable parameters |
| Experiment tracking | Records configurations, runs, and measurements |
| Evaluation | Measures model performance on specified data |
| Approval policy | Determines whether recorded results satisfy acceptance conditions |

The reset gate and update gate are not interchangeable. The reset gate affects candidate-state computation, while the update gate controls the final hidden-state combination.

Similarly, the LSTM forget gate does not perform the same operation as the GRU reset gate. The forget gate acts directly on the previous cell state, whereas the GRU reset gate regulates recurrent information entering the candidate computation.

These distinctions are essential when implementing, evaluating, and comparing gated recurrent architectures.
