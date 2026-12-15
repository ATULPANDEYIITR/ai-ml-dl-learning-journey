# Parameter-Efficient Fine-Tuning (PEFT)

## 1. Project overview

Parameter-Efficient Fine-Tuning (PEFT) is a collection of techniques that adapt pretrained machine learning models to downstream tasks without updating every parameter in the original model.

Traditional full fine-tuning updates all model parameters. This can require substantial GPU memory, computational resources, and storage.

PEFT reduces these requirements by introducing smaller trainable components while keeping most pretrained parameters frozen.

This project implements a cross-language PEFT resource estimator using:

1. Python 3
2. JavaScript (Node.js)
3. C++17
4. Java 17
5. PostgreSQL

All five implementations solve the same resource-estimation problem independently.

The estimator compares four approaches:

- Full Fine-Tuning
- LoRA
- Adapter-Based Fine-Tuning
- QLoRA

## 2. Problem definition

Given a model layer with input dimension, output dimension, LoRA rank, and adapter bottleneck dimension, calculate:

- Total model parameters.
- Trainable parameters.
- Frozen parameters.
- Percentage of parameters not requiring updates.
- Base model storage.
- Trainable weight storage.
- Gradient storage.
- Adam optimizer storage.
- Estimated total training memory.

The objective is to understand how different fine-tuning strategies affect resource requirements.

## 3. Technical concepts

### 3.1 Full fine-tuning

Full fine-tuning updates all parameters of the original model.

For a dense layer:

Total parameters = Input dimension × Output dimension

Trainable parameters = Total parameters

Frozen parameters = 0

This approach provides maximum flexibility but generally has the highest training memory requirements.

### 3.2 LoRA (Low-Rank Adaptation)

LoRA introduces trainable low-rank matrices into a pretrained model.

Instead of updating the original weight matrix directly, it approximates the weight update using two smaller matrices.

The mathematical representation is:

W' = W + BA

Where:

- W represents pretrained weights.
- A represents the down-projection matrix.
- B represents the up-projection matrix.
- BA represents the low-rank weight update.

For an input dimension d_in, output dimension d_out, and rank r:

LoRA trainable parameters = r × (d_in + d_out)

The original pretrained weights remain frozen.

The rank controls the capacity of the low-rank adaptation.

A smaller rank generally reduces the number of trainable parameters.

### 3.3 Adapter-based fine-tuning

Adapters introduce small trainable neural network components into a pretrained architecture.

A typical adapter contains:

1. Down-projection layer.
2. Nonlinear activation.
3. Up-projection layer.
4. Residual connection.

For this estimator, the adapter is represented using two linear projections and their biases.

The trainable parameter count is:

Down projection = d_in × bottleneck

Up projection = bottleneck × d_out

Bias parameters = bottleneck + d_out

Total adapter parameters = (d_in × bottleneck) + (bottleneck × d_out) + bottleneck + d_out

The original base layer remains frozen.

### 3.4 QLoRA (Quantized Low-Rank Adaptation)

QLoRA combines quantization and LoRA.

It keeps pretrained model weights in low-bit quantized storage while training low-rank adaptation parameters.

The principal characteristics are:

- Quantized pretrained weights.
- Frozen original model parameters.
- Trainable LoRA matrices.
- Reduced base-model storage requirements.

The estimator assumes four-bit base-model storage and FP32 trainable parameters.

Actual QLoRA implementations commonly use additional techniques such as NF4 quantization, double quantization, and paged optimizers.

These implementation details are not simulated by this resource estimator.

## 4. Mathematical model

Let:

- I = Input dimension.
- O = Output dimension.
- R = LoRA rank.
- A = Adapter bottleneck dimension.
- P = Total base parameters.
- T = Trainable parameters.
- F = Frozen parameters.

### Total parameters

P = I × O

### LoRA parameters

T = R × (I + O)

### Adapter parameters

T = (I × A) + (A × O) + A + O

### QLoRA parameters

T = R × (I + O)

### Frozen parameters

F = P - T

### Parameter reduction

Reduction (%) = (1 - T/P) × 100

### Memory estimation

The implementations use the following assumptions:

| Component | Precision | Storage |
|---|---:|---:|
| Standard base weights | 32-bit | 4 bytes per parameter |
| QLoRA base weights | 4-bit | 0.5 bytes per parameter |
| Trainable weights | 32-bit | 4 bytes per parameter |
| Gradients | 32-bit | 4 bytes per parameter |
| Adam first moment | 32-bit | 4 bytes per parameter |
| Adam second moment | 32-bit | 4 bytes per parameter |

The estimated training memory is:

Base memory + Trainable weight memory + Gradient memory + Adam optimizer memory

The base-memory calculation includes only frozen weights. Trainable weights are counted separately.

This prevents double-counting.

## 5. Project architecture

### Python implementation

The Python implementation uses:

- Dataclasses for configuration and result management.
- Object-oriented resource estimation.
- Input validation.
- Safe error handling.
- Command-line arguments.
- Structured output formatting.

### JavaScript implementation

The JavaScript implementation uses:

- ES6 classes.
- Constructor-based validation.
- Switch-based method selection.
- Number.isSafeInteger() for numeric safety.
- Node.js command-line arguments.
- CommonJS module exports.

### C++17 implementation

The C++ implementation uses:

- Structures for configuration and results.
- A dedicated estimation class.
- Strong integer overflow checks.
- Standard library containers.
- Exception-based validation.
- C++17 language features.

### Java 17 implementation

The Java implementation uses:

- Java records.
- Encapsulated estimator logic.
- Math.multiplyExact() and Math.addExact().
- ArrayList collections.
- Locale-independent numeric formatting.
- Exception-based validation.

### PostgreSQL implementation

The SQL implementation uses:

- Dedicated PEFT schema.
- Configuration table.
- Estimation history table.
- PL/pgSQL functions.
- Constraints and foreign keys.
- Stored estimation results.
- Historical comparison view.
- Byte-formatting utility.

## 6. Execution instructions

### 6.1 Python

Requirements:

- Python 3.9 or later.
- No external packages required.

Save the script as:

peft_estimator.py

Run:

    python peft_estimator.py

Custom configuration:

    python peft_estimator.py --input-dim 4096 --output-dim 4096 --rank 8 --adapter-dim 64

### 6.2 JavaScript

Requirements:

- Node.js 18 or later.
- No external packages required.

Save the implementation as:

peft_estimator.js

Run:

    node peft_estimator.js

Custom configuration:

    node peft_estimator.js --input-dim 4096 --output-dim 4096 --rank 16 --adapter-dim 32

### 6.3 C++17

Requirements:

- GCC 8 or later, or another C++17-compatible compiler.

Save the implementation as:

peft_estimator.cpp

Compile:

    g++ -std=c++17 -O2 -Wall -Wextra -pedantic peft_estimator.cpp -o peft_estimator

Execute:

    ./peft_estimator

Custom configuration:

    ./peft_estimator --input-dim 4096 --output-dim 4096 --rank 8 --adapter-dim 64

On Windows:

    g++ -std=c++17 -O2 -Wall -Wextra -pedantic peft_estimator.cpp -o peft_estimator.exe

    .\peft_estimator.exe

### 6.4 Java 17

Requirements:

- JDK 17 or later.

Save the implementation as:

PEFTResourceEstimator.java

Compile:

    javac PEFTResourceEstimator.java

Run:

    java PEFTResourceEstimator

Custom configuration:

    java PEFTResourceEstimator --input-dim 4096 --output-dim 4096 --rank 16 --adapter-dim 32

### 6.5 PostgreSQL

Requirements:

- PostgreSQL 14 or later.
- A database account with permission to create schemas, tables, functions, and views.

Save the SQL implementation as:

peft_estimator.sql

Execute:

    psql -U postgres -d your_database -f peft_estimator.sql

The script creates the peft schema and its database objects.

The demonstration registers an example configuration and calculates all four fine-tuning strategies.

For additional configurations:

    SELECT peft.register_configuration(
        'small_transformer',
        2048,
        2048,
        8,
        32
    );

For a specific configuration:

    SELECT *
    FROM peft.estimate(2, 'LORA');

To compare all methods:

    SELECT *
    FROM peft.compare_methods(2);

To inspect historical comparisons:

    SELECT *
    FROM peft.latest_comparison;

## 7. Input validation and security

All implementations validate:

- Positive input dimensions.
- Positive output dimensions.
- Positive LoRA rank.
- Positive adapter bottleneck.
- LoRA rank not exceeding the smaller layer dimension.
- Adapter bottleneck not exceeding output dimension.
- Supported PEFT method names.
- Trainable parameter count not exceeding base parameter count.

Additional safeguards include:

- Python integer validation.
- JavaScript safe integer validation.
- C++ integer overflow checks.
- Java exact arithmetic operations.
- PostgreSQL constraints and parameterized stored functions.

The SQL implementation does not execute dynamically constructed SQL statements.

Database access should follow the principle of least privilege.

## 8. Complexity analysis

Let:

- P represent the number of base parameters.
- T represent the number of trainable parameters.
- M represent the number of fine-tuning methods.

The calculation for each method uses a constant number of arithmetic operations.

Time complexity per method:

O(1)

Time complexity for comparing all methods:

O(M)

Since the implementation compares four fixed methods:

O(1)

Auxiliary space complexity:

O(M)

The comparison result contains a fixed number of records, so memory requirements for the estimator itself remain constant.

The implementation does not load model weights, datasets, or neural network tensors.

## 9. Expected technical considerations

The estimated memory is a simplified theoretical estimate rather than an exact GPU memory prediction.

Real training memory can also include:

- Model activations.
- Attention intermediate tensors.
- CUDA workspace allocations.
- Temporary gradient buffers.
- Quantization metadata.
- Memory fragmentation.
- Framework-specific caching.
- Sequence length and batch-size effects.
- Mixed-precision computation.
- Gradient checkpointing overhead.

For QLoRA, four-bit storage is an approximation. Real quantized storage may require extra memory for quantization scales, metadata, and other quantization parameters.

For adapters, the estimator models a single bottleneck adapter attached to the selected dense layer. A complete transformer model may contain multiple adapters.

The comparison also assumes FP32 trainable weights, FP32 gradients, and two FP32 Adam optimizer states. Mixed-precision training and optimizer implementations can change these requirements.

## 10. Practical applications

This project can support:

1. Comparing full fine-tuning and parameter-efficient approaches.
2. Estimating trainable parameter requirements.
3. Understanding LoRA rank selection.
4. Planning adapter bottleneck dimensions.
5. Understanding QLoRA storage savings.
6. Comparing model adaptation strategies.
7. Building resource-planning tools for transformer models.
8. Supporting AI infrastructure and GPU capacity planning.
9. Developing reproducible PEFT benchmarking workflows.
10. Teaching parameter-efficient machine learning techniques.

## 11. Limitations

This is a resource-estimation project, not a neural network training framework.

It does not:

- Load pretrained transformer models.
- Download model checkpoints.
- Process training datasets.
- Execute gradient descent.
- Generate LoRA matrices.
- Perform real quantization.
- Measure actual GPU memory.
- Calculate model accuracy.
- Evaluate convergence.
- Compare downstream task performance.

Actual PEFT training can be implemented using libraries such as Hugging Face PEFT, Transformers, PyTorch, and bitsandbytes.

## 12. Future extensions

Potential extensions include:

- Multi-layer transformer resource estimation.
- Attention and feed-forward layer analysis.
- Multiple adapter placement strategies.
- NF4 quantization estimation.
- Double quantization overhead.
- FP16 and BF16 memory models.
- Gradient checkpointing estimates.
- Batch-size and sequence-length calculations.
- GPU capacity recommendations.
- Actual LoRA matrix initialization.
- Synthetic training and convergence benchmarking.
- Integration with Hugging Face PEFT.
- Model-specific resource comparison dashboards.

## 13. Conclusion

This project provides five independent implementations of a common PEFT resource-estimation problem.

It demonstrates how Full Fine-Tuning, LoRA, Adapters, and QLoRA differ in trainable parameter counts and estimated training memory.

The implementations provide a foundation for understanding parameter-efficient model adaptation, resource optimization, and practical planning for large language model fine-tuning.
