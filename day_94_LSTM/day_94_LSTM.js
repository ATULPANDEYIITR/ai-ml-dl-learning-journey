"use strict";

/*
 * LSTM Cell State and Gate Mechanisms
 *
 * Node.js 18+
 *
 * Engineering perspective:
 * - Event-driven sequence processing
 * - Asynchronous inference
 * - Gate inspection
 * - State isolation between sequences
 * - Input validation
 * - Cancellation and error handling
 * - Bounded sequence processing
 */

const { EventEmitter } = require("node:events");
const { performance } = require("node:perf_hooks");

// -------------------------------------------------------
// 1. Numerical functions
// -------------------------------------------------------

function sigmoid(value) {
    if (!Number.isFinite(value)) {
        throw new TypeError("Sigmoid input must be finite");
    }

    if (value >= 0) {
        const z = Math.exp(-Math.min(value, 709));
        return 1 / (1 + z);
    }

    const z = Math.exp(Math.max(value, -709));
    return z / (1 + z);
}

function tanh(value) {
    if (!Number.isFinite(value)) {
        throw new TypeError("Tanh input must be finite");
    }

    return Math.tanh(value);
}

function validateVector(vector, expectedLength, name) {
    if (!Array.isArray(vector) || vector.length !== expectedLength) {
        throw new RangeError(
            `${name} must contain exactly ${expectedLength} elements`
        );
    }

    for (const value of vector) {
        if (!Number.isFinite(value)) {
            throw new TypeError(`${name} contains a non-finite value`);
        }
    }
}

function multiplyVectors(a, b) {
    return a.map((value, index) => value * b[index]);
}

function addVectors(a, b) {
    return a.map((value, index) => value + b[index]);
}

// -------------------------------------------------------
// 2. Deterministic parameter initialization
// -------------------------------------------------------

class RandomGenerator {
    constructor(seed = 42) {
        this.state = seed >>> 0;
    }

    next() {
        this.state = (1664525 * this.state + 1013904223) >>> 0;
        return this.state / 4294967296;
    }

    uniform(min, max) {
        return min + this.next() * (max - min);
    }
}

function initializeMatrix(rows, columns, rng, scale) {
    return Array.from(
        { length: rows },
        () => Array.from(
            { length: columns },
            () => rng.uniform(-scale, scale)
        )
    );
}

// -------------------------------------------------------
// 3. LSTM configuration
// -------------------------------------------------------

class LSTMConfiguration {
    constructor(inputSize, hiddenSize) {
        if (!Number.isInteger(inputSize) || inputSize <= 0) {
            throw new RangeError("Invalid input size");
        }

        if (!Number.isInteger(hiddenSize) || hiddenSize <= 0) {
            throw new RangeError("Invalid hidden size");
        }

        this.inputSize = inputSize;
        this.hiddenSize = hiddenSize;

        Object.freeze(this);
    }
}

// -------------------------------------------------------
// 4. LSTM cell
// -------------------------------------------------------

class LSTMCell {
    constructor(configuration, seed = 42) {
        this.configuration = configuration;

        const { inputSize, hiddenSize } = configuration;
        const combinedSize = inputSize + hiddenSize;

        const rng = new RandomGenerator(seed);
        const scale = Math.sqrt(
            2 / (combinedSize + hiddenSize)
        );

        this.parameters = {
            forget: initializeMatrix(
                hiddenSize, combinedSize, rng, scale
            ),
            input: initializeMatrix(
                hiddenSize, combinedSize, rng, scale
            ),
            candidate: initializeMatrix(
                hiddenSize, combinedSize, rng, scale
            ),
            output: initializeMatrix(
                hiddenSize, combinedSize, rng, scale
            )
        };

        this.biases = {
            forget: Array(hiddenSize).fill(1),
            input: Array(hiddenSize).fill(0),
            candidate: Array(hiddenSize).fill(0),
            output: Array(hiddenSize).fill(0)
        };
    }

    createState() {
        const size = this.configuration.hiddenSize;

        return {
            hidden: Array(size).fill(0),
            cell: Array(size).fill(0)
        };
    }

    linear(matrix, vector, bias) {
        return matrix.map((row, index) => {
            let result = bias[index];

            for (let j = 0; j < vector.length; j++) {
                result += row[j] * vector[j];
            }

            return result;
        });
    }

    forward(input, previousState) {
        const { inputSize, hiddenSize } = this.configuration;

        validateVector(input, inputSize, "Input");
        validateVector(
            previousState.hidden, hiddenSize, "Hidden state"
        );
        validateVector(
            previousState.cell, hiddenSize, "Cell state"
        );

        const combined = [
            ...input,
            ...previousState.hidden
        ];

        // Gate activation values.
        const forgetGate = this.linear(
            this.parameters.forget,
            combined,
            this.biases.forget
        ).map(sigmoid);

        const inputGate = this.linear(
            this.parameters.input,
            combined,
            this.biases.input
        ).map(sigmoid);

        const candidate = this.linear(
            this.parameters.candidate,
            combined,
            this.biases.candidate
        ).map(tanh);

        // Preserve selected historical information and
        // introduce selected candidate information.
        const retainedInformation = multiplyVectors(
            forgetGate,
            previousState.cell
        );

        const newInformation = multiplyVectors(
            inputGate,
            candidate
        );

        const cell = addVectors(
            retainedInformation,
            newInformation
        );

        const outputGate = this.linear(
            this.parameters.output,
            combined,
            this.biases.output
        ).map(sigmoid);

        const hidden = multiplyVectors(
            outputGate,
            cell.map(tanh)
        );

        return {
            state: { hidden, cell },
            gates: {
                forget: forgetGate,
                input: inputGate,
                candidate,
                output: outputGate
            }
        };
    }
}

// -------------------------------------------------------
// 5. Event-driven sequence processor
// -------------------------------------------------------

class SequenceProcessor extends EventEmitter {
    constructor(cell, options = {}) {
        super();

        this.cell = cell;
        this.maximumSequenceLength = options.maximumSequenceLength ?? 10000;

        if (
            !Number.isInteger(this.maximumSequenceLength) ||
            this.maximumSequenceLength <= 0
        ) {
            throw new RangeError("Invalid maximum sequence length");
        }

        this.processing = false;
    }

    async process(sequence, options = {}) {
        if (this.processing) {
            throw new Error("This processor is already processing a sequence");
        }

        if (!Array.isArray(sequence) || sequence.length === 0) {
            throw new TypeError("Sequence must be a non-empty array");
        }

        if (sequence.length > this.maximumSequenceLength) {
            throw new RangeError("Sequence exceeds configured limit");
        }

        const { signal } = options;

        if (signal?.aborted) {
            throw new Error("Sequence processing was cancelled");
        }

        this.processing = true;

        const started = performance.now();
        let state = this.cell.createState();
        const history = [];

        try {
            for (let index = 0; index < sequence.length; index++) {
                if (signal?.aborted) {
                    throw new Error("Sequence processing was cancelled");
                }

                const result = this.cell.forward(sequence[index], state);

                state = result.state;

                const event = {
                    timestep: index + 1,
                    gates: result.gates,
                    cellState: [...state.cell],
                    hiddenState: [...state.hidden]
                };

                history.push(event);

                // Consumers can subscribe to individual timesteps.
                this.emit("timestep", Object.freeze(event));

                // Yield periodically to avoid monopolizing the
                // JavaScript event loop on long sequences.
                if ((index + 1) % 64 === 0) {
                    await new Promise(resolve => setImmediate(resolve));
                }
            }

            const result = {
                finalState: state,
                history,
                durationMs: performance.now() - started
            };

            this.emit("complete", result);

            return result;
        } catch (error) {
            this.emit("processingError", error);
            throw error;
        } finally {
            this.processing = false;
        }
    }
}

// -------------------------------------------------------
// 6. Classification service
// -------------------------------------------------------

class SequenceClassifier {
    constructor(hiddenSize, seed = 100) {
        const rng = new RandomGenerator(seed);

        this.weights = Array.from(
            { length: hiddenSize },
            () => rng.uniform(-0.5, 0.5)
        );

        this.bias = 0;
    }

    predict(hiddenState) {
        validateVector(
            hiddenState,
            this.weights.length,
            "Classifier input"
        );

        const score = hiddenState.reduce(
            (sum, value, index) =>
                sum + value * this.weights[index],
            this.bias
        );

        return {
            probability: sigmoid(score),
            predictedClass: sigmoid(score) >= 0.5 ? 1 : 0
        };
    }
}

// -------------------------------------------------------
// 7. Execution and verification
// -------------------------------------------------------

async function main() {
    const configuration = new LSTMConfiguration(2, 4);
    const cell = new LSTMCell(configuration);

    const processor = new SequenceProcessor(cell, {
        maximumSequenceLength: 1000
    });

    const classifier = new SequenceClassifier(4);

    processor.on("timestep", event => {
        console.log(
            `Timestep ${event.timestep}:`,
            {
                forget: event.gates.forget.map(x => x.toFixed(3)),
                input: event.gates.input.map(x => x.toFixed(3)),
                output: event.gates.output.map(x => x.toFixed(3))
            }
        );
    });

    processor.on("processingError", error => {
        console.error("Processing failure:", error.message);
    });

    const sequence = [
        [0.2, 0.8],
        [0.4, 0.6],
        [0.7, 0.3],
        [0.9, 0.1],
        [0.5, 0.5]
    ];

    const result = await processor.process(sequence);

    const classification = classifier.predict(
        result.finalState.hidden
    );

    console.log("\nFinal cell state:", result.finalState.cell);
    console.log("Final hidden state:", result.finalState.hidden);
    console.log("Classification:", classification);
    console.log(
        "Processing time:",
        result.durationMs.toFixed(3),
        "ms"
    );

    // Independent gate checks.
    console.assert(sigmoid(0) === 0.5);
    console.assert(tanh(0) === 0);

    for (const event of result.history) {
        for (const name of ["forget", "input", "output"]) {
            if (!event.gates[name].every(x => x >= 0 && x <= 1)) {
                throw new Error(`Invalid ${name} gate value`);
            }
        }
    }

    console.log("All validation checks passed.");
}

main().catch(error => {
    console.error("Application failure:", error.message);
    process.exitCode = 1;
});
