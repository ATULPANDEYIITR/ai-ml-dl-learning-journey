"use strict";

/*
 * GRU and LSTM: Event-Driven Recurrent Neural Network Simulator
 *
 * Demonstrates:
 * - Reset gate
 * - Update gate
 * - Candidate hidden state
 * - Hidden-state transitions
 * - LSTM input, forget, and output gates
 * - Asynchronous sequence processing
 * - Event-driven monitoring
 * - Numerical validation
 *
 * Runtime: Node.js 18+
 */

const { EventEmitter } = require("node:events");

// ============================================================
// 1. Numerical utilities
// ============================================================

function sigmoid(x) {
    if (!Number.isFinite(x)) {
        throw new RangeError("Sigmoid input must be finite.");
    }

    if (x >= 0) {
        return 1 / (1 + Math.exp(-x));
    }

    const exp = Math.exp(x);
    return exp / (1 + exp);
}

function tanh(x) {
    if (!Number.isFinite(x)) {
        throw new RangeError("Tanh input must be finite.");
    }

    return Math.tanh(x);
}

function validateVector(vector, name) {
    if (!Array.isArray(vector) || vector.length === 0) {
        throw new TypeError(`${name} must be a nonempty array.`);
    }

    for (const value of vector) {
        if (!Number.isFinite(value)) {
            throw new RangeError(`${name} contains invalid numbers.`);
        }
    }
}

function validateMatrix(matrix, rows, columns, name) {
    if (!Array.isArray(matrix) || matrix.length !== rows) {
        throw new RangeError(`${name} has an invalid row count.`);
    }

    for (const row of matrix) {
        validateVector(row, name);

        if (row.length !== columns) {
            throw new RangeError(`${name} has an invalid column count.`);
        }
    }
}

function dot(weights, values) {
    if (weights.length !== values.length) {
        throw new RangeError("Vector dimensions do not match.");
    }

    return weights.reduce(
        (sum, weight, index) => sum + weight * values[index],
        0
    );
}

function matrixVector(matrix, vector) {
    return matrix.map(row => dot(row, vector));
}

function addVectors(a, b) {
    if (a.length !== b.length) {
        throw new RangeError("Vector dimensions do not match.");
    }

    return a.map((value, index) => value + b[index]);
}

function mapVector(vector, operation) {
    return vector.map(operation);
}

function multiplyVectors(a, b) {
    if (a.length !== b.length) {
        throw new RangeError("Vector dimensions do not match.");
    }

    return a.map((value, index) => value * b[index]);
}

function zeros(size) {
    return Array(size).fill(0);
}

// ============================================================
// 2. GRU cell
// ============================================================

class GRUCell {

    constructor(inputSize, hiddenSize, weights) {

        if (inputSize <= 0 || hiddenSize <= 0) {
            throw new RangeError("Layer dimensions must be positive.");
        }

        this.inputSize = inputSize;
        this.hiddenSize = hiddenSize;

        this.weights = structuredClone(weights);

        const groups = ["reset", "update", "candidate"];

        for (const group of groups) {

            const parameters = this.weights[group];

            if (!parameters) {
                throw new Error(`Missing ${group} parameters.`);
            }

            validateMatrix(
                parameters.input,
                hiddenSize,
                inputSize,
                `${group}.input`
            );

            validateMatrix(
                parameters.recurrent,
                hiddenSize,
                hiddenSize,
                `${group}.recurrent`
            );

            validateVector(parameters.bias, `${group}.bias`);

            if (parameters.bias.length !== hiddenSize) {
                throw new RangeError("Invalid bias dimensions.");
            }
        }
    }

    calculateGate(name, input, hidden, activation) {

        const parameters = this.weights[name];

        const inputContribution = matrixVector(
            parameters.input,
            input
        );

        const recurrentContribution = matrixVector(
            parameters.recurrent,
            hidden
        );

        return inputContribution.map((value, index) => {

            const total =
                value +
                recurrentContribution[index] +
                parameters.bias[index];

            return activation(total);
        });
    }

    forward(input, previousHidden) {

        validateVector(input, "Input");
        validateVector(previousHidden, "Previous hidden state");

        if (input.length !== this.inputSize) {
            throw new RangeError("Incorrect input dimensions.");
        }

        if (previousHidden.length !== this.hiddenSize) {
            throw new RangeError("Incorrect hidden dimensions.");
        }

        const resetGate = this.calculateGate(
            "reset",
            input,
            previousHidden,
            sigmoid
        );

        const updateGate = this.calculateGate(
            "update",
            input,
            previousHidden,
            sigmoid
        );

        const candidateParameters = this.weights.candidate;

        const inputContribution = matrixVector(
            candidateParameters.input,
            input
        );

        const recurrentContribution = matrixVector(
            candidateParameters.recurrent,
            previousHidden
        );

        const candidate = inputContribution.map((value, index) => {

            const recurrentTerm =
                resetGate[index] * recurrentContribution[index];

            return tanh(
                value +
                recurrentTerm +
                candidateParameters.bias[index]
            );
        });

        // PyTorch-compatible GRU interpolation:
        // h = (1 - z) * candidate + z * previousHidden

        const hidden = candidate.map((value, index) => {

            return (
                (1 - updateGate[index]) * value +
                updateGate[index] * previousHidden[index]
            );
        });

        return {
            resetGate,
            updateGate,
            candidate,
            hidden
        };
    }
}

// ============================================================
// 3. LSTM cell
// ============================================================

class LSTMCell {

    constructor(inputSize, hiddenSize, weights) {

        this.inputSize = inputSize;
        this.hiddenSize = hiddenSize;
        this.weights = structuredClone(weights);

        for (const gate of ["forget", "input", "output", "candidate"]) {

            const parameters = this.weights[gate];

            if (!parameters) {
                throw new Error(`Missing LSTM ${gate} parameters.`);
            }

            validateMatrix(
                parameters.input,
                hiddenSize,
                inputSize,
                `${gate}.input`
            );

            validateMatrix(
                parameters.recurrent,
                hiddenSize,
                hiddenSize,
                `${gate}.recurrent`
            );

            validateVector(parameters.bias, `${gate}.bias`);

            if (parameters.bias.length !== hiddenSize) {
                throw new RangeError("Invalid LSTM bias dimensions.");
            }
        }
    }

    gate(name, input, hidden, activation) {

        const parameters = this.weights[name];

        const x = matrixVector(parameters.input, input);
        const h = matrixVector(parameters.recurrent, hidden);

        return x.map((value, index) => {
            return activation(
                value + h[index] + parameters.bias[index]
            );
        });
    }

    forward(input, previousHidden, previousCell) {

        validateVector(input, "Input");
        validateVector(previousHidden, "Hidden state");
        validateVector(previousCell, "Cell state");

        if (
            input.length !== this.inputSize ||
            previousHidden.length !== this.hiddenSize ||
            previousCell.length !== this.hiddenSize
        ) {
            throw new RangeError("Invalid LSTM input dimensions.");
        }

        const forgetGate = this.gate(
            "forget", input, previousHidden, sigmoid
        );

        const inputGate = this.gate(
            "input", input, previousHidden, sigmoid
        );

        const outputGate = this.gate(
            "output", input, previousHidden, sigmoid
        );

        const candidate = this.gate(
            "candidate", input, previousHidden, tanh
        );

        const cellState = addVectors(
            multiplyVectors(forgetGate, previousCell),
            multiplyVectors(inputGate, candidate)
        );

        const hidden = multiplyVectors(
            outputGate,
            mapVector(cellState, tanh)
        );

        return {
            forgetGate,
            inputGate,
            outputGate,
            candidate,
            cellState,
            hidden
        };
    }
}

// ============================================================
// 4. Event-driven sequence processor
// ============================================================

class SequenceProcessor extends EventEmitter {

    constructor(model) {
        super();
        this.model = model;
        this.running = false;
    }

    async process(sequence) {

        if (this.running) {
            throw new Error("Sequence processor is already running.");
        }

        if (!Array.isArray(sequence) || sequence.length === 0) {
            throw new TypeError("Sequence cannot be empty.");
        }

        this.running = true;

        let hidden = zeros(this.model.hiddenSize);
        let cell = zeros(this.model.hiddenSize);

        const history = [];

        try {

            for (let index = 0; index < sequence.length; index++) {

                const input = sequence[index];

                validateVector(input, `Sequence element ${index}`);

                let result;

                if (this.model instanceof GRUCell) {

                    result = this.model.forward(input, hidden);
                    hidden = result.hidden;

                } else if (this.model instanceof LSTMCell) {

                    result = this.model.forward(
                        input,
                        hidden,
                        cell
                    );

                    hidden = result.hidden;
                    cell = result.cellState;

                } else {
                    throw new TypeError("Unsupported recurrent cell.");
                }

                const event = {
                    step: index,
                    gates: result,
                    hidden: [...hidden]
                };

                history.push(event);

                this.emit("step", event);

                // Yield control to the event loop.
                await new Promise(resolve => setImmediate(resolve));
            }

            this.emit("complete", {
                steps: history.length,
                finalHidden: [...hidden]
            });

            return history;

        } catch (error) {

            this.emit("failure", {
                message: error.message
            });

            throw error;

        } finally {
            this.running = false;
        }
    }
}

// ============================================================
// 5. Deterministic demonstration parameters
// ============================================================

function createParameters(inputSize, hiddenSize, groups) {

    const weights = {};

    for (const group of groups) {

        weights[group] = {
            input: Array.from(
                { length: hiddenSize },
                (_, row) => Array.from(
                    { length: inputSize },
                    (_, column) =>
                        Math.sin((row + 1) * (column + 2) * 0.4) * 0.5
                )
            ),

            recurrent: Array.from(
                { length: hiddenSize },
                (_, row) => Array.from(
                    { length: hiddenSize },
                    (_, column) =>
                        Math.cos((row + 2) * (column + 1) * 0.3) * 0.3
                )
            ),

            bias: Array.from(
                { length: hiddenSize },
                (_, index) => index * 0.05
            )
        };
    }

    return weights;
}

// ============================================================
// 6. Execution
// ============================================================

async function main() {

    const inputSize = 2;
    const hiddenSize = 3;

    const gru = new GRUCell(
        inputSize,
        hiddenSize,
        createParameters(
            inputSize,
            hiddenSize,
            ["reset", "update", "candidate"]
        )
    );

    const lstm = new LSTMCell(
        inputSize,
        hiddenSize,
        createParameters(
            inputSize,
            hiddenSize,
            ["forget", "input", "output", "candidate"]
        )
    );

    const sequence = [
        [1.0, 0.2],
        [0.5, 0.8],
        [0.1, 0.9],
        [0.7, 0.3]
    ];

    for (const [name, model] of [
        ["GRU", gru],
        ["LSTM", lstm]
    ]) {

        console.log(`\n${name} sequence processing`);

        const processor = new SequenceProcessor(model);

        processor.on("step", event => {

            console.log(
                `Step ${event.step + 1}:`,
                JSON.stringify({
                    hidden: event.hidden,
                    gates: event.gates
                })
            );
        });

        processor.on("complete", event => {
            console.log("Completed:", event.steps, "steps");
        });

        processor.on("failure", event => {
            console.error("Processing failed:", event.message);
        });

        const history = await processor.process(sequence);

        console.log(
            "Final hidden state:",
            history[history.length - 1].hidden
        );
    }

    // Demonstrate validation failure.
    try {
        gru.forward([1.0], [0, 0, 0]);
    } catch (error) {
        console.log("\nExpected validation error:", error.message);
    }
}

main().catch(error => {
    console.error("Application error:", error.message);
    process.exitCode = 1;
});
