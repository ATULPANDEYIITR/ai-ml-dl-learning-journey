"use strict";

/*
 * Recurrent Neural Networks
 *
 * Event-driven sequence processing and streaming inference.
 * Demonstrates hidden-state persistence, independent sessions,
 * asynchronous sequence ingestion, input validation, state reset,
 * backpressure, and failure isolation.
 *
 * Runtime: Node.js 18+
 */

const { EventEmitter } = require("node:events");
const fs = require("node:fs/promises");

// ============================================================
// 1. Validation and numerical operations
// ============================================================

class ValidationError extends Error {
    constructor(message) {
        super(message);
        this.name = "ValidationError";
    }
}

function validateVector(vector, expectedSize, label) {
    if (!Array.isArray(vector) || vector.length !== expectedSize) {
        throw new ValidationError(`${label}: incorrect vector dimension`);
    }

    for (const value of vector) {
        if (typeof value !== "number" || !Number.isFinite(value)) {
            throw new ValidationError(`${label}: non-finite input`);
        }
    }
}

function tanh(value) {
    return Math.tanh(value);
}

function sigmoid(value) {
    value = Math.max(-500, Math.min(500, value));
    return 1 / (1 + Math.exp(-value));
}

// ============================================================
// 2. RNN model
// ============================================================

class RecurrentModel {
    constructor(parameters) {
        const {
            inputSize,
            hiddenSize,
            outputSize,
            Wxh,
            Whh,
            Why,
            bh,
            by
        } = parameters;

        for (const [name, size] of Object.entries({
            inputSize,
            hiddenSize,
            outputSize
        })) {
            if (!Number.isInteger(size) || size <= 0) {
                throw new ValidationError(`Invalid ${name}`);
            }
        }

        this.inputSize = inputSize;
        this.hiddenSize = hiddenSize;
        this.outputSize = outputSize;

        this.Wxh = Wxh;
        this.Whh = Whh;
        this.Why = Why;
        this.bh = bh;
        this.by = by;

        this.validateParameters();
    }

    validateMatrix(matrix, rows, columns, name) {
        if (!Array.isArray(matrix) || matrix.length !== rows) {
            throw new ValidationError(`Invalid ${name} rows`);
        }

        for (const row of matrix) {
            validateVector(row, columns, name);
        }
    }

    validateParameters() {
        this.validateMatrix(
            this.Wxh, this.hiddenSize, this.inputSize, "Wxh"
        );

        this.validateMatrix(
            this.Whh, this.hiddenSize, this.hiddenSize, "Whh"
        );

        this.validateMatrix(
            this.Why, this.outputSize, this.hiddenSize, "Why"
        );

        validateVector(this.bh, this.hiddenSize, "bh");
        validateVector(this.by, this.outputSize, "by");
    }

    static dot(row, vector) {
        return row.reduce(
            (sum, value, index) => sum + value * vector[index],
            0
        );
    }

    initialState() {
        return new Float64Array(this.hiddenSize);
    }

    forwardStep(input, previousState) {
        validateVector(input, this.inputSize, "Input");
        validateVector(previousState, this.hiddenSize, "Hidden state");

        const hidden = new Float64Array(this.hiddenSize);

        for (let i = 0; i < this.hiddenSize; i++) {
            hidden[i] = tanh(
                RecurrentModel.dot(this.Wxh[i], input) +
                RecurrentModel.dot(this.Whh[i], previousState) +
                this.bh[i]
            );
        }

        const output = new Float64Array(this.outputSize);

        for (let i = 0; i < this.outputSize; i++) {
            output[i] = sigmoid(
                RecurrentModel.dot(this.Why[i], hidden) +
                this.by[i]
            );
        }

        return { hidden, output };
    }

    processSequence(sequence, initialState = this.initialState()) {
        if (!Array.isArray(sequence) || sequence.length === 0) {
            throw new ValidationError("Sequence must not be empty");
        }

        let hidden = new Float64Array(initialState);
        const outputs = [];
        const hiddenStates = [Array.from(hidden)];

        for (const input of sequence) {
            const result = this.forwardStep(input, hidden);

            hidden = result.hidden;
            outputs.push(Array.from(result.output));
            hiddenStates.push(Array.from(hidden));
        }

        return {
            outputs,
            hiddenStates,
            finalState: Array.from(hidden)
        };
    }
}

// ============================================================
// 3. Streaming session management
// ============================================================

class SequenceSession {
    constructor(id, model, maximumLength = 10000) {
        if (!id || typeof id !== "string") {
            throw new ValidationError("Invalid session identifier");
        }

        this.id = id;
        this.model = model;
        this.state = model.initialState();
        this.sequenceLength = 0;
        this.maximumLength = maximumLength;
        this.closed = false;
    }

    consume(input) {
        if (this.closed) {
            throw new Error("Session is closed");
        }

        if (this.sequenceLength >= this.maximumLength) {
            throw new Error("Sequence capacity exceeded");
        }

        const result = this.model.forwardStep(input, this.state);

        // State is updated only after successful computation.
        this.state = result.hidden;
        this.sequenceLength++;

        return {
            sessionId: this.id,
            timestep: this.sequenceLength,
            output: Array.from(result.output),
            hiddenNorm: Math.sqrt(
                Array.from(this.state)
                    .reduce((sum, value) => sum + value * value, 0)
            )
        };
    }

    reset() {
        this.state = this.model.initialState();
        this.sequenceLength = 0;
    }

    close() {
        this.closed = true;
        this.state.fill(0);
    }
}

// ============================================================
// 4. Event-driven inference service
// ============================================================

class RNNInferenceService extends EventEmitter {
    constructor(model, options = {}) {
        super();

        this.model = model;
        this.sessions = new Map();

        this.maximumSessions = options.maximumSessions ?? 1000;
        this.maximumSequenceLength = options.maximumSequenceLength ?? 10000;

        this.queue = Promise.resolve();
        this.closed = false;
    }

    createSession(id) {
        if (this.closed) {
            throw new Error("Inference service is shut down");
        }

        if (this.sessions.has(id)) {
            throw new Error("Session already exists");
        }

        if (this.sessions.size >= this.maximumSessions) {
            throw new Error("Session capacity reached");
        }

        const session = new SequenceSession(
            id,
            this.model,
            this.maximumSequenceLength
        );

        this.sessions.set(id, session);

        this.emit("sessionCreated", { sessionId: id });

        return session;
    }

    async ingest(sessionId, input) {
        if (this.closed) {
            throw new Error("Service unavailable");
        }

        const operation = this.queue.then(() => {
            const session = this.sessions.get(sessionId);

            if (!session) {
                throw new Error("Unknown session");
            }

            const result = session.consume(input);

            this.emit("timestepProcessed", result);

            return result;
        });

        // Keep the queue operational after an individual request fails.
        this.queue = operation.catch(error => {
            this.emit("processingError", {
                sessionId,
                message: error.message
            });
        });

        return operation;
    }

    async ingestSequence(sessionId, sequence) {
        if (!Array.isArray(sequence) || sequence.length === 0) {
            throw new ValidationError("Invalid sequence");
        }

        const session = this.sessions.get(sessionId);

        if (!session) {
            throw new Error("Unknown session");
        }

        if (
            session.sequenceLength + sequence.length >
            session.maximumLength
        ) {
            throw new Error("Sequence exceeds session capacity");
        }

        const results = [];

        for (const input of sequence) {
            results.push(await this.ingest(sessionId, input));
        }

        return results;
    }

    resetSession(sessionId) {
        const session = this.sessions.get(sessionId);

        if (!session) {
            throw new Error("Unknown session");
        }

        session.reset();

        this.emit("sessionReset", { sessionId });
    }

    removeSession(sessionId) {
        const session = this.sessions.get(sessionId);

        if (!session) {
            return false;
        }

        session.close();
        this.sessions.delete(sessionId);

        this.emit("sessionRemoved", { sessionId });

        return true;
    }

    async shutdown() {
        await this.queue;

        for (const session of this.sessions.values()) {
            session.close();
        }

        this.sessions.clear();
        this.closed = true;

        this.emit("shutdown");
    }
}

// ============================================================
// 5. Model persistence
// ============================================================

async function loadModel(filename) {
    const raw = await fs.readFile(filename, "utf8");
    const parameters = JSON.parse(raw);

    return new RecurrentModel(parameters);
}

async function saveModel(filename, parameters) {
    const json = JSON.stringify(parameters);

    if (Buffer.byteLength(json, "utf8") > 10_000_000) {
        throw new Error("Model exceeds storage limit");
    }

    await fs.writeFile(filename, json, {
        encoding: "utf8",
        mode: 0o600
    });
}

// ============================================================
// 6. Executable demonstration
// ============================================================

async function main() {
    const parameters = {
        inputSize: 2,
        hiddenSize: 3,
        outputSize: 1,

        Wxh: [
            [0.2, -0.1],
            [0.4, 0.3],
            [-0.2, 0.5]
        ],

        Whh: [
            [0.1, 0.2, -0.1],
            [-0.2, 0.1, 0.3],
            [0.2, -0.3, 0.1]
        ],

        Why: [
            [0.5, -0.4, 0.3]
        ],

        bh: [0, 0, 0],
        by: [0]
    };

    const model = new RecurrentModel(parameters);

    const service = new RNNInferenceService(model, {
        maximumSessions: 100,
        maximumSequenceLength: 500
    });

    service.on("sessionCreated", event => {
        console.log("Session created:", event.sessionId);
    });

    service.on("timestepProcessed", event => {
        console.log(
            `Timestep ${event.timestep}:`,
            event.output
        );
    });

    service.on("processingError", event => {
        console.error("Processing error:", event.message);
    });

    service.createSession("sensor-001");
    service.createSession("sensor-002");

    const sequence = [
        [0.5, 0.2],
        [0.1, 0.8],
        [0.7, 0.4],
        [0.3, 0.9]
    ];

    console.log("\nStreaming inference");

    await service.ingestSequence("sensor-001", sequence);

    console.log("\nIndependent session");

    await service.ingest("sensor-002", [0.2, 0.6]);

    console.log("\nSequence reset");

    service.resetSession("sensor-001");

    console.log("\nBatch inference");

    console.log(model.processSequence(sequence));

    console.log("\nSession removal");

    service.removeSession("sensor-002");

    await service.shutdown();

    // Invalid input test.
    try {
        model.processSequence([]);
    } catch (error) {
        console.log("Expected validation error:", error.message);
    }
}

main().catch(error => {
    console.error("Application failure:", error);
    process.exitCode = 1;
});
