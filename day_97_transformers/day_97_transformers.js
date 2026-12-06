"use strict";

/*
 * Transformer Attention Engine.
 *
 * Event-driven implementation of:
 * - Token embedding processing
 * - Sinusoidal positional encoding
 * - Scaled dot-product self-attention
 * - Multi-head attention
 * - Causal and padding masks
 * - Asynchronous inference requests
 * - Request validation and bounded result caching
 *
 * Runtime: Node.js 18+
 * Dependencies: Node.js standard library only.
 */

const { EventEmitter } = require("node:events");
const crypto = require("node:crypto");

class TransformerError extends Error {}
class ValidationError extends TransformerError {}
class DimensionError extends TransformerError {}
class CapacityError extends TransformerError {}

function validateMatrix(matrix, name = "matrix") {
    if (!Array.isArray(matrix) || matrix.length === 0) {
        throw new ValidationError(`${name} cannot be empty`);
    }

    if (!Array.isArray(matrix[0]) || matrix[0].length === 0) {
        throw new ValidationError(`${name} has an empty row`);
    }

    const columns = matrix[0].length;

    for (const row of matrix) {
        if (!Array.isArray(row) || row.length !== columns) {
            throw new DimensionError(`${name} must be rectangular`);
        }

        for (const value of row) {
            if (typeof value !== "number" || !Number.isFinite(value)) {
                throw new ValidationError(`${name} contains invalid values`);
            }
        }
    }

    return {
        rows: matrix.length,
        columns
    };
}

function transpose(matrix) {
    validateMatrix(matrix);

    return matrix[0].map((_, column) =>
        matrix.map(row => row[column])
    );
}

function multiply(a, b) {
    const left = validateMatrix(a, "left matrix");
    const right = validateMatrix(b, "right matrix");

    if (left.columns !== right.rows) {
        throw new DimensionError("Incompatible matrix dimensions");
    }

    const output = Array.from(
        { length: left.rows },
        () => Array(right.columns).fill(0)
    );

    // Cache-friendly loop ordering.
    for (let i = 0; i < left.rows; i++) {
        for (let k = 0; k < left.columns; k++) {
            for (let j = 0; j < right.columns; j++) {
                output[i][j] += a[i][k] * b[k][j];
            }
        }
    }

    return output;
}

function addMatrices(a, b) {
    const da = validateMatrix(a);
    const db = validateMatrix(b);

    if (da.rows !== db.rows || da.columns !== db.columns) {
        throw new DimensionError("Matrix shapes differ");
    }

    return a.map((row, i) =>
        row.map((value, j) => value + b[i][j])
    );
}

function softmax(values) {
    if (!values.length) {
        throw new ValidationError("Softmax input cannot be empty");
    }

    const maximum = Math.max(...values);

    if (!Number.isFinite(maximum)) {
        throw new ValidationError("Invalid softmax scores");
    }

    const exponentials = values.map(value =>
        Math.exp(value - maximum)
    );

    const denominator = exponentials.reduce(
        (sum, value) => sum + value, 0
    );

    return exponentials.map(value => value / denominator);
}

function layerNormalization(matrix, epsilon = 1e-6) {
    if (!(epsilon > 0)) {
        throw new ValidationError("Invalid normalization epsilon");
    }

    validateMatrix(matrix);

    return matrix.map(row => {
        const mean = row.reduce((a, b) => a + b, 0) / row.length;

        const variance = row.reduce(
            (sum, value) => sum + (value - mean) ** 2,
            0
        ) / row.length;

        return row.map(value =>
            (value - mean) / Math.sqrt(variance + epsilon)
        );
    });
}

function positionalEncoding(sequenceLength, dimensions) {
    if (
        !Number.isInteger(sequenceLength) ||
        !Number.isInteger(dimensions) ||
        sequenceLength <= 0 ||
        dimensions <= 0
    ) {
        throw new ValidationError("Invalid positional encoding dimensions");
    }

    return Array.from({ length: sequenceLength }, (_, position) =>
        Array.from({ length: dimensions }, (_, dimension) => {
            const exponent =
                2 * Math.floor(dimension / 2) / dimensions;

            const angle = position / Math.pow(10000, exponent);

            return dimension % 2 === 0
                ? Math.sin(angle)
                : Math.cos(angle);
        })
    );
}

function addPositionEmbeddings(embeddings) {
    const dimensions = validateMatrix(embeddings).columns;
    const positions = positionalEncoding(embeddings.length, dimensions);

    return addMatrices(embeddings, positions);
}

function scaledDotProductAttention(query, key, value, mask = null) {
    const q = validateMatrix(query, "query");
    const k = validateMatrix(key, "key");
    const v = validateMatrix(value, "value");

    if (q.columns !== k.columns || k.rows !== v.rows) {
        throw new DimensionError("Attention tensor dimensions mismatch");
    }

    const scores = multiply(query, transpose(key));
    const scale = Math.sqrt(q.columns);

    const probabilities = scores.map((row, i) => {
        const adjusted = row.map((score, j) => {
            if (mask === null) return score / scale;

            if (
                !Array.isArray(mask) ||
                !Array.isArray(mask[i]) ||
                mask.length !== q.rows ||
                mask[i].length !== k.rows
            ) {
                throw new DimensionError("Invalid attention mask");
            }

            if (mask[i][j] !== 0 && mask[i][j] !== 1) {
                throw new ValidationError("Mask must contain 0 or 1");
            }

            return mask[i][j] === 0
                ? Number.NEGATIVE_INFINITY
                : score / scale;
        });

        if (adjusted.every(x => x === Number.NEGATIVE_INFINITY)) {
            throw new ValidationError("Attention row is fully masked");
        }

        return softmax(adjusted);
    });

    return {
        output: multiply(probabilities, value),
        weights: probabilities
    };
}

class Projection {
    constructor(inputDimension, outputDimension, seed) {
        this.inputDimension = inputDimension;
        this.outputDimension = outputDimension;

        let state = seed >>> 0;

        const random = () => {
            state = (1664525 * state + 1013904223) >>> 0;
            return state / 4294967296;
        };

        const scale = Math.sqrt(
            2 / (inputDimension + outputDimension)
        );

        this.weights = Array.from(
            { length: inputDimension },
            () => Array.from(
                { length: outputDimension },
                () => (random() * 2 - 1) * scale * Math.sqrt(3)
            )
        );

        this.bias = Array(outputDimension).fill(0);
    }

    forward(inputs) {
        const dimensions = validateMatrix(inputs);

        if (dimensions.columns !== this.inputDimension) {
            throw new DimensionError("Projection input mismatch");
        }

        return multiply(inputs, this.weights).map(row =>
            row.map((value, index) => value + this.bias[index])
        );
    }
}

class MultiHeadAttention {
    constructor(config) {
        const { dModel, heads, seed = 42 } = config;

        if (
            !Number.isInteger(dModel) ||
            !Number.isInteger(heads) ||
            dModel <= 0 ||
            heads <= 0 ||
            dModel % heads !== 0
        ) {
            throw new ValidationError("Invalid multi-head configuration");
        }

        this.dModel = dModel;
        this.heads = heads;
        this.headDimension = dModel / heads;

        this.queryProjection = new Projection(dModel, dModel, seed);
        this.keyProjection = new Projection(dModel, dModel, seed + 1);
        this.valueProjection = new Projection(dModel, dModel, seed + 2);
        this.outputProjection = new Projection(dModel, dModel, seed + 3);
    }

    splitHeads(matrix) {
        return Array.from({ length: this.heads }, (_, head) => {
            const start = head * this.headDimension;
            const end = start + this.headDimension;

            return matrix.map(row => row.slice(start, end));
        });
    }

    forward(inputs, mask = null) {
        const q = this.splitHeads(
            this.queryProjection.forward(inputs)
        );

        const k = this.splitHeads(
            this.keyProjection.forward(inputs)
        );

        const v = this.splitHeads(
            this.valueProjection.forward(inputs)
        );

        const outputs = [];
        const weights = [];

        for (let i = 0; i < this.heads; i++) {
            const result = scaledDotProductAttention(
                q[i], k[i], v[i], mask
            );

            outputs.push(result.output);
            weights.push(result.weights);
        }

        const combined = outputs[0].map((_, position) =>
            outputs.flatMap(head => head[position])
        );

        return {
            output: this.outputProjection.forward(combined),
            weights
        };
    }
}

class FeedForwardNetwork {
    constructor(dModel, hiddenDimension, seed = 100) {
        this.first = new Projection(
            dModel, hiddenDimension, seed
        );

        this.second = new Projection(
            hiddenDimension, dModel, seed + 1
        );
    }

    forward(inputs) {
        const hidden = this.first.forward(inputs).map(row =>
            row.map(value => Math.max(0, value))
        );

        return this.second.forward(hidden);
    }
}

class TransformerEncoderLayer {
    constructor(config) {
        this.attention = new MultiHeadAttention(config);

        this.feedForward = new FeedForwardNetwork(
            config.dModel,
            config.dModel * 4,
            config.seed + 10
        );
    }

    forward(inputs, mask = null) {
        const attention = this.attention.forward(inputs, mask);

        const firstResidual = layerNormalization(
            addMatrices(inputs, attention.output)
        );

        const feedForward = this.feedForward.forward(firstResidual);

        const output = layerNormalization(
            addMatrices(firstResidual, feedForward)
        );

        return {
            output,
            attentionWeights: attention.weights
        };
    }
}

class TransformerModel {
    constructor(config) {
        this.config = Object.freeze({ ...config });

        if (
            !Number.isInteger(config.dModel) ||
            !Number.isInteger(config.heads) ||
            config.dModel <= 0 ||
            config.heads <= 0 ||
            config.dModel % config.heads !== 0
        ) {
            throw new ValidationError("Invalid transformer configuration");
        }

        if (
            !Number.isInteger(config.layers) ||
            config.layers <= 0 ||
            config.layers > 32
        ) {
            throw new ValidationError("Invalid layer count");
        }

        this.encoderLayers = Array.from(
            { length: config.layers },
            (_, index) => new TransformerEncoderLayer({
                ...config,
                seed: config.seed + index * 100
            })
        );
    }

    forward(embeddings, mask = null) {
        const dimensions = validateMatrix(embeddings);

        if (dimensions.columns !== this.config.dModel) {
            throw new DimensionError("Embedding dimension mismatch");
        }

        if (embeddings.length > this.config.maxSequenceLength) {
            throw new CapacityError("Sequence exceeds configured maximum");
        }

        let hidden = addPositionEmbeddings(embeddings);

        const layerResults = [];

        for (const layer of this.encoderLayers) {
            const result = layer.forward(hidden, mask);
            hidden = result.output;
            layerResults.push(result.attentionWeights);
        }

        return {
            output: hidden,
            attentionWeights: layerResults
        };
    }
}

/*
 * InferenceCoordinator separates request handling from computation.
 * Promise scheduling prevents a synchronous caller from blocking
 * the event loop between requests.
 */
class InferenceCoordinator extends EventEmitter {
    constructor(model, options = {}) {
        super();

        this.model = model;
        this.maxPending = options.maxPending ?? 100;
        this.cacheLimit = options.cacheLimit ?? 50;

        if (
            !Number.isInteger(this.maxPending) ||
            this.maxPending <= 0 ||
            !Number.isInteger(this.cacheLimit) ||
            this.cacheLimit < 0
        ) {
            throw new ValidationError("Invalid coordinator limits");
        }

        this.pending = 0;
        this.cache = new Map();
        this.metrics = {
            accepted: 0,
            completed: 0,
            rejected: 0,
            cacheHits: 0,
            failures: 0
        };
    }

    cacheKey(embeddings) {
        // Stable serialization is suitable for this fixed numeric schema.
        return crypto.createHash("sha256")
            .update(JSON.stringify(embeddings))
            .digest("hex");
    }

    async infer(embeddings, mask = null) {
        validateMatrix(embeddings);

        if (this.pending >= this.maxPending) {
            this.metrics.rejected++;
            throw new CapacityError("Inference queue is full");
        }

        const key = this.cacheKey({ embeddings, mask });

        if (this.cache.has(key)) {
            this.metrics.cacheHits++;

            const cached = this.cache.get(key);
            this.cache.delete(key);
            this.cache.set(key, cached);

            return structuredClone(cached);
        }

        this.pending++;
        this.metrics.accepted++;

        this.emit("requestAccepted", {
            pending: this.pending
        });

        try {
            const result = await new Promise((resolve, reject) => {
                setImmediate(() => {
                    try {
                        resolve(this.model.forward(embeddings, mask));
                    } catch (error) {
                        reject(error);
                    }
                });
            });

            if (this.cacheLimit > 0) {
                this.cache.set(key, structuredClone(result));

                while (this.cache.size > this.cacheLimit) {
                    const oldest = this.cache.keys().next().value;
                    this.cache.delete(oldest);
                }
            }

            this.metrics.completed++;
            this.emit("inferenceCompleted", {
                sequenceLength: embeddings.length
            });

            return result;
        } catch (error) {
            this.metrics.failures++;
            this.emit("inferenceFailed", {
                message: error.message
            });

            throw error;
        } finally {
            this.pending--;
        }
    }

    getMetrics() {
        return Object.freeze({
            ...this.metrics,
            pending: this.pending,
            cachedResults: this.cache.size
        });
    }
}

async function runTests() {
    const probabilities = softmax([1000, 1001, 1002]);

    if (Math.abs(probabilities.reduce((a, b) => a + b, 0) - 1) > 1e-9) {
        throw new Error("Softmax test failed");
    }

    const positions = positionalEncoding(4, 8);

    if (positions.length !== 4 || positions[0].length !== 8) {
        throw new Error("Positional encoding test failed");
    }

    let rejected = false;

    try {
        multiply([[1, 2]], [[1]]);
    } catch (error) {
        rejected = error instanceof DimensionError;
    }

    if (!rejected) {
        throw new Error("Dimension validation test failed");
    }

    console.log("Validation tests passed.");
}

async function main() {
    await runTests();

    const config = {
        dModel: 8,
        heads: 2,
        layers: 2,
        maxSequenceLength: 64,
        seed: 42
    };

    const model = new TransformerModel(config);

    const coordinator = new InferenceCoordinator(model, {
        maxPending: 10,
        cacheLimit: 20
    });

    coordinator.on("inferenceCompleted", event => {
        console.log(
            `Inference completed: ${event.sequenceLength} tokens`
        );
    });

    const embeddings = [
        [0.2, 0.1, 0.4, 0.3, 0.5, 0.2, 0.1, 0.6],
        [0.4, 0.3, 0.2, 0.7, 0.1, 0.5, 0.3, 0.2],
        [0.6, 0.2, 0.5, 0.1, 0.4, 0.3, 0.7, 0.2],
        [0.1, 0.5, 0.3, 0.2, 0.6, 0.4, 0.2, 0.5]
    ];

    const causalMask = [
        [1, 0, 0, 0],
        [1, 1, 0, 0],
        [1, 1, 1, 0],
        [1, 1, 1, 1]
    ];

    const result = await coordinator.infer(embeddings);

    console.log("\nEncoder output:");
    console.table(result.output);

    console.log("\nAttention weights from first layer, first head:");
    console.table(result.attentionWeights[0][0]);

    const causalResult = await coordinator.infer(
        embeddings,
        causalMask
    );

    console.log(
        "\nCausal attention output rows:",
        causalResult.output.length
    );

    // Repeated requests demonstrate bounded result caching.
    await coordinator.infer(embeddings);

    console.log("\nInference metrics:");
    console.log(coordinator.getMetrics());

    console.log("\nExecution completed.");
}

main().catch(error => {
    console.error("Transformer execution failed:", error.message);
    process.exitCode = 1;
});
