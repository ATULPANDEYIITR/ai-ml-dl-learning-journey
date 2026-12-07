"use strict";

/*
 * Transformer Architecture: Event-driven Node.js implementation.
 *
 * Demonstrates:
 * - Encoder and decoder processing
 * - Multi-head scaled dot-product attention
 * - Causal masking and cross-attention
 * - Residual connections
 * - Layer normalization
 * - Position-wise feed-forward networks
 * - Asynchronous inference and execution events
 *
 * Runtime: Node.js 18+
 */

const { EventEmitter } = require("node:events");
const { performance } = require("node:perf_hooks");
const assert = require("node:assert/strict");

class TransformerError extends Error {
    constructor(message) {
        super(message);
        this.name = "TransformerError";
    }
}

class Configuration {
    constructor(options = {}) {
        this.vocabularySize = options.vocabularySize ?? 16;
        this.dModel = options.dModel ?? 8;
        this.numHeads = options.numHeads ?? 2;
        this.dFF = options.dFF ?? 16;
        this.encoderLayers = options.encoderLayers ?? 2;
        this.decoderLayers = options.decoderLayers ?? 2;
        this.maxSequenceLength = options.maxSequenceLength ?? 64;
        this.epsilon = options.epsilon ?? 1e-5;
        this.seed = options.seed ?? 42;

        this.validate();
        Object.freeze(this);
    }

    validate() {
        const positive = [
            this.vocabularySize,
            this.dModel,
            this.numHeads,
            this.dFF,
            this.encoderLayers,
            this.decoderLayers,
            this.maxSequenceLength
        ];

        if (!positive.every(Number.isSafeInteger) ||
            positive.some(value => value <= 0)) {
            throw new TransformerError("Configuration dimensions must be positive integers.");
        }

        if (this.vocabularySize < 2) {
            throw new TransformerError("Vocabulary must contain at least two tokens.");
        }

        if (this.dModel % this.numHeads !== 0) {
            throw new TransformerError("dModel must be divisible by numHeads.");
        }

        if (this.dFF < this.dModel) {
            throw new TransformerError("dFF must be at least dModel.");
        }

        if (!Number.isFinite(this.epsilon) || this.epsilon <= 0) {
            throw new TransformerError("Invalid normalization epsilon.");
        }
    }
}

class RandomGenerator {
    constructor(seed) {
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

class TensorMath {
    static zeros(rows, columns) {
        return Array.from(
            { length: rows },
            () => new Array(columns).fill(0)
        );
    }

    static validateMatrix(matrix, name = "matrix") {
        if (!Array.isArray(matrix) || matrix.length === 0) {
            throw new TransformerError(`${name} cannot be empty.`);
        }

        const columns = matrix[0].length;

        if (!Array.isArray(matrix[0]) || columns === 0) {
            throw new TransformerError(`${name} has invalid dimensions.`);
        }

        for (const row of matrix) {
            if (!Array.isArray(row) ||
                row.length !== columns ||
                !row.every(Number.isFinite)) {
                throw new TransformerError(`${name} contains invalid values.`);
            }
        }
    }

    static matmul(a, b) {
        this.validateMatrix(a, "Left matrix");
        this.validateMatrix(b, "Right matrix");

        if (a[0].length !== b.length) {
            throw new TransformerError("Matrix multiplication dimension mismatch.");
        }

        const result = this.zeros(a.length, b[0].length);

        for (let i = 0; i < a.length; i++) {
            for (let k = 0; k < b.length; k++) {
                for (let j = 0; j < b[0].length; j++) {
                    result[i][j] += a[i][k] * b[k][j];
                }
            }
        }

        return result;
    }

    static linear(x, weights, bias) {
        const result = this.matmul(x, weights);

        if (result[0].length !== bias.length) {
            throw new TransformerError("Linear bias dimensions are invalid.");
        }

        return result.map(row =>
            row.map((value, index) => value + bias[index])
        );
    }

    static add(a, b) {
        this.validateMatrix(a);
        this.validateMatrix(b);

        if (a.length !== b.length || a[0].length !== b[0].length) {
            throw new TransformerError("Residual connection dimensions differ.");
        }

        return a.map((row, i) =>
            row.map((value, j) => value + b[i][j])
        );
    }

    static softmax(values) {
        const maximum = Math.max(...values);
        const exponentials = values.map(value => Math.exp(value - maximum));
        const total = exponentials.reduce((sum, value) => sum + value, 0);

        return exponentials.map(value => value / total);
    }

    static normalize(x, gamma, beta, epsilon) {
        return x.map(row => {
            const mean = row.reduce((a, b) => a + b, 0) / row.length;

            const variance = row.reduce(
                (sum, value) => sum + (value - mean) ** 2,
                0
            ) / row.length;

            const inverseStd = 1 / Math.sqrt(variance + epsilon);

            return row.map((value, index) =>
                (value - mean) * inverseStd * gamma[index] + beta[index]
            );
        });
    }

    static relu(x) {
        return x.map(row => row.map(value => Math.max(0, value)));
    }

    static initialize(rows, columns, random) {
        const limit = Math.sqrt(6 / (rows + columns));

        return Array.from(
            { length: rows },
            () => Array.from(
                { length: columns },
                () => random.uniform(-limit, limit)
            )
        );
    }
}

class DenseLayer {
    constructor(inputSize, outputSize, random) {
        this.weights = TensorMath.initialize(inputSize, outputSize, random);
        this.bias = new Array(outputSize).fill(0);
    }

    forward(input) {
        return TensorMath.linear(input, this.weights, this.bias);
    }
}

class FeedForwardNetwork {
    constructor(config, random) {
        this.first = new DenseLayer(config.dModel, config.dFF, random);
        this.second = new DenseLayer(config.dFF, config.dModel, random);
    }

    forward(input) {
        return this.second.forward(
            TensorMath.relu(this.first.forward(input))
        );
    }
}

class MultiHeadAttention {
    constructor(config, random) {
        const dimension = config.dModel;

        this.heads = config.numHeads;
        this.headDimension = dimension / this.heads;
        this.scale = Math.sqrt(this.headDimension);

        this.query = new DenseLayer(dimension, dimension, random);
        this.key = new DenseLayer(dimension, dimension, random);
        this.value = new DenseLayer(dimension, dimension, random);
        this.output = new DenseLayer(dimension, dimension, random);
    }

    split(matrix) {
        return Array.from({ length: this.heads }, (_, head) => {
            const start = head * this.headDimension;

            return matrix.map(row =>
                row.slice(start, start + this.headDimension)
            );
        });
    }

    merge(heads) {
        return heads[0].map((_, position) =>
            heads.flatMap(head => head[position])
        );
    }

    forward(queryInput, keyInput, valueInput, options = {}) {
        const queries = this.split(this.query.forward(queryInput));
        const keys = this.split(this.key.forward(keyInput));
        const values = this.split(this.value.forward(valueInput));

        const causal = options.causal ?? false;
        const paddingMask = options.paddingMask ?? null;

        if (paddingMask !== null &&
            paddingMask.length !== keyInput.length) {
            throw new TransformerError("Invalid padding mask length.");
        }

        const results = [];

        for (let h = 0; h < this.heads; h++) {
            const headOutput = [];

            for (let i = 0; i < queries[h].length; i++) {
                const scores = keys[h].map((key, j) => {
                    const dot = queries[h][i].reduce(
                        (sum, value, d) => sum + value * key[d],
                        0
                    );

                    if (causal && j > i) {
                        return -1e30;
                    }

                    if (paddingMask && !paddingMask[j]) {
                        return -1e30;
                    }

                    return dot / this.scale;
                });

                const probabilities = TensorMath.softmax(scores);

                const outputVector = new Array(this.headDimension).fill(0);

                for (let j = 0; j < values[h].length; j++) {
                    for (let d = 0; d < this.headDimension; d++) {
                        outputVector[d] += probabilities[j] * values[h][j][d];
                    }
                }

                headOutput.push(outputVector);
            }

            results.push(headOutput);
        }

        return this.output.forward(this.merge(results));
    }
}

class PositionalEncoding {
    static apply(embedding, position, dimension) {
        const exponent = 2 * Math.floor(dimension / 2) / embedding.length;
        const angle = position / Math.pow(10000, exponent);

        return dimension % 2 === 0
            ? Math.sin(angle)
            : Math.cos(angle);
    }
}

class EncoderLayer {
    constructor(config, random) {
        this.attention = new MultiHeadAttention(config, random);
        this.feedForward = new FeedForwardNetwork(config, random);

        this.gamma1 = new Array(config.dModel).fill(1);
        this.beta1 = new Array(config.dModel).fill(0);
        this.gamma2 = new Array(config.dModel).fill(1);
        this.beta2 = new Array(config.dModel).fill(0);

        this.epsilon = config.epsilon;
    }

    forward(input, paddingMask) {
        const attention = this.attention.forward(
            input, input, input, { paddingMask }
        );

        const afterAttention = TensorMath.normalize(
            TensorMath.add(input, attention),
            this.gamma1,
            this.beta1,
            this.epsilon
        );

        const feedForward = this.feedForward.forward(afterAttention);

        return TensorMath.normalize(
            TensorMath.add(afterAttention, feedForward),
            this.gamma2,
            this.beta2,
            this.epsilon
        );
    }
}

class DecoderLayer {
    constructor(config, random) {
        this.selfAttention = new MultiHeadAttention(config, random);
        this.crossAttention = new MultiHeadAttention(config, random);
        this.feedForward = new FeedForwardNetwork(config, random);

        this.gamma = Array.from(
            { length: 3 },
            () => new Array(config.dModel).fill(1)
        );

        this.beta = Array.from(
            { length: 3 },
            () => new Array(config.dModel).fill(0)
        );

        this.epsilon = config.epsilon;
    }

    forward(input, encoderOutput, sourceMask) {
        const selfResult = this.selfAttention.forward(
            input, input, input, { causal: true }
        );

        let state = TensorMath.normalize(
            TensorMath.add(input, selfResult),
            this.gamma[0],
            this.beta[0],
            this.epsilon
        );

        const crossResult = this.crossAttention.forward(
            state,
            encoderOutput,
            encoderOutput,
            { paddingMask: sourceMask }
        );

        state = TensorMath.normalize(
            TensorMath.add(state, crossResult),
            this.gamma[1],
            this.beta[1],
            this.epsilon
        );

        const feedForward = this.feedForward.forward(state);

        return TensorMath.normalize(
            TensorMath.add(state, feedForward),
            this.gamma[2],
            this.beta[2],
            this.epsilon
        );
    }
}

class TransformerEngine extends EventEmitter {
    constructor(options = {}) {
        super();

        this.config = new Configuration(options);
        this.random = new RandomGenerator(this.config.seed);

        this.embedding = TensorMath.initialize(
            this.config.vocabularySize,
            this.config.dModel,
            this.random
        );

        this.encoder = Array.from(
            { length: this.config.encoderLayers },
            () => new EncoderLayer(this.config, this.random)
        );

        this.decoder = Array.from(
            { length: this.config.decoderLayers },
            () => new DecoderLayer(this.config, this.random)
        );

        this.outputProjection = new DenseLayer(
            this.config.dModel,
            this.config.vocabularySize,
            this.random
        );
    }

    embed(tokens) {
        if (!Array.isArray(tokens) ||
            tokens.length === 0 ||
            tokens.length > this.config.maxSequenceLength) {
            throw new TransformerError("Invalid token sequence length.");
        }

        return tokens.map((token, position) => {
            if (!Number.isSafeInteger(token) ||
                token < 0 ||
                token >= this.config.vocabularySize) {
                throw new TransformerError(`Invalid token ID: ${token}`);
            }

            return this.embedding[token].map((value, dimension) =>
                value + PositionalEncoding.apply(
                    this.embedding[token],
                    position,
                    dimension
                )
            );
        });
    }

    encode(source, sourceMask) {
        let state = this.embed(source);

        for (let index = 0; index < this.encoder.length; index++) {
            state = this.encoder[index].forward(state, sourceMask);

            this.emit("layer", {
                stage: "encoder",
                index: index + 1,
                tokenCount: state.length
            });
        }

        return state;
    }

    decode(target, encoderOutput, sourceMask) {
        let state = this.embed(target);

        for (let index = 0; index < this.decoder.length; index++) {
            state = this.decoder[index].forward(
                state,
                encoderOutput,
                sourceMask
            );

            this.emit("layer", {
                stage: "decoder",
                index: index + 1,
                tokenCount: state.length
            });
        }

        return state;
    }

    async forward(source, target, sourceMask = null) {
        const started = performance.now();

        this.emit("inferenceStarted", {
            sourceLength: source.length,
            targetLength: target.length
        });

        try {
            // Yield to the event loop before processing the model.
            await new Promise(resolve => setImmediate(resolve));

            const encoderOutput = this.encode(source, sourceMask);
            const decoderOutput = this.decode(
                target,
                encoderOutput,
                sourceMask
            );

            const logits = this.outputProjection.forward(decoderOutput);

            const result = {
                logits,
                predictions: logits.map(row =>
                    row.indexOf(Math.max(...row))
                ),
                durationMs: performance.now() - started
            };

            this.emit("inferenceCompleted", {
                durationMs: result.durationMs,
                predictions: result.predictions
            });

            return result;
        } catch (error) {
            this.emit("inferenceFailed", {
                message: error.message
            });

            throw error;
        }
    }
}

async function main() {
    const engine = new TransformerEngine({
        vocabularySize: 16,
        dModel: 8,
        numHeads: 2,
        dFF: 16,
        encoderLayers: 2,
        decoderLayers: 2,
        seed: 42
    });

    engine.on("layer", event => {
        console.log(
            `${event.stage} layer ${event.index}: ${event.tokenCount} tokens`
        );
    });

    engine.on("inferenceStarted", event => {
        console.log("Inference started:", event);
    });

    engine.on("inferenceCompleted", event => {
        console.log("Inference completed:", event);
    });

    engine.on("inferenceFailed", event => {
        console.error("Inference failed:", event);
    });

    const result = await engine.forward(
        [1, 2, 3, 4],
        [1, 5, 6]
    );

    assert.equal(result.logits.length, 3);
    assert.equal(result.logits[0].length, 16);
    assert.equal(result.predictions.length, 3);

    assert.ok(result.logits.flat().every(Number.isFinite));

    // An invalid token must be rejected.
    await assert.rejects(
        () => engine.forward([1, 999], [1]),
        TransformerError
    );

    // Incompatible attention configuration must be rejected.
    assert.throws(
        () => new Configuration({
            dModel: 7,
            numHeads: 2
        }),
        TransformerError
    );

    console.log("Predictions:", result.predictions);
    console.log("Inference duration:", result.durationMs.toFixed(3), "ms");
    console.log("All JavaScript transformer tests passed.");
}

main().catch(error => {
    console.error(error);
    process.exitCode = 1;
});
