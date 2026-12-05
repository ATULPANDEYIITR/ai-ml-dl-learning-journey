"use strict";

/*
 * Attention Mechanism
 *
 * JavaScript implementation emphasizing:
 * - Event-driven attention processing.
 * - Promise-based batch execution.
 * - Query, key and value representations.
 * - Attention score evaluation.
 * - Weighted value aggregation.
 * - Causal and padding masks.
 * - Multi-head attention.
 * - Operational event logging.
 *
 * Runtime: Node.js 18+
 * Dependencies: None.
 */

const { EventEmitter } = require("node:events");

class AttentionError extends Error {
    constructor(message) {
        super(message);
        this.name = "AttentionError";
    }
}

function validateMatrix(matrix, name) {
    if (!Array.isArray(matrix) || matrix.length === 0) {
        throw new AttentionError(`${name} must be a non-empty matrix.`);
    }

    if (!Array.isArray(matrix[0]) || matrix[0].length === 0) {
        throw new AttentionError(`${name} contains an empty row.`);
    }

    const width = matrix[0].length;

    for (const row of matrix) {
        if (!Array.isArray(row) || row.length !== width) {
            throw new AttentionError(`${name} must be rectangular.`);
        }

        for (const value of row) {
            if (typeof value !== "number" || !Number.isFinite(value)) {
                throw new AttentionError(`${name} contains an invalid number.`);
            }
        }
    }

    return { rows: matrix.length, columns: width };
}

function transpose(matrix) {
    validateMatrix(matrix, "Matrix");

    return matrix[0].map((_, column) =>
        matrix.map(row => row[column])
    );
}

function multiply(a, b) {
    const left = validateMatrix(a, "Matrix A");
    const right = validateMatrix(b, "Matrix B");

    if (left.columns !== right.rows) {
        throw new AttentionError("Matrix dimensions are incompatible.");
    }

    const result = Array.from(
        { length: left.rows },
        () => Array(right.columns).fill(0)
    );

    for (let i = 0; i < left.rows; i++) {
        for (let k = 0; k < left.columns; k++) {
            for (let j = 0; j < right.columns; j++) {
                result[i][j] += a[i][k] * b[k][j];
            }
        }
    }

    return result;
}

function stableSoftmax(scores) {
    if (!scores.length) {
        throw new AttentionError("Softmax input cannot be empty.");
    }

    if (!scores.every(Number.isFinite)) {
        throw new AttentionError("Softmax requires finite scores.");
    }

    const maximum = Math.max(...scores);

    const exponentials = scores.map(
        score => Math.exp(score - maximum)
    );

    const denominator = exponentials.reduce(
        (sum, value) => sum + value,
        0
    );

    if (!(denominator > 0) || !Number.isFinite(denominator)) {
        throw new AttentionError("Softmax normalization failed.");
    }

    return exponentials.map(value => value / denominator);
}

class AttentionMask {
    static causal(length) {
        if (!Number.isInteger(length) || length <= 0) {
            throw new AttentionError("Invalid sequence length.");
        }

        return Array.from(
            { length },
            (_, i) => Array.from(
                { length },
                (_, j) => j <= i
            )
        );
    }

    static padding(validTokens, queryLength) {
        if (
            !Array.isArray(validTokens) ||
            validTokens.length === 0 ||
            !Number.isInteger(queryLength) ||
            queryLength <= 0 ||
            !validTokens.every(x => typeof x === "boolean")
        ) {
            throw new AttentionError("Invalid padding mask.");
        }

        return Array.from(
            { length: queryLength },
            () => [...validTokens]
        );
    }

    static combine(...masks) {
        if (!masks.length) {
            throw new AttentionError("At least one mask is required.");
        }

        const dimensions = validateMatrix(
            masks[0].map(row => row.map(x => Number(x))),
            "Mask"
        );

        for (const mask of masks) {
            if (
                mask.length !== dimensions.rows ||
                mask.some(row => row.length !== dimensions.columns)
            ) {
                throw new AttentionError("Mask dimensions differ.");
            }
        }

        return masks[0].map((row, i) =>
            row.map((_, j) =>
                masks.every(mask => mask[i][j] === true)
            )
        );
    }
}

class ScaledDotProductAttention {
    compute(query, key, value, mask = null) {
        const q = validateMatrix(query, "Query");
        const k = validateMatrix(key, "Key");
        const v = validateMatrix(value, "Value");

        if (q.columns !== k.columns) {
            throw new AttentionError("Query and key dimensions differ.");
        }

        if (k.rows !== v.rows) {
            throw new AttentionError("Key and value sequence lengths differ.");
        }

        if (mask !== null) {
            if (
                !Array.isArray(mask) ||
                mask.length !== q.rows ||
                mask.some(row => row.length !== k.rows)
            ) {
                throw new AttentionError("Invalid attention mask dimensions.");
            }
        }

        const rawScores = multiply(query, transpose(key));
        const scale = Math.sqrt(k.columns);

        const scores = rawScores.map(row =>
            row.map(score => score / scale)
        );

        const weights = scores.map((row, i) => {
            const permitted = row
                .map((score, j) => ({
                    score,
                    index: j,
                    allowed: mask === null || mask[i][j] === true
                }))
                .filter(item => item.allowed);

            if (!permitted.length) {
                throw new AttentionError(
                    `No valid key for query position ${i}.`
                );
            }

            const probabilities = stableSoftmax(
                permitted.map(item => item.score)
            );

            const output = Array(k.rows).fill(0);

            permitted.forEach((item, index) => {
                output[item.index] = probabilities[index];
            });

            return output;
        });

        const representations = multiply(weights, value);

        return Object.freeze({
            scores,
            weights,
            representations
        });
    }
}

/*
 * Deterministic projection initialization.
 * This is an educational numerical implementation, not a trained model.
 */
class LinearProjection {
    constructor(inputDimension, outputDimension, seed = 17) {
        if (
            !Number.isInteger(inputDimension) ||
            !Number.isInteger(outputDimension) ||
            inputDimension <= 0 ||
            outputDimension <= 0
        ) {
            throw new AttentionError("Invalid projection dimensions.");
        }

        let state = seed >>> 0;

        const random = () => {
            state = (1664525 * state + 1013904223) >>> 0;
            return state / 4294967296;
        };

        const limit = Math.sqrt(6 / (inputDimension + outputDimension));

        this.weights = Array.from(
            { length: inputDimension },
            () => Array.from(
                { length: outputDimension },
                () => (random() * 2 - 1) * limit
            )
        );
    }

    forward(inputs) {
        return multiply(inputs, this.weights);
    }
}

class MultiHeadAttention {
    constructor(modelDimension, headCount) {
        if (
            !Number.isInteger(modelDimension) ||
            !Number.isInteger(headCount) ||
            modelDimension <= 0 ||
            headCount <= 0 ||
            modelDimension % headCount !== 0
        ) {
            throw new AttentionError("Invalid multi-head configuration.");
        }

        this.modelDimension = modelDimension;
        this.headCount = headCount;
        this.headDimension = modelDimension / headCount;

        this.projections = Array.from(
            { length: headCount },
            (_, index) => ({
                query: new LinearProjection(
                    modelDimension, modelDimension, 100 + index
                ),
                key: new LinearProjection(
                    modelDimension, modelDimension, 200 + index
                ),
                value: new LinearProjection(
                    modelDimension, modelDimension, 300 + index
                )
            })
        );

        this.outputProjection = new LinearProjection(
            modelDimension,
            modelDimension,
            400
        );

        this.attention = new ScaledDotProductAttention();
    }

    forward(inputs, mask = null) {
        const dimensions = validateMatrix(inputs, "Multi-head input");

        if (dimensions.columns !== this.modelDimension) {
            throw new AttentionError("Model input dimension mismatch.");
        }

        const headOutputs = [];
        const attentionWeights = [];

        for (const projection of this.projections) {
            const q = projection.query.forward(inputs);
            const k = projection.key.forward(inputs);
            const v = projection.value.forward(inputs);

            const result = this.attention.compute(
                q.map(row => row.slice(0, this.headDimension)),
                k.map(row => row.slice(0, this.headDimension)),
                v.map(row => row.slice(0, this.headDimension)),
                mask
            );

            headOutputs.push(result.representations);
            attentionWeights.push(result.weights);
        }

        const concatenated = inputs.map((_, position) =>
            headOutputs.flatMap(head => head[position])
        );

        return {
            output: this.outputProjection.forward(concatenated),
            attentionWeights
        };
    }
}

/*
 * Event-driven service.
 * Events represent completed computation stages, not training updates.
 */
class AttentionService extends EventEmitter {
    constructor() {
        super();
        this.engine = new ScaledDotProductAttention();
        this.processed = 0;
        this.failed = 0;
    }

    async execute(request) {
        try {
            await Promise.resolve();

            const result = this.engine.compute(
                request.query,
                request.key,
                request.value,
                request.mask ?? null
            );

            this.processed++;

            this.emit("attention:completed", {
                requestId: request.id,
                sequenceLength: request.query.length
            });

            return result;
        } catch (error) {
            this.failed++;

            this.emit("attention:failed", {
                requestId: request.id,
                message: error.message
            });

            throw error;
        }
    }

    getMetrics() {
        return Object.freeze({
            processed: this.processed,
            failed: this.failed
        });
    }
}

async function main() {
    const service = new AttentionService();

    service.on("attention:completed", event => {
        console.log("Completed:", event);
    });

    service.on("attention:failed", event => {
        console.error("Failed:", event);
    });

    const query = [
        [1, 0],
        [0, 1]
    ];

    const key = [
        [1, 0],
        [0, 1],
        [1, 1]
    ];

    const value = [
        [10, 0],
        [0, 10],
        [5, 5]
    ];

    console.log("\n1. Scaled dot-product attention");

    const result = await service.execute({
        id: "attention-001",
        query,
        key,
        value
    });

    console.log("Scores:", result.scores);
    console.log("Weights:", result.weights);
    console.log("Representations:", result.representations);

    console.log("\n2. Causal attention");

    const causal = await service.execute({
        id: "attention-002",
        query: [
            [1, 0],
            [0, 1],
            [1, 1]
        ],
        key,
        value,
        mask: AttentionMask.causal(3)
    });

    console.log("Causal weights:", causal.weights);

    console.log("\n3. Multi-head attention");

    const multiHead = new MultiHeadAttention(4, 2);

    const multiResult = multiHead.forward([
        [1, 0, 0.5, 0.2],
        [0, 1, 0.2, 0.7],
        [0.5, 0.5, 0.3, 0.4]
    ]);

    console.log("Output:", multiResult.output);
    console.log("Head weights:", multiResult.attentionWeights);

    console.log("\n4. Concurrent independent requests");

    const requests = Array.from({ length: 3 }, (_, index) => ({
        id: `batch-${index + 1}`,
        query,
        key,
        value
    }));

    const batchResults = await Promise.all(
        requests.map(request => service.execute(request))
    );

    console.log("Batch results:", batchResults.length);

    console.log("\n5. Failure handling");

    try {
        await service.execute({
            id: "invalid-001",
            query: [[1, 2]],
            key: [[1, 2]],
            value: [[1, 2]],
            mask: [[false]]
        });
    } catch (error) {
        console.log("Expected validation error:", error.message);
    }

    console.log("\n6. Operational metrics");
    console.log(service.getMetrics());

    // Numerical correctness checks.
    for (const row of result.weights) {
        const total = row.reduce((sum, x) => sum + x, 0);
        if (Math.abs(total - 1) > 1e-9) {
            throw new AttentionError("Probability normalization failed.");
        }
    }

    if (causal.weights[0][1] !== 0 || causal.weights[0][2] !== 0) {
        throw new AttentionError("Causal masking failed.");
    }

    if (multiResult.output.length !== 3) {
        throw new AttentionError("Multi-head output validation failed.");
    }

    console.log("\nAll JavaScript checks passed.");
}

main().catch(error => {
    console.error("Application failure:", error.message);
    process.exitCode = 1;
});
