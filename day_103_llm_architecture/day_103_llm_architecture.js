"use strict";

/**
 * LLM Architecture Simulator
 * Native JavaScript implementation of a miniature decoder-only Transformer.
 *
 * Pipeline:
 * Tokenization -> Embeddings -> Causal Attention ->
 * Residual + LayerNorm -> MLP -> Residual + LayerNorm -> Logits
 */

const VOCAB = [
    "the", "model", "learns", "language",
    "data", "ai", "transformer", "token"
];

const VOCAB_SIZE = VOCAB.length;
const D_MODEL = 4;
const MAX_SEQUENCE_LENGTH = 32;
const EPSILON = 1e-5;

function tokenize(text) {
    if (typeof text !== "string" || !text.trim()) {
        throw new Error("Input text cannot be empty.");
    }

    const words = text.toLowerCase().trim().split(/\s+/);

    if (words.length > MAX_SEQUENCE_LENGTH) {
        throw new Error("Input exceeds maximum sequence length.");
    }

    return words.map(word => {
        const index = VOCAB.indexOf(word);

        if (index === -1) {
            throw new Error(`Unknown token: ${word}`);
        }

        return index;
    });
}

function embedding(tokenId, position) {
    if (
        !Number.isInteger(tokenId) ||
        tokenId < 0 ||
        tokenId >= VOCAB_SIZE
    ) {
        throw new Error("Invalid token ID.");
    }

    const tokenVector = Array.from(
        { length: D_MODEL },
        (_, d) => (((tokenId + 1) * (d + 2)) % 7 - 3) * 0.1
    );

    const positionVector = Array.from(
        { length: D_MODEL },
        (_, d) => (((position + 2) * (d + 1)) % 5 - 2) * 0.05
    );

    return tokenVector.map(
        (value, d) => value + positionVector[d]
    );
}

function dot(a, b) {
    return a.reduce((sum, value, index) => {
        return sum + value * b[index];
    }, 0);
}

function softmax(values) {
    const maximum = Math.max(...values);

    const exponentials = values.map(
        value => Math.exp(value - maximum)
    );

    const total = exponentials.reduce(
        (sum, value) => sum + value, 0
    );

    if (!Number.isFinite(total) || total <= 0) {
        throw new Error("Invalid softmax normalization.");
    }

    return exponentials.map(value => value / total);
}

function layerNorm(vector) {
    const mean = vector.reduce(
        (sum, value) => sum + value, 0
    ) / vector.length;

    const variance = vector.reduce(
        (sum, value) => sum + (value - mean) ** 2, 0
    ) / vector.length;

    const scale = Math.sqrt(variance + EPSILON);

    return vector.map(value => (value - mean) / scale);
}

function causalAttention(vectors) {
    return vectors.map((current, i) => {
        // Future positions are excluded by the causal mask.
        const scores = vectors.slice(0, i + 1).map(previous => {
            return dot(current, previous) / Math.sqrt(D_MODEL);
        });

        const weights = softmax(scores);

        return Array.from({ length: D_MODEL }, (_, d) => {
            return weights.reduce(
                (sum, weight, j) =>
                    sum + weight * vectors[j][d],
                0
            );
        });
    });
}

function mlp(vector) {
    const hidden = Array.from({ length: D_MODEL }, (_, h) => {
        let value = 0;

        for (let d = 0; d < D_MODEL; d++) {
            value += vector[d] *
                ((((d + 1) * (h + 2)) % 5) - 2) * 0.1;
        }

        return Math.max(0, value);
    });

    return Array.from({ length: D_MODEL }, (_, d) => {
        let value = 0;

        for (let h = 0; h < D_MODEL; h++) {
            value += hidden[h] *
                ((((h + 2) * (d + 1)) % 5) - 2) * 0.1;
        }

        return value;
    });
}

function transformerBlock(vectors) {
    const attentionOutputs = causalAttention(vectors);

    const normalized = vectors.map((vector, i) => {
        const residual = vector.map(
            (value, d) => value + attentionOutputs[i][d]
        );

        return layerNorm(residual);
    });

    return normalized.map(vector => {
        const feedForward = mlp(vector);

        const residual = vector.map(
            (value, d) => value + feedForward[d]
        );

        return layerNorm(residual);
    });
}

function calculateLogits(vector) {
    return VOCAB.map((_, tokenId) => {
        return dot(vector, embedding(tokenId, 0));
    });
}

function runTransformer(text) {
    const tokenIds = tokenize(text);

    const vectors = tokenIds.map(
        (tokenId, position) => embedding(tokenId, position)
    );

    const encoded = transformerBlock(vectors);

    const logits = calculateLogits(
        encoded[encoded.length - 1]
    );

    const predictedId = logits.reduce(
        (best, value, index) =>
            value > logits[best] ? index : best,
        0
    );

    return {
        tokenIds,
        logits,
        predictedToken: VOCAB[predictedId]
    };
}

function main() {
    try {
        const input = process.argv.slice(2).join(" ") ||
            "the model learns language";

        const result = runTransformer(input);

        console.log("LLM ARCHITECTURE SIMULATOR");
        console.log("----------------------------------------");
        console.log("Input:", input);
        console.log("Token IDs:", result.tokenIds);
        console.log("Embedding dimension:", D_MODEL);
        console.log("Transformer blocks:", 1);
        console.log("Attention heads:", 1);
        console.log("MLP hidden dimension:", D_MODEL);
        console.log("Causal attention: Enabled");
        console.log("Residual connections: Enabled");
        console.log("Layer normalization: Enabled");
        console.log(
            "Output logits:",
            result.logits.map(value => Number(value.toFixed(6)))
        );
        console.log("Predicted next token:", result.predictedToken);

    } catch (error) {
        console.error("Error:", error.message);
        process.exitCode = 1;
    }
}

if (require.main === module) {
    main();
}

module.exports = {
    tokenize,
    embedding,
    causalAttention,
    mlp,
    transformerBlock,
    calculateLogits,
    runTransformer
};
