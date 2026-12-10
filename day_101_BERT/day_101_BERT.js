"use strict";

/*
 * BERT: Bidirectional Encoder Representations from Transformers
 *
 * JavaScript implementation focused on:
 * - Event-driven pretraining pipeline
 * - Vocabulary and tokenization
 * - MLM masking with 80/10/10 replacement
 * - Bidirectional multi-head attention
 * - Transformer encoder inference
 * - MLM prediction and evaluation
 * - Asynchronous corpus processing
 * - Validation and failure handling
 *
 * Runtime: Node.js 18+
 * Dependencies: None
 */

const crypto = require("node:crypto");
const fs = require("node:fs/promises");

// ============================================================
// 1. Configuration
// ============================================================

const SPECIAL = Object.freeze({
    PAD: "[PAD]",
    UNK: "[UNK]",
    CLS: "[CLS]",
    SEP: "[SEP]",
    MASK: "[MASK]"
});

const SPECIAL_TOKENS = Object.values(SPECIAL);

class BertConfig {
    constructor({
        vocabSize,
        hiddenSize = 32,
        heads = 4,
        layers = 2,
        maxPositions = 64,
        intermediateSize = 64
    }) {
        if (!Number.isInteger(vocabSize) || vocabSize < 8) {
            throw new Error("Invalid vocabulary size.");
        }

        if (
            hiddenSize <= 0 ||
            heads <= 0 ||
            hiddenSize % heads !== 0
        ) {
            throw new Error("Invalid attention dimensions.");
        }

        if (
            layers <= 0 ||
            maxPositions <= 0 ||
            intermediateSize < hiddenSize
        ) {
            throw new Error("Invalid encoder configuration.");
        }

        Object.assign(this, {
            vocabSize,
            hiddenSize,
            heads,
            layers,
            maxPositions,
            intermediateSize
        });

        Object.freeze(this);
    }
}


// ============================================================
// 2. Deterministic random number generator
// ============================================================

class RandomGenerator {
    constructor(seed = 42) {
        this.state = seed >>> 0;
    }

    next() {
        let x = this.state;

        x ^= x << 13;
        x ^= x >>> 17;
        x ^= x << 5;

        this.state = x >>> 0;

        return this.state / 4294967296;
    }

    integer(maximum) {
        if (!Number.isInteger(maximum) || maximum <= 0) {
            throw new Error("Invalid random integer range.");
        }

        return Math.floor(this.next() * maximum);
    }
}


// ============================================================
// 3. Vocabulary
// ============================================================

class Vocabulary {
    constructor(tokens) {
        if (!Array.isArray(tokens) || tokens.length === 0) {
            throw new Error("Vocabulary must be a nonempty array.");
        }

        if (new Set(tokens).size !== tokens.length) {
            throw new Error("Duplicate vocabulary tokens.");
        }

        for (const token of SPECIAL_TOKENS) {
            if (!tokens.includes(token)) {
                throw new Error(`Missing special token ${token}`);
            }
        }

        this.tokens = Object.freeze([...tokens]);

        this.ids = new Map(
            tokens.map((token, index) => [token, index])
        );

        this.specialIds = new Set(
            SPECIAL_TOKENS.map(token => this.ids.get(token))
        );
    }

    static fromCorpus(corpus) {
        if (!Array.isArray(corpus) || corpus.length === 0) {
            throw new Error("Corpus cannot be empty.");
        }

        const words = new Set();

        for (const sentence of corpus) {
            if (typeof sentence !== "string") {
                throw new TypeError("Corpus must contain strings.");
            }

            const tokens = sentence.toLowerCase().match(
                /\p{L}+|\p{N}+|[^\s\p{L}\p{N}]/gu
            ) || [];

            tokens.forEach(token => words.add(token));
        }

        return new Vocabulary([
            ...SPECIAL_TOKENS,
            ...Array.from(words).sort()
        ]);
    }

    tokenize(text) {
        if (typeof text !== "string") {
            throw new TypeError("Text must be a string.");
        }

        const tokens = text.toLowerCase().match(
            /\p{L}+|\p{N}+|[^\s\p{L}\p{N}]/gu
        ) || [];

        return tokens.map(
            token => this.ids.has(token) ? token : SPECIAL.UNK
        );
    }

    encode(text, maxLength) {
        if (!Number.isInteger(maxLength) || maxLength < 2) {
            throw new Error("Maximum length must be at least two.");
        }

        const tokens = this.tokenize(text)
            .slice(0, maxLength - 2);

        tokens.unshift(SPECIAL.CLS);
        tokens.push(SPECIAL.SEP);

        const inputIds = tokens.map(
            token => this.ids.get(token)
        );

        const attentionMask = inputIds.map(() => 1);

        while (inputIds.length < maxLength) {
            inputIds.push(this.ids.get(SPECIAL.PAD));
            attentionMask.push(0);
        }

        return {
            tokens,
            inputIds,
            attentionMask
        };
    }

    decode(ids) {
        return ids.map(id => {
            if (!Number.isInteger(id) || !this.tokens[id]) {
                throw new Error(`Unknown token ID: ${id}`);
            }

            return this.tokens[id];
        }).filter(token => !SPECIAL_TOKENS.includes(token))
            .join(" ");
    }
}


// ============================================================
// 4. MLM corruption
// ============================================================

class MaskingEngine {
    constructor(vocabulary, probability = 0.15, seed = 42) {
        if (probability < 0 || probability > 1) {
            throw new Error("Invalid masking probability.");
        }

        this.vocabulary = vocabulary;
        this.probability = probability;
        this.random = new RandomGenerator(seed);
    }

    apply(inputIds) {
        if (!Array.isArray(inputIds) || inputIds.length === 0) {
            throw new Error("Invalid input sequence.");
        }

        const output = [...inputIds];
        const labels = output.map(() => -100);

        const eligible = inputIds
            .map((id, index) => ({ id, index }))
            .filter(item => !this.vocabulary.specialIds.has(item.id));

        if (eligible.length === 0) {
            return { inputIds: output, labels };
        }

        let selected = eligible.filter(
            () => this.random.next() < this.probability
        );

        if (selected.length === 0) {
            selected = [
                eligible[this.random.integer(eligible.length)]
            ];
        }

        for (const { id, index } of selected) {
            labels[index] = id;

            const choice = this.random.next();

            if (choice < 0.8) {
                output[index] = this.vocabulary.ids.get(SPECIAL.MASK);
            } else if (choice < 0.9) {
                output[index] = this.random.integer(
                    this.vocabulary.tokens.length
                );
            }
        }

        return {
            inputIds: output,
            labels
        };
    }
}


// ============================================================
// 5. Numerical utilities
// ============================================================

function softmax(values) {
    const maximum = Math.max(...values);

    const exponentials = values.map(
        value => Math.exp(value - maximum)
    );

    const total = exponentials.reduce(
        (sum, value) => sum + value,
        0
    );

    if (!Number.isFinite(total) || total === 0) {
        throw new Error("Softmax normalization failed.");
    }

    return exponentials.map(value => value / total);
}

function gelu(x) {
    return 0.5 * x * (
        1 + Math.tanh(
            Math.sqrt(2 / Math.PI) *
            (x + 0.044715 * x ** 3)
        )
    );
}

function normalize(vector) {
    const mean = vector.reduce((a, b) => a + b, 0)
        / vector.length;

    const variance = vector.reduce(
        (sum, value) => sum + (value - mean) ** 2,
        0
    ) / vector.length;

    return vector.map(
        value => (value - mean) / Math.sqrt(variance + 1e-6)
    );
}

function dot(a, b) {
    if (a.length !== b.length) {
        throw new Error("Vector dimension mismatch.");
    }

    return a.reduce((sum, value, i) => sum + value * b[i], 0);
}


// ============================================================
// 6. Random weight initialization
// ============================================================

class WeightInitializer {
    constructor(seed = 42) {
        this.random = new RandomGenerator(seed);
    }

    matrix(rows, columns, scale) {
        return Array.from({ length: rows }, () =>
            Array.from(
                { length: columns },
                () => (this.random.next() * 2 - 1) * scale
            )
        );
    }

    vector(size) {
        return Array(size).fill(0);
    }
}


// ============================================================
// 7. Bidirectional multi-head attention
// ============================================================

class MultiHeadAttention {
    constructor(config, initializer) {
        this.config = config;

        const size = config.hiddenSize;
        const scale = 1 / Math.sqrt(size);

        this.query = initializer.matrix(size, size, scale);
        this.key = initializer.matrix(size, size, scale);
        this.value = initializer.matrix(size, size, scale);
        this.output = initializer.matrix(size, size, scale);
    }

    project(input, weights) {
        return input.map(row =>
            weights[0].map((_, column) =>
                row.reduce(
                    (sum, value, index) =>
                        sum + value * weights[index][column],
                    0
                )
            )
        );
    }

    forward(hidden, mask) {
        const length = hidden.length;
        const size = this.config.hiddenSize;
        const headSize = size / this.config.heads;

        if (mask.length !== length) {
            throw new Error("Attention mask length mismatch.");
        }

        if (!mask.some(value => value === 1)) {
            throw new Error("No valid attention keys.");
        }

        const q = this.project(hidden, this.query);
        const k = this.project(hidden, this.key);
        const v = this.project(hidden, this.value);

        const output = Array.from(
            { length },
            () => Array(size).fill(0)
        );

        const attentionMaps = [];

        for (let head = 0; head < this.config.heads; head++) {
            const start = head * headSize;

            const map = [];

            for (let i = 0; i < length; i++) {
                const scores = [];

                for (let j = 0; j < length; j++) {
                    if (mask[j] === 0) {
                        scores.push(-Infinity);
                        continue;
                    }

                    const querySlice = q[i].slice(
                        start, start + headSize
                    );

                    const keySlice = k[j].slice(
                        start, start + headSize
                    );

                    scores.push(
                        dot(querySlice, keySlice) /
                        Math.sqrt(headSize)
                    );
                }

                const probabilities = softmax(scores);
                map.push(probabilities);

                for (let d = 0; d < headSize; d++) {
                    let value = 0;

                    for (let j = 0; j < length; j++) {
                        value += probabilities[j] *
                            v[j][start + d];
                    }

                    output[i][start + d] = value;
                }
            }

            attentionMaps.push(map);
        }

        return {
            output: this.project(output, this.output),
            attentionMaps
        };
    }
}


// ============================================================
// 8. Transformer encoder layer
// ============================================================

class EncoderLayer {
    constructor(config, initializer) {
        this.attention = new MultiHeadAttention(
            config,
            initializer
        );

        this.intermediate = initializer.matrix(
            config.hiddenSize,
            config.intermediateSize,
            1 / Math.sqrt(config.hiddenSize)
        );

        this.projection = initializer.matrix(
            config.intermediateSize,
            config.hiddenSize,
            1 / Math.sqrt(config.intermediateSize)
        );
    }

    forward(hidden, mask) {
        const attentionResult = this.attention.forward(
            hidden,
            mask
        );

        const residual = hidden.map((row, i) =>
            normalize(row.map(
                (value, j) => value + attentionResult.output[i][j]
            ))
        );

        const feedForward = residual.map(row => {
            const intermediate = this.intermediate[0].map(
                (_, column) => gelu(
                    row.reduce(
                        (sum, value, index) =>
                            sum + value *
                            this.intermediate[index][column],
                        0
                    )
                )
            );

            return this.projection[0].map(
                (_, column) =>
                    intermediate.reduce(
                        (sum, value, index) =>
                            sum + value *
                            this.projection[index][column],
                        0
                    )
            );
        });

        const output = residual.map((row, i) =>
            normalize(row.map(
                (value, j) => value + feedForward[i][j]
            ))
        );

        return {
            hidden: output,
            attention: attentionResult.attentionMaps
        };
    }
}


// ============================================================
// 9. BERT encoder and MLM prediction
// ============================================================

class BertModel {
    constructor(config, seed = 42) {
        this.config = config;
        this.initializer = new WeightInitializer(seed);

        const scale = 0.02;

        this.tokenEmbeddings = this.initializer.matrix(
            config.vocabSize,
            config.hiddenSize,
            scale
        );

        this.positionEmbeddings = this.initializer.matrix(
            config.maxPositions,
            config.hiddenSize,
            scale
        );

        this.layers = Array.from(
            { length: config.layers },
            () => new EncoderLayer(config, this.initializer)
        );

        this.mlmTransform = this.initializer.matrix(
            config.hiddenSize,
            config.hiddenSize,
            1 / Math.sqrt(config.hiddenSize)
        );

        this.mlmBias = this.initializer.vector(
            config.hiddenSize
        );

        this.decoderBias = this.initializer.vector(
            config.vocabSize
        );
    }

    forward(inputIds, mask) {
        if (
            !Array.isArray(inputIds) ||
            inputIds.length === 0 ||
            inputIds.length !== mask.length
        ) {
            throw new Error("Invalid sequence or mask.");
        }

        if (inputIds.length > this.config.maxPositions) {
            throw new Error("Sequence exceeds maximum positions.");
        }

        const hidden = inputIds.map((id, position) => {
            if (!Number.isInteger(id) ||
                id < 0 ||
                id >= this.config.vocabSize) {
                throw new Error(`Invalid token ID: ${id}`);
            }

            return this.tokenEmbeddings[id].map(
                (value, index) =>
                    value + this.positionEmbeddings[position][index]
            );
        });

        let states = hidden;
        const attentionHistory = [];

        for (const layer of this.layers) {
            const result = layer.forward(states, mask);

            states = result.hidden;
            attentionHistory.push(result.attention);
        }

        const logits = states.map(row => {
            const transformed = this.mlmTransform[0].map(
                (_, column) => gelu(
                    row.reduce(
                        (sum, value, index) =>
                            sum + value *
                            this.mlmTransform[index][column],
                        0
                    ) + this.mlmBias[column]
                )
            );

            const normalized = normalize(transformed);

            // Decoder weights are tied to token embeddings.
            return this.tokenEmbeddings.map(
                (embedding, tokenId) =>
                    dot(normalized, embedding) +
                    this.decoderBias[tokenId]
            );
        });

        return {
            hiddenStates: states,
            logits,
            attentionHistory
        };
    }
}


// ============================================================
// 10. MLM evaluation
// ============================================================

function evaluateMLM(logits, labels) {
    if (logits.length !== labels.length) {
        throw new Error("Logit and label lengths differ.");
    }

    const losses = [];
    let correct = 0;

    for (let i = 0; i < labels.length; i++) {
        if (labels[i] === -100) {
            continue;
        }

        if (
            !Number.isInteger(labels[i]) ||
            labels[i] < 0 ||
            labels[i] >= logits[i].length
        ) {
            throw new Error("Invalid MLM label.");
        }

        const probabilities = softmax(logits[i]);

        losses.push(
            -Math.log(
                Math.max(probabilities[labels[i]], 1e-12)
            )
        );

        const prediction = logits[i].indexOf(
            Math.max(...logits[i])
        );

        if (prediction === labels[i]) {
            correct++;
        }
    }

    if (losses.length === 0) {
        throw new Error("No masked tokens to evaluate.");
    }

    return {
        loss: losses.reduce((a, b) => a + b, 0) / losses.length,
        accuracy: correct / losses.length,
        targets: losses.length
    };
}


// ============================================================
// 11. Event-driven pretraining pipeline
// ============================================================

class PretrainingPipeline {
    constructor(model, vocabulary) {
        this.model = model;
        this.vocabulary = vocabulary;

        this.masking = new MaskingEngine(
            vocabulary,
            0.15,
            42
        );

        this.listeners = new Map();
        this.state = "IDLE";
    }

    on(event, callback) {
        if (typeof callback !== "function") {
            throw new TypeError("Listener must be a function.");
        }

        if (!this.listeners.has(event)) {
            this.listeners.set(event, new Set());
        }

        this.listeners.get(event).add(callback);

        return () => this.listeners.get(event).delete(callback);
    }

    emit(event, payload) {
        for (const callback of this.listeners.get(event) || []) {
            try {
                callback(payload);
            } catch (error) {
                process.stderr.write(
                    `Listener error: ${error.message}\n`
                );
            }
        }
    }

    async run(corpus, maxLength = 24) {
        if (this.state === "RUNNING") {
            throw new Error("Pipeline is already running.");
        }

        if (!Array.isArray(corpus) || corpus.length === 0) {
            throw new Error("Training corpus cannot be empty.");
        }

        this.state = "RUNNING";

        this.emit("started", {
            examples: corpus.length
        });

        try {
            const results = [];

            for (let index = 0; index < corpus.length; index++) {
                const sentence = corpus[index];

                if (typeof sentence !== "string") {
                    throw new Error(
                        `Invalid corpus entry at ${index}`
                    );
                }

                const encoded = this.vocabulary.encode(
                    sentence,
                    maxLength
                );

                const masked = this.masking.apply(
                    encoded.inputIds
                );

                const output = this.model.forward(
                    masked.inputIds,
                    encoded.attentionMask
                );

                const metrics = evaluateMLM(
                    output.logits,
                    masked.labels
                );

                const result = {
                    index,
                    ...metrics
                };

                results.push(result);

                this.emit("example", result);

                // Yield to the event loop between examples.
                await new Promise(resolve => setImmediate(resolve));
            }

            this.state = "COMPLETED";

            this.emit("completed", results);

            return results;

        } catch (error) {
            this.state = "FAILED";

            this.emit("failed", {
                message: error.message
            });

            throw error;
        }
    }
}


// ============================================================
// 12. Metadata persistence
// ============================================================

async function saveMetadata(config, vocabulary) {
    const metadata = {
        architecture: "BERT",
        objective: "Masked Language Modeling",
        configuration: config,
        vocabulary: vocabulary.tokens,
        timestamp: new Date().toISOString()
    };

    await fs.writeFile(
        "bert_metadata.json",
        JSON.stringify(metadata, null, 2),
        {
            encoding: "utf8",
            mode: 0o600
        }
    );
}


// ============================================================
// 13. Main execution
// ============================================================

async function main() {
    const corpus = [
        "BERT learns contextual language representations.",
        "Transformers use bidirectional self attention.",
        "Masked language modeling predicts missing tokens.",
        "Language models learn from large text collections.",
        "Attention connects words across a sequence.",
        "BERT uses transformer encoder layers."
    ];

    const vocabulary = Vocabulary.fromCorpus(corpus);

    const config = new BertConfig({
        vocabSize: vocabulary.tokens.length,
        hiddenSize: 32,
        heads: 4,
        layers: 2,
        maxPositions: 32,
        intermediateSize: 64
    });

    const model = new BertModel(config);

    const pipeline = new PretrainingPipeline(
        model,
        vocabulary
    );

    pipeline.on("started", event => {
        console.log("Pretraining started:", event.examples);
    });

    pipeline.on("example", event => {
        console.log(
            `Example ${event.index + 1}:`,
            `loss=${event.loss.toFixed(4)}`,
            `accuracy=${event.accuracy.toFixed(4)}`
        );
    });

    pipeline.on("completed", () => {
        console.log("Pretraining evaluation completed.");
    });

    const results = await pipeline.run(corpus);

    const averageLoss = results.reduce(
        (sum, item) => sum + item.loss,
        0
    ) / results.length;

    console.log("\nBERT RESULTS");
    console.log("Vocabulary:", vocabulary.tokens.length);
    console.log("Hidden dimensions:", config.hiddenSize);
    console.log("Attention heads:", config.heads);
    console.log("Encoder layers:", config.layers);
    console.log("Average initial MLM loss:", averageLoss.toFixed(4));

    await saveMetadata(config, vocabulary);

    console.log("Metadata saved.");
    console.log(
        "Note: Forward evaluation is implemented; gradient-based training is not."
    );
}

if (require.main === module) {
    main().catch(error => {
        console.error("BERT execution failed:", error.message);
        process.exitCode = 1;
    });
}

module.exports = {
    BertConfig,
    Vocabulary,
    MaskingEngine,
    MultiHeadAttention,
    BertModel,
    PretrainingPipeline,
    evaluateMLM
};
