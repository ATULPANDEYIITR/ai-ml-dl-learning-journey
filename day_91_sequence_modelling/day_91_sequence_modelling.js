"use strict";

/*
 * Sequence Modeling
 *
 * Event-driven temporal processing and sequence-to-sequence inference.
 *
 * Features:
 * - Ordered event ingestion
 * - Event-time validation
 * - Sliding windows
 * - Temporal feature extraction
 * - Sequence vocabulary
 * - Asynchronous sequence processing
 * - Encoder-decoder recurrent inference
 * - Teacher forcing
 * - Greedy decoding
 * - Numerical forecasting
 * - Evaluation and error handling
 *
 * Runtime: Node.js 18+
 * Dependencies: Node.js standard library only.
 */

const fs = require("node:fs/promises");
const { EventEmitter } = require("node:events");

class SequenceError extends Error {
    constructor(message) {
        super(message);
        this.name = "SequenceError";
    }
}

class EventRecord {
    constructor(id, timestamp, value) {
        if (!Number.isInteger(id) || id < 0) {
            throw new SequenceError("Invalid event identifier.");
        }

        if (!Number.isFinite(timestamp) || timestamp < 0) {
            throw new SequenceError("Invalid timestamp.");
        }

        if (!Number.isFinite(value)) {
            throw new SequenceError("Invalid numerical value.");
        }

        this.id = id;
        this.timestamp = timestamp;
        this.value = value;
        Object.freeze(this);
    }
}

class TemporalStream extends EventEmitter {
    constructor(maximumRecords = 10000) {
        super();

        if (!Number.isInteger(maximumRecords) ||
            maximumRecords < 2) {
            throw new SequenceError("Invalid stream capacity.");
        }

        this.records = [];
        this.maximumRecords = maximumRecords;
        this.lastTimestamp = -1;
        this.processing = Promise.resolve();
    }

    ingest(record) {
        if (!(record instanceof EventRecord)) {
            throw new SequenceError("Expected EventRecord.");
        }

        if (record.timestamp <= this.lastTimestamp) {
            throw new SequenceError(
                "Events must arrive in increasing event-time order."
            );
        }

        if (this.records.length >= this.maximumRecords) {
            throw new SequenceError("Stream capacity exceeded.");
        }

        this.records.push(record);
        this.lastTimestamp = record.timestamp;

        this.emit("event", record);
    }

    async process(handler) {
        if (typeof handler !== "function") {
            throw new SequenceError("Handler must be a function.");
        }

        // Serializes asynchronous processing to preserve event order.
        for (const record of this.records) {
            await handler(record);
        }
    }

    getWindows(windowSize, horizon = 1) {
        if (!Number.isInteger(windowSize) ||
            !Number.isInteger(horizon) ||
            windowSize <= 0 ||
            horizon <= 0) {
            throw new SequenceError("Invalid window configuration.");
        }

        const windows = [];

        for (
            let index = 0;
            index + windowSize + horizon <= this.records.length;
            index++
        ) {
            windows.push({
                input: this.records
                    .slice(index, index + windowSize)
                    .map(record => record.value),

                target: this.records
                    .slice(
                        index + windowSize,
                        index + windowSize + horizon
                    )
                    .map(record => record.value)
            });
        }

        if (windows.length === 0) {
            throw new SequenceError(
                "Insufficient records for requested windows."
            );
        }

        return windows;
    }

    async persist(filePath) {
        const serialized = JSON.stringify(
            this.records,
            null,
            2
        );

        await fs.writeFile(filePath, serialized, {
            encoding: "utf8",
            flag: "w"
        });
    }
}

class TokenVocabulary {
    constructor() {
        this.tokens = ["<PAD>", "<SOS>", "<EOS>", "<UNK>"];
        this.indices = new Map(
            this.tokens.map((token, index) => [token, index])
        );
    }

    fit(sequences) {
        if (!Array.isArray(sequences)) {
            throw new SequenceError("Expected an array of sequences.");
        }

        for (const sequence of sequences) {
            if (!Array.isArray(sequence)) {
                throw new SequenceError("Invalid token sequence.");
            }

            for (const token of sequence) {
                if (typeof token !== "string" || token.length === 0) {
                    throw new SequenceError("Invalid token.");
                }

                if (!this.indices.has(token)) {
                    this.indices.set(token, this.tokens.length);
                    this.tokens.push(token);
                }
            }
        }
    }

    encode(sequence) {
        return sequence.map(token =>
            this.indices.get(token) ?? this.indices.get("<UNK>")
        );
    }

    decode(ids) {
        const output = [];

        for (const id of ids) {
            if (!Number.isInteger(id) ||
                id < 0 ||
                id >= this.tokens.length) {
                throw new SequenceError("Invalid token identifier.");
            }

            const token = this.tokens[id];

            if (token === "<EOS>") break;

            if (token !== "<PAD>" && token !== "<SOS>") {
                output.push(token);
            }
        }

        return output;
    }
}

function tanhVector(inputs) {
    return inputs.map(Math.tanh);
}

function softmax(logits) {
    if (!logits.length) {
        throw new SequenceError("Empty logits.");
    }

    const maximum = Math.max(...logits);

    const exponents = logits.map(value =>
        Math.exp(value - maximum)
    );

    const total = exponents.reduce(
        (sum, value) => sum + value,
        0
    );

    return exponents.map(value => value / total);
}

class RecurrentNetwork {
    constructor(inputSize, hiddenSize, seed = 17) {
        if (inputSize <= 0 || hiddenSize <= 0) {
            throw new SequenceError("Invalid network dimensions.");
        }

        this.inputSize = inputSize;
        this.hiddenSize = hiddenSize;

        let state = seed >>> 0;

        const random = () => {
            state = (1664525 * state + 1013904223) >>> 0;
            return state / 4294967296 - 0.5;
        };

        this.wx = Array.from(
            { length: hiddenSize },
            () => Array.from(
                { length: inputSize },
                () => random()
            )
        );

        this.wh = Array.from(
            { length: hiddenSize },
            () => Array.from(
                { length: hiddenSize },
                () => random()
            )
        );

        this.bias = Array(hiddenSize).fill(0);
    }

    forward(input, previous) {
        if (input.length !== this.inputSize ||
            previous.length !== this.hiddenSize) {
            throw new SequenceError("Recurrent dimension mismatch.");
        }

        const output = [];

        for (let row = 0; row < this.hiddenSize; row++) {
            let value = this.bias[row];

            for (let column = 0; column < this.inputSize; column++) {
                value += this.wx[row][column] * input[column];
            }

            for (let column = 0; column < this.hiddenSize; column++) {
                value += this.wh[row][column] * previous[column];
            }

            output.push(Math.tanh(value));
        }

        return output;
    }
}

class SequenceToSequenceEngine {
    constructor(vocabularySize, embeddingSize = 8, hiddenSize = 12) {
        if (vocabularySize < 4) {
            throw new SequenceError("Invalid vocabulary size.");
        }

        this.vocabularySize = vocabularySize;
        this.embeddingSize = embeddingSize;
        this.hiddenSize = hiddenSize;

        let seed = 12345;

        const random = () => {
            seed = (1664525 * seed + 1013904223) >>> 0;
            return (seed / 4294967296 - 0.5) * 0.4;
        };

        this.embeddings = Array.from(
            { length: vocabularySize },
            () => Array.from(
                { length: embeddingSize },
                random
            )
        );

        this.encoder = new RecurrentNetwork(
            embeddingSize,
            hiddenSize,
            21
        );

        this.decoder = new RecurrentNetwork(
            embeddingSize,
            hiddenSize,
            22
        );

        this.outputWeights = Array.from(
            { length: vocabularySize },
            () => Array.from(
                { length: hiddenSize },
                random
            )
        );

        this.outputBias = Array(vocabularySize).fill(0);
    }

    validateToken(token) {
        if (!Number.isInteger(token) ||
            token < 0 ||
            token >= this.vocabularySize) {
            throw new SequenceError("Token out of range.");
        }
    }

    encode(source) {
        if (!source.length) {
            throw new SequenceError("Empty source sequence.");
        }

        let hidden = Array(this.hiddenSize).fill(0);

        for (const token of source) {
            this.validateToken(token);

            hidden = this.encoder.forward(
                this.embeddings[token],
                hidden
            );
        }

        return hidden;
    }

    decodeStep(token, hidden) {
        this.validateToken(token);

        const nextHidden = this.decoder.forward(
            this.embeddings[token],
            hidden
        );

        const logits = this.outputWeights.map(
            (weights, index) => {
                let value = this.outputBias[index];

                for (let i = 0; i < this.hiddenSize; i++) {
                    value += weights[i] * nextHidden[i];
                }

                return value;
            }
        );

        return {
            hidden: nextHidden,
            probabilities: softmax(logits)
        };
    }

    teacherForcedPass(source, target) {
        if (!target.length) {
            throw new SequenceError("Empty target sequence.");
        }

        let hidden = this.encode(source);
        let previousToken = 1;

        const probabilities = [];

        for (const expected of target) {
            this.validateToken(expected);

            const result = this.decodeStep(
                previousToken,
                hidden
            );

            hidden = result.hidden;
            probabilities.push(result.probabilities);

            previousToken = expected;
        }

        return probabilities;
    }

    generate(source, maxLength = 20) {
        if (!Number.isInteger(maxLength) || maxLength <= 0) {
            throw new SequenceError("Invalid decoding length.");
        }

        let hidden = this.encode(source);
        let previousToken = 1;

        const output = [];

        for (let step = 0; step < maxLength; step++) {
            const result = this.decodeStep(
                previousToken,
                hidden
            );

            hidden = result.hidden;

            const nextToken = result.probabilities.reduce(
                (best, probability, index, values) =>
                    probability > values[best] ? index : best,
                0
            );

            if (nextToken === 2) break;

            output.push(nextToken);
            previousToken = nextToken;
        }

        return output;
    }
}

class TemporalFeatureExtractor {
    static extract(values) {
        if (!values.length ||
            !values.every(Number.isFinite)) {
            throw new SequenceError("Invalid temporal values.");
        }

        const mean = values.reduce(
            (sum, value) => sum + value,
            0
        ) / values.length;

        const variance = values.reduce(
            (sum, value) => sum + (value - mean) ** 2,
            0
        ) / values.length;

        const first = values[0];
        const last = values[values.length - 1];

        return {
            length: values.length,
            mean,
            variance,
            minimum: Math.min(...values),
            maximum: Math.max(...values),
            firstDifference: last - first,
            trendPerStep: values.length > 1
                ? (last - first) / (values.length - 1)
                : 0
        };
    }
}

class ExponentialForecaster {
    static forecast(history, horizon, alpha = 0.4) {
        if (!history.length ||
            !history.every(Number.isFinite)) {
            throw new SequenceError("Invalid history.");
        }

        if (!Number.isInteger(horizon) || horizon <= 0) {
            throw new SequenceError("Invalid forecast horizon.");
        }

        if (!(alpha > 0 && alpha <= 1)) {
            throw new SequenceError("Alpha must be in (0, 1].");
        }

        let level = history[0];

        for (const observation of history.slice(1)) {
            level = alpha * observation + (1 - alpha) * level;
        }

        return Array(horizon).fill(level);
    }
}

function meanAbsoluteError(actual, predicted) {
    if (!actual.length || actual.length !== predicted.length) {
        throw new SequenceError("Evaluation lengths do not match.");
    }

    return actual.reduce(
        (sum, value, index) =>
            sum + Math.abs(value - predicted[index]),
        0
    ) / actual.length;
}

async function main() {
    console.log("SEQUENCE MODELING");
    console.log("=================");

    const stream = new TemporalStream(1000);

    stream.on("event", event => {
        if (event.id % 10 === 0) {
            console.log(`Accepted event ${event.id}`);
        }
    });

    for (let i = 0; i < 40; i++) {
        stream.ingest(
            new EventRecord(
                i,
                i * 60,
                100 + 2.5 * i + Math.sin(i / 3) * 4
            )
        );
    }

    console.log("\nSliding-window samples");

    const windows = stream.getWindows(5, 2);

    console.log(windows.slice(0, 3));

    console.log("\nTemporal features");

    console.log(
        TemporalFeatureExtractor.extract(
            windows[0].input
        )
    );

    console.log("\nAsynchronous processing");

    let processed = 0;

    await stream.process(async event => {
        await Promise.resolve(event.id);
        processed++;
    });

    console.log("Processed events:", processed);

    console.log("\nSequence-to-sequence inference");

    const vocabulary = new TokenVocabulary();

    vocabulary.fit([
        ["sensor", "detects", "motion"],
        ["system", "records", "events"],
        ["model", "predicts", "sequences"],
        ["motion", "detected"],
        ["events", "recorded"]
    ]);

    const model = new SequenceToSequenceEngine(
        vocabulary.tokens.length
    );

    const source = vocabulary.encode([
        "sensor", "detects", "motion"
    ]);

    const target = vocabulary.encode([
        "motion", "detected"
    ]);

    const teacherForced = model.teacherForcedPass(
        source,
        target
    );

    const generated = model.generate(source, 5);

    console.log("Decoder steps:", teacherForced.length);
    console.log("Generated:", vocabulary.decode(generated));

    console.log("\nNumerical forecasting");

    const history = stream.records
        .slice(0, 30)
        .map(record => record.value);

    const predictions = ExponentialForecaster.forecast(
        history,
        5
    );

    const actual = stream.records
        .slice(30, 35)
        .map(record => record.value);

    console.log("Predictions:", predictions);
    console.log(
        "MAE:",
        meanAbsoluteError(actual, predictions).toFixed(4)
    );

    console.log("\nPersistence");

    await stream.persist("sequence_events.json");

    console.log("Saved sequence_events.json");

    console.log("\nValidation demonstration");

    try {
        stream.ingest(new EventRecord(50, 10, 20));
    } catch (error) {
        console.log("Expected failure:", error.message);
    }

    console.log("\nExecution completed.");
}

main().catch(error => {
    console.error("Sequence processing failed:", error.message);
    process.exitCode = 1;
});
