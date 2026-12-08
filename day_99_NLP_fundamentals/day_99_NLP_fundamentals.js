"use strict";

const crypto = require("node:crypto");
const fs = require("node:fs");

class NLPError extends Error {
    constructor(message) {
        super(message);
        this.name = "NLPError";
    }
}

class TextTokenizer {
    static tokenize(text) {
        if (typeof text !== "string") {
            throw new TypeError("Text must be a string.");
        }

        return text.toLowerCase().match(
            /[a-z]+(?:'[a-z]+)?|\d+(?:\.\d+)?|[^\w\s]/gu
        ) || [];
    }

    static tokenizeBatch(documents) {
        if (!Array.isArray(documents)) {
            throw new TypeError("Documents must be an array.");
        }

        return documents.map(document => this.tokenize(document));
    }
}

class VocabularyIndex {
    constructor(maxSize = 1000, minimumFrequency = 1) {
        if (!Number.isInteger(maxSize) || maxSize < 4) {
            throw new NLPError("Vocabulary capacity must be at least four.");
        }

        if (!Number.isInteger(minimumFrequency) || minimumFrequency < 1) {
            throw new NLPError("Minimum frequency must be positive.");
        }

        this.maxSize = maxSize;
        this.minimumFrequency = minimumFrequency;

        this.tokenToId = new Map([
            ["<PAD>", 0],
            ["<UNK>", 1],
            ["<BOS>", 2],
            ["<EOS>", 3]
        ]);

        this.idToToken = ["<PAD>", "<UNK>", "<BOS>", "<EOS>"];
    }

    build(documents) {
        const frequency = new Map();

        for (const document of documents) {
            for (const token of document) {
                frequency.set(
                    token,
                    (frequency.get(token) || 0) + 1
                );
            }
        }

        const sorted = [...frequency.entries()]
            .filter(([token, count]) =>
                count >= this.minimumFrequency &&
                !this.tokenToId.has(token)
            )
            .sort((a, b) =>
                b[1] - a[1] || a[0].localeCompare(b[0])
            );

        for (const [token] of sorted) {
            if (this.tokenToId.size >= this.maxSize) {
                break;
            }

            const id = this.idToToken.length;
            this.tokenToId.set(token, id);
            this.idToToken.push(token);
        }

        return this;
    }

    encode(tokens) {
        return tokens.map(token =>
            this.tokenToId.get(token) ?? 1
        );
    }

    decode(ids) {
        return ids.map(id => {
            if (!Number.isInteger(id) || id < 0 ||
                id >= this.idToToken.length) {
                throw new NLPError(`Invalid token ID: ${id}`);
            }

            return this.idToToken[id];
        });
    }

    save(filename) {
        const data = Object.fromEntries(this.tokenToId);
        fs.writeFileSync(
            filename,
            JSON.stringify(data, null, 2),
            { encoding: "utf8", mode: 0o600 }
        );
    }

    static load(filename) {
        const data = JSON.parse(
            fs.readFileSync(filename, "utf8")
        );

        const vocabulary = new VocabularyIndex(
            Math.max(4, Object.keys(data).length)
        );

        const entries = Object.entries(data);

        if (new Set(entries.map(([, id]) => id)).size !== entries.length) {
            throw new NLPError("Duplicate token identifiers.");
        }

        entries.sort((a, b) => a[1] - b[1]);

        if (entries.some(([, id], index) =>
            !Number.isInteger(id) || id !== index
        )) {
            throw new NLPError("Token IDs must be contiguous.");
        }

        vocabulary.tokenToId = new Map(entries);
        vocabulary.idToToken = entries.map(([token]) => token);

        return vocabulary;
    }
}

class VectorEncoder {
    constructor(dimensions = 32, seed = "nlp-seed") {
        if (!Number.isInteger(dimensions) || dimensions < 1) {
            throw new NLPError("Invalid embedding dimension.");
        }

        this.dimensions = dimensions;
        this.seed = seed;
        this.cache = new Map();
    }

    encode(token) {
        if (!this.cache.has(token)) {
            const vector = [];

            for (let i = 0; i < this.dimensions; i++) {
                const hash = crypto.createHash("sha256")
                    .update(`${this.seed}:${token}:${i}`)
                    .digest();

                const number = hash.readUInt32BE(0);
                vector.push((number / 4294967295) * 2 - 1);
            }

            const norm = Math.sqrt(
                vector.reduce((sum, value) => sum + value * value, 0)
            );

            this.cache.set(
                token,
                vector.map(value => value / norm)
            );
        }

        return [...this.cache.get(token)];
    }

    static cosine(a, b) {
        if (!Array.isArray(a) || !Array.isArray(b) ||
            a.length === 0 || a.length !== b.length) {
            throw new NLPError("Vectors must have equal nonzero dimensions.");
        }

        let dot = 0;
        let normA = 0;
        let normB = 0;

        for (let i = 0; i < a.length; i++) {
            dot += a[i] * b[i];
            normA += a[i] ** 2;
            normB += b[i] ** 2;
        }

        if (normA === 0 || normB === 0) {
            return 0;
        }

        return dot / Math.sqrt(normA * normB);
    }
}

class BigramModel {
    constructor(vocabulary, smoothing = 0.1) {
        if (smoothing <= 0 || !Number.isFinite(smoothing)) {
            throw new NLPError("Smoothing must be positive.");
        }

        this.vocabulary = vocabulary;
        this.smoothing = smoothing;
        this.counts = new Map();
        this.contextCounts = new Map();
    }

    train(documents) {
        this.counts.clear();
        this.contextCounts.clear();

        for (const document of documents) {
            const normalized = document.map(token =>
                this.vocabulary.tokenToId.has(token) ? token : "<UNK>"
            );

            const sequence = ["<BOS>", ...normalized, "<EOS>"];

            for (let i = 0; i < sequence.length - 1; i++) {
                const previous = sequence[i];
                const current = sequence[i + 1];

                if (!this.counts.has(previous)) {
                    this.counts.set(previous, new Map());
                }

                const next = this.counts.get(previous);

                next.set(current, (next.get(current) || 0) + 1);

                this.contextCounts.set(
                    previous,
                    (this.contextCounts.get(previous) || 0) + 1
                );
            }
        }
    }

    probability(previous, current) {
        if (!this.vocabulary.tokenToId.has(previous)) {
            previous = "<UNK>";
        }

        if (!this.vocabulary.tokenToId.has(current)) {
            current = "<UNK>";
        }

        const count = this.counts.get(previous)?.get(current) || 0;
        const context = this.contextCounts.get(previous) || 0;
        const size = this.vocabulary.tokenToId.size;

        return (count + this.smoothing) /
            (context + this.smoothing * size);
    }

    predict(previous, limit = 5) {
        if (!Number.isInteger(limit) || limit < 1) {
            throw new NLPError("Prediction limit must be positive.");
        }

        return [...this.vocabulary.tokenToId.keys()]
            .filter(token => token !== "<PAD>")
            .map(token => ({
                token,
                probability: this.probability(previous, token)
            }))
            .sort((a, b) =>
                b.probability - a.probability ||
                a.token.localeCompare(b.token)
            )
            .slice(0, limit);
    }

    perplexity(documents) {
        let loss = 0;
        let count = 0;

        for (const document of documents) {
            const sequence = ["<BOS>", ...document, "<EOS>"];

            for (let i = 0; i < sequence.length - 1; i++) {
                const p = this.probability(
                    sequence[i],
                    sequence[i + 1]
                );

                loss -= Math.log(p);
                count++;
            }
        }

        if (count === 0) {
            throw new NLPError("Perplexity requires nonempty data.");
        }

        return Math.exp(loss / count);
    }
}

class NLPApplication {
    constructor() {
        this.tokenizer = TextTokenizer;
        this.vocabulary = new VocabularyIndex(500);
        this.embeddings = new VectorEncoder(32);
        this.model = new BigramModel(this.vocabulary);
        this.trained = false;
    }

    async train(documents) {
        if (!Array.isArray(documents) || documents.length === 0) {
            throw new NLPError("Training documents are required.");
        }

        // Promise-based processing allows integration with asynchronous pipelines.
        const tokenized = await Promise.all(
            documents.map(async document => {
                return this.tokenizer.tokenize(document);
            })
        );

        if (!tokenized.some(document => document.length > 0)) {
            throw new NLPError("No tokens available for training.");
        }

        this.vocabulary.build(tokenized);
        this.model.train(tokenized);
        this.trained = true;

        return {
            documentCount: documents.length,
            vocabularySize: this.vocabulary.tokenToId.size
        };
    }

    analyze(text) {
        if (!this.trained) {
            throw new NLPError("Train the application before analysis.");
        }

        const tokens = this.tokenizer.tokenize(text);

        return {
            tokens,
            ids: this.vocabulary.encode(tokens),
            vectors: Object.fromEntries(
                [...new Set(tokens)].map(token => [
                    token,
                    this.embeddings.encode(token)
                ])
            ),
            predictions: tokens.length
                ? this.model.predict(tokens[tokens.length - 1])
                : [],
            vocabularySize: this.vocabulary.tokenToId.size
        };
    }
}

async function main() {
    const documents = [
        "Natural language processing analyzes language.",
        "Language models predict words.",
        "Tokenization converts text into tokens.",
        "Vocabulary assigns numerical identifiers.",
        "Embeddings represent tokens as vectors.",
        "Statistical models learn token probabilities."
    ];

    const application = new NLPApplication();

    const training = await application.train(documents);

    console.log("TRAINING:", training);
    console.log("ANALYSIS:", application.analyze(
        "Language models predict words."
    ));

    console.log(
        "PERPLEXITY:",
        application.model.perplexity(
            TextTokenizer.tokenizeBatch(documents)
        )
    );

    console.log(
        "VECTOR SIMILARITY:",
        VectorEncoder.cosine(
            application.embeddings.encode("language"),
            application.embeddings.encode("processing")
        )
    );

    application.vocabulary.save("nlp_vocabulary_js.json");

    console.log("Vocabulary exported.");

    if (application.vocabulary.encode(["unknown"])[0] !== 1) {
        throw new NLPError("Unknown-token validation failed.");
    }
}

main().catch(error => {
    console.error("NLP execution failed:", error.message);
    process.exitCode = 1;
});
