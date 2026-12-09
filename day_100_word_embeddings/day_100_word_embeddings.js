"use strict";

/*
 * Word Embeddings Engineering Pipeline
 * Implements corpus processing, Word2Vec training examples,
 * GloVe weighted factorization and contextual self-attention.
 *
 * Runtime: Node.js 18+
 */

const { EventEmitter } = require("node:events");
const crypto = require("node:crypto");

class ValidationError extends Error {
    constructor(message) {
        super(message);
        this.name = "ValidationError";
    }
}

class Vocabulary {
    constructor(minCount = 1) {
        if (!Number.isInteger(minCount) || minCount < 1) {
            throw new ValidationError("Invalid minimum frequency.");
        }

        this.minCount = minCount;
        this.frequencies = new Map();
        this.wordToId = new Map();
        this.idToWord = [];
    }

    tokenize(text) {
        if (typeof text !== "string" || !text.trim()) {
            throw new ValidationError("Document must be nonempty text.");
        }

        return text.toLowerCase().match(/[a-z]+(?:'[a-z]+)?/g) || [];
    }

    build(documents) {
        if (!Array.isArray(documents) || documents.length === 0) {
            throw new ValidationError("Corpus cannot be empty.");
        }

        const sentences = documents.map(document => this.tokenize(document));

        for (const sentence of sentences) {
            for (const word of sentence) {
                this.frequencies.set(
                    word,
                    (this.frequencies.get(word) || 0) + 1
                );
            }
        }

        this.idToWord = [...this.frequencies.entries()]
            .filter(([, count]) => count >= this.minCount)
            .map(([word]) => word)
            .sort();

        this.wordToId = new Map(
            this.idToWord.map((word, index) => [word, index])
        );

        return sentences
            .map(sentence =>
                sentence
                    .filter(word => this.wordToId.has(word))
                    .map(word => this.wordToId.get(word))
            )
            .filter(sentence => sentence.length > 0);
    }

    get size() {
        return this.idToWord.length;
    }
}

class CooccurrenceMatrix {
    constructor(windowSize = 2) {
        if (!Number.isInteger(windowSize) || windowSize < 1) {
            throw new ValidationError("Invalid context window.");
        }

        this.windowSize = windowSize;
        this.counts = new Map();
    }

    add(center, context, distance) {
        const key = `${center}:${context}`;
        this.counts.set(
            key,
            (this.counts.get(key) || 0) + 1 / distance
        );
    }

    build(sentences) {
        for (const sentence of sentences) {
            for (let i = 0; i < sentence.length; i++) {
                const start = Math.max(0, i - this.windowSize);
                const end = Math.min(
                    sentence.length,
                    i + this.windowSize + 1
                );

                for (let j = start; j < end; j++) {
                    if (i !== j) {
                        this.add(
                            sentence[i],
                            sentence[j],
                            Math.abs(i - j)
                        );
                    }
                }
            }
        }

        return this.counts;
    }

    entries() {
        return [...this.counts.entries()].map(([key, count]) => {
            const [center, context] = key.split(":").map(Number);
            return { center, context, count };
        });
    }
}

class RandomGenerator {
    constructor(seed = 42) {
        this.seed = seed >>> 0;
    }

    next() {
        this.seed = (1664525 * this.seed + 1013904223) >>> 0;
        return this.seed / 4294967296;
    }

    shuffle(array) {
        for (let i = array.length - 1; i > 0; i--) {
            const j = Math.floor(this.next() * (i + 1));
            [array[i], array[j]] = [array[j], array[i]];
        }
        return array;
    }
}

function dot(a, b) {
    if (a.length !== b.length) {
        throw new ValidationError("Vector dimensions do not match.");
    }

    return a.reduce((sum, value, index) =>
        sum + value * b[index], 0);
}

function cosineSimilarity(a, b) {
    const denominator = Math.sqrt(dot(a, a) * dot(b, b));
    return denominator === 0 ? 0 : dot(a, b) / denominator;
}

class EmbeddingModel extends EventEmitter {
    constructor(vocabularySize, dimension = 16, seed = 42) {
        super();

        if (
            !Number.isInteger(vocabularySize) || vocabularySize < 1 ||
            !Number.isInteger(dimension) || dimension < 2
        ) {
            throw new ValidationError("Invalid embedding configuration.");
        }

        this.dimension = dimension;
        this.size = vocabularySize;
        this.random = new RandomGenerator(seed);

        const initialize = () =>
            Array.from({ length: dimension }, () =>
                (this.random.next() - 0.5) / dimension
            );

        this.wordVectors = Array.from(
            { length: vocabularySize }, initialize
        );

        this.contextVectors = Array.from(
            { length: vocabularySize }, initialize
        );

        this.wordBias = Array(vocabularySize).fill(0);
        this.contextBias = Array(vocabularySize).fill(0);
    }

    trainGlove(entries, epochs = 80, learningRate = 0.025) {
        if (!entries.length || epochs < 1 || learningRate <= 0) {
            throw new ValidationError("Invalid GloVe training parameters.");
        }

        for (let epoch = 0; epoch < epochs; epoch++) {
            this.random.shuffle(entries);

            let totalLoss = 0;

            for (const entry of entries) {
                const { center, context, count } = entry;

                if (
                    !Number.isInteger(center) ||
                    !Number.isInteger(context) ||
                    center < 0 || context < 0 ||
                    center >= this.size || context >= this.size ||
                    !Number.isFinite(count) || count <= 0
                ) {
                    throw new ValidationError("Invalid co-occurrence entry.");
                }

                const word = this.wordVectors[center];
                const contextVector = this.contextVectors[context];

                const prediction =
                    dot(word, contextVector) +
                    this.wordBias[center] +
                    this.contextBias[context];

                const weight = Math.min(
                    1,
                    Math.pow(count / 100, 0.75)
                );

                const error = weight * (prediction - Math.log(count));
                totalLoss += error * error;

                for (let d = 0; d < this.dimension; d++) {
                    const originalWord = word[d];
                    const originalContext = contextVector[d];

                    word[d] -= learningRate * error * originalContext;
                    contextVector[d] -= learningRate * error * originalWord;
                }

                this.wordBias[center] -= learningRate * error;
                this.contextBias[context] -= learningRate * error;
            }

            this.emit("epoch", {
                epoch: epoch + 1,
                loss: totalLoss / entries.length
            });
        }

        return this.wordVectors.map((word, index) =>
            word.map((value, d) =>
                value + this.contextVectors[index][d]
            )
        );
    }

    createWord2VecExamples(sentences, windowSize, method) {
        if (!["cbow", "skipgram"].includes(method)) {
            throw new ValidationError("Unknown Word2Vec architecture.");
        }

        const examples = [];

        for (const sentence of sentences) {
            for (let i = 0; i < sentence.length; i++) {
                const context = sentence.filter(
                    (_, j) => j !== i &&
                        Math.abs(i - j) <= windowSize
                );

                if (context.length === 0) continue;

                if (method === "cbow") {
                    examples.push({
                        context,
                        target: sentence[i]
                    });
                } else {
                    for (const target of context) {
                        examples.push({
                            context: [sentence[i]],
                            target
                        });
                    }
                }
            }
        }

        return examples;
    }
}

class ContextualEncoder {
    constructor(embeddings) {
        if (!Array.isArray(embeddings) || embeddings.length === 0) {
            throw new ValidationError("Embeddings are required.");
        }

        this.embeddings = embeddings;
        this.dimension = embeddings[0].length;

        if (
            this.dimension < 1 ||
            embeddings.some(vector =>
                vector.length !== this.dimension ||
                vector.some(value => !Number.isFinite(value))
            )
        ) {
            throw new ValidationError("Inconsistent embedding dimensions.");
        }
    }

    encode(tokenIds) {
        if (
            !Array.isArray(tokenIds) ||
            tokenIds.length === 0 ||
            tokenIds.some(id =>
                !Number.isInteger(id) ||
                id < 0 ||
                id >= this.embeddings.length
            )
        ) {
            throw new ValidationError("Invalid input sequence.");
        }

        const vectors = tokenIds.map(id => this.embeddings[id]);
        const scale = Math.sqrt(this.dimension);

        return vectors.map((query, position) => {
            const scores = vectors.map(key => dot(query, key) / scale);
            const maximum = Math.max(...scores);

            const weights = scores.map(score =>
                Math.exp(score - maximum)
            );

            const denominator = weights.reduce((a, b) => a + b, 0);

            return query.map((value, d) => {
                const attention = vectors.reduce(
                    (sum, vector, index) =>
                        sum + weights[index] / denominator * vector[d],
                    0
                );

                return value + attention;
            });
        });
    }
}

async function* processCorpus(documents, vocabulary) {
    for (let index = 0; index < documents.length; index++) {
        await new Promise(resolve => setImmediate(resolve));

        yield {
            document: index + 1,
            tokens: vocabulary.tokenize(documents[index])
        };
    }
}

async function main() {
    const documents = [
        "king queen kingdom royal power",
        "king rules the kingdom",
        "queen rules the kingdom",
        "man woman human society",
        "king man powerful leader",
        "queen woman powerful leader",
        "machine learning neural networks",
        "neural networks learn representations",
        "word embeddings capture semantic relationships",
        "language models represent contextual meaning"
    ].map(text => text + " " + text);

    const vocabulary = new Vocabulary(1);
    const sentences = vocabulary.build(documents);

    if (vocabulary.size < 2) {
        throw new Error("Vocabulary is too small.");
    }

    const matrix = new CooccurrenceMatrix(2);
    matrix.build(sentences);

    const model = new EmbeddingModel(vocabulary.size, 12, 42);

    model.on("epoch", event => {
        if (event.epoch % 20 === 0) {
            console.log(
                `Epoch ${event.epoch}: loss=${event.loss.toFixed(6)}`
            );
        }
    });

    const cbowExamples = model.createWord2VecExamples(
        sentences, 2, "cbow"
    );

    const skipGramExamples = model.createWord2VecExamples(
        sentences, 2, "skipgram"
    );

    const embeddings = model.trainGlove(matrix.entries(), 80);

    const contextualEncoder = new ContextualEncoder(embeddings);

    const contextual = contextualEncoder.encode(sentences[0]);

    console.log("\nVOCABULARY");
    console.log(vocabulary.idToWord);

    console.log("\nWORD2VEC TRAINING EXAMPLES");
    console.log({
        cbow: cbowExamples.length,
        skipGram: skipGramExamples.length
    });

    console.log("\nGLOVE CO-OCCURRENCE PAIRS");
    console.log(matrix.counts.size);

    console.log("\nCONTEXTUAL REPRESENTATIONS");
    sentences[0].forEach((id, index) => {
        console.log(vocabulary.idToWord[id], contextual[index].slice(0, 4));
    });

    const king = vocabulary.wordToId.get("king");
    if (king !== undefined) {
        const similar = embeddings
            .map((vector, index) => ({
                word: vocabulary.idToWord[index],
                score: cosineSimilarity(embeddings[king], vector)
            }))
            .filter(item => item.word !== "king")
            .sort((a, b) => b.score - a.score)
            .slice(0, 5);

        console.log("\nWORDS SIMILAR TO KING");
        console.table(similar);
    }

    console.log("\nSTREAMING VALIDATION");

    for await (const item of processCorpus(documents, vocabulary)) {
        if (item.document <= 2) {
            console.log(item);
        }
    }

    console.log("\nPipeline completed.");
}

main().catch(error => {
    console.error("Pipeline failed:", error.message);
    process.exitCode = 1;
});
