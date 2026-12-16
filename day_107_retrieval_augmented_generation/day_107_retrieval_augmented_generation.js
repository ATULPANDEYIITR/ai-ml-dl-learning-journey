"use strict";

/*
 * Retrieval-Augmented Generation
 * Complete implementation using Node.js built-in modules.
 *
 * Pipeline:
 * Documents -> Chunking -> Embeddings -> Vector Store
 * -> Similarity Search -> Context Selection -> Generation
 *
 * Requirements: Node.js 18+
 */

const crypto = require("node:crypto");

const CONFIG = Object.freeze({
    dimensions: 128,
    chunkSize: 80,
    overlap: 15,
    topK: 3,
    maxDocuments: 1000,
    maxInputLength: 1_000_000
});

function validateText(value, field) {
    if (typeof value !== "string") {
        throw new TypeError(`${field} must be a string.`);
    }

    const normalized = value.trim();

    if (!normalized) {
        throw new Error(`${field} cannot be empty.`);
    }

    if (
        normalized.length > CONFIG.maxInputLength ||
        normalized.includes("\0")
    ) {
        throw new Error(`${field} contains invalid or oversized input.`);
    }

    return normalized;
}

function tokenize(text) {
    return text.toLowerCase().match(/[a-zA-Z0-9_]+/g) || [];
}

function featureIndex(token) {
    const digest = crypto
        .createHash("sha256")
        .update(token, "utf8")
        .digest();

    const index =
        Number(digest.readBigUInt64BE(0) % BigInt(CONFIG.dimensions));

    const sign = digest[8] % 2 === 0 ? 1 : -1;

    return { index, sign };
}

function normalize(vector) {
    const magnitude = Math.sqrt(
        vector.reduce((sum, value) => sum + value * value, 0)
    );

    if (magnitude === 0) {
        return vector;
    }

    return vector.map(value => value / magnitude);
}

function embed(text) {
    const vector = new Array(CONFIG.dimensions).fill(0);

    for (const token of tokenize(text)) {
        const { index, sign } = featureIndex(token);
        vector[index] += sign;
    }

    return normalize(vector);
}

function cosineSimilarity(first, second) {
    if (
        !Array.isArray(first) ||
        !Array.isArray(second) ||
        first.length !== second.length
    ) {
        throw new Error("Embedding dimensions do not match.");
    }

    return first.reduce(
        (sum, value, index) => sum + value * second[index],
        0
    );
}

function chunkDocument(document) {
    const documentId = validateText(
        document.id,
        "Document ID"
    );

    const content = validateText(
        document.content,
        "Document content"
    );

    const words = content.split(/\s+/);

    const chunks = [];
    const step = CONFIG.chunkSize - CONFIG.overlap;

    if (step <= 0) {
        throw new Error("Invalid chunk configuration.");
    }

    for (let start = 0; start < words.length; start += step) {
        const text = words
            .slice(start, start + CONFIG.chunkSize)
            .join(" ");

        if (!text) {
            continue;
        }

        chunks.push({
            documentId,
            chunkId: chunks.length,
            text,
            embedding: embed(text)
        });
    }

    return chunks;
}

class VectorStore {
    constructor() {
        this.chunks = [];
        this.documentIds = new Set();
    }

    addDocument(document) {
        if (!document || typeof document !== "object") {
            throw new TypeError("Document must be an object.");
        }

        const id = validateText(document.id, "Document ID");

        if (this.documentIds.has(id)) {
            throw new Error(`Duplicate document ID: ${id}`);
        }

        if (this.documentIds.size >= CONFIG.maxDocuments) {
            throw new Error("Maximum document count exceeded.");
        }

        if (this.chunks.length >= 100_000) {
            throw new Error("Vector store capacity exceeded.");
        }

        const chunks = chunkDocument({
            id,
            content: document.content
        });

        if (this.chunks.length + chunks.length > 100_000) {
            throw new Error("Vector store capacity exceeded.");
        }

        this.chunks.push(...chunks);
        this.documentIds.add(id);
    }

    search(query, topK = CONFIG.topK) {
        query = validateText(query, "Query");

        if (
            !Number.isInteger(topK) ||
            topK < 1 ||
            topK > 100
        ) {
            throw new RangeError("topK must be between 1 and 100.");
        }

        const queryEmbedding = embed(query);

        const results = this.chunks.map(chunk => ({
            chunk,
            score: cosineSimilarity(
                queryEmbedding,
                chunk.embedding
            )
        }));

        results.sort((a, b) => {
            const difference = b.score - a.score;

            if (difference !== 0) {
                return difference;
            }

            return (
                a.chunk.documentId.localeCompare(b.chunk.documentId) ||
                a.chunk.chunkId - b.chunk.chunkId
            );
        });

        return results.slice(0, topK);
    }
}

function generateAnswer(query, results) {
    const queryTerms = new Set(tokenize(query));

    if (!results.length) {
        return "No relevant information was found.";
    }

    const selected = [];

    for (const result of results) {
        if (result.score <= 0) {
            continue;
        }

        const sentences = result.chunk.text.match(
            /[^.!?]+[.!?]*/g
        ) || [];

        let bestSentence = "";
        let bestOverlap = 0;

        for (const sentence of sentences) {
            const sentenceTerms = new Set(tokenize(sentence));

            let overlap = 0;

            for (const term of queryTerms) {
                if (sentenceTerms.has(term)) {
                    overlap++;
                }
            }

            if (overlap > bestOverlap) {
                bestOverlap = overlap;
                bestSentence = sentence.trim();
            }
        }

        if (bestSentence && bestOverlap > 0) {
            selected.push({
                sentence: bestSentence,
                documentId: result.chunk.documentId,
                chunkId: result.chunk.chunkId,
                score: result.score
            });
        }
    }

    if (!selected.length) {
        return "Insufficient relevant evidence was retrieved.";
    }

    return selected
        .map(item =>
            `${item.sentence} [Source: ${item.documentId}, ` +
            `chunk: ${item.chunkId}, similarity: ${item.score.toFixed(4)}]`
        )
        .join("\n");
}

function main() {
    const documents = [
        {
            id: "DOC001",
            content: `
                Retrieval-Augmented Generation combines information
                retrieval with language generation. It retrieves
                external knowledge before generating a response.
                RAG improves factual grounding and reduces dependence
                on information stored in model parameters.
            `
        },
        {
            id: "DOC002",
            content: `
                Embeddings represent text as numerical vectors.
                Semantic similarity is measured using cosine similarity.
                Vector databases store embeddings and support
                nearest-neighbor retrieval.
            `
        },
        {
            id: "DOC003",
            content: `
                Chunking divides large documents into smaller sections.
                Overlapping chunks preserve context across boundaries.
                Chunk size influences retrieval precision and recall.
            `
        },
        {
            id: "DOC004",
            content: `
                A RAG pipeline embeds a user query and retrieves
                relevant document chunks. Retrieved passages become
                context for a language model. The model generates
                an answer grounded in the retrieved evidence.
            `
        }
    ];

    try {
        const args = process.argv.slice(2);

        const query = validateText(
            args.length ? args.join(" ") :
                "How does vector search retrieve relevant documents?",
            "Query"
        );

        const store = new VectorStore();

        for (const document of documents) {
            store.addDocument(document);
        }

        const results = store.search(query);

        console.log("\nRETRIEVED CHUNKS");
        console.log("=".repeat(60));

        for (const result of results) {
            console.log(`\nDocument: ${result.chunk.documentId}`);
            console.log(`Chunk: ${result.chunk.chunkId}`);
            console.log(`Similarity: ${result.score.toFixed(4)}`);
            console.log(`Text: ${result.chunk.text}`);
        }

        console.log("\nGENERATED ANSWER");
        console.log("=".repeat(60));

        console.log(generateAnswer(query, results));

    } catch (error) {
        console.error(`Error: ${error.message}`);
        process.exitCode = 1;
    }
}

if (require.main === module) {
    main();
}

module.exports = {
    embed,
    chunkDocument,
    cosineSimilarity,
    VectorStore,
    generateAnswer
};
