#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <regex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

using namespace std;

/*
 * Retrieval-Augmented Generation
 *
 * C++17 standalone implementation:
 * 1. Document validation
 * 2. Text chunking
 * 3. Feature-hashing embeddings
 * 4. Cosine similarity
 * 5. Vector retrieval
 * 6. Extractive answer generation
 */

constexpr size_t DIMENSIONS = 128;
constexpr size_t CHUNK_SIZE = 80;
constexpr size_t OVERLAP = 15;
constexpr size_t TOP_K = 3;
constexpr size_t MAX_DOCUMENTS = 1000;
constexpr size_t MAX_INPUT_LENGTH = 1000000;

using Embedding = array<double, DIMENSIONS>;

struct Document {
    string id;
    string content;
};

struct Chunk {
    string documentId;
    size_t chunkId;
    string text;
    Embedding embedding;
};

struct RetrievalResult {
    const Chunk* chunk;
    double score;
};

string validateText(const string& input, const string& field) {
    if (input.empty()) {
        throw invalid_argument(field + " cannot be empty.");
    }

    if (input.size() > MAX_INPUT_LENGTH) {
        throw invalid_argument(field + " exceeds maximum length.");
    }

    if (input.find('\0') != string::npos) {
        throw invalid_argument(field + " contains null characters.");
    }

    size_t first = input.find_first_not_of(" \t\n\r");

    if (first == string::npos) {
        throw invalid_argument(field + " cannot contain only whitespace.");
    }

    size_t last = input.find_last_not_of(" \t\n\r");

    return input.substr(first, last - first + 1);
}

string lowercase(string text) {
    transform(
        text.begin(),
        text.end(),
        text.begin(),
        [](unsigned char c) {
            return static_cast<char>(tolower(c));
        }
    );

    return text;
}

vector<string> tokenize(const string& text) {
    vector<string> tokens;

    static const regex pattern("[a-zA-Z0-9_]+");

    auto begin = sregex_iterator(
        text.begin(),
        text.end(),
        pattern
    );

    auto end = sregex_iterator();

    for (auto iterator = begin; iterator != end; ++iterator) {
        tokens.push_back(lowercase(iterator->str()));
    }

    return tokens;
}

uint64_t fnv1a(const string& token) {
    uint64_t hash = 14695981039346656037ULL;

    for (unsigned char c : token) {
        hash ^= c;
        hash *= 1099511628211ULL;
    }

    return hash;
}

Embedding normalize(Embedding vector) {
    double magnitude = 0.0;

    for (double value : vector) {
        magnitude += value * value;
    }

    magnitude = sqrt(magnitude);

    if (magnitude > 0.0) {
        for (double& value : vector) {
            value /= magnitude;
        }
    }

    return vector;
}

Embedding embed(const string& text) {
    Embedding vector{};

    for (const string& token : tokenize(text)) {
        uint64_t hash = fnv1a(token);

        size_t index = hash % DIMENSIONS;

        double sign = (hash & (1ULL << 63))
            ? -1.0
            : 1.0;

        vector[index] += sign;
    }

    return normalize(vector);
}

double cosineSimilarity(
    const Embedding& first,
    const Embedding& second
) {
    double similarity = 0.0;

    for (size_t i = 0; i < DIMENSIONS; ++i) {
        similarity += first[i] * second[i];
    }

    return similarity;
}

vector<string> splitWords(const string& text) {
    istringstream stream(text);

    vector<string> words;
    string word;

    while (stream >> word) {
        words.push_back(word);
    }

    return words;
}

vector<Chunk> chunkDocument(const Document& document) {
    vector<string> words = splitWords(document.content);

    vector<Chunk> chunks;

    if (words.empty()) {
        return chunks;
    }

    const size_t step = CHUNK_SIZE - OVERLAP;

    for (size_t start = 0; start < words.size(); start += step) {
        size_t end = min(
            start + CHUNK_SIZE,
            words.size()
        );

        stringstream text;

        for (size_t i = start; i < end; ++i) {
            if (i > start) {
                text << " ";
            }

            text << words[i];
        }

        string content = text.str();

        chunks.push_back({
            document.id,
            chunks.size(),
            content,
            embed(content)
        });
    }

    return chunks;
}

class VectorStore {
private:
    vector<Chunk> chunks;
    unordered_set<string> documentIds;

public:
    void addDocument(const Document& input) {
        if (documentIds.size() >= MAX_DOCUMENTS) {
            throw runtime_error("Maximum document count exceeded.");
        }

        string id = validateText(input.id, "Document ID");

        string content = validateText(
            input.content,
            "Document content"
        );

        if (documentIds.count(id)) {
            throw invalid_argument("Duplicate document ID.");
        }

        Document document{id, content};

        vector<Chunk> newChunks = chunkDocument(document);

        if (chunks.size() + newChunks.size() > 100000) {
            throw runtime_error("Vector store capacity exceeded.");
        }

        chunks.insert(
            chunks.end(),
            newChunks.begin(),
            newChunks.end()
        );

        documentIds.insert(id);
    }

    vector<RetrievalResult> search(
        const string& query,
        size_t topK = TOP_K
    ) const {

        validateText(query, "Query");

        if (topK == 0 || topK > 100) {
            throw invalid_argument("topK must be between 1 and 100.");
        }

        Embedding queryEmbedding = embed(query);

        vector<RetrievalResult> results;

        results.reserve(chunks.size());

        for (const Chunk& chunk : chunks) {
            double score = cosineSimilarity(
                queryEmbedding,
                chunk.embedding
            );

            results.push_back({&chunk, score});
        }

        sort(
            results.begin(),
            results.end(),
            [](const RetrievalResult& a, const RetrievalResult& b) {
                if (a.score != b.score) {
                    return a.score > b.score;
                }

                if (a.chunk->documentId != b.chunk->documentId) {
                    return a.chunk->documentId < b.chunk->documentId;
                }

                return a.chunk->chunkId < b.chunk->chunkId;
            }
        );

        if (results.size() > topK) {
            results.resize(topK);
        }

        return results;
    }
};

string generateAnswer(
    const string& query,
    const vector<RetrievalResult>& results
) {
    unordered_set<string> queryTerms;

    for (const string& token : tokenize(query)) {
        queryTerms.insert(token);
    }

    if (results.empty()) {
        return "No relevant information was found.";
    }

    struct Candidate {
        double score;
        string documentId;
        size_t chunkId;
        string sentence;
    };

    vector<Candidate> candidates;

    for (const auto& result : results) {
        if (result.score <= 0.0) {
            continue;
        }

        string text = result.chunk->text;

        stringstream sentenceStream(text);
        string sentence;

        string bestSentence;
        size_t bestOverlap = 0;

        while (getline(sentenceStream, sentence, '.')) {
            size_t overlap = 0;

            for (const string& token : tokenize(sentence)) {
                if (queryTerms.count(token)) {
                    overlap++;
                }
            }

            if (overlap > bestOverlap) {
                bestOverlap = overlap;
                bestSentence = sentence;
            }
        }

        if (bestOverlap > 0) {
            candidates.push_back({
                result.score,
                result.chunk->documentId,
                result.chunk->chunkId,
                bestSentence
            });
        }
    }

    if (candidates.empty()) {
        return "Insufficient relevant evidence was retrieved.";
    }

    sort(
        candidates.begin(),
        candidates.end(),
        [](const Candidate& a, const Candidate& b) {
            return a.score > b.score;
        }
    );

    stringstream answer;

    for (const auto& candidate : candidates) {
        answer << candidate.sentence
               << " [Source: " << candidate.documentId
               << ", chunk: " << candidate.chunkId
               << ", similarity: "
               << fixed << setprecision(4)
               << candidate.score << "]\n";
    }

    return answer.str();
}

int main(int argc, char* argv[]) {
    try {
        string query;

        if (argc > 1) {
            for (int i = 1; i < argc; ++i) {
                if (!query.empty()) {
                    query += " ";
                }

                query += argv[i];
            }
        } else {
            query =
                "How does vector search retrieve relevant documents?";
        }

        query = validateText(query, "Query");

        vector<Document> documents = {
            {
                "DOC001",
                "Retrieval-Augmented Generation combines "
                "information retrieval with language generation. "
                "It retrieves external knowledge before generating "
                "a response. RAG improves factual grounding."
            },
            {
                "DOC002",
                "Embeddings represent text as numerical vectors. "
                "Cosine similarity measures semantic similarity. "
                "Vector databases store embeddings and support "
                "nearest-neighbor retrieval."
            },
            {
                "DOC003",
                "Chunking divides large documents into smaller "
                "sections. Overlapping chunks preserve context. "
                "Chunk size affects retrieval precision and recall."
            },
            {
                "DOC004",
                "A RAG pipeline embeds a user query and retrieves "
                "relevant document chunks. Retrieved passages "
                "become context for a language model. The model "
                "generates an evidence-grounded response."
            }
        };

        VectorStore store;

        for (const Document& document : documents) {
            store.addDocument(document);
        }

        auto results = store.search(query);

        cout << "\nRETRIEVED CHUNKS\n";
        cout << string(60, '=') << "\n";

        for (const auto& result : results) {
            cout << "\nDocument: "
                 << result.chunk->documentId;

            cout << "\nChunk: "
                 << result.chunk->chunkId;

            cout << "\nSimilarity: "
                 << fixed << setprecision(4)
                 << result.score;

            cout << "\nText: "
                 << result.chunk->text << "\n";
        }

        cout << "\nGENERATED ANSWER\n";
        cout << string(60, '=') << "\n";

        cout << generateAnswer(query, results);

        return 0;

    } catch (const exception& error) {
        cerr << "Error: " << error.what() << "\n";
        return 1;
    }
}
