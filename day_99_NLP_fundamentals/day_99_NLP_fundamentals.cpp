#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace std;

class Tokenizer {
public:
    static vector<string> tokenize(const string& text) {
        vector<string> tokens;
        string current;

        for (unsigned char character : text) {
            if (isalnum(character) || character == '\'') {
                current += static_cast<char>(tolower(character));
            } else {
                if (!current.empty()) {
                    tokens.push_back(current);
                    current.clear();
                }

                if (!isspace(character)) {
                    tokens.emplace_back(1, static_cast<char>(character));
                }
            }
        }

        if (!current.empty()) {
            tokens.push_back(current);
        }

        return tokens;
    }
};

class Vocabulary {
private:
    unordered_map<string, int> tokenToId;
    vector<string> idToToken;
    size_t maximumSize;

public:
    explicit Vocabulary(size_t maximum = 1000)
        : maximumSize(maximum) {
        if (maximum < 4) {
            throw invalid_argument("Vocabulary must contain four special tokens.");
        }

        addSpecial("<PAD>");
        addSpecial("<UNK>");
        addSpecial("<BOS>");
        addSpecial("<EOS>");
    }

    void addSpecial(const string& token) {
        tokenToId[token] = static_cast<int>(idToToken.size());
        idToToken.push_back(token);
    }

    void build(const vector<vector<string>>& documents) {
        unordered_map<string, int> frequencies;

        for (const auto& document : documents) {
            for (const auto& token : document) {
                frequencies[token]++;
            }
        }

        vector<pair<string, int>> ordered(
            frequencies.begin(), frequencies.end()
        );

        sort(
            ordered.begin(),
            ordered.end(),
            [](const auto& a, const auto& b) {
                if (a.second != b.second) {
                    return a.second > b.second;
                }
                return a.first < b.first;
            }
        );

        for (const auto& [token, count] : ordered) {
            if (tokenToId.count(token)) {
                continue;
            }

            if (idToToken.size() >= maximumSize) {
                break;
            }

            tokenToId[token] = static_cast<int>(idToToken.size());
            idToToken.push_back(token);
        }
    }

    int encode(const string& token) const {
        auto it = tokenToId.find(token);

        return it == tokenToId.end() ? 1 : it->second;
    }

    string decode(int id) const {
        if (id < 0 || static_cast<size_t>(id) >= idToToken.size()) {
            throw out_of_range("Invalid token ID.");
        }

        return idToToken[id];
    }

    size_t size() const {
        return idToToken.size();
    }

    const vector<string>& tokens() const {
        return idToToken;
    }
};

class EmbeddingEngine {
private:
    size_t dimensions;
    uint32_t seed;
    unordered_map<string, vector<double>> cache;

public:
    EmbeddingEngine(size_t dimension = 32, uint32_t randomSeed = 42)
        : dimensions(dimension), seed(randomSeed) {
        if (dimensions == 0) {
            throw invalid_argument("Embedding dimension must be positive.");
        }
    }

    const vector<double>& encode(const string& token) {
        auto existing = cache.find(token);

        if (existing != cache.end()) {
            return existing->second;
        }

        vector<double> vector(dimensions);
        mt19937 generator(seed ^ static_cast<uint32_t>(
            hash<string>{}(token)
        ));

        uniform_real_distribution<double> distribution(-1.0, 1.0);

        double norm = 0.0;

        for (double& value : vector) {
            value = distribution(generator);
            norm += value * value;
        }

        norm = sqrt(norm);

        if (norm > 0.0) {
            for (double& value : vector) {
                value /= norm;
            }
        }

        return cache.emplace(token, move(vector)).first->second;
    }

    static double cosine(
        const vector<double>& a,
        const vector<double>& b
    ) {
        if (a.empty() || a.size() != b.size()) {
            throw invalid_argument("Incompatible embedding dimensions.");
        }

        double dot = inner_product(
            a.begin(), a.end(), b.begin(), 0.0
        );

        double normA = sqrt(inner_product(
            a.begin(), a.end(), a.begin(), 0.0
        ));

        double normB = sqrt(inner_product(
            b.begin(), b.end(), b.begin(), 0.0
        ));

        if (normA == 0.0 || normB == 0.0) {
            return 0.0;
        }

        return dot / (normA * normB);
    }
};

class LanguageModel {
private:
    const Vocabulary& vocabulary;
    double alpha;

    map<string, map<string, size_t>> bigrams;
    map<string, size_t> contexts;

public:
    LanguageModel(const Vocabulary& vocab, double smoothing = 0.1)
        : vocabulary(vocab), alpha(smoothing) {
        if (alpha <= 0.0) {
            throw invalid_argument("Smoothing must be positive.");
        }
    }

    void train(const vector<vector<string>>& documents) {
        bigrams.clear();
        contexts.clear();

        for (const auto& document : documents) {
            vector<string> sequence = {"<BOS>"};

            for (const auto& token : document) {
                sequence.push_back(
                    vocabulary.encode(token) == 1
                        ? "<UNK>"
                        : token
                );
            }

            sequence.push_back("<EOS>");

            for (size_t i = 0; i + 1 < sequence.size(); i++) {
                bigrams[sequence[i]][sequence[i + 1]]++;
                contexts[sequence[i]]++;
            }
        }
    }

    double probability(
        const string& previous,
        const string& current
    ) const {
        string context = previous;
        string token = current;

        if (vocabulary.encode(context) == 1 &&
            context != "<UNK>") {
            context = "<UNK>";
        }

        if (vocabulary.encode(token) == 1 &&
            token != "<UNK>") {
            token = "<UNK>";
        }

        size_t count = 0;
        size_t total = 0;

        auto contextIt = bigrams.find(context);

        if (contextIt != bigrams.end()) {
            auto tokenIt = contextIt->second.find(token);

            if (tokenIt != contextIt->second.end()) {
                count = tokenIt->second;
            }
        }

        auto totalIt = contexts.find(context);

        if (totalIt != contexts.end()) {
            total = totalIt->second;
        }

        return (count + alpha) /
            (total + alpha * vocabulary.size());
    }

    double sentenceProbability(
        const vector<string>& tokens
    ) const {
        vector<string> sequence = {"<BOS>"};

        sequence.insert(
            sequence.end(), tokens.begin(), tokens.end()
        );

        sequence.push_back("<EOS>");

        double logProbability = 0.0;

        for (size_t i = 0; i + 1 < sequence.size(); i++) {
            logProbability += log(
                probability(sequence[i], sequence[i + 1])
            );
        }

        return exp(logProbability);
    }

    double perplexity(
        const vector<vector<string>>& documents
    ) const {
        double loss = 0.0;
        size_t count = 0;

        for (const auto& document : documents) {
            vector<string> sequence = {"<BOS>"};

            sequence.insert(
                sequence.end(), document.begin(), document.end()
            );

            sequence.push_back("<EOS>");

            for (size_t i = 0; i + 1 < sequence.size(); i++) {
                loss -= log(
                    probability(sequence[i], sequence[i + 1])
                );

                count++;
            }
        }

        if (count == 0) {
            throw runtime_error("Cannot calculate empty-data perplexity.");
        }

        return exp(loss / count);
    }

    vector<pair<string, double>> predict(
        const string& previous,
        size_t limit = 5
    ) const {
        if (limit == 0) {
            throw invalid_argument("Prediction limit must be positive.");
        }

        vector<pair<string, double>> results;

        for (const auto& token : vocabulary.tokens()) {
            if (token == "<PAD>") {
                continue;
            }

            results.emplace_back(
                token,
                probability(previous, token)
            );
        }

        sort(
            results.begin(),
            results.end(),
            [](const auto& a, const auto& b) {
                if (a.second != b.second) {
                    return a.second > b.second;
                }
                return a.first < b.first;
            }
        );

        if (results.size() > limit) {
            results.resize(limit);
        }

        return results;
    }
};

class NLPSystem {
private:
    Vocabulary vocabulary;
    EmbeddingEngine embeddings;
    unique_ptr<LanguageModel> model;

public:
    NLPSystem()
        : vocabulary(500), embeddings(32, 42) {}

    void train(const vector<string>& documents) {
        if (documents.empty()) {
            throw invalid_argument("Training corpus is empty.");
        }

        vector<vector<string>> tokenized;

        for (const auto& document : documents) {
            tokenized.push_back(Tokenizer::tokenize(document));
        }

        bool hasTokens = any_of(
            tokenized.begin(),
            tokenized.end(),
            [](const auto& tokens) {
                return !tokens.empty();
            }
        );

        if (!hasTokens) {
            throw invalid_argument("Corpus contains no tokens.");
        }

        vocabulary.build(tokenized);

        model = make_unique<LanguageModel>(vocabulary);
        model->train(tokenized);
    }

    void analyze(const string& text) {
        if (!model) {
            throw runtime_error("Model has not been trained.");
        }

        vector<string> tokens = Tokenizer::tokenize(text);

        cout << "\nTOKENS\n";

        for (const auto& token : tokens) {
            cout << token << " ";
        }

        cout << "\n\nTOKEN IDS\n";

        for (const auto& token : tokens) {
            cout << vocabulary.encode(token) << " ";
        }

        cout << "\n\nEMBEDDING DIMENSIONS\n";

        if (!tokens.empty()) {
            const auto& vector = embeddings.encode(tokens.front());

            cout << tokens.front() << ": "
                 << vector.size() << "\n";
        }

        cout << "\nSENTENCE PROBABILITY\n"
             << model->sentenceProbability(tokens) << "\n";

        cout << "\nNEXT TOKEN PREDICTIONS\n";

        if (!tokens.empty()) {
            auto predictions = model->predict(tokens.back());

            for (const auto& [token, probability] : predictions) {
                cout << token << ": "
                     << fixed << setprecision(5)
                     << probability << "\n";
            }
        }
    }

    void evaluate(const vector<string>& documents) {
        vector<vector<string>> tokenized;

        for (const auto& document : documents) {
            tokenized.push_back(Tokenizer::tokenize(document));
        }

        cout << "\nPERPLEXITY\n"
             << model->perplexity(tokenized) << "\n";
    }
};

int main() {
    try {
        vector<string> documents = {
            "Natural language processing studies language.",
            "Language models predict the next word.",
            "Tokenization converts text into tokens.",
            "Vocabulary maps tokens to numerical identifiers.",
            "Embeddings represent tokens as numerical vectors.",
            "Statistical models learn word probabilities."
        };

        NLPSystem system;
        system.train(documents);

        system.analyze(
            "Language models predict natural language."
        );

        system.evaluate(documents);

        cout << "\nExecution completed successfully.\n";

    } catch (const exception& error) {
        cerr << "NLP error: " << error.what() << "\n";
        return 1;
    }

    return 0;
}
