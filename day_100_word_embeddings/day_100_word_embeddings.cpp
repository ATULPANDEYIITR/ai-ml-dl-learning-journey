#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

using namespace std;

using Vector = vector<double>;
using Matrix = vector<Vector>;

enum class EmbeddingMethod {
    CBOW,
    SKIP_GRAM,
    GLOVE
};

struct Configuration {
    size_t dimension = 12;
    size_t window = 2;
    size_t epochs = 80;
    double learningRate = 0.025;
    double xMax = 100.0;
    double alpha = 0.75;

    void validate() const {
        if (dimension < 2 || window < 1 || epochs < 1 ||
            learningRate <= 0 || xMax <= 0 ||
            alpha <= 0 || alpha > 1) {
            throw invalid_argument("Invalid embedding configuration.");
        }
    }
};

class Corpus {
private:
    vector<string> documents;
    unordered_map<string, size_t> frequencies;
    unordered_map<string, size_t> wordToId;
    vector<string> idToWord;
    vector<vector<size_t>> sentences;

    static vector<string> tokenize(const string& document) {
        vector<string> tokens;
        string token;

        for (unsigned char character : document) {
            if (isalpha(character)) {
                token += static_cast<char>(tolower(character));
            } else if (!token.empty()) {
                tokens.push_back(token);
                token.clear();
            }
        }

        if (!token.empty()) {
            tokens.push_back(token);
        }

        return tokens;
    }

public:
    explicit Corpus(vector<string> input)
        : documents(move(input)) {
        if (documents.empty()) {
            throw invalid_argument("Corpus cannot be empty.");
        }

        for (const string& document : documents) {
            if (document.empty()) {
                throw invalid_argument("Empty document encountered.");
            }

            for (const string& token : tokenize(document)) {
                ++frequencies[token];
            }
        }

        for (const auto& entry : frequencies) {
            idToWord.push_back(entry.first);
        }

        sort(idToWord.begin(), idToWord.end());

        for (size_t i = 0; i < idToWord.size(); ++i) {
            wordToId[idToWord[i]] = i;
        }

        for (const string& document : documents) {
            vector<size_t> sentence;

            for (const string& token : tokenize(document)) {
                sentence.push_back(wordToId.at(token));
            }

            if (!sentence.empty()) {
                sentences.push_back(move(sentence));
            }
        }
    }

    size_t size() const {
        return idToWord.size();
    }

    const vector<string>& vocabulary() const {
        return idToWord;
    }

    const vector<vector<size_t>>& encoded() const {
        return sentences;
    }

    size_t id(const string& word) const {
        auto iterator = wordToId.find(word);

        if (iterator == wordToId.end()) {
            throw out_of_range("Unknown word: " + word);
        }

        return iterator->second;
    }

    string word(size_t index) const {
        if (index >= idToWord.size()) {
            throw out_of_range("Invalid vocabulary index.");
        }

        return idToWord[index];
    }
};

struct CooccurrenceEntry {
    size_t center;
    size_t context;
    double count;
};

class CooccurrenceBuilder {
public:
    static vector<CooccurrenceEntry> build(
        const Corpus& corpus,
        size_t window
    ) {
        map<pair<size_t, size_t>, double> counts;

        for (const auto& sentence : corpus.encoded()) {
            for (size_t i = 0; i < sentence.size(); ++i) {
                size_t start = i > window ? i - window : 0;
                size_t end = min(sentence.size(), i + window + 1);

                for (size_t j = start; j < end; ++j) {
                    if (i == j) continue;

                    size_t distance = i > j ? i - j : j - i;

                    counts[{sentence[i], sentence[j]}] +=
                        1.0 / static_cast<double>(distance);
                }
            }
        }

        vector<CooccurrenceEntry> result;
        result.reserve(counts.size());

        for (const auto& entry : counts) {
            result.push_back({
                entry.first.first,
                entry.first.second,
                entry.second
            });
        }

        return result;
    }
};

double dot(const Vector& first, const Vector& second) {
    if (first.size() != second.size()) {
        throw invalid_argument("Vector dimensions do not match.");
    }

    return inner_product(
        first.begin(), first.end(), second.begin(), 0.0
    );
}

double cosineSimilarity(const Vector& first, const Vector& second) {
    double denominator = sqrt(dot(first, first) * dot(second, second));
    return denominator == 0 ? 0 : dot(first, second) / denominator;
}

class GloveModel {
private:
    Configuration config;
    Matrix wordVectors;
    Matrix contextVectors;
    Vector wordBias;
    Vector contextBias;
    mt19937 generator;

    double weightingFunction(double count) const {
        return pow(
            min(1.0, count / config.xMax),
            config.alpha
        );
    }

public:
    GloveModel(size_t vocabularySize, Configuration configuration)
        : config(configuration), generator(42) {
        config.validate();

        if (vocabularySize < 2) {
            throw invalid_argument("Vocabulary is too small.");
        }

        uniform_real_distribution<double> distribution(-0.1, 0.1);

        wordVectors.assign(
            vocabularySize, Vector(config.dimension)
        );

        contextVectors.assign(
            vocabularySize, Vector(config.dimension)
        );

        for (auto& vector : wordVectors) {
            for (double& value : vector) {
                value = distribution(generator);
            }
        }

        for (auto& vector : contextVectors) {
            for (double& value : vector) {
                value = distribution(generator);
            }
        }

        wordBias.assign(vocabularySize, 0.0);
        contextBias.assign(vocabularySize, 0.0);
    }

    Matrix train(vector<CooccurrenceEntry> entries) {
        if (entries.empty()) {
            throw invalid_argument("Co-occurrence data is empty.");
        }

        for (size_t epoch = 0; epoch < config.epochs; ++epoch) {
            shuffle(entries.begin(), entries.end(), generator);
            double totalLoss = 0.0;

            for (const auto& entry : entries) {
                size_t i = entry.center;
                size_t j = entry.context;
                double count = entry.count;

                if (i >= wordVectors.size() ||
                    j >= contextVectors.size() ||
                    count <= 0 || !isfinite(count)) {
                    throw invalid_argument("Invalid training entry.");
                }

                double prediction =
                    dot(wordVectors[i], contextVectors[j]) +
                    wordBias[i] + contextBias[j];

                double weight = weightingFunction(count);
                double error = weight * (prediction - log(count));

                totalLoss += error * error;

                // Save the original vector values for simultaneous updates.
                Vector originalWord = wordVectors[i];
                Vector originalContext = contextVectors[j];

                for (size_t d = 0; d < config.dimension; ++d) {
                    wordVectors[i][d] -=
                        config.learningRate * error * originalContext[d];

                    contextVectors[j][d] -=
                        config.learningRate * error * originalWord[d];
                }

                wordBias[i] -= config.learningRate * error;
                contextBias[j] -= config.learningRate * error;
            }

            if ((epoch + 1) % 20 == 0) {
                cout << "GloVe epoch " << epoch + 1
                     << ", mean squared weighted error: "
                     << totalLoss / entries.size() << '\n';
            }
        }

        Matrix combined = wordVectors;

        for (size_t i = 0; i < combined.size(); ++i) {
            for (size_t d = 0; d < config.dimension; ++d) {
                combined[i][d] += contextVectors[i][d];
            }
        }

        return combined;
    }
};

struct TrainingExample {
    vector<size_t> context;
    size_t target;
};

class Word2VecDataset {
public:
    static vector<TrainingExample> generate(
        const Corpus& corpus,
        size_t window,
        EmbeddingMethod method
    ) {
        vector<TrainingExample> examples;

        for (const auto& sentence : corpus.encoded()) {
            for (size_t i = 0; i < sentence.size(); ++i) {
                vector<size_t> context;

                size_t start = i > window ? i - window : 0;
                size_t end = min(sentence.size(), i + window + 1);

                for (size_t j = start; j < end; ++j) {
                    if (i != j) {
                        context.push_back(sentence[j]);
                    }
                }

                if (context.empty()) continue;

                if (method == EmbeddingMethod::CBOW) {
                    examples.push_back({context, sentence[i]});
                } else if (method == EmbeddingMethod::SKIP_GRAM) {
                    for (size_t target : context) {
                        examples.push_back({{sentence[i]}, target});
                    }
                }
            }
        }

        return examples;
    }
};

class ContextualAttention {
public:
    static Matrix encode(
        const Matrix& embeddings,
        const vector<size_t>& tokens
    ) {
        if (tokens.empty()) {
            throw invalid_argument("Token sequence cannot be empty.");
        }

        if (embeddings.empty() || embeddings[0].empty()) {
            throw invalid_argument("Embedding matrix cannot be empty.");
        }

        size_t dimension = embeddings[0].size();

        for (const auto& vector : embeddings) {
            if (vector.size() != dimension) {
                throw invalid_argument("Inconsistent dimensions.");
            }
        }

        Matrix result;

        for (size_t token : tokens) {
            if (token >= embeddings.size()) {
                throw out_of_range("Invalid token index.");
            }
        }

        double scale = sqrt(static_cast<double>(dimension));

        for (size_t i = 0; i < tokens.size(); ++i) {
            const Vector& query = embeddings[tokens[i]];
            Vector scores;

            for (size_t token : tokens) {
                scores.push_back(
                    dot(query, embeddings[token]) / scale
                );
            }

            double maximum = *max_element(
                scores.begin(), scores.end()
            );

            Vector weights;
            double denominator = 0;

            for (double score : scores) {
                double weight = exp(score - maximum);
                weights.push_back(weight);
                denominator += weight;
            }

            Vector output = query;

            for (size_t j = 0; j < tokens.size(); ++j) {
                double weight = weights[j] / denominator;
                const Vector& value = embeddings[tokens[j]];

                for (size_t d = 0; d < dimension; ++d) {
                    output[d] += weight * value[d];
                }
            }

            result.push_back(move(output));
        }

        return result;
    }
};

void displayNearestWords(
    const Corpus& corpus,
    const Matrix& embeddings,
    const string& target,
    size_t limit
) {
    size_t targetId = corpus.id(target);

    vector<pair<string, double>> results;

    for (size_t i = 0; i < embeddings.size(); ++i) {
        if (i == targetId) continue;

        results.emplace_back(
            corpus.word(i),
            cosineSimilarity(
                embeddings[targetId], embeddings[i]
            )
        );
    }

    sort(
        results.begin(), results.end(),
        [](const auto& a, const auto& b) {
            return a.second > b.second;
        }
    );

    cout << "\nNearest words to " << target << ":\n";

    for (size_t i = 0; i < min(limit, results.size()); ++i) {
        cout << setw(15) << left << results[i].first
             << fixed << setprecision(4)
             << results[i].second << '\n';
    }
}

int main() {
    try {
        Configuration config;
        config.dimension = 12;
        config.window = 2;
        config.epochs = 80;

        vector<string> documents = {
            "king queen kingdom royal power",
            "king rules the kingdom",
            "queen rules the kingdom",
            "man woman human society",
            "king man powerful leader",
            "queen woman powerful leader",
            "machine learning neural networks",
            "neural networks learn representations",
            "word embeddings capture semantic relationships",
            "language models represent contextual meaning",
            "machine learning processes language data"
        };

        Corpus corpus(documents);

        cout << "Vocabulary size: " << corpus.size() << '\n';

        auto cooccurrence = CooccurrenceBuilder::build(
            corpus, config.window
        );

        cout << "Co-occurrence pairs: "
             << cooccurrence.size() << '\n';

        auto cbow = Word2VecDataset::generate(
            corpus, config.window, EmbeddingMethod::CBOW
        );

        auto skipGram = Word2VecDataset::generate(
            corpus, config.window, EmbeddingMethod::SKIP_GRAM
        );

        cout << "CBOW examples: " << cbow.size() << '\n';
        cout << "Skip-Gram examples: " << skipGram.size() << '\n';

        GloveModel model(corpus.size(), config);
        Matrix embeddings = model.train(cooccurrence);

        displayNearestWords(corpus, embeddings, "king", 5);

        Matrix contextual = ContextualAttention::encode(
            embeddings, corpus.encoded().front()
        );

        cout << "\nContextual representations:\n";

        const auto& sentence = corpus.encoded().front();

        for (size_t i = 0; i < sentence.size(); ++i) {
            cout << corpus.word(sentence[i]) << ": ";

            for (size_t d = 0; d < 4; ++d) {
                cout << fixed << setprecision(4)
                     << contextual[i][d] << ' ';
            }

            cout << '\n';
        }

        cout << "\nEmbedding pipeline completed successfully.\n";

    } catch (const exception& error) {
        cerr << "Execution failed: " << error.what() << '\n';
        return 1;
    }

    return 0;
}
