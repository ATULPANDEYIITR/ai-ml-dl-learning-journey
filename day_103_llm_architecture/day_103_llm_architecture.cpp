#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

/*
 * LLM Architecture Simulator
 * C++17 implementation of a miniature decoder-only Transformer.
 *
 * Components:
 * Tokenization, embeddings, causal attention,
 * residual connections, layer normalization,
 * MLP feed-forward network and output logits.
 */

constexpr int VOCAB_SIZE = 8;
constexpr int D_MODEL = 4;
constexpr int MAX_SEQUENCE_LENGTH = 32;
constexpr double EPSILON = 1e-5;

using Vector = std::array<double, D_MODEL>;
using Sequence = std::vector<Vector>;

const std::array<std::string, VOCAB_SIZE> VOCAB = {
    "the", "model", "learns", "language",
    "data", "ai", "transformer", "token"
};

const std::unordered_map<std::string, int> TOKEN_MAP = {
    {"the", 0},
    {"model", 1},
    {"learns", 2},
    {"language", 3},
    {"data", 4},
    {"ai", 5},
    {"transformer", 6},
    {"token", 7}
};

std::vector<int> tokenize(const std::string& text) {
    if (text.empty()) {
        throw std::invalid_argument("Input cannot be empty.");
    }

    std::istringstream stream(text);
    std::vector<int> tokens;
    std::string word;

    while (stream >> word) {
        std::transform(
            word.begin(), word.end(), word.begin(),
            [](unsigned char c) {
                return static_cast<char>(std::tolower(c));
            }
        );

        auto it = TOKEN_MAP.find(word);

        if (it == TOKEN_MAP.end()) {
            throw std::invalid_argument("Unknown token: " + word);
        }

        tokens.push_back(it->second);

        if (tokens.size() > MAX_SEQUENCE_LENGTH) {
            throw std::invalid_argument(
                "Maximum sequence length exceeded."
            );
        }
    }

    if (tokens.empty()) {
        throw std::invalid_argument("Input cannot be empty.");
    }

    return tokens;
}

Vector embedding(int tokenId, int position) {
    if (tokenId < 0 || tokenId >= VOCAB_SIZE ||
        position < 0 || position >= MAX_SEQUENCE_LENGTH) {
        throw std::out_of_range("Invalid embedding index.");
    }

    Vector result{};

    for (int d = 0; d < D_MODEL; ++d) {
        const double tokenValue =
            (((tokenId + 1) * (d + 2)) % 7 - 3) * 0.1;

        const double positionValue =
            (((position + 2) * (d + 1)) % 5 - 2) * 0.05;

        result[d] = tokenValue + positionValue;
    }

    return result;
}

double dot(const Vector& a, const Vector& b) {
    double result = 0.0;

    for (int i = 0; i < D_MODEL; ++i) {
        result += a[i] * b[i];
    }

    return result;
}

std::vector<double> softmax(
    const std::vector<double>& values
) {
    if (values.empty()) {
        throw std::invalid_argument("Softmax input cannot be empty.");
    }

    const double maximum =
        *std::max_element(values.begin(), values.end());

    std::vector<double> result;
    double total = 0.0;

    for (double value : values) {
        const double exponential = std::exp(value - maximum);
        result.push_back(exponential);
        total += exponential;
    }

    if (!std::isfinite(total) || total <= 0.0) {
        throw std::runtime_error("Invalid softmax normalization.");
    }

    for (double& value : result) {
        value /= total;
    }

    return result;
}

Vector layerNorm(const Vector& input) {
    double mean = 0.0;

    for (double value : input) {
        mean += value;
    }

    mean /= D_MODEL;

    double variance = 0.0;

    for (double value : input) {
        variance += (value - mean) * (value - mean);
    }

    variance /= D_MODEL;

    const double scale = std::sqrt(variance + EPSILON);

    Vector result{};

    for (int i = 0; i < D_MODEL; ++i) {
        result[i] = (input[i] - mean) / scale;
    }

    return result;
}

Sequence causalAttention(const Sequence& vectors) {
    Sequence output;

    for (std::size_t i = 0; i < vectors.size(); ++i) {
        std::vector<double> scores;

        for (std::size_t j = 0; j <= i; ++j) {
            scores.push_back(
                dot(vectors[i], vectors[j]) /
                std::sqrt(static_cast<double>(D_MODEL))
            );
        }

        const auto weights = softmax(scores);

        Vector context{};

        for (std::size_t j = 0; j <= i; ++j) {
            for (int d = 0; d < D_MODEL; ++d) {
                context[d] += weights[j] * vectors[j][d];
            }
        }

        output.push_back(context);
    }

    return output;
}

Vector mlp(const Vector& input) {
    Vector hidden{};
    Vector output{};

    // First linear layer with ReLU activation.
    for (int h = 0; h < D_MODEL; ++h) {
        for (int d = 0; d < D_MODEL; ++d) {
            const double weight =
                (((d + 1) * (h + 2)) % 5 - 2) * 0.1;

            hidden[h] += input[d] * weight;
        }

        hidden[h] = std::max(0.0, hidden[h]);
    }

    // Second linear layer.
    for (int d = 0; d < D_MODEL; ++d) {
        for (int h = 0; h < D_MODEL; ++h) {
            const double weight =
                (((h + 2) * (d + 1)) % 5 - 2) * 0.1;

            output[d] += hidden[h] * weight;
        }
    }

    return output;
}

Sequence transformerBlock(const Sequence& vectors) {
    const Sequence attention = causalAttention(vectors);

    Sequence normalized;

    for (std::size_t i = 0; i < vectors.size(); ++i) {
        Vector residual{};

        for (int d = 0; d < D_MODEL; ++d) {
            residual[d] = vectors[i][d] + attention[i][d];
        }

        normalized.push_back(layerNorm(residual));
    }

    Sequence output;

    for (const Vector& vector : normalized) {
        const Vector feedForward = mlp(vector);
        Vector residual{};

        for (int d = 0; d < D_MODEL; ++d) {
            residual[d] = vector[d] + feedForward[d];
        }

        output.push_back(layerNorm(residual));
    }

    return output;
}

Vector calculateLogits(const Vector& vector) {
    Vector logits{};

    for (int token = 0; token < VOCAB_SIZE; ++token) {
        const Vector tokenVector = embedding(token, 0);
        logits[token] = dot(vector, tokenVector);
    }

    return logits;
}

void runTransformer(const std::string& text) {
    const std::vector<int> tokenIds = tokenize(text);

    Sequence vectors;

    for (std::size_t position = 0;
         position < tokenIds.size(); ++position) {
        vectors.push_back(
            embedding(tokenIds[position],
                      static_cast<int>(position))
        );
    }

    const Sequence encoded = transformerBlock(vectors);

    const Vector logits = calculateLogits(encoded.back());

    const int predictedId = static_cast<int>(
        std::max_element(logits.begin(), logits.end())
        - logits.begin()
    );

    std::cout << "LLM ARCHITECTURE SIMULATOR\n";
    std::cout << "----------------------------------------\n";
    std::cout << "Input: " << text << '\n';

    std::cout << "Token IDs: ";

    for (int id : tokenIds) {
        std::cout << id << ' ';
    }

    std::cout << "\nEmbedding dimension: " << D_MODEL;
    std::cout << "\nTransformer blocks: 1";
    std::cout << "\nAttention heads: 1";
    std::cout << "\nMLP hidden dimension: " << D_MODEL;
    std::cout << "\nCausal attention: Enabled";
    std::cout << "\nResidual connections: Enabled";
    std::cout << "\nLayer normalization: Enabled";

    std::cout << "\nOutput logits: ";

    std::cout << std::fixed << std::setprecision(6);

    for (double value : logits) {
        std::cout << value << ' ';
    }

    std::cout << "\nPredicted next token: "
              << VOCAB[predictedId] << '\n';
}

int main(int argc, char* argv[]) {
    try {
        std::string input;

        for (int i = 1; i < argc; ++i) {
            if (!input.empty()) {
                input += ' ';
            }

            input += argv[i];
        }

        if (input.empty()) {
            input = "the model learns language";
        }

        runTransformer(input);

        return EXIT_SUCCESS;

    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
