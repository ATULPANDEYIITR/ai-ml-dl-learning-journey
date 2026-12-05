#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

using Matrix = std::vector<std::vector<double>>;

class AttentionError : public std::runtime_error {
public:
    explicit AttentionError(const std::string& message)
        : std::runtime_error(message) {}
};

enum class MaskType {
    None,
    Causal,
    Padding
};

struct AttentionResult {
    Matrix scores;
    Matrix weights;
    Matrix representations;
};

void validateMatrix(const Matrix& matrix, const std::string& name) {
    if (matrix.empty() || matrix.front().empty()) {
        throw AttentionError(name + " cannot be empty.");
    }

    const std::size_t width = matrix.front().size();

    for (const auto& row : matrix) {
        if (row.size() != width) {
            throw AttentionError(name + " must be rectangular.");
        }

        for (double value : row) {
            if (!std::isfinite(value)) {
                throw AttentionError(name + " contains non-finite values.");
            }
        }
    }
}

Matrix transpose(const Matrix& matrix) {
    validateMatrix(matrix, "Matrix");

    Matrix result(
        matrix.front().size(),
        std::vector<double>(matrix.size(), 0.0)
    );

    for (std::size_t i = 0; i < matrix.size(); ++i) {
        for (std::size_t j = 0; j < matrix[i].size(); ++j) {
            result[j][i] = matrix[i][j];
        }
    }

    return result;
}

Matrix multiply(const Matrix& a, const Matrix& b) {
    validateMatrix(a, "Matrix A");
    validateMatrix(b, "Matrix B");

    if (a.front().size() != b.size()) {
        throw AttentionError("Matrix dimensions are incompatible.");
    }

    Matrix result(
        a.size(),
        std::vector<double>(b.front().size(), 0.0)
    );

    // Standard matrix multiplication: O(m * n * p).
    for (std::size_t i = 0; i < a.size(); ++i) {
        for (std::size_t k = 0; k < b.size(); ++k) {
            for (std::size_t j = 0; j < b.front().size(); ++j) {
                result[i][j] += a[i][k] * b[k][j];
            }
        }
    }

    return result;
}

std::vector<double> softmax(const std::vector<double>& scores) {
    if (scores.empty()) {
        throw AttentionError("Softmax input cannot be empty.");
    }

    for (double score : scores) {
        if (!std::isfinite(score)) {
            throw AttentionError("Invalid softmax score.");
        }
    }

    const double maximum =
        *std::max_element(scores.begin(), scores.end());

    std::vector<double> probabilities;
    probabilities.reserve(scores.size());

    double denominator = 0.0;

    for (double score : scores) {
        double value = std::exp(score - maximum);
        probabilities.push_back(value);
        denominator += value;
    }

    if (!(denominator > 0.0) || !std::isfinite(denominator)) {
        throw AttentionError("Softmax normalization failed.");
    }

    for (double& probability : probabilities) {
        probability /= denominator;
    }

    return probabilities;
}

class AttentionMask {
public:
    static Matrix create(
        MaskType type,
        std::size_t queryLength,
        std::size_t keyLength,
        const std::vector<bool>& validKeys = {}
    ) {
        if (queryLength == 0 || keyLength == 0) {
            throw AttentionError("Mask dimensions must be positive.");
        }

        Matrix mask(
            queryLength,
            std::vector<double>(keyLength, 0.0)
        );

        for (std::size_t i = 0; i < queryLength; ++i) {
            for (std::size_t j = 0; j < keyLength; ++j) {
                bool allowed = true;

                if (type == MaskType::Causal) {
                    allowed = j <= i;
                }

                if (type == MaskType::Padding) {
                    if (validKeys.size() != keyLength) {
                        throw AttentionError("Invalid padding dimensions.");
                    }
                    allowed = validKeys[j];
                }

                mask[i][j] = allowed ? 1.0 : 0.0;
            }
        }

        return mask;
    }
};

class ScaledDotProductAttention {
public:
    AttentionResult compute(
        const Matrix& query,
        const Matrix& key,
        const Matrix& value,
        const Matrix* mask = nullptr
    ) const {
        validateMatrix(query, "Query");
        validateMatrix(key, "Key");
        validateMatrix(value, "Value");

        if (query.front().size() != key.front().size()) {
            throw AttentionError("Query and key dimensions differ.");
        }

        if (key.size() != value.size()) {
            throw AttentionError("Key and value lengths differ.");
        }

        if (mask != nullptr) {
            validateMatrix(*mask, "Mask");

            if (
                mask->size() != query.size() ||
                mask->front().size() != key.size()
            ) {
                throw AttentionError("Mask dimensions differ.");
            }
        }

        Matrix scores = multiply(query, transpose(key));

        const double scale = std::sqrt(
            static_cast<double>(query.front().size())
        );

        for (auto& row : scores) {
            for (double& score : row) {
                score /= scale;
            }
        }

        Matrix weights(
            query.size(),
            std::vector<double>(key.size(), 0.0)
        );

        for (std::size_t i = 0; i < query.size(); ++i) {
            std::vector<double> permitted;
            std::vector<std::size_t> indices;

            for (std::size_t j = 0; j < key.size(); ++j) {
                bool allowed = mask == nullptr || (*mask)[i][j] != 0.0;

                if (allowed) {
                    permitted.push_back(scores[i][j]);
                    indices.push_back(j);
                }
            }

            if (permitted.empty()) {
                throw AttentionError("Attention row has no valid keys.");
            }

            const auto probabilities = softmax(permitted);

            for (std::size_t j = 0; j < indices.size(); ++j) {
                weights[i][indices[j]] = probabilities[j];
            }
        }

        Matrix representations = multiply(weights, value);

        return {scores, weights, representations};
    }
};

class MergeEligibilityInspiredAttentionMonitor {
public:
    static bool validProbabilities(const Matrix& weights) {
        for (const auto& row : weights) {
            double total = std::accumulate(
                row.begin(), row.end(), 0.0
            );

            if (std::abs(total - 1.0) > 1e-9) {
                return false;
            }

            for (double value : row) {
                if (value < 0.0 || value > 1.0) {
                    return false;
                }
            }
        }

        return true;
    }
};

void printMatrix(const std::string& title, const Matrix& matrix) {
    std::cout << "\n" << title << "\n";

    for (const auto& row : matrix) {
        for (double value : row) {
            std::cout << std::setw(11)
                      << std::fixed
                      << std::setprecision(4)
                      << value;
        }
        std::cout << '\n';
    }
}

class MultiHeadAttention {
private:
    std::size_t modelDimension;
    std::size_t headCount;
    std::size_t headDimension;

    std::vector<Matrix> queryWeights;
    std::vector<Matrix> keyWeights;
    std::vector<Matrix> valueWeights;

    ScaledDotProductAttention attention;

    static Matrix makeProjection(std::size_t dimension, double seed) {
        Matrix result(
            dimension,
            std::vector<double>(dimension)
        );

        for (std::size_t i = 0; i < dimension; ++i) {
            for (std::size_t j = 0; j < dimension; ++j) {
                result[i][j] =
                    0.1 * std::sin(seed + static_cast<double>(i * dimension + j));
            }
        }

        return result;
    }

public:
    MultiHeadAttention(
        std::size_t dimension,
        std::size_t heads
    )
        : modelDimension(dimension),
          headCount(heads),
          headDimension(dimension / heads) {

        if (
            dimension == 0 ||
            heads == 0 ||
            dimension % heads != 0
        ) {
            throw AttentionError("Invalid multi-head configuration.");
        }

        for (std::size_t h = 0; h < heads; ++h) {
            queryWeights.push_back(makeProjection(dimension, 1.0 + h));
            keyWeights.push_back(makeProjection(dimension, 2.0 + h));
            valueWeights.push_back(makeProjection(dimension, 3.0 + h));
        }
    }

    Matrix forward(const Matrix& inputs) const {
        validateMatrix(inputs, "Multi-head input");

        if (inputs.front().size() != modelDimension) {
            throw AttentionError("Input dimension mismatch.");
        }

        std::vector<Matrix> outputs;

        for (std::size_t h = 0; h < headCount; ++h) {
            Matrix q = multiply(inputs, queryWeights[h]);
            Matrix k = multiply(inputs, keyWeights[h]);
            Matrix v = multiply(inputs, valueWeights[h]);

            for (auto* matrix : {&q, &k, &v}) {
                for (auto& row : *matrix) {
                    row.resize(headDimension);
                }
            }

            AttentionResult result = attention.compute(q, k, v);
            outputs.push_back(result.representations);
        }

        Matrix concatenated(
            inputs.size(),
            std::vector<double>(modelDimension, 0.0)
        );

        for (std::size_t i = 0; i < inputs.size(); ++i) {
            std::size_t offset = 0;

            for (const auto& head : outputs) {
                for (double value : head[i]) {
                    concatenated[i][offset++] = value;
                }
            }
        }

        return concatenated;
    }
};

void runTests() {
    ScaledDotProductAttention attention;

    Matrix q = {{1, 0}, {0, 1}};
    Matrix k = {{1, 0}, {0, 1}, {1, 1}};
    Matrix v = {{10, 0}, {0, 10}, {5, 5}};

    AttentionResult result = attention.compute(q, k, v);

    if (!MergeEligibilityInspiredAttentionMonitor::validProbabilities(
            result.weights)) {
        throw AttentionError("Probability validation failed.");
    }

    Matrix causal = AttentionMask::create(
        MaskType::Causal, 3, 3
    );

    Matrix causalQuery = {{1, 0}, {0, 1}, {1, 1}};

    AttentionResult causalResult = attention.compute(
        causalQuery, k, v, &causal
    );

    if (
        causalResult.weights[0][1] != 0.0 ||
        causalResult.weights[0][2] != 0.0
    ) {
        throw AttentionError("Causal mask validation failed.");
    }

    Matrix padding = AttentionMask::create(
        MaskType::Padding,
        2,
        3,
        {true, true, false}
    );

    AttentionResult padded = attention.compute(q, k, v, &padding);

    if (padded.weights[0][2] != 0.0) {
        throw AttentionError("Padding mask validation failed.");
    }

    bool rejected = false;

    try {
        Matrix invalid = {{0, 0}, {0}};
        validateMatrix(invalid, "Invalid");
    } catch (const AttentionError&) {
        rejected = true;
    }

    if (!rejected) {
        throw AttentionError("Invalid matrix was not rejected.");
    }

    MultiHeadAttention multihead(4, 2);

    Matrix input = {
        {1, 0, 0.5, 0.2},
        {0, 1, 0.2, 0.7},
        {0.5, 0.5, 0.3, 0.4}
    };

    Matrix output = multihead.forward(input);

    if (output.size() != input.size()) {
        throw AttentionError("Multi-head output size is incorrect.");
    }

    std::cout << "\nAll C++17 tests passed.\n";
}

int main() {
    try {
        std::cout << "ATTENTION MECHANISM ENGINE\n";
        std::cout << "==========================\n";

        Matrix query = {
            {1.0, 0.0},
            {0.0, 1.0}
        };

        Matrix key = {
            {1.0, 0.0},
            {0.0, 1.0},
            {1.0, 1.0}
        };

        Matrix value = {
            {10.0, 0.0},
            {0.0, 10.0},
            {5.0, 5.0}
        };

        ScaledDotProductAttention engine;

        AttentionResult result = engine.compute(
            query, key, value
        );

        printMatrix("1. Attention scores", result.scores);
        printMatrix("2. Attention weights", result.weights);
        printMatrix(
            "3. Weighted representations",
            result.representations
        );

        Matrix causalMask = AttentionMask::create(
            MaskType::Causal, 3, 3
        );

        Matrix causalQuery = {
            {1, 0},
            {0, 1},
            {1, 1}
        };

        AttentionResult causal = engine.compute(
            causalQuery,
            key,
            value,
            &causalMask
        );

        printMatrix("4. Causal attention weights", causal.weights);

        Matrix paddingMask = AttentionMask::create(
            MaskType::Padding,
            2,
            3,
            {true, true, false}
        );

        AttentionResult padded = engine.compute(
            query,
            key,
            value,
            &paddingMask
        );

        printMatrix("5. Padding attention weights", padded.weights);

        MultiHeadAttention multihead(4, 2);

        Matrix input = {
            {1.0, 0.0, 0.5, 0.2},
            {0.0, 1.0, 0.2, 0.7},
            {0.5, 0.5, 0.3, 0.4}
        };

        Matrix multiOutput = multihead.forward(input);

        printMatrix("6. Multi-head output", multiOutput);

        runTests();

        std::cout << "\nExecution completed successfully.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Execution error: " << error.what() << '\n';
        return 1;
    }
}
