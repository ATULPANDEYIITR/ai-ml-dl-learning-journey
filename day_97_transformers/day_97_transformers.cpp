#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include <functional>

using Vector = std::vector<double>;
using Matrix = std::vector<Vector>;

class TransformerException : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

class DimensionException : public TransformerException {
public:
    using TransformerException::TransformerException;
};

class ValidationException : public TransformerException {
public:
    using TransformerException::TransformerException;
};

struct ModelConfig {
    std::size_t d_model = 8;
    std::size_t heads = 2;
    std::size_t max_sequence_length = 128;
    std::size_t seed = 42;

    void validate() const {
        if (d_model == 0 || heads == 0) {
            throw ValidationException("Dimensions must be positive");
        }

        if (d_model % heads != 0) {
            throw ValidationException(
                "Model dimension must be divisible by head count"
            );
        }

        if (max_sequence_length == 0) {
            throw ValidationException("Sequence limit must be positive");
        }
    }

    std::size_t head_dimension() const {
        return d_model / heads;
    }
};

class TensorOperations {
public:
    static std::pair<std::size_t, std::size_t>
    validate(const Matrix& matrix, const std::string& name) {
        if (matrix.empty() || matrix.front().empty()) {
            throw ValidationException(name + " cannot be empty");
        }

        const std::size_t columns = matrix.front().size();

        for (const auto& row : matrix) {
            if (row.size() != columns) {
                throw DimensionException(name + " is not rectangular");
            }

            for (double value : row) {
                if (!std::isfinite(value)) {
                    throw ValidationException(
                        name + " contains non-finite values"
                    );
                }
            }
        }

        return {matrix.size(), columns};
    }

    static Matrix zeros(std::size_t rows, std::size_t columns) {
        return Matrix(rows, Vector(columns, 0.0));
    }

    static Matrix transpose(const Matrix& matrix) {
        validate(matrix, "matrix");

        Matrix result(
            matrix.front().size(),
            Vector(matrix.size())
        );

        for (std::size_t i = 0; i < matrix.size(); ++i) {
            for (std::size_t j = 0; j < matrix[i].size(); ++j) {
                result[j][i] = matrix[i][j];
            }
        }

        return result;
    }

    static Matrix multiply(const Matrix& a, const Matrix& b) {
        auto [rows_a, cols_a] = validate(a, "left matrix");
        auto [rows_b, cols_b] = validate(b, "right matrix");

        if (cols_a != rows_b) {
            throw DimensionException(
                "Matrix multiplication dimensions mismatch"
            );
        }

        Matrix result = zeros(rows_a, cols_b);

        // i-k-j ordering reuses each left-hand value.
        for (std::size_t i = 0; i < rows_a; ++i) {
            for (std::size_t k = 0; k < cols_a; ++k) {
                for (std::size_t j = 0; j < cols_b; ++j) {
                    result[i][j] += a[i][k] * b[k][j];
                }
            }
        }

        return result;
    }

    static Matrix add(const Matrix& a, const Matrix& b) {
        auto da = validate(a, "first matrix");
        auto db = validate(b, "second matrix");

        if (da != db) {
            throw DimensionException("Matrix shapes differ");
        }

        Matrix result = a;

        for (std::size_t i = 0; i < a.size(); ++i) {
            for (std::size_t j = 0; j < a[i].size(); ++j) {
                result[i][j] += b[i][j];
            }
        }

        return result;
    }

    static Vector softmax(const Vector& values) {
        if (values.empty()) {
            throw ValidationException("Softmax input cannot be empty");
        }

        const double maximum =
            *std::max_element(values.begin(), values.end());

        if (!std::isfinite(maximum)) {
            throw ValidationException("Invalid softmax input");
        }

        Vector result(values.size());
        double total = 0.0;

        for (std::size_t i = 0; i < values.size(); ++i) {
            result[i] = std::exp(values[i] - maximum);
            total += result[i];
        }

        if (!(total > 0.0) || !std::isfinite(total)) {
            throw ValidationException("Invalid softmax normalization");
        }

        for (double& value : result) {
            value /= total;
        }

        return result;
    }

    static Matrix layer_norm(
        const Matrix& matrix,
        double epsilon = 1e-6
    ) {
        validate(matrix, "normalization input");

        if (!(epsilon > 0.0)) {
            throw ValidationException("Invalid normalization epsilon");
        }

        Matrix result = matrix;

        for (std::size_t i = 0; i < matrix.size(); ++i) {
            const auto& row = matrix[i];

            const double mean =
                std::accumulate(row.begin(), row.end(), 0.0)
                / row.size();

            double variance = 0.0;

            for (double value : row) {
                variance += (value - mean) * (value - mean);
            }

            variance /= row.size();

            for (std::size_t j = 0; j < row.size(); ++j) {
                result[i][j] =
                    (row[j] - mean) / std::sqrt(variance + epsilon);
            }
        }

        return result;
    }
};

class LinearProjection {
private:
    Matrix weights_;
    Vector bias_;
    std::size_t input_dimension_;
    std::size_t output_dimension_;

public:
    LinearProjection(
        std::size_t input_dimension,
        std::size_t output_dimension,
        std::mt19937& generator
    )
        : input_dimension_(input_dimension),
          output_dimension_(output_dimension),
          bias_(output_dimension, 0.0) {

        if (input_dimension == 0 || output_dimension == 0) {
            throw ValidationException("Invalid projection dimensions");
        }

        const double scale = std::sqrt(
            2.0 / (input_dimension + output_dimension)
        );

        std::normal_distribution<double> distribution(0.0, scale);

        weights_ = TensorOperations::zeros(
            input_dimension, output_dimension
        );

        for (auto& row : weights_) {
            for (double& value : row) {
                value = distribution(generator);
            }
        }
    }

    Matrix forward(const Matrix& inputs) const {
        auto dimensions = TensorOperations::validate(
            inputs, "projection input"
        );

        if (dimensions.second != input_dimension_) {
            throw DimensionException("Projection input mismatch");
        }

        Matrix output = TensorOperations::multiply(inputs, weights_);

        for (auto& row : output) {
            for (std::size_t j = 0; j < output_dimension_; ++j) {
                row[j] += bias_[j];
            }
        }

        return output;
    }
};

struct AttentionResult {
    Matrix output;
    Matrix weights;
};

class AttentionEngine {
public:
    static AttentionResult scaled_dot_product(
        const Matrix& query,
        const Matrix& key,
        const Matrix& value,
        const Matrix* mask = nullptr
    ) {
        auto q = TensorOperations::validate(query, "query");
        auto k = TensorOperations::validate(key, "key");
        auto v = TensorOperations::validate(value, "value");

        if (q.second != k.second || k.first != v.first) {
            throw DimensionException("Attention dimensions mismatch");
        }

        Matrix scores = TensorOperations::multiply(
            query, TensorOperations::transpose(key)
        );

        const double scale = std::sqrt(
            static_cast<double>(q.second)
        );

        for (auto& row : scores) {
            for (double& score : row) {
                score /= scale;
            }
        }

        if (mask != nullptr) {
            auto m = TensorOperations::validate(*mask, "mask");

            if (m.first != q.first || m.second != k.first) {
                throw DimensionException("Attention mask mismatch");
            }

            for (std::size_t i = 0; i < q.first; ++i) {
                for (std::size_t j = 0; j < k.first; ++j) {
                    if ((*mask)[i][j] == 0.0) {
                        scores[i][j] =
                            -std::numeric_limits<double>::infinity();
                    } else if ((*mask)[i][j] != 1.0) {
                        throw ValidationException(
                            "Mask must contain zero or one"
                        );
                    }
                }
            }
        }

        Matrix weights = scores;

        for (std::size_t i = 0; i < scores.size(); ++i) {
            const bool fully_masked = std::all_of(
                scores[i].begin(),
                scores[i].end(),
                [](double value) {
                    return value == -std::numeric_limits<double>::infinity();
                }
            );

            if (fully_masked) {
                throw ValidationException("Fully masked attention row");
            }

            weights[i] = TensorOperations::softmax(scores[i]);
        }

        return {
            TensorOperations::multiply(weights, value),
            weights
        };
    }
};

class PositionalEncoding {
private:
    Matrix encoding_;

public:
    PositionalEncoding(
        std::size_t max_length,
        std::size_t dimensions
    ) {
        if (max_length == 0 || dimensions == 0) {
            throw ValidationException("Invalid positional dimensions");
        }

        encoding_ = TensorOperations::zeros(
            max_length, dimensions
        );

        for (std::size_t position = 0; position < max_length; ++position) {
            for (std::size_t dimension = 0;
                 dimension < dimensions;
                 ++dimension) {

                const double exponent =
                    2.0 * (dimension / 2) / dimensions;

                const double angle =
                    position / std::pow(10000.0, exponent);

                encoding_[position][dimension] =
                    dimension % 2 == 0
                    ? std::sin(angle)
                    : std::cos(angle);
            }
        }
    }

    Matrix apply(const Matrix& embeddings) const {
        auto dimensions = TensorOperations::validate(
            embeddings, "embeddings"
        );

        if (dimensions.first > encoding_.size() ||
            dimensions.second != encoding_.front().size()) {
            throw DimensionException(
                "Positional encoding dimensions mismatch"
            );
        }

        Matrix positions(
            encoding_.begin(),
            encoding_.begin() + dimensions.first
        );

        return TensorOperations::add(embeddings, positions);
    }
};

class MultiHeadAttention {
private:
    ModelConfig config_;
    LinearProjection query_;
    LinearProjection key_;
    LinearProjection value_;
    LinearProjection output_;

    std::vector<Matrix> split_heads(const Matrix& matrix) const {
        const std::size_t head_dim = config_.head_dimension();

        std::vector<Matrix> heads(
            config_.heads,
            Matrix(matrix.size(), Vector(head_dim))
        );

        for (std::size_t h = 0; h < config_.heads; ++h) {
            for (std::size_t i = 0; i < matrix.size(); ++i) {
                for (std::size_t j = 0; j < head_dim; ++j) {
                    heads[h][i][j] =
                        matrix[i][h * head_dim + j];
                }
            }
        }

        return heads;
    }

    Matrix combine_heads(const std::vector<Matrix>& heads) const {
        if (heads.size() != config_.heads || heads.empty()) {
            throw DimensionException("Invalid attention head count");
        }

        const std::size_t sequence_length = heads.front().size();

        Matrix combined(
            sequence_length,
            Vector(config_.d_model, 0.0)
        );

        for (std::size_t h = 0; h < heads.size(); ++h) {
            if (heads[h].size() != sequence_length) {
                throw DimensionException("Head sequence mismatch");
            }

            for (std::size_t i = 0; i < sequence_length; ++i) {
                if (heads[h][i].size() != config_.head_dimension()) {
                    throw DimensionException("Head dimension mismatch");
                }

                for (std::size_t j = 0;
                     j < config_.head_dimension();
                     ++j) {
                    combined[i][h * config_.head_dimension() + j] =
                        heads[h][i][j];
                }
            }
        }

        return combined;
    }

public:
    explicit MultiHeadAttention(const ModelConfig& config)
        : config_(config),
          query_(config.d_model, config.d_model,
                 *new std::mt19937(config.seed)),
          key_(config.d_model, config.d_model,
               *new std::mt19937(config.seed + 1)),
          value_(config.d_model, config.d_model,
                 *new std::mt19937(config.seed + 2)),
          output_(config.d_model, config.d_model,
                  *new std::mt19937(config.seed + 3)) {
        config_.validate();
    }

    struct Result {
        Matrix output;
        std::vector<Matrix> attention_weights;
    };

    Result forward(
        const Matrix& inputs,
        const Matrix* mask = nullptr
    ) const {
        auto q = split_heads(query_.forward(inputs));
        auto k = split_heads(key_.forward(inputs));
        auto v = split_heads(value_.forward(inputs));

        std::vector<Matrix> outputs;
        std::vector<Matrix> weights;

        for (std::size_t h = 0; h < config_.heads; ++h) {
            auto result = AttentionEngine::scaled_dot_product(
                q[h], k[h], v[h], mask
            );

            outputs.push_back(std::move(result.output));
            weights.push_back(std::move(result.weights));
        }

        return {
            output_.forward(combine_heads(outputs)),
            weights
        };
    }
};

class FeedForwardNetwork {
private:
    LinearProjection first_;
    LinearProjection second_;

public:
    FeedForwardNetwork(
        std::size_t dimensions,
        std::size_t hidden,
        std::size_t seed
    )
        : first_(
            dimensions, hidden,
            *new std::mt19937(seed)
        ),
          second_(
            hidden, dimensions,
            *new std::mt19937(seed + 1)
        ) {}

    Matrix forward(const Matrix& inputs) const {
        Matrix hidden = first_.forward(inputs);

        for (auto& row : hidden) {
            for (double& value : row) {
                value = std::max(0.0, value);
            }
        }

        return second_.forward(hidden);
    }
};

class TransformerEncoderLayer {
private:
    MultiHeadAttention attention_;
    FeedForwardNetwork feed_forward_;

public:
    TransformerEncoderLayer(const ModelConfig& config)
        : attention_(config),
          feed_forward_(
              config.d_model,
              config.d_model * 4,
              config.seed + 10
          ) {}

    struct Result {
        Matrix output;
        std::vector<Matrix> weights;
    };

    Result forward(
        const Matrix& inputs,
        const Matrix* mask = nullptr
    ) const {
        auto attention = attention_.forward(inputs, mask);

        Matrix residual = TensorOperations::layer_norm(
            TensorOperations::add(inputs, attention.output)
        );

        Matrix feed_forward = feed_forward_.forward(residual);

        Matrix output = TensorOperations::layer_norm(
            TensorOperations::add(residual, feed_forward)
        );

        return {output, attention.attention_weights};
    }
};

class TransformerEncoder {
private:
    ModelConfig config_;
    PositionalEncoding positions_;
    std::vector<TransformerEncoderLayer> layers_;

public:
    explicit TransformerEncoder(ModelConfig config)
        : config_(config),
          positions_(
              config.max_sequence_length,
              config.d_model
          ) {
        config_.validate();

        layers_.emplace_back(config_);

        ModelConfig second = config_;
        second.seed += 100;

        layers_.emplace_back(second);
    }

    Matrix forward(const Matrix& embeddings) const {
        auto dimensions = TensorOperations::validate(
            embeddings, "encoder input"
        );

        if (dimensions.first > config_.max_sequence_length ||
            dimensions.second != config_.d_model) {
            throw ValidationException(
                "Input exceeds encoder configuration"
            );
        }

        Matrix hidden = positions_.apply(embeddings);

        for (const auto& layer : layers_) {
            hidden = layer.forward(hidden).output;
        }

        return hidden;
    }
};

void print_matrix(const std::string& title, const Matrix& matrix) {
    std::cout << "\n" << title << "\n";

    for (const auto& row : matrix) {
        for (double value : row) {
            std::cout << std::setw(10)
                      << std::fixed
                      << std::setprecision(5)
                      << value;
        }
        std::cout << '\n';
    }
}

void run_tests() {
    Vector probabilities =
        TensorOperations::softmax({1000.0, 1001.0});

    const double total =
        std::accumulate(
            probabilities.begin(),
            probabilities.end(),
            0.0
        );

    if (std::abs(total - 1.0) > 1e-9) {
        throw TransformerException("Softmax test failed");
    }

    bool dimension_rejected = false;

    try {
        TensorOperations::multiply(
            {{1.0, 2.0}},
            {{1.0}}
        );
    } catch (const DimensionException&) {
        dimension_rejected = true;
    }

    if (!dimension_rejected) {
        throw TransformerException("Dimension test failed");
    }

    bool mask_rejected = false;

    try {
        AttentionEngine::scaled_dot_product(
            {{1.0}},
            {{1.0}},
            {{1.0}},
            new Matrix{{0.0}}
        );
    } catch (const ValidationException&) {
        mask_rejected = true;
    }

    if (!mask_rejected) {
        throw TransformerException("Mask test failed");
    }

    std::cout << "All validation tests passed.\n";
}

int main() {
    try {
        run_tests();

        ModelConfig config;
        config.d_model = 8;
        config.heads = 2;
        config.max_sequence_length = 32;
        config.seed = 42;

        TransformerEncoder encoder(config);

        Matrix embeddings = {
            {0.2, 0.1, 0.4, 0.3, 0.5, 0.2, 0.1, 0.6},
            {0.4, 0.3, 0.2, 0.7, 0.1, 0.5, 0.3, 0.2},
            {0.6, 0.2, 0.5, 0.1, 0.4, 0.3, 0.7, 0.2},
            {0.1, 0.5, 0.3, 0.2, 0.6, 0.4, 0.2, 0.5}
        };

        print_matrix("Input embeddings", embeddings);

        Matrix output = encoder.forward(embeddings);

        print_matrix("Transformer encoder output", output);

        std::cout << "\nConfiguration:\n";
        std::cout << "Model dimension: " << config.d_model << '\n';
        std::cout << "Attention heads: " << config.heads << '\n';
        std::cout << "Head dimension: "
                  << config.head_dimension() << '\n';
        std::cout << "Encoder layers: 2\n";
        std::cout << "Sequence length: " << embeddings.size() << '\n';

        std::cout << "\nExecution completed successfully.\n";

    } catch (const std::exception& error) {
        std::cerr << "Execution failed: "
                  << error.what() << '\n';
        return 1;
    }

    return 0;
}
