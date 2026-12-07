#include <algorithm>
#include <cassert>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using Matrix = std::vector<std::vector<double>>;
using Vector = std::vector<double>;

class TransformerError : public std::runtime_error {
public:
    explicit TransformerError(const std::string& message)
        : std::runtime_error(message) {}
};

struct Config {
    int vocabularySize = 16;
    int dModel = 8;
    int numHeads = 2;
    int dFF = 16;
    int encoderLayers = 2;
    int decoderLayers = 2;
    int maxSequenceLength = 64;
    double epsilon = 1e-5;
    unsigned int seed = 42;

    void validate() const {
        if (vocabularySize < 2 || dModel <= 0 ||
            numHeads <= 0 || dFF < dModel ||
            encoderLayers <= 0 || decoderLayers <= 0 ||
            maxSequenceLength <= 0 || epsilon <= 0.0) {
            throw TransformerError("Invalid transformer configuration.");
        }

        if (dModel % numHeads != 0) {
            throw TransformerError(
                "dModel must be divisible by numHeads."
            );
        }
    }
};

enum class AttentionType {
    SELF_ATTENTION,
    CROSS_ATTENTION,
    CAUSAL_SELF_ATTENTION
};

enum class LayerType {
    ENCODER,
    DECODER
};

class MathEngine {
public:
    static void validate(const Matrix& matrix) {
        if (matrix.empty() || matrix.front().empty()) {
            throw TransformerError("Matrix cannot be empty.");
        }

        const size_t columns = matrix.front().size();

        for (const auto& row : matrix) {
            if (row.size() != columns) {
                throw TransformerError("Matrix must be rectangular.");
            }

            for (double value : row) {
                if (!std::isfinite(value)) {
                    throw TransformerError("Matrix contains non-finite values.");
                }
            }
        }
    }

    static Matrix zeros(size_t rows, size_t columns) {
        return Matrix(rows, Vector(columns, 0.0));
    }

    static Matrix multiply(const Matrix& a, const Matrix& b) {
        validate(a);
        validate(b);

        if (a.front().size() != b.size()) {
            throw TransformerError("Matrix dimensions do not match.");
        }

        Matrix result = zeros(a.size(), b.front().size());

        for (size_t i = 0; i < a.size(); ++i) {
            for (size_t k = 0; k < b.size(); ++k) {
                for (size_t j = 0; j < b.front().size(); ++j) {
                    result[i][j] += a[i][k] * b[k][j];
                }
            }
        }

        return result;
    }

    static Matrix add(const Matrix& a, const Matrix& b) {
        validate(a);
        validate(b);

        if (a.size() != b.size() ||
            a.front().size() != b.front().size()) {
            throw TransformerError("Residual dimensions do not match.");
        }

        Matrix result = a;

        for (size_t i = 0; i < a.size(); ++i) {
            for (size_t j = 0; j < a[i].size(); ++j) {
                result[i][j] += b[i][j];
            }
        }

        return result;
    }

    static Vector softmax(const Vector& values) {
        if (values.empty()) {
            throw TransformerError("Softmax input cannot be empty.");
        }

        const double maximum =
            *std::max_element(values.begin(), values.end());

        Vector result(values.size());
        double total = 0.0;

        for (size_t i = 0; i < values.size(); ++i) {
            result[i] = std::exp(values[i] - maximum);
            total += result[i];
        }

        if (!std::isfinite(total) || total <= 0.0) {
            throw TransformerError("Invalid softmax normalization.");
        }

        for (double& value : result) {
            value /= total;
        }

        return result;
    }

    static Matrix normalize(
        const Matrix& input,
        const Vector& gamma,
        const Vector& beta,
        double epsilon
    ) {
        validate(input);

        if (input.front().size() != gamma.size() ||
            gamma.size() != beta.size()) {
            throw TransformerError("Layer normalization dimensions differ.");
        }

        Matrix result = input;

        for (size_t i = 0; i < input.size(); ++i) {
            const double mean =
                std::accumulate(
                    input[i].begin(),
                    input[i].end(),
                    0.0
                ) / input[i].size();

            double variance = 0.0;

            for (double value : input[i]) {
                variance += (value - mean) * (value - mean);
            }

            variance /= input[i].size();

            const double inverseStd =
                1.0 / std::sqrt(variance + epsilon);

            for (size_t j = 0; j < input[i].size(); ++j) {
                result[i][j] =
                    (input[i][j] - mean) * inverseStd * gamma[j]
                    + beta[j];
            }
        }

        return result;
    }

    static Matrix relu(const Matrix& input) {
        Matrix result = input;

        for (auto& row : result) {
            for (double& value : row) {
                value = std::max(0.0, value);
            }
        }

        return result;
    }
};

class Initializer {
private:
    std::mt19937 generator;

public:
    explicit Initializer(unsigned int seed) : generator(seed) {}

    Matrix matrix(int rows, int columns) {
        const double limit =
            std::sqrt(6.0 / (rows + columns));

        std::uniform_real_distribution<double> distribution(
            -limit, limit
        );

        Matrix result(rows, Vector(columns));

        for (auto& row : result) {
            for (double& value : row) {
                value = distribution(generator);
            }
        }

        return result;
    }

    Vector vector(int size, double value = 0.0) {
        return Vector(size, value);
    }
};

class DenseLayer {
private:
    Matrix weights;
    Vector bias;

public:
    DenseLayer(int inputSize, int outputSize, Initializer& initializer)
        : weights(initializer.matrix(inputSize, outputSize)),
          bias(initializer.vector(outputSize)) {}

    Matrix forward(const Matrix& input) const {
        Matrix output = MathEngine::multiply(input, weights);

        for (auto& row : output) {
            for (size_t j = 0; j < row.size(); ++j) {
                row[j] += bias[j];
            }
        }

        return output;
    }
};

class MultiHeadAttention {
private:
    int heads;
    int headDimension;
    double scale;

    DenseLayer queryProjection;
    DenseLayer keyProjection;
    DenseLayer valueProjection;
    DenseLayer outputProjection;

    std::vector<Matrix> split(const Matrix& input) const {
        std::vector<Matrix> result(
            heads,
            Matrix(input.size(), Vector(headDimension))
        );

        for (int h = 0; h < heads; ++h) {
            for (size_t i = 0; i < input.size(); ++i) {
                for (int j = 0; j < headDimension; ++j) {
                    result[h][i][j] =
                        input[i][h * headDimension + j];
                }
            }
        }

        return result;
    }

    Matrix merge(const std::vector<Matrix>& headsOutput) const {
        Matrix result(
            headsOutput.front().size(),
            Vector(heads * headDimension)
        );

        for (int h = 0; h < heads; ++h) {
            for (size_t i = 0; i < result.size(); ++i) {
                for (int j = 0; j < headDimension; ++j) {
                    result[i][h * headDimension + j] =
                        headsOutput[h][i][j];
                }
            }
        }

        return result;
    }

public:
    MultiHeadAttention(const Config& config, Initializer& initializer)
        : heads(config.numHeads),
          headDimension(config.dModel / config.numHeads),
          scale(std::sqrt(
              static_cast<double>(config.dModel / config.numHeads)
          )),
          queryProjection(config.dModel, config.dModel, initializer),
          keyProjection(config.dModel, config.dModel, initializer),
          valueProjection(config.dModel, config.dModel, initializer),
          outputProjection(config.dModel, config.dModel, initializer) {}

    Matrix forward(
        const Matrix& queryInput,
        const Matrix& keyInput,
        const Matrix& valueInput,
        AttentionType type,
        const std::vector<bool>& paddingMask = {}
    ) const {
        MathEngine::validate(queryInput);
        MathEngine::validate(keyInput);
        MathEngine::validate(valueInput);

        if (keyInput.size() != valueInput.size()) {
            throw TransformerError("Key and value sequence lengths differ.");
        }

        if (!paddingMask.empty() &&
            paddingMask.size() != keyInput.size()) {
            throw TransformerError("Padding mask dimensions are invalid.");
        }

        const auto q = split(queryProjection.forward(queryInput));
        const auto k = split(keyProjection.forward(keyInput));
        const auto v = split(valueProjection.forward(valueInput));

        std::vector<Matrix> outputs;

        for (int h = 0; h < heads; ++h) {
            Matrix headOutput;

            for (size_t i = 0; i < q[h].size(); ++i) {
                Vector scores(k[h].size(), 0.0);

                for (size_t j = 0; j < k[h].size(); ++j) {
                    double dot = 0.0;

                    for (int d = 0; d < headDimension; ++d) {
                        dot += q[h][i][d] * k[h][j][d];
                    }

                    const bool causalViolation =
                        type == AttentionType::CAUSAL_SELF_ATTENTION
                        && j > i;

                    const bool paddingViolation =
                        !paddingMask.empty() && !paddingMask[j];

                    scores[j] =
                        (causalViolation || paddingViolation)
                        ? -1e30
                        : dot / scale;
                }

                const Vector probabilities = MathEngine::softmax(scores);
                Vector output(headDimension, 0.0);

                for (size_t j = 0; j < v[h].size(); ++j) {
                    for (int d = 0; d < headDimension; ++d) {
                        output[d] += probabilities[j] * v[h][j][d];
                    }
                }

                headOutput.push_back(output);
            }

            outputs.push_back(headOutput);
        }

        return outputProjection.forward(merge(outputs));
    }
};

class FeedForwardNetwork {
private:
    DenseLayer first;
    DenseLayer second;

public:
    FeedForwardNetwork(const Config& config, Initializer& initializer)
        : first(config.dModel, config.dFF, initializer),
          second(config.dFF, config.dModel, initializer) {}

    Matrix forward(const Matrix& input) const {
        return second.forward(MathEngine::relu(first.forward(input)));
    }
};

class EncoderBlock {
private:
    MultiHeadAttention attention;
    FeedForwardNetwork feedForward;

    Vector gamma1, beta1, gamma2, beta2;
    double epsilon;

public:
    EncoderBlock(const Config& config, Initializer& initializer)
        : attention(config, initializer),
          feedForward(config, initializer),
          gamma1(config.dModel, 1.0),
          beta1(config.dModel, 0.0),
          gamma2(config.dModel, 1.0),
          beta2(config.dModel, 0.0),
          epsilon(config.epsilon) {}

    Matrix forward(
        const Matrix& input,
        const std::vector<bool>& paddingMask
    ) const {
        Matrix attentionOutput = attention.forward(
            input,
            input,
            input,
            AttentionType::SELF_ATTENTION,
            paddingMask
        );

        Matrix state = MathEngine::normalize(
            MathEngine::add(input, attentionOutput),
            gamma1,
            beta1,
            epsilon
        );

        Matrix feedForwardOutput = feedForward.forward(state);

        return MathEngine::normalize(
            MathEngine::add(state, feedForwardOutput),
            gamma2,
            beta2,
            epsilon
        );
    }
};

class DecoderBlock {
private:
    MultiHeadAttention selfAttention;
    MultiHeadAttention crossAttention;
    FeedForwardNetwork feedForward;

    Vector gamma1, beta1;
    Vector gamma2, beta2;
    Vector gamma3, beta3;

    double epsilon;

public:
    DecoderBlock(const Config& config, Initializer& initializer)
        : selfAttention(config, initializer),
          crossAttention(config, initializer),
          feedForward(config, initializer),
          gamma1(config.dModel, 1.0),
          beta1(config.dModel, 0.0),
          gamma2(config.dModel, 1.0),
          beta2(config.dModel, 0.0),
          gamma3(config.dModel, 1.0),
          beta3(config.dModel, 0.0),
          epsilon(config.epsilon) {}

    Matrix forward(
        const Matrix& input,
        const Matrix& encoderOutput,
        const std::vector<bool>& sourceMask
    ) const {
        Matrix selfOutput = selfAttention.forward(
            input,
            input,
            input,
            AttentionType::CAUSAL_SELF_ATTENTION
        );

        Matrix state = MathEngine::normalize(
            MathEngine::add(input, selfOutput),
            gamma1,
            beta1,
            epsilon
        );

        Matrix crossOutput = crossAttention.forward(
            state,
            encoderOutput,
            encoderOutput,
            AttentionType::CROSS_ATTENTION,
            sourceMask
        );

        state = MathEngine::normalize(
            MathEngine::add(state, crossOutput),
            gamma2,
            beta2,
            epsilon
        );

        Matrix feedOutput = feedForward.forward(state);

        return MathEngine::normalize(
            MathEngine::add(state, feedOutput),
            gamma3,
            beta3,
            epsilon
        );
    }
};

class Transformer {
private:
    Config config;
    Initializer initializer;

    Matrix embedding;
    std::vector<EncoderBlock> encoder;
    std::vector<DecoderBlock> decoder;
    DenseLayer outputProjection;

    double positionalEncoding(int position, int dimension) const {
        const double exponent =
            2.0 * (dimension / 2) / config.dModel;

        const double angle =
            position / std::pow(10000.0, exponent);

        return dimension % 2 == 0
            ? std::sin(angle)
            : std::cos(angle);
    }

    Matrix embed(const std::vector<int>& tokens) const {
        if (tokens.empty() ||
            tokens.size() > static_cast<size_t>(config.maxSequenceLength)) {
            throw TransformerError("Invalid sequence length.");
        }

        Matrix result;

        for (size_t position = 0; position < tokens.size(); ++position) {
            const int token = tokens[position];

            if (token < 0 || token >= config.vocabularySize) {
                throw TransformerError("Token ID outside vocabulary.");
            }

            Vector row = embedding[token];

            for (int d = 0; d < config.dModel; ++d) {
                row[d] += positionalEncoding(
                    static_cast<int>(position), d
                );
            }

            result.push_back(row);
        }

        return result;
    }

public:
    explicit Transformer(const Config& configuration)
        : config(configuration),
          initializer(configuration.seed),
          embedding(),
          encoder(),
          decoder(),
          outputProjection(
              configuration.dModel,
              configuration.vocabularySize,
              initializer
          ) {
        config.validate();

        embedding = initializer.matrix(
            config.vocabularySize,
            config.dModel
        );

        for (int i = 0; i < config.encoderLayers; ++i) {
            encoder.emplace_back(config, initializer);
        }

        for (int i = 0; i < config.decoderLayers; ++i) {
            decoder.emplace_back(config, initializer);
        }
    }

    Matrix encode(
        const std::vector<int>& source,
        const std::vector<bool>& sourceMask = {}
    ) const {
        if (!sourceMask.empty() &&
            sourceMask.size() != source.size()) {
            throw TransformerError("Source mask length mismatch.");
        }

        Matrix state = embed(source);

        for (const auto& block : encoder) {
            state = block.forward(state, sourceMask);
        }

        return state;
    }

    Matrix decode(
        const std::vector<int>& target,
        const Matrix& encoderOutput,
        const std::vector<bool>& sourceMask = {}
    ) const {
        Matrix state = embed(target);

        for (const auto& block : decoder) {
            state = block.forward(
                state,
                encoderOutput,
                sourceMask
            );
        }

        return state;
    }

    Matrix forward(
        const std::vector<int>& source,
        const std::vector<int>& target
    ) const {
        Matrix encoderOutput = encode(source);
        Matrix decoderOutput = decode(target, encoderOutput);

        return outputProjection.forward(decoderOutput);
    }

    std::vector<int> predict(
        const std::vector<int>& source,
        const std::vector<int>& target
    ) const {
        Matrix logits = forward(source, target);

        std::vector<int> predictions;

        for (const auto& row : logits) {
            predictions.push_back(
                static_cast<int>(
                    std::distance(
                        row.begin(),
                        std::max_element(row.begin(), row.end())
                    )
                )
            );
        }

        return predictions;
    }
};

int main() {
    try {
        Config config;
        config.validate();

        Transformer transformer(config);

        const std::vector<int> source = {1, 2, 3, 4};
        const std::vector<int> target = {1, 5, 6};

        Matrix logits = transformer.forward(source, target);
        std::vector<int> predictions =
            transformer.predict(source, target);

        assert(logits.size() == target.size());
        assert(logits.front().size() == config.vocabularySize);
        assert(predictions.size() == target.size());

        for (const auto& row : logits) {
            for (double value : row) {
                assert(std::isfinite(value));
            }
        }

        // Verify invalid token rejection.
        bool invalidTokenRejected = false;

        try {
            transformer.forward({1, 999}, {1});
        } catch (const TransformerError&) {
            invalidTokenRejected = true;
        }

        assert(invalidTokenRejected);

        // Verify residual dimension validation.
        bool dimensionRejected = false;

        try {
            MathEngine::add({{1.0, 2.0}}, {{1.0}});
        } catch (const TransformerError&) {
            dimensionRejected = true;
        }

        assert(dimensionRejected);

        std::cout << "Transformer Architecture Engine\n";
        std::cout << "-------------------------------\n";
        std::cout << "Encoder layers: "
                  << config.encoderLayers << '\n';
        std::cout << "Decoder layers: "
                  << config.decoderLayers << '\n';
        std::cout << "Model dimension: "
                  << config.dModel << '\n';
        std::cout << "Attention heads: "
                  << config.numHeads << '\n';
        std::cout << "Feed-forward dimension: "
                  << config.dFF << '\n';

        std::cout << "Predictions: ";

        for (int token : predictions) {
            std::cout << token << ' ';
        }

        std::cout << "\nAll C++17 tests passed.\n";

    } catch (const std::exception& error) {
        std::cerr << "Execution error: "
                  << error.what() << '\n';
        return 1;
    }

    return 0;
}
