#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

/*
 * Recurrent Neural Network Engine
 *
 * C++17 implementation of:
 * - Vanilla recurrent neural networks
 * - Hidden-state transitions
 * - Sequence-level classification
 * - Multiple independent inference streams
 * - State reset and session management
 * - Numerical validation
 * - Model parameter management
 *
 * No external libraries.
 */

using Vector = std::vector<double>;
using Matrix = std::vector<Vector>;

// ============================================================
// 1. Numerical utilities
// ============================================================

namespace Math {

    double sigmoid(double x) {
        x = std::clamp(x, -500.0, 500.0);
        return 1.0 / (1.0 + std::exp(-x));
    }

    double dot(const Vector& a, const Vector& b) {
        if (a.size() != b.size()) {
            throw std::invalid_argument("Dot product dimension mismatch");
        }

        return std::inner_product(
            a.begin(), a.end(), b.begin(), 0.0
        );
    }

    Vector multiply(const Matrix& matrix, const Vector& vector) {
        Vector result;
        result.reserve(matrix.size());

        for (const auto& row : matrix) {
            result.push_back(dot(row, vector));
        }

        return result;
    }

    void validateVector(const Vector& vector, std::size_t expected) {
        if (vector.size() != expected) {
            throw std::invalid_argument("Invalid vector dimension");
        }

        for (double value : vector) {
            if (!std::isfinite(value)) {
                throw std::invalid_argument("Non-finite input");
            }
        }
    }

    void validateMatrix(
        const Matrix& matrix,
        std::size_t rows,
        std::size_t columns
    ) {
        if (matrix.size() != rows) {
            throw std::invalid_argument("Invalid matrix row count");
        }

        for (const auto& row : matrix) {
            validateVector(row, columns);
        }
    }

    double norm(const Vector& vector) {
        return std::sqrt(dot(vector, vector));
    }
}

// ============================================================
// 2. Domain configuration
// ============================================================

struct RNNConfig {
    std::size_t inputSize;
    std::size_t hiddenSize;
    std::size_t outputSize;

    double gradientClip = 5.0;

    void validate() const {
        if (
            inputSize == 0 ||
            hiddenSize == 0 ||
            outputSize == 0
        ) {
            throw std::invalid_argument("Dimensions must be positive");
        }

        if (!std::isfinite(gradientClip) || gradientClip <= 0) {
            throw std::invalid_argument("Invalid gradient threshold");
        }
    }
};

struct StepResult {
    Vector hidden;
    Vector output;
};

struct SequenceResult {
    std::vector<Vector> hiddenStates;
    std::vector<Vector> outputs;
    Vector finalState;
};

// ============================================================
// 3. Recurrent neural network
// ============================================================

class RecurrentNeuralNetwork {
private:
    RNNConfig config;

    Matrix Wxh;
    Matrix Whh;
    Matrix Why;

    Vector bh;
    Vector by;

    static Matrix initializeMatrix(
        std::size_t rows,
        std::size_t columns,
        std::mt19937& generator
    ) {
        double scale = std::sqrt(1.0 / columns);

        std::uniform_real_distribution<double> distribution(
            -scale, scale
        );

        Matrix matrix(rows, Vector(columns));

        for (auto& row : matrix) {
            for (double& value : row) {
                value = distribution(generator);
            }
        }

        return matrix;
    }

public:
    explicit RecurrentNeuralNetwork(
        const RNNConfig& configuration,
        unsigned int seed = 42
    ) : config(configuration) {

        config.validate();

        std::mt19937 generator(seed);

        Wxh = initializeMatrix(
            config.hiddenSize,
            config.inputSize,
            generator
        );

        Whh = initializeMatrix(
            config.hiddenSize,
            config.hiddenSize,
            generator
        );

        Why = initializeMatrix(
            config.outputSize,
            config.hiddenSize,
            generator
        );

        bh.assign(config.hiddenSize, 0.0);
        by.assign(config.outputSize, 0.0);
    }

    Vector initialState() const {
        return Vector(config.hiddenSize, 0.0);
    }

    StepResult forwardStep(
        const Vector& input,
        const Vector& previousState
    ) const {

        Math::validateVector(input, config.inputSize);
        Math::validateVector(previousState, config.hiddenSize);

        Vector inputPart = Math::multiply(Wxh, input);
        Vector recurrentPart = Math::multiply(Whh, previousState);

        Vector hidden(config.hiddenSize);

        for (std::size_t i = 0; i < config.hiddenSize; ++i) {
            hidden[i] = std::tanh(
                inputPart[i] + recurrentPart[i] + bh[i]
            );
        }

        Vector outputPart = Math::multiply(Why, hidden);

        Vector output(config.outputSize);

        for (std::size_t i = 0; i < config.outputSize; ++i) {
            output[i] = Math::sigmoid(outputPart[i] + by[i]);
        }

        return {std::move(hidden), std::move(output)};
    }

    SequenceResult processSequence(
        const std::vector<Vector>& sequence,
        const Vector& initialHidden
    ) const {

        if (sequence.empty()) {
            throw std::invalid_argument("Sequence cannot be empty");
        }

        Math::validateVector(initialHidden, config.hiddenSize);

        SequenceResult result;

        Vector hidden = initialHidden;

        result.hiddenStates.push_back(hidden);

        for (const auto& input : sequence) {
            StepResult step = forwardStep(input, hidden);

            hidden = std::move(step.hidden);

            result.hiddenStates.push_back(hidden);
            result.outputs.push_back(std::move(step.output));
        }

        result.finalState = hidden;

        return result;
    }

    SequenceResult processSequence(
        const std::vector<Vector>& sequence
    ) const {
        return processSequence(sequence, initialState());
    }

    Vector predict(const std::vector<Vector>& sequence) const {
        auto result = processSequence(sequence);
        return result.outputs.back();
    }

    // Parameter inspection without exposing mutable internal storage.
    const RNNConfig& getConfig() const {
        return config;
    }

    void displayParameters() const {
        std::cout << "\nParameter dimensions\n";

        std::cout << "Wxh: "
                  << Wxh.size() << " x "
                  << Wxh.front().size() << '\n';

        std::cout << "Whh: "
                  << Whh.size() << " x "
                  << Whh.front().size() << '\n';

        std::cout << "Why: "
                  << Why.size() << " x "
                  << Why.front().size() << '\n';
    }
};

// ============================================================
// 4. Independent streaming inference sessions
// ============================================================

class InferenceSession {
private:
    std::string identifier;
    const RecurrentNeuralNetwork& model;

    Vector hiddenState;
    std::size_t timestep = 0;
    std::size_t maximumLength;
    bool active = true;

public:
    InferenceSession(
        std::string id,
        const RecurrentNeuralNetwork& network,
        std::size_t limit = 10000
    )
        : identifier(std::move(id)),
          model(network),
          hiddenState(network.initialState()),
          maximumLength(limit) {

        if (identifier.empty() || maximumLength == 0) {
            throw std::invalid_argument("Invalid session configuration");
        }
    }

    StepResult consume(const Vector& input) {
        if (!active) {
            throw std::runtime_error("Session is closed");
        }

        if (timestep >= maximumLength) {
            throw std::runtime_error("Sequence capacity exceeded");
        }

        // Calculate the next state before committing it.
        StepResult result = model.forwardStep(input, hiddenState);

        hiddenState = result.hidden;
        ++timestep;

        return result;
    }

    void reset() {
        if (!active) {
            throw std::runtime_error("Cannot reset closed session");
        }

        hiddenState = model.initialState();
        timestep = 0;
    }

    void close() {
        std::fill(hiddenState.begin(), hiddenState.end(), 0.0);
        active = false;
    }

    const std::string& id() const {
        return identifier;
    }

    std::size_t getTimestep() const {
        return timestep;
    }
};

// ============================================================
// 5. Session registry
// ============================================================

class InferenceEngine {
private:
    const RecurrentNeuralNetwork& model;

    std::unordered_map<
        std::string,
        InferenceSession
    > sessions;

    std::size_t maximumSessions;

public:
    explicit InferenceEngine(
        const RecurrentNeuralNetwork& network,
        std::size_t capacity = 1000
    ) : model(network), maximumSessions(capacity) {

        if (capacity == 0) {
            throw std::invalid_argument("Capacity must be positive");
        }
    }

    void createSession(const std::string& id) {
        if (id.empty()) {
            throw std::invalid_argument("Session ID cannot be empty");
        }

        if (sessions.count(id)) {
            throw std::runtime_error("Duplicate session");
        }

        if (sessions.size() >= maximumSessions) {
            throw std::runtime_error("Maximum sessions reached");
        }

        sessions.emplace(
            std::piecewise_construct,
            std::forward_as_tuple(id),
            std::forward_as_tuple(id, model)
        );
    }

    StepResult process(
        const std::string& id,
        const Vector& input
    ) {
        auto iterator = sessions.find(id);

        if (iterator == sessions.end()) {
            throw std::runtime_error("Unknown session");
        }

        return iterator->second.consume(input);
    }

    void resetSession(const std::string& id) {
        auto iterator = sessions.find(id);

        if (iterator == sessions.end()) {
            throw std::runtime_error("Unknown session");
        }

        iterator->second.reset();
    }

    void removeSession(const std::string& id) {
        auto iterator = sessions.find(id);

        if (iterator == sessions.end()) {
            return;
        }

        iterator->second.close();
        sessions.erase(iterator);
    }

    std::size_t activeSessions() const {
        return sessions.size();
    }
};

// ============================================================
// 6. Demonstration
// ============================================================

int main() {
    try {
        RNNConfig config{
            2,
            4,
            1,
            5.0
        };

        RecurrentNeuralNetwork model(config, 42);

        model.displayParameters();

        std::vector<Vector> sequence = {
            {0.5, 0.2},
            {0.1, 0.8},
            {0.7, 0.4},
            {0.3, 0.9}
        };

        std::cout << "\nSequence-level inference\n";

        SequenceResult result = model.processSequence(sequence);

        for (std::size_t t = 0; t < sequence.size(); ++t) {
            std::cout << "Timestep " << t + 1
                      << " | Input: ";

            for (double value : sequence[t]) {
                std::cout << value << ' ';
            }

            std::cout << "| Hidden: ";

            for (double value : result.hiddenStates[t + 1]) {
                std::cout << std::fixed
                          << std::setprecision(4)
                          << value << ' ';
            }

            std::cout << "| Output: "
                      << result.outputs[t][0] << '\n';
        }

        std::cout << "\nStreaming inference\n";

        InferenceEngine engine(model, 100);

        engine.createSession("sensor-A");
        engine.createSession("sensor-B");

        StepResult first = engine.process("sensor-A", {0.2, 0.6});
        StepResult second = engine.process("sensor-B", {0.8, 0.3});

        std::cout << "Sensor A: " << first.output[0] << '\n';
        std::cout << "Sensor B: " << second.output[0] << '\n';

        std::cout << "Active sessions: "
                  << engine.activeSessions() << '\n';

        engine.resetSession("sensor-A");
        engine.removeSession("sensor-B");

        std::cout << "Sessions after removal: "
                  << engine.activeSessions() << '\n';

        // Invalid sequence test.
        try {
            model.processSequence({});
        } catch (const std::exception& error) {
            std::cout << "Expected error: "
                      << error.what() << '\n';
        }

        // Invalid input dimension test.
        try {
            model.forwardStep({1.0}, model.initialState());
        } catch (const std::exception& error) {
            std::cout << "Dimension error: "
                      << error.what() << '\n';
        }

    } catch (const std::exception& error) {
        std::cerr << "Fatal error: " << error.what() << '\n';
        return 1;
    }

    return 0;
}
