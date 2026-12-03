#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace std;

/*
 * LSTM Cell State and Gate Mechanisms
 *
 * C++17 implementation of a numerical LSTM engine.
 *
 * Features:
 * - Domain-specific state representation
 * - Forget, input, candidate and output gates
 * - Cell-state transition
 * - Hidden-state generation
 * - Sequence execution
 * - Gate validation
 * - Classification
 * - Numerical stability
 * - Explicit error handling
 */

using Vector = vector<double>;
using Matrix = vector<Vector>;

// -------------------------------------------------------
// 1. Activation functions
// -------------------------------------------------------

double sigmoid(double value) {
    if (!isfinite(value)) {
        throw invalid_argument("Non-finite sigmoid input");
    }

    if (value >= 0.0) {
        return 1.0 / (1.0 + exp(-min(value, 709.0)));
    }

    double exponential = exp(max(value, -709.0));

    return exponential / (1.0 + exponential);
}

double activationTanh(double value) {
    if (!isfinite(value)) {
        throw invalid_argument("Non-finite tanh input");
    }

    return tanh(value);
}

// -------------------------------------------------------
// 2. Validation
// -------------------------------------------------------

void validateVector(
    const Vector& values,
    size_t expected,
    const string& name
) {
    if (values.size() != expected) {
        throw invalid_argument(
            name + " has an incorrect dimension"
        );
    }

    for (double value : values) {
        if (!isfinite(value)) {
            throw invalid_argument(
                name + " contains a non-finite value"
            );
        }
    }
}

// -------------------------------------------------------
// 3. Configuration and domain structures
// -------------------------------------------------------

struct Configuration {
    size_t inputSize;
    size_t hiddenSize;

    Configuration(size_t input, size_t hidden)
        : inputSize(input), hiddenSize(hidden) {

        if (input == 0 || hidden == 0) {
            throw invalid_argument(
                "LSTM dimensions must be positive"
            );
        }
    }
};

struct LSTMState {
    Vector hidden;
    Vector cell;
};

struct GateValues {
    Vector forget;
    Vector input;
    Vector candidate;
    Vector output;
};

struct TimeStepResult {
    LSTMState state;
    GateValues gates;
};

// -------------------------------------------------------
// 4. Matrix operations
// -------------------------------------------------------

Matrix initializeMatrix(
    size_t rows,
    size_t columns,
    mt19937& generator,
    double scale
) {
    uniform_real_distribution<double> distribution(
        -scale,
        scale
    );

    Matrix matrix(
        rows,
        Vector(columns)
    );

    for (auto& row : matrix) {
        for (double& value : row) {
            value = distribution(generator);
        }
    }

    return matrix;
}

Vector linearTransform(
    const Matrix& weights,
    const Vector& inputs,
    const Vector& bias
) {
    Vector result(weights.size(), 0.0);

    for (size_t i = 0; i < weights.size(); ++i) {
        if (weights[i].size() != inputs.size()) {
            throw logic_error("Matrix dimension mismatch");
        }

        result[i] = bias[i];

        for (size_t j = 0; j < inputs.size(); ++j) {
            result[i] += weights[i][j] * inputs[j];
        }
    }

    return result;
}

Vector applyActivation(
    const Vector& values,
    double (*activation)(double)
) {
    Vector result;

    result.reserve(values.size());

    for (double value : values) {
        result.push_back(activation(value));
    }

    return result;
}

// -------------------------------------------------------
// 5. LSTM engine
// -------------------------------------------------------

class LSTMCell {
private:
    Configuration config;

    Matrix Wf;
    Matrix Wi;
    Matrix Wc;
    Matrix Wo;

    Vector bf;
    Vector bi;
    Vector bc;
    Vector bo;

    mt19937 generator;

    Vector concatenate(
        const Vector& first,
        const Vector& second
    ) const {
        Vector result = first;

        result.insert(
            result.end(),
            second.begin(),
            second.end()
        );

        return result;
    }

public:
    explicit LSTMCell(
        const Configuration& configuration,
        unsigned int seed = 42
    )
        : config(configuration),
          generator(seed) {

        size_t combined =
            config.inputSize + config.hiddenSize;

        double scale = sqrt(
            2.0 / (combined + config.hiddenSize)
        );

        Wf = initializeMatrix(
            config.hiddenSize, combined, generator, scale
        );

        Wi = initializeMatrix(
            config.hiddenSize, combined, generator, scale
        );

        Wc = initializeMatrix(
            config.hiddenSize, combined, generator, scale
        );

        Wo = initializeMatrix(
            config.hiddenSize, combined, generator, scale
        );

        bf = Vector(config.hiddenSize, 1.0);
        bi = Vector(config.hiddenSize, 0.0);
        bc = Vector(config.hiddenSize, 0.0);
        bo = Vector(config.hiddenSize, 0.0);
    }

    LSTMState initialState() const {
        return {
            Vector(config.hiddenSize, 0.0),
            Vector(config.hiddenSize, 0.0)
        };
    }

    TimeStepResult forward(
        const Vector& input,
        const LSTMState& previous
    ) const {

        validateVector(
            input, config.inputSize, "Input"
        );

        validateVector(
            previous.hidden,
            config.hiddenSize,
            "Previous hidden state"
        );

        validateVector(
            previous.cell,
            config.hiddenSize,
            "Previous cell state"
        );

        Vector combined = concatenate(
            input,
            previous.hidden
        );

        // Forget gate.
        Vector forget = applyActivation(
            linearTransform(Wf, combined, bf),
            sigmoid
        );

        // Input gate.
        Vector inputGate = applyActivation(
            linearTransform(Wi, combined, bi),
            sigmoid
        );

        // Candidate cell information.
        Vector candidate = applyActivation(
            linearTransform(Wc, combined, bc),
            activationTanh
        );

        // Cell-state transition:
        // C(t) = f(t) * C(t-1) + i(t) * candidate(t)
        Vector newCell(config.hiddenSize);

        for (size_t i = 0; i < config.hiddenSize; ++i) {
            newCell[i] =
                forget[i] * previous.cell[i]
                + inputGate[i] * candidate[i];
        }

        // Output gate.
        Vector output = applyActivation(
            linearTransform(Wo, combined, bo),
            sigmoid
        );

        // Hidden-state transition.
        Vector newHidden(config.hiddenSize);

        for (size_t i = 0; i < config.hiddenSize; ++i) {
            newHidden[i] =
                output[i] * activationTanh(newCell[i]);
        }

        LSTMState state {
            newHidden,
            newCell
        };

        GateValues gates {
            forget,
            inputGate,
            candidate,
            output
        };

        return {
            state,
            gates
        };
    }
};

// -------------------------------------------------------
// 6. Sequence processing
// -------------------------------------------------------

class SequenceEngine {
private:
    const LSTMCell& cell;

public:
    explicit SequenceEngine(const LSTMCell& model)
        : cell(model) {}

    vector<TimeStepResult> process(
        const vector<Vector>& sequence
    ) const {

        if (sequence.empty()) {
            throw invalid_argument(
                "Cannot process an empty sequence"
            );
        }

        if (sequence.size() > 100000) {
            throw length_error(
                "Sequence exceeds maximum permitted length"
            );
        }

        LSTMState state = cell.initialState();

        vector<TimeStepResult> history;
        history.reserve(sequence.size());

        for (const auto& input : sequence) {
            TimeStepResult result = cell.forward(
                input,
                state
            );

            state = result.state;

            history.push_back(move(result));
        }

        return history;
    }
};

// -------------------------------------------------------
// 7. Classification
// -------------------------------------------------------

class SequenceClassifier {
private:
    Vector weights;
    double bias;

public:
    explicit SequenceClassifier(
        size_t hiddenSize,
        unsigned int seed = 100
    ) : weights(hiddenSize), bias(0.0) {

        if (hiddenSize == 0) {
            throw invalid_argument(
                "Classifier dimension must be positive"
            );
        }

        mt19937 generator(seed);

        uniform_real_distribution<double> distribution(
            -0.5, 0.5
        );

        for (double& weight : weights) {
            weight = distribution(generator);
        }
    }

    double predict(const Vector& hidden) const {
        validateVector(
            hidden,
            weights.size(),
            "Classifier input"
        );

        double score = bias;

        for (size_t i = 0; i < hidden.size(); ++i) {
            score += weights[i] * hidden[i];
        }

        return sigmoid(score);
    }
};

// -------------------------------------------------------
// 8. Reporting and diagnostics
// -------------------------------------------------------

void printVector(
    const string& name,
    const Vector& values
) {
    cout << left << setw(18) << name << ": ";

    for (double value : values) {
        cout << fixed << setprecision(4)
             << value << " ";
    }

    cout << '\n';
}

void printResult(
    size_t timestep,
    const TimeStepResult& result
) {
    cout << "\nTIME STEP " << timestep << "\n";

    printVector(
        "Forget gate",
        result.gates.forget
    );

    printVector(
        "Input gate",
        result.gates.input
    );

    printVector(
        "Candidate",
        result.gates.candidate
    );

    printVector(
        "Output gate",
        result.gates.output
    );

    printVector(
        "Cell state",
        result.state.cell
    );

    printVector(
        "Hidden state",
        result.state.hidden
    );
}

// -------------------------------------------------------
// 9. Tests
// -------------------------------------------------------

void runTests() {
    if (abs(sigmoid(0.0) - 0.5) > 1e-9) {
        throw runtime_error("Sigmoid test failed");
    }

    if (abs(activationTanh(0.0)) > 1e-9) {
        throw runtime_error("Tanh test failed");
    }

    Configuration config(2, 3);

    LSTMCell cell(config);

    auto state = cell.initialState();

    auto result = cell.forward(
        {0.2, 0.4},
        state
    );

    if (result.state.cell.size() != 3) {
        throw runtime_error("Cell dimension test failed");
    }

    for (double value : result.gates.forget) {
        if (value < 0.0 || value > 1.0) {
            throw runtime_error("Invalid forget gate");
        }
    }

    try {
        cell.forward({0.2}, state);
        throw runtime_error("Invalid input was accepted");
    } catch (const invalid_argument&) {
        // Expected validation behavior.
    }
}

// -------------------------------------------------------
// 10. Main application
// -------------------------------------------------------

int main() {
    try {
        runTests();

        Configuration configuration(2, 4);

        LSTMCell cell(configuration);

        SequenceEngine engine(cell);

        vector<Vector> sequence = {
            {0.2, 0.8},
            {0.4, 0.6},
            {0.7, 0.3},
            {0.9, 0.1},
            {0.5, 0.5}
        };

        auto history = engine.process(sequence);

        cout << "LSTM CELL-STATE AND GATE ENGINE\n";
        cout << "================================\n";

        for (size_t i = 0; i < history.size(); ++i) {
            printResult(i + 1, history[i]);
        }

        const Vector& finalHidden =
            history.back().state.hidden;

        const Vector& finalCell =
            history.back().state.cell;

        SequenceClassifier classifier(4);

        double probability = classifier.predict(finalHidden);

        cout << "\nFINAL CLASSIFICATION\n";

        printVector("Final cell", finalCell);
        printVector("Final hidden", finalHidden);

        cout << "Probability: "
             << fixed << setprecision(4)
             << probability << '\n';

        cout << "Predicted class: "
             << (probability >= 0.5 ? 1 : 0)
             << '\n';

        cout << "\nAll tests passed.\n";

    } catch (const exception& error) {
        cerr << "Execution error: "
             << error.what() << '\n';

        return 1;
    }

    return 0;
}
