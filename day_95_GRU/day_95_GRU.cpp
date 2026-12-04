#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

/*
 * GRU and LSTM Recurrent Neural Network Engine
 *
 * C++17 implementation covering:
 * - Reset and update gates
 * - GRU hidden-state interpolation
 * - LSTM input, forget, and output gates
 * - Cell-state management
 * - Sequential inference
 * - Numerical validation
 * - Parameter counting
 * - Model comparison
 *
 * Compile:
 * g++ -std=c++17 -O2 -Wall -Wextra -pedantic gru_lstm.cpp -o gru_lstm
 */

using Vector = std::vector<double>;
using Matrix = std::vector<Vector>;

// ============================================================
// 1. Numerical operations
// ============================================================

double sigmoid(double value) {

    if (!std::isfinite(value)) {
        throw std::invalid_argument("Non-finite sigmoid input.");
    }

    if (value >= 0.0) {
        return 1.0 / (1.0 + std::exp(-value));
    }

    double exp_value = std::exp(value);

    return exp_value / (1.0 + exp_value);
}

double tanh_activation(double value) {

    if (!std::isfinite(value)) {
        throw std::invalid_argument("Non-finite tanh input.");
    }

    return std::tanh(value);
}

void validate_vector(const Vector& values, const std::string& name) {

    if (values.empty()) {
        throw std::invalid_argument(name + " cannot be empty.");
    }

    for (double value : values) {
        if (!std::isfinite(value)) {
            throw std::invalid_argument(
                name + " contains a non-finite value."
            );
        }
    }
}

void validate_matrix(
    const Matrix& matrix,
    std::size_t rows,
    std::size_t columns,
    const std::string& name
) {

    if (matrix.size() != rows) {
        throw std::invalid_argument(name + " row mismatch.");
    }

    for (const auto& row : matrix) {

        if (row.size() != columns) {
            throw std::invalid_argument(name + " column mismatch.");
        }

        validate_vector(row, name);
    }
}

double dot(const Vector& a, const Vector& b) {

    if (a.size() != b.size()) {
        throw std::invalid_argument("Vector dimensions do not match.");
    }

    double result = 0.0;

    for (std::size_t i = 0; i < a.size(); ++i) {
        result += a[i] * b[i];
    }

    return result;
}

Vector matrix_vector(const Matrix& matrix, const Vector& vector) {

    Vector result;

    result.reserve(matrix.size());

    for (const auto& row : matrix) {
        result.push_back(dot(row, vector));
    }

    return result;
}

Vector add(const Vector& a, const Vector& b) {

    if (a.size() != b.size()) {
        throw std::invalid_argument("Addition dimension mismatch.");
    }

    Vector result(a.size());

    for (std::size_t i = 0; i < a.size(); ++i) {
        result[i] = a[i] + b[i];
    }

    return result;
}

Vector multiply(const Vector& a, const Vector& b) {

    if (a.size() != b.size()) {
        throw std::invalid_argument("Multiplication dimension mismatch.");
    }

    Vector result(a.size());

    for (std::size_t i = 0; i < a.size(); ++i) {
        result[i] = a[i] * b[i];
    }

    return result;
}

Vector activate(const Vector& values, bool use_sigmoid) {

    Vector result;

    for (double value : values) {
        result.push_back(
            use_sigmoid ? sigmoid(value) : tanh_activation(value)
        );
    }

    return result;
}

Vector zeros(std::size_t size) {
    return Vector(size, 0.0);
}

void print_vector(const std::string& name, const Vector& values) {

    std::cout << name << ": ";

    for (double value : values) {
        std::cout << std::fixed << std::setprecision(4)
                  << value << " ";
    }

    std::cout << '\n';
}

// ============================================================
// 2. Gate parameters
// ============================================================

struct GateParameters {
    Matrix input_weights;
    Matrix recurrent_weights;
    Vector bias;
};

struct GRUParameters {
    GateParameters reset;
    GateParameters update;
    GateParameters candidate;
};

struct LSTMParameters {
    GateParameters forget;
    GateParameters input;
    GateParameters output;
    GateParameters candidate;
};

void validate_gate(
    const GateParameters& parameters,
    std::size_t input_size,
    std::size_t hidden_size
) {

    validate_matrix(
        parameters.input_weights,
        hidden_size,
        input_size,
        "Input weights"
    );

    validate_matrix(
        parameters.recurrent_weights,
        hidden_size,
        hidden_size,
        "Recurrent weights"
    );

    validate_vector(parameters.bias, "Bias");

    if (parameters.bias.size() != hidden_size) {
        throw std::invalid_argument("Bias dimension mismatch.");
    }
}

Vector calculate_gate(
    const GateParameters& parameters,
    const Vector& input,
    const Vector& hidden,
    bool use_sigmoid
) {

    Vector input_part = matrix_vector(
        parameters.input_weights,
        input
    );

    Vector recurrent_part = matrix_vector(
        parameters.recurrent_weights,
        hidden
    );

    Vector combined = add(
        add(input_part, recurrent_part),
        parameters.bias
    );

    return activate(combined, use_sigmoid);
}

// ============================================================
// 3. GRU model
// ============================================================

struct GRUResult {
    Vector reset_gate;
    Vector update_gate;
    Vector candidate;
    Vector hidden;
};

class GRUCell {

private:

    std::size_t input_size;
    std::size_t hidden_size;
    GRUParameters parameters;

public:

    GRUCell(
        std::size_t input_dimension,
        std::size_t hidden_dimension,
        GRUParameters model_parameters
    )
        : input_size(input_dimension),
          hidden_size(hidden_dimension),
          parameters(std::move(model_parameters)) {

        if (input_size == 0 || hidden_size == 0) {
            throw std::invalid_argument(
                "GRU dimensions must be positive."
            );
        }

        validate_gate(parameters.reset, input_size, hidden_size);
        validate_gate(parameters.update, input_size, hidden_size);
        validate_gate(parameters.candidate, input_size, hidden_size);
    }

    GRUResult forward(
        const Vector& input,
        const Vector& previous_hidden
    ) const {

        validate_vector(input, "GRU input");
        validate_vector(previous_hidden, "GRU hidden state");

        if (
            input.size() != input_size ||
            previous_hidden.size() != hidden_size
        ) {
            throw std::invalid_argument(
                "GRU input dimensions are invalid."
            );
        }

        Vector reset_gate = calculate_gate(
            parameters.reset,
            input,
            previous_hidden,
            true
        );

        Vector update_gate = calculate_gate(
            parameters.update,
            input,
            previous_hidden,
            true
        );

        Vector input_part = matrix_vector(
            parameters.candidate.input_weights,
            input
        );

        Vector recurrent_part = matrix_vector(
            parameters.candidate.recurrent_weights,
            previous_hidden
        );

        // Reset gate controls the recurrent contribution
        // to the candidate state.

        Vector candidate_input(hidden_size);

        for (std::size_t i = 0; i < hidden_size; ++i) {

            candidate_input[i] =
                input_part[i]
                + reset_gate[i] * recurrent_part[i]
                + parameters.candidate.bias[i];
        }

        Vector candidate = activate(candidate_input, false);

        // Update gate interpolates old and candidate states.

        Vector hidden(hidden_size);

        for (std::size_t i = 0; i < hidden_size; ++i) {

            hidden[i] =
                (1.0 - update_gate[i]) * candidate[i]
                + update_gate[i] * previous_hidden[i];
        }

        return {
            reset_gate,
            update_gate,
            candidate,
            hidden
        };
    }

    std::size_t parameter_count() const {

        std::size_t total = 0;

        auto count = [&](const GateParameters& gate) {

            for (const auto& row : gate.input_weights) {
                total += row.size();
            }

            for (const auto& row : gate.recurrent_weights) {
                total += row.size();
            }

            total += gate.bias.size();
        };

        count(parameters.reset);
        count(parameters.update);
        count(parameters.candidate);

        return total;
    }
};

// ============================================================
// 4. LSTM model
// ============================================================

struct LSTMResult {
    Vector forget_gate;
    Vector input_gate;
    Vector output_gate;
    Vector candidate;
    Vector cell_state;
    Vector hidden;
};

class LSTMCell {

private:

    std::size_t input_size;
    std::size_t hidden_size;
    LSTMParameters parameters;

public:

    LSTMCell(
        std::size_t input_dimension,
        std::size_t hidden_dimension,
        LSTMParameters model_parameters
    )
        : input_size(input_dimension),
          hidden_size(hidden_dimension),
          parameters(std::move(model_parameters)) {

        if (input_size == 0 || hidden_size == 0) {
            throw std::invalid_argument(
                "LSTM dimensions must be positive."
            );
        }

        validate_gate(parameters.forget, input_size, hidden_size);
        validate_gate(parameters.input, input_size, hidden_size);
        validate_gate(parameters.output, input_size, hidden_size);
        validate_gate(parameters.candidate, input_size, hidden_size);
    }

    LSTMResult forward(
        const Vector& input,
        const Vector& previous_hidden,
        const Vector& previous_cell
    ) const {

        validate_vector(input, "LSTM input");
        validate_vector(previous_hidden, "LSTM hidden");
        validate_vector(previous_cell, "LSTM cell");

        if (
            input.size() != input_size ||
            previous_hidden.size() != hidden_size ||
            previous_cell.size() != hidden_size
        ) {
            throw std::invalid_argument(
                "LSTM dimensions are invalid."
            );
        }

        Vector forget_gate = calculate_gate(
            parameters.forget,
            input,
            previous_hidden,
            true
        );

        Vector input_gate = calculate_gate(
            parameters.input,
            input,
            previous_hidden,
            true
        );

        Vector output_gate = calculate_gate(
            parameters.output,
            input,
            previous_hidden,
            true
        );

        Vector candidate = calculate_gate(
            parameters.candidate,
            input,
            previous_hidden,
            false
        );

        Vector cell_state(hidden_size);

        for (std::size_t i = 0; i < hidden_size; ++i) {

            cell_state[i] =
                forget_gate[i] * previous_cell[i]
                + input_gate[i] * candidate[i];
        }

        Vector hidden(hidden_size);

        for (std::size_t i = 0; i < hidden_size; ++i) {

            hidden[i] =
                output_gate[i] * std::tanh(cell_state[i]);
        }

        return {
            forget_gate,
            input_gate,
            output_gate,
            candidate,
            cell_state,
            hidden
        };
    }

    std::size_t parameter_count() const {

        std::size_t total = 0;

        auto count = [&](const GateParameters& gate) {

            for (const auto& row : gate.input_weights) {
                total += row.size();
            }

            for (const auto& row : gate.recurrent_weights) {
                total += row.size();
            }

            total += gate.bias.size();
        };

        count(parameters.forget);
        count(parameters.input);
        count(parameters.output);
        count(parameters.candidate);

        return total;
    }
};

// ============================================================
// 5. Deterministic parameter initialization
// ============================================================

GateParameters make_gate(
    std::size_t input_size,
    std::size_t hidden_size,
    double scale
) {

    GateParameters parameters;

    parameters.input_weights.resize(hidden_size);
    parameters.recurrent_weights.resize(hidden_size);
    parameters.bias.resize(hidden_size);

    for (std::size_t i = 0; i < hidden_size; ++i) {

        parameters.input_weights[i].resize(input_size);
        parameters.recurrent_weights[i].resize(hidden_size);

        for (std::size_t j = 0; j < input_size; ++j) {

            parameters.input_weights[i][j] =
                scale * std::sin((i + 1) * (j + 2) * 0.4);
        }

        for (std::size_t j = 0; j < hidden_size; ++j) {

            parameters.recurrent_weights[i][j] =
                scale * std::cos((i + 2) * (j + 1) * 0.3);
        }

        parameters.bias[i] = 0.05 * i;
    }

    return parameters;
}

GRUParameters make_gru_parameters(
    std::size_t input_size,
    std::size_t hidden_size
) {

    return {
        make_gate(input_size, hidden_size, 0.5),
        make_gate(input_size, hidden_size, 0.5),
        make_gate(input_size, hidden_size, 0.5)
    };
}

LSTMParameters make_lstm_parameters(
    std::size_t input_size,
    std::size_t hidden_size
) {

    return {
        make_gate(input_size, hidden_size, 0.4),
        make_gate(input_size, hidden_size, 0.4),
        make_gate(input_size, hidden_size, 0.4),
        make_gate(input_size, hidden_size, 0.4)
    };
}

// ============================================================
// 6. Sequential inference
// ============================================================

void demonstrate_gru(const GRUCell& model) {

    std::cout << "\nGRU INFERENCE\n";

    const std::vector<Vector> sequence = {
        {1.0, 0.2},
        {0.5, 0.8},
        {0.1, 0.9},
        {0.7, 0.3}
    };

    Vector hidden(3, 0.0);

    for (std::size_t step = 0; step < sequence.size(); ++step) {

        GRUResult result = model.forward(sequence[step], hidden);

        hidden = result.hidden;

        std::cout << "\nStep " << step + 1 << '\n';

        print_vector("Reset gate", result.reset_gate);
        print_vector("Update gate", result.update_gate);
        print_vector("Candidate", result.candidate);
        print_vector("Hidden state", result.hidden);
    }
}

void demonstrate_lstm(const LSTMCell& model) {

    std::cout << "\nLSTM INFERENCE\n";

    const std::vector<Vector> sequence = {
        {1.0, 0.2},
        {0.5, 0.8},
        {0.1, 0.9},
        {0.7, 0.3}
    };

    Vector hidden(3, 0.0);
    Vector cell(3, 0.0);

    for (std::size_t step = 0; step < sequence.size(); ++step) {

        LSTMResult result = model.forward(
            sequence[step],
            hidden,
            cell
        );

        hidden = result.hidden;
        cell = result.cell_state;

        std::cout << "\nStep " << step + 1 << '\n';

        print_vector("Forget gate", result.forget_gate);
        print_vector("Input gate", result.input_gate);
        print_vector("Output gate", result.output_gate);
        print_vector("Cell state", result.cell_state);
        print_vector("Hidden state", result.hidden);
    }
}

// ============================================================
// 7. Application entry point
// ============================================================

int main() {

    try {

        constexpr std::size_t input_size = 2;
        constexpr std::size_t hidden_size = 3;

        GRUCell gru(
            input_size,
            hidden_size,
            make_gru_parameters(input_size, hidden_size)
        );

        LSTMCell lstm(
            input_size,
            hidden_size,
            make_lstm_parameters(input_size, hidden_size)
        );

        demonstrate_gru(gru);
        demonstrate_lstm(lstm);

        std::cout << "\nPARAMETER COMPARISON\n";

        std::cout
            << "GRU parameters: "
            << gru.parameter_count()
            << '\n';

        std::cout
            << "LSTM parameters: "
            << lstm.parameter_count()
            << '\n';

        // Test invalid dimensions.
        try {

            gru.forward({1.0}, {0.0, 0.0, 0.0});

        } catch (const std::invalid_argument& error) {

            std::cout
                << "\nExpected validation error: "
                << error.what()
                << '\n';
        }

        std::cout << "\nExecution completed successfully.\n";

    } catch (const std::exception& error) {

        std::cerr << "Fatal error: " << error.what() << '\n';

        return 1;
    }

    return 0;
}
