#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

/*
 * C++17 RNN Gradient Stability Engine.
 *
 * Implements:
 * - Recurrent network forward propagation.
 * - Backpropagation through time.
 * - Gradient norm analysis.
 * - Global norm clipping.
 * - Protected training updates.
 * - Merge-like eligibility evaluation for numerical stability:
 *   a training update is committed only when every required
 *   numerical condition passes.
 *
 * Compile:
 * g++ -std=c++17 -O2 -Wall -Wextra -pedantic rnn_stability.cpp -o rnn_stability
 */

enum class GradientCondition {
    Vanishing,
    Stable,
    Exploding,
    Invalid
};

enum class UpdateStatus {
    Accepted,
    Clipped,
    Rejected
};

std::string toString(GradientCondition condition) {
    switch (condition) {
        case GradientCondition::Vanishing:
            return "VANISHING";
        case GradientCondition::Stable:
            return "STABLE";
        case GradientCondition::Exploding:
            return "EXPLODING";
        default:
            return "INVALID";
    }
}

struct RNNParameters {
    double inputWeight = 0.4;
    double recurrentWeight = 0.85;
    double bias = 0.0;
    double learningRate = 0.01;
    double clippingThreshold = 0.5;

    void validate() const {
        const double values[] = {
            inputWeight,
            recurrentWeight,
            bias,
            learningRate,
            clippingThreshold
        };

        for (double value : values) {
            if (!std::isfinite(value)) {
                throw std::invalid_argument(
                    "Parameters must be finite."
                );
            }
        }

        if (learningRate <= 0 || clippingThreshold <= 0) {
            throw std::invalid_argument(
                "Learning rate and clipping threshold must be positive."
            );
        }
    }
};

struct RecurrentStep {
    double input;
    double previousState;
    double state;
    double derivative;
};

struct Gradients {
    double inputWeight = 0;
    double recurrentWeight = 0;
    double bias = 0;

    double norm() const {
        // hypot reduces intermediate overflow compared with
        // directly summing squared components.
        return std::hypot(
            std::hypot(inputWeight, recurrentWeight),
            bias
        );
    }

    bool finite() const {
        return std::isfinite(inputWeight)
            && std::isfinite(recurrentWeight)
            && std::isfinite(bias);
    }
};

struct Diagnostic {
    double norm;
    GradientCondition condition;
};

struct UpdateResult {
    UpdateStatus status;
    Diagnostic diagnostic;
    double loss;
};

class RecurrentNetwork {
private:
    RNNParameters parameters;
    std::vector<RecurrentStep> cache;

    static double activate(double value) {
        if (!std::isfinite(value)) {
            throw std::overflow_error(
                "Invalid activation input."
            );
        }

        return std::tanh(value);
    }

public:
    explicit RecurrentNetwork(
        const RNNParameters& config
    ) : parameters(config) {
        parameters.validate();
    }

    double forward(const std::vector<double>& inputs) {
        if (inputs.empty()) {
            throw std::invalid_argument(
                "Input sequence cannot be empty."
            );
        }

        if (inputs.size() > 100000) {
            throw std::invalid_argument(
                "Sequence exceeds supported maximum length."
            );
        }

        cache.clear();
        cache.reserve(inputs.size());

        double state = 0.0;

        for (double input : inputs) {
            if (!std::isfinite(input)) {
                throw std::invalid_argument(
                    "Input must be finite."
                );
            }

            const double previous = state;

            const double z =
                parameters.inputWeight * input
                + parameters.recurrentWeight * previous
                + parameters.bias;

            state = activate(z);

            const double derivative = 1.0 - state * state;

            cache.push_back({
                input,
                previous,
                state,
                derivative
            });
        }

        return state;
    }

    Gradients backward(double target) const {
        if (cache.empty()) {
            throw std::logic_error(
                "Forward propagation must precede backward propagation."
            );
        }

        if (!std::isfinite(target)) {
            throw std::invalid_argument(
                "Target must be finite."
            );
        }

        double delta = cache.back().state - target;

        Gradients gradients;

        for (
            auto it = cache.rbegin();
            it != cache.rend();
            ++it
        ) {
            delta *= it->derivative;

            gradients.inputWeight += delta * it->input;
            gradients.recurrentWeight += delta * it->previousState;
            gradients.bias += delta;

            delta *= parameters.recurrentWeight;

            if (!gradients.finite() || !std::isfinite(delta)) {
                throw std::overflow_error(
                    "BPTT produced invalid gradients."
                );
            }
        }

        return gradients;
    }

    Diagnostic diagnose(const Gradients& gradients) const {
        if (!gradients.finite()) {
            return {
                std::numeric_limits<double>::infinity(),
                GradientCondition::Invalid
            };
        }

        const double magnitude = gradients.norm();

        GradientCondition condition;

        if (magnitude < 1e-5) {
            condition = GradientCondition::Vanishing;
        } else if (magnitude > 10.0) {
            condition = GradientCondition::Exploding;
        } else {
            condition = GradientCondition::Stable;
        }

        return {magnitude, condition};
    }

    Gradients clip(const Gradients& gradients) const {
        const double magnitude = gradients.norm();

        if (!std::isfinite(magnitude)) {
            throw std::overflow_error(
                "Cannot clip invalid gradient."
            );
        }

        if (magnitude <= parameters.clippingThreshold) {
            return gradients;
        }

        const double factor =
            parameters.clippingThreshold / magnitude;

        return {
            gradients.inputWeight * factor,
            gradients.recurrentWeight * factor,
            gradients.bias * factor
        };
    }

    void apply(const Gradients& gradients) {
        if (!gradients.finite()) {
            throw std::invalid_argument(
                "Cannot apply non-finite gradients."
            );
        }

        // Prepare new parameters before committing the update.
        RNNParameters candidate = parameters;

        candidate.inputWeight -=
            candidate.learningRate * gradients.inputWeight;

        candidate.recurrentWeight -=
            candidate.learningRate * gradients.recurrentWeight;

        candidate.bias -=
            candidate.learningRate * gradients.bias;

        candidate.validate();

        parameters = candidate;
    }

    UpdateResult train(
        const std::vector<double>& inputs,
        double target
    ) {
        const double prediction = forward(inputs);

        const double error = prediction - target;
        const double loss = 0.5 * error * error;

        const Gradients gradients = backward(target);
        const Diagnostic diagnostic = diagnose(gradients);

        if (diagnostic.condition == GradientCondition::Invalid) {
            return {
                UpdateStatus::Rejected,
                diagnostic,
                loss
            };
        }

        const bool needsClipping =
            diagnostic.norm > parameters.clippingThreshold;

        const Gradients safeGradients = clip(gradients);

        apply(safeGradients);

        return {
            needsClipping
                ? UpdateStatus::Clipped
                : UpdateStatus::Accepted,
            diagnostic,
            loss
        };
    }

    const RNNParameters& getParameters() const {
        return parameters;
    }
};

class GradientStabilityEngine {
public:
    static double recurrentProduct(
        double recurrentWeight,
        std::size_t sequenceLength,
        double activationDerivative = 1.0
    ) {
        if (
            !std::isfinite(recurrentWeight)
            || !std::isfinite(activationDerivative)
            || activationDerivative < 0
            || activationDerivative > 1
        ) {
            throw std::invalid_argument(
                "Invalid recurrent gradient parameters."
            );
        }

        const double factor =
            std::abs(recurrentWeight * activationDerivative);

        if (factor == 0 && sequenceLength > 0) {
            return 0.0;
        }

        const double exponent =
            static_cast<double>(sequenceLength)
            * std::log(factor == 0 ? 1.0 : factor);

        if (exponent > std::log(
            std::numeric_limits<double>::max()
        )) {
            return std::numeric_limits<double>::infinity();
        }

        if (exponent < std::log(
            std::numeric_limits<double>::min()
        )) {
            return 0.0;
        }

        return factor == 0
            ? 1.0
            : std::exp(exponent);
    }

    static void analyze(
        const std::vector<double>& weights,
        const std::vector<std::size_t>& lengths
    ) {
        std::cout
            << "\nRECURRENT GRADIENT ANALYSIS\n"
            << std::string(75, '-') << '\n';

        std::cout << std::scientific << std::setprecision(5);

        for (double weight : weights) {
            for (std::size_t length : lengths) {
                const double magnitude =
                    recurrentProduct(weight, length);

                std::string condition;

                if (magnitude < 1e-5) {
                    condition = "VANISHING";
                } else if (magnitude > 10.0) {
                    condition = "EXPLODING";
                } else {
                    condition = "STABLE";
                }

                std::cout
                    << "Weight=" << weight
                    << " Length=" << length
                    << " Gradient=" << magnitude
                    << " State=" << condition
                    << '\n';
            }
        }
    }
};

void runAssertions() {
    const double vanishing =
        GradientStabilityEngine::recurrentProduct(0.5, 20);

    const double exploding =
        GradientStabilityEngine::recurrentProduct(1.5, 20);

    if (!(vanishing < 1e-5)) {
        throw std::runtime_error(
            "Vanishing gradient assertion failed."
        );
    }

    if (!(exploding > 10.0)) {
        throw std::runtime_error(
            "Exploding gradient assertion failed."
        );
    }

    const double stable =
        GradientStabilityEngine::recurrentProduct(1.0, 20);

    if (std::abs(stable - 1.0) > 1e-10) {
        throw std::runtime_error(
            "Stable gradient assertion failed."
        );
    }

    RNNParameters config;
    config.clippingThreshold = 0.1;

    RecurrentNetwork network(config);

    network.forward({0.2, 0.4, 0.1});
    const Gradients gradients = network.backward(0.8);

    const Gradients clipped = network.clip(gradients);

    if (clipped.norm() > 0.100000001) {
        throw std::runtime_error(
            "Gradient clipping assertion failed."
        );
    }
}

int main() {
    try {
        runAssertions();

        RNNParameters parameters;
        parameters.recurrentWeight = 0.85;
        parameters.inputWeight = 0.4;
        parameters.learningRate = 0.01;
        parameters.clippingThreshold = 0.5;

        RecurrentNetwork network(parameters);

        const std::vector<double> sequence = {
            0.2, 0.4, 0.1, 0.3, -0.2,
            0.1, 0.5, -0.3, 0.2, 0.4
        };

        std::cout
            << "RNN TRAINING STABILITY ENGINE\n"
            << std::string(75, '=') << '\n';

        for (int epoch = 1; epoch <= 10; ++epoch) {
            const double target =
                epoch % 2 == 0 ? -0.5 : 0.5;

            const UpdateResult result =
                network.train(sequence, target);

            std::cout
                << "Epoch=" << epoch
                << " Loss=" << std::fixed
                << std::setprecision(7) << result.loss
                << " Gradient="
                << std::scientific
                << result.diagnostic.norm
                << " Condition="
                << toString(result.diagnostic.condition)
                << " Update="
                << (
                    result.status == UpdateStatus::Clipped
                    ? "CLIPPED"
                    : result.status == UpdateStatus::Accepted
                        ? "ACCEPTED"
                        : "REJECTED"
                )
                << '\n';
        }

        GradientStabilityEngine::analyze(
            {0.5, 0.9, 1.0, 1.1, 1.5},
            {5, 10, 20, 50, 100}
        );

        const auto& finalParameters = network.getParameters();

        std::cout
            << "\nFINAL PARAMETERS\n"
            << "Input weight: "
            << finalParameters.inputWeight << '\n'
            << "Recurrent weight: "
            << finalParameters.recurrentWeight << '\n'
            << "Bias: "
            << finalParameters.bias << '\n';

        std::cout << "\nAll assertions passed.\n";

    } catch (const std::exception& error) {
        std::cerr
            << "Execution failed: "
            << error.what() << '\n';

        return 1;
    }

    return 0;
}
