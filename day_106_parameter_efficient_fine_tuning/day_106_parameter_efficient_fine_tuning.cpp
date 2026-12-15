#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

/*
 * Parameter-Efficient Fine-Tuning Resource Estimator
 *
 * C++17 implementation.
 * Supports Full Fine-Tuning, LoRA, Adapters, and QLoRA.
 */

using namespace std;

using uint64 = uint64_t;

struct ModelConfig {
    uint64 inputDim;
    uint64 outputDim;
    uint64 rank;
    uint64 adapterDim;
};

struct PEFTResult {
    string method;
    uint64 totalParameters;
    uint64 trainableParameters;
    uint64 frozenParameters;
    int basePrecisionBits;

    uint64 baseMemoryBytes;
    uint64 trainableMemoryBytes;
    uint64 gradientMemoryBytes;
    uint64 optimizerMemoryBytes;
    uint64 totalMemoryBytes;

    double reductionPercentage;
};

uint64 safeMultiply(uint64 a, uint64 b) {
    if (a != 0 && b > numeric_limits<uint64>::max() / a) {
        throw overflow_error("Integer multiplication overflow.");
    }

    return a * b;
}

uint64 safeAdd(uint64 a, uint64 b) {
    if (b > numeric_limits<uint64>::max() - a) {
        throw overflow_error("Integer addition overflow.");
    }

    return a + b;
}

void validateConfig(const ModelConfig& config) {
    if (
        config.inputDim == 0 ||
        config.outputDim == 0 ||
        config.rank == 0 ||
        config.adapterDim == 0
    ) {
        throw invalid_argument("All dimensions must be positive.");
    }

    if (config.rank > min(config.inputDim, config.outputDim)) {
        throw invalid_argument("LoRA rank exceeds the smaller model dimension.");
    }

    if (config.adapterDim > config.outputDim) {
        throw invalid_argument("Adapter dimension exceeds output dimension.");
    }
}

class PEFTEstimator {
private:
    ModelConfig config;
    uint64 baseParameters;

public:
    explicit PEFTEstimator(const ModelConfig& cfg)
        : config(cfg), baseParameters(0) {

        validateConfig(config);

        baseParameters = safeMultiply(
            config.inputDim,
            config.outputDim
        );
    }

    PEFTResult estimate(const string& method) const {
        uint64 trainable = 0;
        int basePrecision = 32;

        const uint64 input = config.inputDim;
        const uint64 output = config.outputDim;

        if (method == "full") {
            trainable = baseParameters;
        }
        else if (method == "lora" || method == "qlora") {
            trainable = safeMultiply(
                config.rank,
                safeAdd(input, output)
            );

            if (method == "qlora") {
                basePrecision = 4;
            }
        }
        else if (method == "adapter") {
            const uint64 bottleneck = config.adapterDim;

            uint64 down = safeMultiply(input, bottleneck);
            uint64 up = safeMultiply(bottleneck, output);

            trainable = safeAdd(
                safeAdd(down, up),
                safeAdd(bottleneck, output)
            );
        }
        else {
            throw invalid_argument("Unsupported PEFT method: " + method);
        }

        if (trainable > baseParameters) {
            throw invalid_argument(
                "Trainable parameters exceed base parameters."
            );
        }

        uint64 frozen = baseParameters - trainable;

        uint64 baseMemory = safeMultiply(
            frozen,
            static_cast<uint64>(basePrecision)
        ) / 8;

        uint64 trainableMemory = safeMultiply(trainable, 4);
        uint64 gradientMemory = safeMultiply(trainable, 4);
        uint64 optimizerMemory = safeMultiply(trainable, 8);

        uint64 totalMemory = safeAdd(
            safeAdd(baseMemory, trainableMemory),
            safeAdd(gradientMemory, optimizerMemory)
        );

        double reduction =
            (1.0 - static_cast<double>(trainable) /
             static_cast<double>(baseParameters)) * 100.0;

        return {
            method,
            baseParameters,
            trainable,
            frozen,
            basePrecision,
            baseMemory,
            trainableMemory,
            gradientMemory,
            optimizerMemory,
            totalMemory,
            reduction
        };
    }

    vector<PEFTResult> compare() const {
        const array<string, 4> methods = {
            "full", "lora", "adapter", "qlora"
        };

        vector<PEFTResult> results;

        for (const auto& method : methods) {
            try {
                results.push_back(estimate(method));
            }
            catch (const exception& error) {
                cerr << "Skipping " << method << ": "
                     << error.what() << '\n';
            }
        }

        return results;
    }
};

string formatBytes(uint64 bytes) {
    static const array<string, 5> units = {
        "B", "KB", "MB", "GB", "TB"
    };

    double size = static_cast<double>(bytes);

    for (const auto& unit : units) {
        if (size < 1024.0 || unit == "TB") {
            ostringstream stream;
            stream << fixed << setprecision(2) << size << " " << unit;
            return stream.str();
        }

        size /= 1024.0;
    }

    return "Overflow";
}

void displayResults(const vector<PEFTResult>& results) {
    if (results.empty()) {
        cout << "No valid configurations available.\n";
        return;
    }

    cout << "\nPARAMETER-EFFICIENT FINE-TUNING COMPARISON\n";
    cout << string(95, '=') << '\n';

    cout << left
         << setw(12) << "METHOD"
         << right
         << setw(15) << "TRAINABLE"
         << setw(15) << "FROZEN"
         << setw(14) << "REDUCTION"
         << setw(20) << "EST. MEMORY"
         << '\n';

    cout << string(95, '-') << '\n';

    for (const auto& result : results) {
        cout << left << setw(12) << result.method
             << right
             << setw(15) << result.trainableParameters
             << setw(15) << result.frozenParameters
             << setw(13) << fixed << setprecision(2)
             << result.reductionPercentage << "%"
             << setw(20) << formatBytes(result.totalMemoryBytes)
             << '\n';
    }

    cout << string(95, '=') << '\n';

    for (const auto& result : results) {
        cout << "\n" << result.method << '\n';

        cout << "  Base weights:      "
             << formatBytes(result.baseMemoryBytes) << '\n';

        cout << "  Trainable weights: "
             << formatBytes(result.trainableMemoryBytes) << '\n';

        cout << "  Gradients:         "
             << formatBytes(result.gradientMemoryBytes) << '\n';

        cout << "  Adam states:       "
             << formatBytes(result.optimizerMemoryBytes) << '\n';

        cout << "  Total:             "
             << formatBytes(result.totalMemoryBytes) << '\n';
    }
}

uint64 parsePositiveInteger(const string& value) {
    if (value.empty() ||
        value.find_first_not_of("0123456789") != string::npos) {
        throw invalid_argument("Expected a positive integer.");
    }

    size_t consumed = 0;
    unsigned long long parsed = stoull(value, &consumed);

    if (consumed != value.size() || parsed == 0) {
        throw invalid_argument("Expected a positive integer.");
    }

    return static_cast<uint64>(parsed);
}

ModelConfig parseArguments(int argc, char* argv[]) {
    ModelConfig config = {4096, 4096, 8, 64};

    for (int i = 1; i < argc; i++) {
        if (i + 1 >= argc) {
            throw invalid_argument("Missing argument value.");
        }

        string key = argv[i];
        uint64 value = parsePositiveInteger(argv[++i]);

        if (key == "--input-dim") {
            config.inputDim = value;
        }
        else if (key == "--output-dim") {
            config.outputDim = value;
        }
        else if (key == "--rank") {
            config.rank = value;
        }
        else if (key == "--adapter-dim") {
            config.adapterDim = value;
        }
        else {
            throw invalid_argument("Unknown argument: " + key);
        }
    }

    return config;
}

int main(int argc, char* argv[]) {
    try {
        ModelConfig config = parseArguments(argc, argv);

        PEFTEstimator estimator(config);

        displayResults(estimator.compare());

        return 0;
    }
    catch (const exception& error) {
        cerr << "Configuration error: " << error.what() << '\n';
        return 1;
    }
}
