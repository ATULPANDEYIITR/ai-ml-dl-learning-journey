#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>

using namespace std;

struct TrainingConfig {
    uint64_t datasetTokens = 1000000000ULL;
    uint64_t modelParameters = 7000000000ULL;
    uint64_t sequenceLength = 2048;
    uint64_t batchSequences = 512;
    uint64_t epochs = 1;
    double peakGpuTflops = 312.0;
    double utilization = 0.45;
    uint64_t gpuCount = 8;
};

struct TrainingEstimate {
    long double trainingTokens;
    long double sequencesPerEpoch;
    long double totalSequences;
    long double nextTokenTargets;
    long double optimizationSteps;
    long double estimatedFlops;
    long double wallClockSeconds;
    long double wallClockHours;
    long double totalGpuHours;
};

uint64_t parseUnsigned(const string& value, const string& name) {
    if (value.empty() || value.front() == '-') {
        throw invalid_argument(name + " must be a positive integer.");
    }

    size_t position = 0;

    unsigned long long parsed;

    try {
        parsed = stoull(value, &position);
    } catch (...) {
        throw invalid_argument("Invalid integer for " + name);
    }

    if (position != value.size() || parsed == 0) {
        throw invalid_argument(name + " must be a positive integer.");
    }

    return static_cast<uint64_t>(parsed);
}

double parseDouble(const string& value, const string& name) {
    size_t position = 0;
    double parsed;

    try {
        parsed = stod(value, &position);
    } catch (...) {
        throw invalid_argument("Invalid number for " + name);
    }

    if (position != value.size() || !isfinite(parsed)) {
        throw invalid_argument(name + " must be finite.");
    }

    return parsed;
}

void validate(const TrainingConfig& config) {
    if (
        config.datasetTokens < config.sequenceLength
    ) {
        throw invalid_argument(
            "Dataset must contain at least one complete sequence."
        );
    }

    if (
        !isfinite(config.peakGpuTflops) ||
        config.peakGpuTflops <= 0
    ) {
        throw invalid_argument(
            "GPU TFLOPS must be positive and finite."
        );
    }

    if (
        !isfinite(config.utilization) ||
        config.utilization <= 0 ||
        config.utilization > 1
    ) {
        throw invalid_argument(
            "GPU utilization must be between 0 and 1."
        );
    }
}

long double ceilDivide(uint64_t a, uint64_t b) {
    return static_cast<long double>(a / b + (a % b != 0));
}

TrainingEstimate estimatePretraining(
    const TrainingConfig& config
) {
    validate(config);

    const long double sequencesPerEpoch =
        ceilDivide(
            config.datasetTokens,
            config.sequenceLength
        );

    const long double totalSequences =
        sequencesPerEpoch * config.epochs;

    const long double trainingTokens =
        static_cast<long double>(config.datasetTokens) *
        config.epochs;

    const long double nextTokenTargets =
        (
            static_cast<long double>(config.datasetTokens)
            - sequencesPerEpoch
        ) * config.epochs;

    const long double optimizationSteps =
        ceil(totalSequences / config.batchSequences);

    // Approximate dense-transformer training cost.
    const long double estimatedFlops =
        6.0L * config.modelParameters * trainingTokens;

    const long double effectiveClusterFlops =
        config.peakGpuTflops *
        1.0e12L *
        config.utilization *
        config.gpuCount;

    const long double wallClockSeconds =
        estimatedFlops / effectiveClusterFlops;

    const long double wallClockHours =
        wallClockSeconds / 3600.0L;

    const long double totalGpuHours =
        wallClockHours * config.gpuCount;

    return {
        trainingTokens,
        sequencesPerEpoch,
        totalSequences,
        nextTokenTargets,
        optimizationSteps,
        estimatedFlops,
        wallClockSeconds,
        wallClockHours,
        totalGpuHours
    };
}

void printReport(
    const TrainingConfig& config,
    const TrainingEstimate& result
) {
    cout << "\n" << string(65, '=') << "\n";
    cout << "             LLM PRETRAINING COMPUTE REPORT\n";
    cout << string(65, '=') << "\n";

    cout << "\nMODEL CONFIGURATION\n";

    cout << "Model parameters       : "
         << config.modelParameters << "\n";

    cout << "Dataset tokens         : "
         << config.datasetTokens << "\n";

    cout << "Sequence length        : "
         << config.sequenceLength << "\n";

    cout << "Sequences per batch    : "
         << config.batchSequences << "\n";

    cout << "Training epochs        : "
         << config.epochs << "\n";

    cout << "GPU count              : "
         << config.gpuCount << "\n";

    cout << "Peak GPU TFLOPS        : "
         << config.peakGpuTflops << "\n";

    cout << "GPU utilization        : "
         << config.utilization * 100 << "%\n";

    cout << "\nDATASET AND TRAINING\n";

    cout << "Total training tokens  : "
         << result.trainingTokens << "\n";

    cout << "Sequences per epoch    : "
         << result.sequencesPerEpoch << "\n";

    cout << "Total sequences        : "
         << result.totalSequences << "\n";

    cout << "Next-token targets     : "
         << result.nextTokenTargets << "\n";

    cout << "Optimization steps     : "
         << result.optimizationSteps << "\n";

    cout << "\nCOMPUTE REQUIREMENTS\n";

    cout << scientific << setprecision(4);

    cout << "Estimated FLOPs        : "
         << result.estimatedFlops << "\n";

    cout << fixed << setprecision(4);

    cout << "Wall-clock seconds     : "
         << result.wallClockSeconds << "\n";

    cout << "Wall-clock hours       : "
         << result.wallClockHours << "\n";

    cout << "Total GPU-hours        : "
         << result.totalGpuHours << "\n";

    cout << "\nASSUMPTIONS\n";
    cout << "- Dense-transformer training approximation: 6 * P * D.\n";
    cout << "- Independent sequence padding or truncation.\n";
    cout << "- GPU utilization reflects effective hardware performance.\n";
    cout << "- Communication and data-loading overhead are excluded.\n";

    cout << string(65, '=') << "\n";
}

void parseArguments(
    int argc,
    char* argv[],
    TrainingConfig& config
) {
    const unordered_map<string, string> mappings = {
        {"--dataset-tokens", "datasetTokens"},
        {"--parameters", "modelParameters"},
        {"--sequence-length", "sequenceLength"},
        {"--batch-sequences", "batchSequences"},
        {"--epochs", "epochs"},
        {"--gpu-tflops", "peakGpuTflops"},
        {"--utilization", "utilization"},
        {"--gpus", "gpuCount"}
    };

    for (int i = 1; i < argc; i += 2) {
        string key = argv[i];

        auto it = mappings.find(key);

        if (it == mappings.end()) {
            throw invalid_argument("Unknown argument: " + key);
        }

        if (i + 1 >= argc) {
            throw invalid_argument("Missing value for " + key);
        }

        const string value = argv[i + 1];
        const string field = it->second;

        if (field == "peakGpuTflops") {
            config.peakGpuTflops =
                parseDouble(value, field);
        } else if (field == "utilization") {
            config.utilization =
                parseDouble(value, field);
        } else if (field == "datasetTokens") {
            config.datasetTokens =
                parseUnsigned(value, field);
        } else if (field == "modelParameters") {
            config.modelParameters =
                parseUnsigned(value, field);
        } else if (field == "sequenceLength") {
            config.sequenceLength =
                parseUnsigned(value, field);
        } else if (field == "batchSequences") {
            config.batchSequences =
                parseUnsigned(value, field);
        } else if (field == "epochs") {
            config.epochs =
                parseUnsigned(value, field);
        } else if (field == "gpuCount") {
            config.gpuCount =
                parseUnsigned(value, field);
        }
    }
}

int main(int argc, char* argv[]) {
    try {
        TrainingConfig config;

        parseArguments(argc, argv, config);

        const TrainingEstimate result =
            estimatePretraining(config);

        printReport(config, result);

        return EXIT_SUCCESS;

    } catch (const exception& error) {
        cerr << "Configuration error: "
             << error.what() << "\n";

        return EXIT_FAILURE;
    }
}
