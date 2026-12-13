#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

/*
 * LLM Fine-Tuning Readiness Analyzer
 * C++17, standard library only.
 *
 * Input format: UTF-8 TSV
 * Required columns: instruction, input, output
 *
 * Modes:
 * full, instruction, sft
 */

namespace fs = std::filesystem;

constexpr std::uintmax_t MAX_FILE_SIZE = 500ULL * 1024 * 1024;
constexpr std::size_t MAX_FIELD_LENGTH = 100000;

struct Config {
    std::string dataset;
    std::string mode = "sft";
    std::uint64_t parameters = 7000000000ULL;
    std::uint64_t epochs = 3;
    std::uint64_t batchSize = 4;
    std::uint64_t sequenceLength = 2048;
    double validationPercent = 20.0;
    std::string report;
};

struct Record {
    std::string instruction;
    std::string input;
    std::string output;
    std::size_t line;
};

struct Rejection {
    std::size_t line;
    std::string reason;
};

struct Result {
    std::vector<std::uint64_t> tokens;
    std::vector<Rejection> rejected;
    std::uint64_t duplicates = 0;
    std::uint64_t totalTokens = 0;
    std::uint64_t instructionTokens = 0;
    std::uint64_t outputTokens = 0;
};

std::uint64_t parsePositive(const std::string& value) {
    std::size_t position = 0;

    unsigned long long number = std::stoull(value, &position);

    if (position != value.size() || number == 0) {
        throw std::invalid_argument("Expected a positive integer.");
    }

    return number;
}

Config parseArguments(int argc, char* argv[]) {
    Config config;

    if (argc < 2) {
        throw std::invalid_argument(
            "Usage: finetune dataset.tsv [--mode sft]"
        );
    }

    config.dataset = argv[1];

    for (int i = 2; i < argc; ++i) {
        std::string option = argv[i];

        if (i + 1 >= argc) {
            throw std::invalid_argument("Missing option value: " + option);
        }

        std::string value = argv[++i];

        if (option == "--mode") {
            config.mode = value;
        } else if (option == "--parameters") {
            config.parameters = parsePositive(value);
        } else if (option == "--epochs") {
            config.epochs = parsePositive(value);
        } else if (option == "--batch-size") {
            config.batchSize = parsePositive(value);
        } else if (option == "--sequence-length") {
            config.sequenceLength = parsePositive(value);
        } else if (option == "--validation-percent") {
            config.validationPercent = std::stod(value);
        } else if (option == "--report") {
            config.report = value;
        } else {
            throw std::invalid_argument("Unknown option: " + option);
        }
    }

    if (config.mode != "full" &&
        config.mode != "instruction" &&
        config.mode != "sft") {
        throw std::invalid_argument("Invalid fine-tuning mode.");
    }

    if (!std::isfinite(config.validationPercent) ||
        config.validationPercent < 1 ||
        config.validationPercent > 49) {
        throw std::invalid_argument(
            "Validation percentage must be between 1 and 49."
        );
    }

    return config;
}

std::vector<std::string> splitTSV(const std::string& line) {
    std::vector<std::string> fields;
    std::stringstream stream(line);
    std::string field;

    while (std::getline(stream, field, '\t')) {
        fields.push_back(field);
    }

    if (!line.empty() && line.back() == '\t') {
        fields.emplace_back();
    }

    return fields;
}

std::uint64_t estimateTokens(const std::string& text) {
    return std::max<std::uint64_t>(
        1,
        (text.size() + 3) / 4
    );
}

std::string fingerprint(const Record& record) {
    return record.instruction + '\x1f' +
           record.input + '\x1f' +
           record.output;
}

std::string escapeJSON(const std::string& value) {
    std::ostringstream out;

    for (unsigned char c : value) {
        switch (c) {
            case '"': out << "\\\""; break;
            case '\\': out << "\\\\"; break;
            case '\n': out << "\\n"; break;
            case '\r': out << "\\r"; break;
            case '\t': out << "\\t"; break;
            default:
                if (c < 32) {
                    out << "\\u"
                        << std::hex << std::setw(4)
                        << std::setfill('0')
                        << static_cast<int>(c)
                        << std::dec;
                } else {
                    out << static_cast<char>(c);
                }
        }
    }

    return out.str();
}

Result analyze(const Config& config) {
    fs::path datasetPath = fs::absolute(config.dataset);

    if (!fs::exists(datasetPath) || !fs::is_regular_file(datasetPath)) {
        throw std::runtime_error("Dataset is not a regular file.");
    }

    if (fs::file_size(datasetPath) > MAX_FILE_SIZE) {
        throw std::runtime_error("Dataset exceeds 500 MB.");
    }

    std::ifstream file(datasetPath);

    if (!file) {
        throw std::runtime_error("Cannot open dataset.");
    }

    std::string header;

    if (!std::getline(file, header)) {
        throw std::runtime_error("Empty dataset.");
    }

    if (!header.empty() && header.back() == '\r') {
        header.pop_back();
    }

    auto headers = splitTSV(header);

    auto findColumn = [&](const std::string& name) {
        auto it = std::find(headers.begin(), headers.end(), name);

        if (it == headers.end()) {
            throw std::runtime_error("Missing TSV column: " + name);
        }

        return static_cast<std::size_t>(
            std::distance(headers.begin(), it)
        );
    };

    const auto instructionIndex = findColumn("instruction");
    const auto inputIndex = findColumn("input");
    const auto outputIndex = findColumn("output");

    Result result;
    std::unordered_set<std::string> seen;

    std::string line;
    std::size_t lineNumber = 1;

    while (std::getline(file, line)) {
        ++lineNumber;

        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }

        if (line.empty()) continue;

        auto columns = splitTSV(line);

        if (columns.size() != headers.size()) {
            result.rejected.push_back({
                lineNumber, "Incorrect TSV column count"
            });
            continue;
        }

        Record record{
            columns[instructionIndex],
            columns[inputIndex],
            columns[outputIndex],
            lineNumber
        };

        auto trim = [](std::string& value) {
            auto first = value.find_first_not_of(" \t\r\n");
            if (first == std::string::npos) {
                value.clear();
                return;
            }

            auto last = value.find_last_not_of(" \t\r\n");
            value = value.substr(first, last - first + 1);
        };

        trim(record.instruction);
        trim(record.input);
        trim(record.output);

        if (record.instruction.empty() || record.output.empty()) {
            result.rejected.push_back({
                lineNumber, "Missing instruction or output"
            });
            continue;
        }

        if (record.instruction.size() > MAX_FIELD_LENGTH ||
            record.input.size() > MAX_FIELD_LENGTH ||
            record.output.size() > MAX_FIELD_LENGTH) {
            result.rejected.push_back({
                lineNumber, "Field exceeds maximum length"
            });
            continue;
        }

        std::string key = fingerprint(record);

        if (!seen.insert(key).second) {
            ++result.duplicates;
            continue;
        }

        std::string prompt = record.instruction;

        if (!record.input.empty()) {
            prompt += "\n" + record.input;
        }

        std::string trainingText = prompt;

        if (config.mode != "instruction") {
            trainingText += "\n" + record.output;
        }

        auto tokens = estimateTokens(trainingText);

        if (tokens > config.sequenceLength) {
            result.rejected.push_back({
                lineNumber, "Sequence length exceeds configured limit"
            });
            continue;
        }

        result.tokens.push_back(tokens);
        result.totalTokens += tokens;
        result.instructionTokens += estimateTokens(record.instruction);
        result.outputTokens += estimateTokens(record.output);
    }

    if (result.tokens.size() < 2) {
        throw std::runtime_error(
            "At least two unique valid records are required."
        );
    }

    return result;
}

std::string createJSON(
    const Config& config,
    const Result& result,
    const std::string& dataset
) {
    const std::uint64_t total = result.tokens.size();

    const auto validation = std::max<std::uint64_t>(
        1,
        static_cast<std::uint64_t>(
            std::round(total * config.validationPercent / 100.0)
        )
    );

    if (validation >= total) {
        throw std::runtime_error("Training split is empty.");
    }

    const auto training = total - validation;
    const auto steps =
        (training + config.batchSize - 1) / config.batchSize;

    const long double parameterGB =
        static_cast<long double>(config.parameters) * 4 / 1e9;

    const long double memoryGB =
        static_cast<long double>(config.parameters) * 16 / 1e9;

    double average =
        static_cast<double>(result.totalTokens) / total;

    std::ostringstream json;

    json << std::fixed << std::setprecision(3);

    json << "{\n"
         << "  \"project\": \"LLM Fine-Tuning Readiness Analyzer\",\n"
         << "  \"mode\": \"" << config.mode << "\",\n"
         << "  \"dataset\": \"" << escapeJSON(dataset) << "\",\n"
         << "  \"datasetAnalysis\": {\n"
         << "    \"uniqueValidRecords\": " << total << ",\n"
         << "    \"trainingRecords\": " << training << ",\n"
         << "    \"validationRecords\": " << validation << ",\n"
         << "    \"rejectedRecords\": " << result.rejected.size() << ",\n"
         << "    \"duplicateRecords\": " << result.duplicates << ",\n"
         << "    \"rejectionDetails\": [";

    for (std::size_t i = 0; i < result.rejected.size(); ++i) {
        const auto& item = result.rejected[i];

        if (i) json << ",";

        json << "\n      {\"line\": " << item.line
             << ", \"reason\": \""
             << escapeJSON(item.reason) << "\"}";
    }

    json << "\n    ]\n  },\n"
         << "  \"tokenAnalysis\": {\n"
         << "    \"estimatedTotalTokens\": " << result.totalTokens << ",\n"
         << "    \"instructionTokens\": " << result.instructionTokens << ",\n"
         << "    \"outputTokens\": " << result.outputTokens << ",\n"
         << "    \"averageTokensPerRecord\": " << average << "\n"
         << "  },\n"
         << "  \"trainingPlan\": {\n"
         << "    \"epochs\": " << config.epochs << ",\n"
         << "    \"batchSize\": " << config.batchSize << ",\n"
         << "    \"sequenceLength\": " << config.sequenceLength << ",\n"
         << "    \"stepsPerEpoch\": " << steps << ",\n"
         << "    \"totalOptimizerSteps\": "
         << steps * config.epochs << ",\n"
         << "    \"parameters\": " << config.parameters << ",\n"
         << "    \"parameterStorageGB\": " << parameterGB << ",\n"
         << "    \"estimatedTrainingMemoryGB\": " << memoryGB << ",\n"
         << "    \"memoryNote\": \"FP32 Adam estimate; excludes activations, "
            "temporary buffers and framework overhead.\"\n"
         << "  },\n"
         << "  \"recommendations\": [\n"
         << "    \"Full fine-tuning updates all model parameters.\",\n"
         << "    \"Instruction tuning improves instruction following.\",\n"
         << "    \"SFT uses labeled input-output demonstrations.\",\n"
         << "    \"Consider LoRA or QLoRA for limited GPU memory.\",\n"
         << "    \"Monitor validation loss for overfitting.\"\n"
         << "  ]\n"
         << "}\n";

    return json.str();
}

int main(int argc, char* argv[]) {
    try {
        Config config = parseArguments(argc, argv);

        Result result = analyze(config);

        std::string output = createJSON(
            config,
            result,
            fs::absolute(config.dataset).string()
        );

        if (!config.report.empty()) {
            if (fs::exists(config.report)) {
                throw std::runtime_error(
                    "Report already exists; refusing to overwrite."
                );
            }

            std::ofstream report(config.report);

            if (!report) {
                throw std::runtime_error("Cannot create report.");
            }

            report << output;
        }

        std::cout << output;

        return 0;

    } catch (const std::exception& error) {
        std::cerr << "ERROR: " << error.what() << '\n';
        return 1;
    }
}
