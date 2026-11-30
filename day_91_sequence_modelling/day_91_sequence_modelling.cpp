#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

/*
 * Sequence Modeling
 *
 * C++17 sequential-data processing and inference engine.
 *
 * Implements:
 * - Temporal event storage
 * - Sequence validation
 * - Sliding-window construction
 * - Temporal statistics
 * - Chronological dataset partitioning
 * - Token encoding
 * - Recurrent encoder-decoder inference
 * - Teacher forcing
 * - Greedy sequence generation
 * - Autoregressive forecasting
 * - Merge-free, deterministic evaluation
 *
 * Build:
 * g++ -std=c++17 -O2 sequence_modeling.cpp -o sequence_modeling
 */

namespace sequence {

class SequenceException : public std::runtime_error {
public:
    explicit SequenceException(const std::string& message)
        : std::runtime_error(message) {}
};

struct Observation {
    int id;
    long long timestamp;
    double value;
};

struct Window {
    std::vector<double> input;
    std::vector<double> target;
};

struct TemporalStatistics {
    double mean;
    double variance;
    double minimum;
    double maximum;
    double trend;
};

struct Forecast {
    std::vector<double> values;
};

enum class Partition {
    Training,
    Validation,
    Testing
};

struct DatasetSplit {
    std::vector<Observation> training;
    std::vector<Observation> validation;
    std::vector<Observation> testing;
};

class TemporalDataset {
private:
    std::vector<Observation> observations;

public:
    explicit TemporalDataset(
        std::vector<Observation> data
    ) : observations(std::move(data)) {

        if (observations.size() < 2) {
            throw SequenceException(
                "At least two observations are required."
            );
        }

        for (std::size_t i = 0; i < observations.size(); ++i) {
            const auto& item = observations[i];

            if (item.id < 0 ||
                item.timestamp < 0 ||
                !std::isfinite(item.value)) {
                throw SequenceException(
                    "Invalid observation."
                );
            }

            if (i > 0 &&
                item.timestamp <= observations[i - 1].timestamp) {
                throw SequenceException(
                    "Timestamps must be strictly increasing."
                );
            }
        }
    }

    const std::vector<Observation>& data() const {
        return observations;
    }

    std::vector<Window> createWindows(
        std::size_t windowSize,
        std::size_t horizon
    ) const {

        if (windowSize == 0 || horizon == 0) {
            throw SequenceException(
                "Window size and horizon must be positive."
            );
        }

        if (windowSize > observations.size() ||
            horizon > observations.size() - windowSize) {
            throw SequenceException(
                "Insufficient observations."
            );
        }

        std::vector<Window> windows;

        const std::size_t limit =
            observations.size() - windowSize - horizon + 1;

        for (std::size_t i = 0; i < limit; ++i) {
            Window window;

            for (std::size_t j = 0; j < windowSize; ++j) {
                window.input.push_back(
                    observations[i + j].value
                );
            }

            for (std::size_t j = 0; j < horizon; ++j) {
                window.target.push_back(
                    observations[i + windowSize + j].value
                );
            }

            windows.push_back(std::move(window));
        }

        return windows;
    }

    DatasetSplit split(
        double trainingRatio,
        double validationRatio
    ) const {

        if (trainingRatio <= 0 ||
            trainingRatio >= 1 ||
            validationRatio < 0 ||
            trainingRatio + validationRatio >= 1) {
            throw SequenceException("Invalid split ratios.");
        }

        const std::size_t count = observations.size();

        const std::size_t trainingEnd =
            static_cast<std::size_t>(
                count * trainingRatio
            );

        const std::size_t validationEnd =
            trainingEnd + static_cast<std::size_t>(
                count * validationRatio
            );

        if (trainingEnd == 0 || validationEnd >= count) {
            throw SequenceException(
                "Dataset too small for chronological split."
            );
        }

        DatasetSplit result;

        result.training.assign(
            observations.begin(),
            observations.begin() + trainingEnd
        );

        result.validation.assign(
            observations.begin() + trainingEnd,
            observations.begin() + validationEnd
        );

        result.testing.assign(
            observations.begin() + validationEnd,
            observations.end()
        );

        return result;
    }
};

class FeatureExtractor {
public:
    static TemporalStatistics calculate(
        const std::vector<double>& values
    ) {

        if (values.empty()) {
            throw SequenceException(
                "Cannot extract features from empty sequence."
            );
        }

        if (!std::all_of(
            values.begin(),
            values.end(),
            [](double value) {
                return std::isfinite(value);
            }
        )) {
            throw SequenceException(
                "Non-finite temporal value."
            );
        }

        const double mean =
            std::accumulate(
                values.begin(),
                values.end(),
                0.0
            ) / values.size();

        double squaredError = 0.0;

        for (double value : values) {
            squaredError += std::pow(value - mean, 2);
        }

        const double variance =
            squaredError / values.size();

        const auto [minimum, maximum] =
            std::minmax_element(
                values.begin(),
                values.end()
            );

        const double trend = values.size() > 1
            ? (values.back() - values.front()) /
                (values.size() - 1)
            : 0.0;

        return {
            mean,
            variance,
            *minimum,
            *maximum,
            trend
        };
    }
};

class Vocabulary {
private:
    std::vector<std::string> tokens;
    std::unordered_map<std::string, int> indices;

public:
    Vocabulary() {
        const std::vector<std::string> special = {
            "<PAD>", "<SOS>", "<EOS>", "<UNK>"
        };

        for (const auto& token : special) {
            add(token);
        }
    }

    int add(const std::string& token) {
        if (token.empty()) {
            throw SequenceException("Empty token.");
        }

        auto found = indices.find(token);

        if (found != indices.end()) {
            return found->second;
        }

        int identifier = static_cast<int>(tokens.size());

        tokens.push_back(token);
        indices.emplace(token, identifier);

        return identifier;
    }

    void fit(
        const std::vector<std::vector<std::string>>& sequences
    ) {
        for (const auto& sequence : sequences) {
            for (const auto& token : sequence) {
                add(token);
            }
        }
    }

    std::vector<int> encode(
        const std::vector<std::string>& sequence
    ) const {

        std::vector<int> result;

        for (const auto& token : sequence) {
            auto found = indices.find(token);

            result.push_back(
                found == indices.end() ? 3 : found->second
            );
        }

        return result;
    }

    std::vector<std::string> decode(
        const std::vector<int>& sequence
    ) const {

        std::vector<std::string> result;

        for (int identifier : sequence) {
            if (identifier < 0 ||
                identifier >= static_cast<int>(tokens.size())) {
                throw SequenceException(
                    "Invalid vocabulary identifier."
                );
            }

            const std::string& token = tokens[identifier];

            if (token == "<EOS>") {
                break;
            }

            if (token != "<PAD>" && token != "<SOS>") {
                result.push_back(token);
            }
        }

        return result;
    }

    std::size_t size() const {
        return tokens.size();
    }
};

using Vector = std::vector<double>;
using Matrix = std::vector<Vector>;

class RecurrentCell {
private:
    std::size_t inputSize;
    std::size_t hiddenSize;

    Matrix inputWeights;
    Matrix recurrentWeights;
    Vector bias;

public:
    RecurrentCell(
        std::size_t inputs,
        std::size_t hidden,
        unsigned int seed
    ) : inputSize(inputs),
        hiddenSize(hidden),
        inputWeights(hidden, Vector(inputs)),
        recurrentWeights(hidden, Vector(hidden)),
        bias(hidden, 0.0) {

        if (inputs == 0 || hidden == 0) {
            throw SequenceException(
                "Invalid recurrent dimensions."
            );
        }

        // Deterministic initialization for reproducible examples.
        std::mt19937 generator(seed);
        std::uniform_real_distribution<double> distribution(
            -0.2, 0.2
        );

        for (auto& row : inputWeights) {
            for (double& value : row) {
                value = distribution(generator);
            }
        }

        for (auto& row : recurrentWeights) {
            for (double& value : row) {
                value = distribution(generator);
            }
        }
    }

    Vector forward(
        const Vector& input,
        const Vector& previous
    ) const {

        if (input.size() != inputSize ||
            previous.size() != hiddenSize) {
            throw SequenceException(
                "Recurrent input dimension mismatch."
            );
        }

        Vector output(hiddenSize, 0.0);

        for (std::size_t row = 0; row < hiddenSize; ++row) {
            double activation = bias[row];

            for (std::size_t column = 0;
                 column < inputSize;
                 ++column) {
                activation +=
                    inputWeights[row][column] * input[column];
            }

            for (std::size_t column = 0;
                 column < hiddenSize;
                 ++column) {
                activation +=
                    recurrentWeights[row][column] *
                    previous[column];
            }

            output[row] = std::tanh(activation);
        }

        return output;
    }
};

std::vector<double> softmax(const Vector& logits) {
    if (logits.empty()) {
        throw SequenceException("Empty logits.");
    }

    const double maximum =
        *std::max_element(logits.begin(), logits.end());

    Vector probabilities(logits.size());
    double total = 0.0;

    for (std::size_t i = 0; i < logits.size(); ++i) {
        probabilities[i] = std::exp(logits[i] - maximum);
        total += probabilities[i];
    }

    for (double& probability : probabilities) {
        probability /= total;
    }

    return probabilities;
}

class Seq2SeqModel {
private:
    std::size_t vocabularySize;
    std::size_t embeddingSize;
    std::size_t hiddenSize;

    Matrix embeddings;
    RecurrentCell encoder;
    RecurrentCell decoder;
    Matrix outputWeights;
    Vector outputBias;

    Vector embedding(int token) const {
        if (token < 0 ||
            token >= static_cast<int>(vocabularySize)) {
            throw SequenceException(
                "Token identifier out of range."
            );
        }

        return embeddings[token];
    }

    Vector outputLogits(const Vector& hidden) const {
        Vector logits(vocabularySize, 0.0);

        for (std::size_t row = 0;
             row < vocabularySize;
             ++row) {

            logits[row] = outputBias[row];

            for (std::size_t column = 0;
                 column < hiddenSize;
                 ++column) {
                logits[row] +=
                    outputWeights[row][column] * hidden[column];
            }
        }

        return logits;
    }

public:
    Seq2SeqModel(
        std::size_t vocabulary,
        std::size_t embedding,
        std::size_t hidden
    ) :
        vocabularySize(vocabulary),
        embeddingSize(embedding),
        hiddenSize(hidden),
        embeddings(vocabulary, Vector(embedding)),
        encoder(embedding, hidden, 101),
        decoder(embedding, hidden, 102),
        outputWeights(vocabulary, Vector(hidden)),
        outputBias(vocabulary, 0.0) {

        if (vocabulary < 4) {
            throw SequenceException(
                "Vocabulary must contain special tokens."
            );
        }

        std::mt19937 generator(103);
        std::uniform_real_distribution<double> distribution(
            -0.2, 0.2
        );

        for (auto& row : embeddings) {
            for (double& value : row) {
                value = distribution(generator);
            }
        }

        for (auto& row : outputWeights) {
            for (double& value : row) {
                value = distribution(generator);
            }
        }
    }

    Vector encode(const std::vector<int>& source) const {
        if (source.empty()) {
            throw SequenceException("Empty source sequence.");
        }

        Vector hidden(hiddenSize, 0.0);

        for (int token : source) {
            hidden = encoder.forward(
                embedding(token),
                hidden
            );
        }

        return hidden;
    }

    std::pair<Vector, Vector> decodeStep(
        int previousToken,
        const Vector& hidden
    ) const {

        Vector nextHidden = decoder.forward(
            embedding(previousToken),
            hidden
        );

        return {
            nextHidden,
            softmax(outputLogits(nextHidden))
        };
    }

    std::vector<Vector> teacherForcedPass(
        const std::vector<int>& source,
        const std::vector<int>& target
    ) const {

        if (target.empty()) {
            throw SequenceException("Empty target sequence.");
        }

        Vector hidden = encode(source);
        int previousToken = 1;

        std::vector<Vector> predictions;

        for (int expectedToken : target) {
            embedding(expectedToken);

            auto result = decodeStep(previousToken, hidden);

            hidden = result.first;
            predictions.push_back(result.second);

            previousToken = expectedToken;
        }

        return predictions;
    }

    std::vector<int> generate(
        const std::vector<int>& source,
        std::size_t maximumLength
    ) const {

        if (maximumLength == 0) {
            throw SequenceException(
                "Maximum decoding length must be positive."
            );
        }

        Vector hidden = encode(source);
        int previousToken = 1;

        std::vector<int> generated;

        for (std::size_t step = 0;
             step < maximumLength;
             ++step) {

            auto result = decodeStep(previousToken, hidden);

            hidden = result.first;

            int nextToken = static_cast<int>(
                std::distance(
                    result.second.begin(),
                    std::max_element(
                        result.second.begin(),
                        result.second.end()
                    )
                )
            );

            if (nextToken == 2) {
                break;
            }

            generated.push_back(nextToken);
            previousToken = nextToken;
        }

        return generated;
    }
};

class Forecaster {
public:
    static Forecast exponentialSmoothing(
        const Vector& history,
        std::size_t horizon,
        double alpha
    ) {

        if (history.empty() || horizon == 0) {
            throw SequenceException(
                "History and horizon are required."
            );
        }

        if (alpha <= 0 || alpha > 1) {
            throw SequenceException(
                "Alpha must be in (0, 1]."
            );
        }

        if (!std::all_of(
            history.begin(),
            history.end(),
            [](double value) {
                return std::isfinite(value);
            }
        )) {
            throw SequenceException(
                "History contains invalid values."
            );
        }

        double level = history.front();

        for (std::size_t i = 1; i < history.size(); ++i) {
            level =
                alpha * history[i] +
                (1 - alpha) * level;
        }

        return {
            Vector(horizon, level)
        };
    }
};

double meanAbsoluteError(
    const Vector& actual,
    const Vector& predicted
) {

    if (actual.empty() ||
        actual.size() != predicted.size()) {
        throw SequenceException(
            "Invalid evaluation dimensions."
        );
    }

    double total = 0.0;

    for (std::size_t i = 0; i < actual.size(); ++i) {
        total += std::abs(actual[i] - predicted[i]);
    }

    return total / actual.size();
}

void runDemonstration() {
    std::cout << std::fixed << std::setprecision(3);

    std::vector<Observation> observations;

    for (int i = 0; i < 40; ++i) {
        observations.push_back({
            i,
            static_cast<long long>(i) * 60,
            100 + 2.5 * i + std::sin(i / 3.0) * 4
        });
    }

    TemporalDataset dataset(observations);

    std::cout << "SEQUENCE MODELING\n";
    std::cout << "=================\n";

    auto windows = dataset.createWindows(5, 2);

    std::cout << "\nSliding windows: "
              << windows.size() << '\n';

    std::cout << "First input: ";

    for (double value : windows.front().input) {
        std::cout << value << ' ';
    }

    std::cout << "\nFirst target: ";

    for (double value : windows.front().target) {
        std::cout << value << ' ';
    }

    std::cout << "\n\nTemporal statistics\n";

    auto features = FeatureExtractor::calculate(
        windows.front().input
    );

    std::cout << "Mean: " << features.mean << '\n';
    std::cout << "Variance: " << features.variance << '\n';
    std::cout << "Trend: " << features.trend << '\n';

    std::cout << "\nChronological split\n";

    auto partitions = dataset.split(0.7, 0.15);

    std::cout << "Training: "
              << partitions.training.size() << '\n';

    std::cout << "Validation: "
              << partitions.validation.size() << '\n';

    std::cout << "Testing: "
              << partitions.testing.size() << '\n';

    std::cout << "\nVocabulary encoding\n";

    Vocabulary vocabulary;

    vocabulary.fit({
        {"sensor", "detects", "motion"},
        {"system", "records", "events"},
        {"motion", "detected"},
        {"events", "recorded"}
    });

    auto source = vocabulary.encode({
        "sensor", "detects", "motion"
    });

    auto target = vocabulary.encode({
        "motion", "detected"
    });

    Seq2SeqModel model(
        vocabulary.size(),
        8,
        12
    );

    auto teacherPredictions =
        model.teacherForcedPass(source, target);

    auto generated = model.generate(source, 5);

    std::cout << "Decoder steps: "
              << teacherPredictions.size() << '\n';

    std::cout << "Generated tokens: ";

    for (const auto& token : vocabulary.decode(generated)) {
        std::cout << token << ' ';
    }

    std::cout << "\n\nNumerical forecasting\n";

    Vector history;

    for (int i = 0; i < 30; ++i) {
        history.push_back(observations[i].value);
    }

    auto forecast = Forecaster::exponentialSmoothing(
        history,
        5,
        0.4
    );

    Vector actual;

    for (int i = 30; i < 35; ++i) {
        actual.push_back(observations[i].value);
    }

    std::cout << "MAE: "
              << meanAbsoluteError(
                  actual,
                  forecast.values
              ) << '\n';

    std::cout << "\nValidation demonstration\n";

    try {
        dataset.createWindows(100, 2);
    } catch (const SequenceException& error) {
        std::cout << "Expected error: "
                  << error.what() << '\n';
    }
}

} // namespace sequence

int main() {
    try {
        sequence::runDemonstration();
    } catch (const std::exception& error) {
        std::cerr << "Execution failed: "
                  << error.what() << '\n';

        return 1;
    }

    return 0;
}
