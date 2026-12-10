#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <exception>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

/*
 * BERT: Bidirectional Encoder Representations from Transformers
 *
 * C++17 repository-independent language modeling engine.
 *
 * Implements:
 * 1. Vocabulary management
 * 2. Tokenization
 * 3. Masked language modeling
 * 4. Bidirectional multi-head self-attention
 * 5. Transformer encoder
 * 6. MLM prediction
 * 7. Cross-entropy evaluation
 * 8. Pretraining dataset processing
 *
 * Numerical implementation uses the C++ standard library only.
 */

namespace bert {

// ============================================================
// 1. Domain configuration
// ============================================================

struct Config {
    std::size_t vocabulary_size;
    std::size_t hidden_size = 32;
    std::size_t heads = 4;
    std::size_t layers = 2;
    std::size_t max_positions = 64;
    std::size_t intermediate_size = 64;

    void validate() const {
        if (vocabulary_size < 8) {
            throw std::invalid_argument("Vocabulary is too small.");
        }

        if (hidden_size == 0 || heads == 0 ||
            hidden_size % heads != 0) {
            throw std::invalid_argument(
                "Invalid attention dimensions."
            );
        }

        if (layers == 0 || max_positions == 0 ||
            intermediate_size < hidden_size) {
            throw std::invalid_argument(
                "Invalid encoder configuration."
            );
        }
    }
};

enum class TokenType {
    PAD,
    UNKNOWN,
    CLASSIFICATION,
    SEPARATOR,
    MASK,
    NORMAL
};

struct Token {
    std::string text;
    TokenType type;
};

using Vector = std::vector<double>;
using Matrix = std::vector<Vector>;


// ============================================================
// 2. Vocabulary
// ============================================================

class Vocabulary {
private:
    std::vector<Token> tokens_;
    std::unordered_map<std::string, int> ids_;

    static const std::array<std::string, 6> special_tokens;

public:
    explicit Vocabulary(const std::vector<std::string>& words) {
        for (const auto& special : special_tokens) {
            tokens_.push_back({special, TokenType::PAD});
        }

        tokens_[1].type = TokenType::UNKNOWN;
        tokens_[2].type = TokenType::CLASSIFICATION;
        tokens_[3].type = TokenType::SEPARATOR;
        tokens_[4].type = TokenType::MASK;

        std::set<std::string> unique;

        for (const auto& word : words) {
            if (word.empty()) {
                continue;
            }

            if (std::find(
                special_tokens.begin(),
                special_tokens.end(),
                word
            ) != special_tokens.end()) {
                continue;
            }

            unique.insert(word);
        }

        for (const auto& word : unique) {
            tokens_.push_back({word, TokenType::NORMAL});
        }

        for (std::size_t i = 0; i < tokens_.size(); ++i) {
            ids_[tokens_[i].text] = static_cast<int>(i);
        }
    }

    int id(const std::string& token) const {
        auto iterator = ids_.find(token);

        return iterator == ids_.end()
            ? 1
            : iterator->second;
    }

    const std::string& token(int id) const {
        if (id < 0 || static_cast<std::size_t>(id) >= tokens_.size()) {
            throw std::out_of_range("Invalid token ID.");
        }

        return tokens_[id].text;
    }

    std::size_t size() const {
        return tokens_.size();
    }

    bool is_special(int id) const {
        return id >= 0 && id <= 4;
    }

    int pad_id() const { return 0; }
    int unk_id() const { return 1; }
    int cls_id() const { return 2; }
    int sep_id() const { return 3; }
    int mask_id() const { return 4; }

    static std::vector<std::string> tokenize(
        const std::string& sentence
    ) {
        std::vector<std::string> result;
        std::string current;

        for (unsigned char character : sentence) {
            if (std::isalnum(character) || character == '_') {
                current.push_back(
                    static_cast<char>(std::tolower(character))
                );
            } else {
                if (!current.empty()) {
                    result.push_back(current);
                    current.clear();
                }

                if (!std::isspace(character)) {
                    result.emplace_back(
                        1,
                        static_cast<char>(character)
                    );
                }
            }
        }

        if (!current.empty()) {
            result.push_back(current);
        }

        return result;
    }

    std::vector<int> encode(
        const std::string& sentence,
        std::size_t max_length
    ) const {

        if (max_length < 2) {
            throw std::invalid_argument(
                "Sequence must have at least two positions."
            );
        }

        auto words = tokenize(sentence);

        std::vector<int> ids = {cls_id()};

        const std::size_t count = std::min(
            words.size(),
            max_length - 2
        );

        for (std::size_t i = 0; i < count; ++i) {
            ids.push_back(id(words[i]));
        }

        ids.push_back(sep_id());

        ids.resize(max_length, pad_id());

        return ids;
    }
};

const std::array<std::string, 6> Vocabulary::special_tokens = {
    "[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "[UNUSED]"
};


// ============================================================
// 3. Training example
// ============================================================

struct TrainingExample {
    std::vector<int> input_ids;
    std::vector<int> attention_mask;
    std::vector<int> labels;
};

class MaskingEngine {
private:
    double probability_;
    std::mt19937 generator_;

    double random_probability() {
        return std::generate_canonical<double, 32>(generator_);
    }

public:
    explicit MaskingEngine(
        double probability = 0.15,
        unsigned seed = 42
    ) : probability_(probability), generator_(seed) {

        if (probability < 0 || probability > 1) {
            throw std::invalid_argument(
                "Masking probability must be in [0,1]."
            );
        }
    }

    TrainingExample apply(
        const std::vector<int>& original,
        const Vocabulary& vocabulary
    ) {

        if (original.empty()) {
            throw std::invalid_argument("Empty sequence.");
        }

        TrainingExample result;

        result.input_ids = original;
        result.attention_mask.resize(original.size(), 1);
        result.labels.resize(original.size(), -100);

        std::vector<std::size_t> eligible;

        for (std::size_t i = 0; i < original.size(); ++i) {
            if (original[i] == vocabulary.pad_id()) {
                result.attention_mask[i] = 0;
            }

            if (!vocabulary.is_special(original[i])) {
                eligible.push_back(i);
            }
        }

        if (eligible.empty()) {
            return result;
        }

        std::vector<std::size_t> selected;

        for (auto index : eligible) {
            if (random_probability() < probability_) {
                selected.push_back(index);
            }
        }

        if (selected.empty()) {
            std::uniform_int_distribution<std::size_t> distribution(
                0,
                eligible.size() - 1
            );

            selected.push_back(
                eligible[distribution(generator_)]
            );
        }

        for (auto index : selected) {
            int original_id = original[index];

            result.labels[index] = original_id;

            double choice = random_probability();

            if (choice < 0.80) {
                result.input_ids[index] = vocabulary.mask_id();
            } else if (choice < 0.90) {
                std::uniform_int_distribution<int> distribution(
                    0,
                    static_cast<int>(vocabulary.size() - 1)
                );

                result.input_ids[index] = distribution(generator_);
            }
        }

        return result;
    }
};


// ============================================================
// 4. Numerical utilities
// ============================================================

double gelu(double x) {
    return 0.5 * x * (
        1.0 + std::tanh(
            std::sqrt(2.0 / M_PI) *
            (x + 0.044715 * std::pow(x, 3))
        )
    );
}

Vector softmax(const Vector& values) {
    if (values.empty()) {
        throw std::invalid_argument("Empty softmax input.");
    }

    double maximum = *std::max_element(
        values.begin(),
        values.end()
    );

    Vector output(values.size());
    double denominator = 0;

    for (std::size_t i = 0; i < values.size(); ++i) {
        output[i] = std::exp(values[i] - maximum);
        denominator += output[i];
    }

    if (!std::isfinite(denominator) || denominator <= 0) {
        throw std::runtime_error("Softmax failed.");
    }

    for (double& value : output) {
        value /= denominator;
    }

    return output;
}

Vector layer_norm(const Vector& values) {
    if (values.empty()) {
        throw std::invalid_argument("Cannot normalize empty vector.");
    }

    double mean = std::accumulate(
        values.begin(),
        values.end(),
        0.0
    ) / values.size();

    double variance = 0;

    for (double value : values) {
        variance += std::pow(value - mean, 2);
    }

    variance /= values.size();

    Vector result(values.size());

    for (std::size_t i = 0; i < values.size(); ++i) {
        result[i] = (
            values[i] - mean
        ) / std::sqrt(variance + 1e-6);
    }

    return result;
}

double dot(const Vector& a, const Vector& b) {
    if (a.size() != b.size()) {
        throw std::invalid_argument("Vector dimension mismatch.");
    }

    return std::inner_product(
        a.begin(), a.end(), b.begin(), 0.0
    );
}


// ============================================================
// 5. Weight initialization
// ============================================================

class Initializer {
private:
    std::mt19937 generator_;

public:
    explicit Initializer(unsigned seed = 42)
        : generator_(seed) {}

    Matrix matrix(
        std::size_t rows,
        std::size_t columns,
        double scale
    ) {

        std::normal_distribution<double> distribution(
            0,
            scale
        );

        Matrix result(
            rows,
            Vector(columns)
        );

        for (auto& row : result) {
            for (double& value : row) {
                value = distribution(generator_);
            }
        }

        return result;
    }
};


// ============================================================
// 6. Matrix projection
// ============================================================

Matrix project(
    const Matrix& input,
    const Matrix& weights
) {

    if (input.empty() || weights.empty()) {
        throw std::invalid_argument("Empty projection matrix.");
    }

    Matrix output(
        input.size(),
        Vector(weights[0].size(), 0)
    );

    for (std::size_t i = 0; i < input.size(); ++i) {
        if (input[i].size() != weights.size()) {
            throw std::invalid_argument(
                "Projection dimensions do not match."
            );
        }

        for (std::size_t j = 0; j < weights[0].size(); ++j) {
            for (std::size_t k = 0; k < weights.size(); ++k) {
                output[i][j] += input[i][k] * weights[k][j];
            }
        }
    }

    return output;
}


// ============================================================
// 7. Multi-head bidirectional self-attention
// ============================================================

struct AttentionResult {
    Matrix output;
    std::vector<Matrix> attention_maps;
};

class MultiHeadAttention {
private:
    Config config_;
    Matrix query_;
    Matrix key_;
    Matrix value_;
    Matrix output_;

public:
    MultiHeadAttention(
        const Config& config,
        Initializer& initializer
    ) : config_(config) {

        const auto hidden = config.hidden_size;
        const double scale = 1.0 / std::sqrt(hidden);

        query_ = initializer.matrix(hidden, hidden, scale);
        key_ = initializer.matrix(hidden, hidden, scale);
        value_ = initializer.matrix(hidden, hidden, scale);
        output_ = initializer.matrix(hidden, hidden, scale);
    }

    AttentionResult forward(
        const Matrix& hidden,
        const std::vector<int>& mask
    ) const {

        if (hidden.empty() || hidden.size() != mask.size()) {
            throw std::invalid_argument(
                "Invalid attention input."
            );
        }

        if (std::none_of(
            mask.begin(),
            mask.end(),
            [](int value) { return value == 1; }
        )) {
            throw std::invalid_argument(
                "At least one valid key is required."
            );
        }

        Matrix q = project(hidden, query_);
        Matrix k = project(hidden, key_);
        Matrix v = project(hidden, value_);

        const std::size_t sequence = hidden.size();
        const std::size_t head_size =
            config_.hidden_size / config_.heads;

        Matrix context(
            sequence,
            Vector(config_.hidden_size, 0)
        );

        std::vector<Matrix> all_attention;

        for (std::size_t head = 0; head < config_.heads; ++head) {
            const std::size_t start = head * head_size;

            Matrix attention(
                sequence,
                Vector(sequence, 0)
            );

            for (std::size_t i = 0; i < sequence; ++i) {
                Vector scores(sequence);

                for (std::size_t j = 0; j < sequence; ++j) {
                    if (mask[j] == 0) {
                        scores[j] =
                            -std::numeric_limits<double>::infinity();
                        continue;
                    }

                    double score = 0;

                    for (std::size_t d = 0; d < head_size; ++d) {
                        score += q[i][start + d] *
                            k[j][start + d];
                    }

                    scores[j] = score / std::sqrt(
                        static_cast<double>(head_size)
                    );
                }

                attention[i] = softmax(scores);

                for (std::size_t d = 0; d < head_size; ++d) {
                    for (std::size_t j = 0; j < sequence; ++j) {
                        context[i][start + d] +=
                            attention[i][j] *
                            v[j][start + d];
                    }
                }
            }

            all_attention.push_back(std::move(attention));
        }

        return {
            project(context, output_),
            std::move(all_attention)
        };
    }
};


// ============================================================
// 8. Transformer encoder
// ============================================================

class EncoderLayer {
private:
    MultiHeadAttention attention_;
    Matrix intermediate_;
    Matrix projection_;

public:
    EncoderLayer(
        const Config& config,
        Initializer& initializer
    ) : attention_(config, initializer) {

        intermediate_ = initializer.matrix(
            config.hidden_size,
            config.intermediate_size,
            1.0 / std::sqrt(config.hidden_size)
        );

        projection_ = initializer.matrix(
            config.intermediate_size,
            config.hidden_size,
            1.0 / std::sqrt(config.intermediate_size)
        );
    }

    std::pair<Matrix, std::vector<Matrix>> forward(
        const Matrix& input,
        const std::vector<int>& mask
    ) const {

        auto attention = attention_.forward(input, mask);

        Matrix residual = input;

        for (std::size_t i = 0; i < input.size(); ++i) {
            for (std::size_t j = 0; j < input[i].size(); ++j) {
                residual[i][j] += attention.output[i][j];
            }

            residual[i] = layer_norm(residual[i]);
        }

        Matrix intermediate = project(
            residual,
            intermediate_
        );

        for (auto& row : intermediate) {
            for (double& value : row) {
                value = gelu(value);
            }
        }

        Matrix feed_forward = project(
            intermediate,
            projection_
        );

        Matrix output = residual;

        for (std::size_t i = 0; i < output.size(); ++i) {
            for (std::size_t j = 0; j < output[i].size(); ++j) {
                output[i][j] += feed_forward[i][j];
            }

            output[i] = layer_norm(output[i]);
        }

        return {
            std::move(output),
            std::move(attention.attention_maps)
        };
    }
};


// ============================================================
// 9. BERT model
// ============================================================

struct ModelOutput {
    Matrix hidden_states;
    Matrix logits;
    std::vector<std::vector<Matrix>> attention_history;
};

class BertModel {
private:
    Config config_;
    Initializer initializer_;

    Matrix token_embeddings_;
    Matrix position_embeddings_;

    std::vector<EncoderLayer> layers_;

    Matrix mlm_transform_;
    Vector mlm_bias_;
    Vector decoder_bias_;

public:
    explicit BertModel(
        const Config& config,
        unsigned seed = 42
    ) : config_(config), initializer_(seed) {

        config_.validate();

        token_embeddings_ = initializer_.matrix(
            config.vocabulary_size,
            config.hidden_size,
            0.02
        );

        position_embeddings_ = initializer_.matrix(
            config.max_positions,
            config.hidden_size,
            0.02
        );

        for (std::size_t i = 0; i < config.layers; ++i) {
            layers_.emplace_back(config, initializer_);
        }

        mlm_transform_ = initializer_.matrix(
            config.hidden_size,
            config.hidden_size,
            1.0 / std::sqrt(config.hidden_size)
        );

        mlm_bias_.resize(config.hidden_size, 0);
        decoder_bias_.resize(config.vocabulary_size, 0);
    }

    ModelOutput forward(
        const std::vector<int>& input_ids,
        const std::vector<int>& mask
    ) const {

        if (input_ids.empty() ||
            input_ids.size() != mask.size()) {
            throw std::invalid_argument("Invalid model input.");
        }

        if (input_ids.size() > config_.max_positions) {
            throw std::length_error(
                "Sequence exceeds maximum positions."
            );
        }

        Matrix hidden(
            input_ids.size(),
            Vector(config_.hidden_size)
        );

        for (std::size_t i = 0; i < input_ids.size(); ++i) {
            int id = input_ids[i];

            if (id < 0 ||
                static_cast<std::size_t>(id) >=
                    config_.vocabulary_size) {
                throw std::out_of_range("Invalid token ID.");
            }

            for (std::size_t j = 0; j < config_.hidden_size; ++j) {
                hidden[i][j] =
                    token_embeddings_[id][j] +
                    position_embeddings_[i][j];
            }
        }

        std::vector<std::vector<Matrix>> history;

        for (const auto& layer : layers_) {
            auto result = layer.forward(hidden, mask);

            hidden = std::move(result.first);

            history.push_back(std::move(result.second));
        }

        Matrix transformed = project(
            hidden,
            mlm_transform_
        );

        Matrix logits(
            input_ids.size(),
            Vector(config_.vocabulary_size, 0)
        );

        for (std::size_t i = 0; i < transformed.size(); ++i) {
            transformed[i] = layer_norm(transformed[i]);

            for (double& value : transformed[i]) {
                value = gelu(value);
            }

            // Weight tying: output projection reuses token embeddings.
            for (std::size_t token = 0;
                 token < config_.vocabulary_size;
                 ++token) {

                logits[i][token] =
                    dot(transformed[i], token_embeddings_[token]) +
                    decoder_bias_[token];
            }
        }

        return {
            std::move(hidden),
            std::move(logits),
            std::move(history)
        };
    }
};


// ============================================================
// 10. Evaluation
// ============================================================

struct Metrics {
    double loss;
    double accuracy;
    std::size_t targets;
};

Metrics evaluate(
    const Matrix& logits,
    const std::vector<int>& labels
) {

    if (logits.size() != labels.size()) {
        throw std::invalid_argument("Evaluation dimensions differ.");
    }

    double total_loss = 0;
    std::size_t correct = 0;
    std::size_t count = 0;

    for (std::size_t i = 0; i < labels.size(); ++i) {
        if (labels[i] == -100) {
            continue;
        }

        if (labels[i] < 0 ||
            static_cast<std::size_t>(labels[i]) >= logits[i].size()) {
            throw std::out_of_range("Invalid target token.");
        }

        Vector probabilities = softmax(logits[i]);

        total_loss -= std::log(
            std::max(
                probabilities[labels[i]],
                1e-12
            )
        );

        auto prediction = std::distance(
            logits[i].begin(),
            std::max_element(
                logits[i].begin(),
                logits[i].end()
            )
        );

        if (prediction == labels[i]) {
            ++correct;
        }

        ++count;
    }

    if (count == 0) {
        throw std::runtime_error("No MLM targets.");
    }

    return {
        total_loss / count,
        static_cast<double>(correct) / count,
        count
    };
}


// ============================================================
// 11. Pretraining engine
// ============================================================

class PretrainingEngine {
private:
    const Vocabulary& vocabulary_;
    BertModel model_;
    MaskingEngine masking_;

public:
    PretrainingEngine(
        const Config& config,
        const Vocabulary& vocabulary
    ) : vocabulary_(vocabulary),
        model_(config),
        masking_(0.15, 42) {}

    void run(
        const std::vector<std::string>& corpus,
        std::size_t max_length
    ) {

        if (corpus.empty()) {
            throw std::invalid_argument("Training corpus is empty.");
        }

        double total_loss = 0;
        double total_accuracy = 0;
        std::size_t total_targets = 0;

        for (std::size_t index = 0;
             index < corpus.size();
             ++index) {

            auto input = vocabulary_.encode(
                corpus[index],
                max_length
            );

            auto example = masking_.apply(
                input,
                vocabulary_
            );

            auto output = model_.forward(
                example.input_ids,
                example.attention_mask
            );

            Metrics metrics = evaluate(
                output.logits,
                example.labels
            );

            total_loss += metrics.loss;
            total_accuracy += metrics.accuracy;
            total_targets += metrics.targets;

            std::cout
                << "Example " << index + 1
                << " | MLM loss: "
                << std::fixed << std::setprecision(4)
                << metrics.loss
                << " | Accuracy: "
                << metrics.accuracy
                << '\n';
        }

        std::cout << "\nPRETRAINING EVALUATION\n";
        std::cout << "Examples: " << corpus.size() << '\n';
        std::cout << "Masked targets: " << total_targets << '\n';
        std::cout << "Mean initial loss: "
                  << total_loss / corpus.size() << '\n';
        std::cout << "Mean initial accuracy: "
                  << total_accuracy / corpus.size() << '\n';
    }
};

} // namespace bert


// ============================================================
// 12. Application entry point
// ============================================================

int main() {
    try {
        const std::vector<std::string> corpus = {
            "BERT learns contextual language representations.",
            "Transformers use bidirectional self attention.",
            "Masked language modeling predicts missing tokens.",
            "Language models learn from large text collections.",
            "Attention connects words across a sequence.",
            "BERT uses transformer encoder layers."
        };

        std::set<std::string> vocabulary_words;

        for (const auto& sentence : corpus) {
            auto tokens = bert::Vocabulary::tokenize(sentence);

            vocabulary_words.insert(
                tokens.begin(),
                tokens.end()
            );
        }

        std::vector<std::string> words(
            vocabulary_words.begin(),
            vocabulary_words.end()
        );

        bert::Vocabulary vocabulary(words);

        bert::Config config{
            vocabulary.size(),
            32,
            4,
            2,
            32,
            64
        };

        config.validate();

        bert::PretrainingEngine engine(
            config,
            vocabulary
        );

        std::cout << "BERT BIDIRECTIONAL ENCODER\n";
        std::cout << "==========================\n";
        std::cout << "Vocabulary: " << vocabulary.size() << '\n';
        std::cout << "Hidden size: " << config.hidden_size << '\n';
        std::cout << "Attention heads: " << config.heads << '\n';
        std::cout << "Encoder layers: " << config.layers << '\n';
        std::cout << "Maximum positions: "
                  << config.max_positions << '\n';

        engine.run(corpus, 24);

        std::cout << "\nExecution completed.\n";
        std::cout
            << "This implementation evaluates randomly initialized "
            << "parameters and does not perform gradient-based training.\n";

    } catch (const std::exception& error) {
        std::cerr << "BERT error: "
                  << error.what() << '\n';

        return 1;
    }

    return 0;
}
