import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Random;
import java.util.Set;
import java.util.regex.Pattern;
import java.util.stream.Collectors;

/*
 * BERT: Bidirectional Encoder Representations from Transformers
 *
 * Java 17 enterprise-oriented implementation.
 *
 * Components:
 * - Immutable configuration and domain records
 * - Vocabulary and tokenizer
 * - MLM corruption service
 * - Bidirectional multi-head attention
 * - Transformer encoder
 * - MLM output head
 * - Evaluation and metrics
 * - Pretraining orchestration
 * - Validation and metadata persistence
 *
 * No third-party dependencies.
 */

public class BertEnterprise {

    // ========================================================
    // 1. Domain constants
    // ========================================================

    enum SpecialToken {
        PAD("[PAD]"),
        UNK("[UNK]"),
        CLS("[CLS]"),
        SEP("[SEP]"),
        MASK("[MASK]");

        private final String value;

        SpecialToken(String value) {
            this.value = value;
        }

        public String value() {
            return value;
        }
    }

    enum PipelineState {
        IDLE,
        RUNNING,
        COMPLETED,
        FAILED
    }

    enum MaskingAction {
        MASK,
        RANDOM_REPLACEMENT,
        UNCHANGED
    }


    // ========================================================
    // 2. Configuration
    // ========================================================

    record BertConfig(
        int vocabularySize,
        int hiddenSize,
        int attentionHeads,
        int encoderLayers,
        int maximumPositions,
        int intermediateSize
    ) {
        BertConfig {
            if (vocabularySize < 8) {
                throw new IllegalArgumentException(
                    "Vocabulary is too small."
                );
            }

            if (hiddenSize <= 0 ||
                attentionHeads <= 0 ||
                hiddenSize % attentionHeads != 0) {
                throw new IllegalArgumentException(
                    "Invalid attention dimensions."
                );
            }

            if (encoderLayers <= 0 ||
                maximumPositions <= 0 ||
                intermediateSize < hiddenSize) {
                throw new IllegalArgumentException(
                    "Invalid encoder configuration."
                );
            }
        }
    }


    // ========================================================
    // 3. Domain records
    // ========================================================

    record EncodedSequence(
        List<Integer> inputIds,
        List<Integer> attentionMask
    ) {
        EncodedSequence {
            inputIds = List.copyOf(inputIds);
            attentionMask = List.copyOf(attentionMask);

            if (inputIds.size() != attentionMask.size()) {
                throw new IllegalArgumentException(
                    "Sequence dimensions differ."
                );
            }
        }
    }

    record MaskedExample(
        List<Integer> inputIds,
        List<Integer> attentionMask,
        List<Integer> labels
    ) {
        MaskedExample {
            inputIds = List.copyOf(inputIds);
            attentionMask = List.copyOf(attentionMask);
            labels = List.copyOf(labels);
        }
    }

    record Metrics(
        double loss,
        double accuracy,
        int targets
    ) {
        Metrics {
            if (!Double.isFinite(loss) ||
                !Double.isFinite(accuracy) ||
                targets <= 0) {
                throw new IllegalArgumentException(
                    "Invalid evaluation metrics."
                );
            }
        }
    }

    record ExampleResult(
        int exampleNumber,
        Metrics metrics
    ) {}


    // ========================================================
    // 4. Vocabulary service
    // ========================================================

    static final class Vocabulary {

        private static final Pattern TOKEN_PATTERN =
            Pattern.compile("\\p{L}+|\\p{N}+|[^\\s\\p{L}\\p{N}]");

        private final List<String> tokens;
        private final Map<String, Integer> ids;
        private final Set<Integer> specialIds;

        Vocabulary(List<String> vocabulary) {
            Objects.requireNonNull(vocabulary);

            if (vocabulary.isEmpty()) {
                throw new IllegalArgumentException(
                    "Vocabulary cannot be empty."
                );
            }

            if (new HashSet<>(vocabulary).size() != vocabulary.size()) {
                throw new IllegalArgumentException(
                    "Duplicate vocabulary tokens."
                );
            }

            for (SpecialToken special : SpecialToken.values()) {
                if (!vocabulary.contains(special.value())) {
                    throw new IllegalArgumentException(
                        "Missing special token: " + special.value()
                    );
                }
            }

            this.tokens = List.copyOf(vocabulary);

            Map<String, Integer> index = new HashMap<>();

            for (int i = 0; i < tokens.size(); i++) {
                index.put(tokens.get(i), i);
            }

            this.ids = Collections.unmodifiableMap(index);

            this.specialIds = Set.of(
                id(SpecialToken.PAD.value()),
                id(SpecialToken.UNK.value()),
                id(SpecialToken.CLS.value()),
                id(SpecialToken.SEP.value()),
                id(SpecialToken.MASK.value())
            );
        }

        static Vocabulary fromCorpus(List<String> corpus) {
            if (corpus == null || corpus.isEmpty()) {
                throw new IllegalArgumentException(
                    "Corpus cannot be empty."
                );
            }

            Set<String> words = new HashSet<>();

            for (String sentence : corpus) {
                Objects.requireNonNull(sentence);

                var matcher = TOKEN_PATTERN.matcher(
                    sentence.toLowerCase()
                );

                while (matcher.find()) {
                    words.add(matcher.group());
                }
            }

            List<String> result = new ArrayList<>();

            for (SpecialToken special : SpecialToken.values()) {
                result.add(special.value());
            }

            result.addAll(
                words.stream().sorted().toList()
            );

            return new Vocabulary(result);
        }

        int id(String token) {
            return ids.getOrDefault(
                token,
                ids.get(SpecialToken.UNK.value())
            );
        }

        int size() {
            return tokens.size();
        }

        int padId() {
            return id(SpecialToken.PAD.value());
        }

        int maskId() {
            return id(SpecialToken.MASK.value());
        }

        boolean isSpecial(int tokenId) {
            return specialIds.contains(tokenId);
        }

        List<String> tokens() {
            return tokens;
        }

        List<Integer> encode(
            String sentence,
            int maximumLength
        ) {
            return encodeSequence(
                sentence,
                maximumLength
            ).inputIds();
        }

        EncodedSequence encodeSequence(
            String sentence,
            int maximumLength
        ) {
            Objects.requireNonNull(sentence);

            if (maximumLength < 2) {
                throw new IllegalArgumentException(
                    "Maximum length must be at least two."
                );
            }

            var matcher = TOKEN_PATTERN.matcher(
                sentence.toLowerCase()
            );

            List<Integer> inputIds = new ArrayList<>();

            inputIds.add(id(SpecialToken.CLS.value()));

            int contentLimit = maximumLength - 2;

            while (matcher.find() &&
                inputIds.size() <= contentLimit) {

                inputIds.add(id(matcher.group()));
            }

            inputIds.add(id(SpecialToken.SEP.value()));

            List<Integer> mask = new ArrayList<>();

            for (int ignored : inputIds) {
                mask.add(1);
            }

            while (inputIds.size() < maximumLength) {
                inputIds.add(padId());
                mask.add(0);
            }

            return new EncodedSequence(inputIds, mask);
        }

        String decode(List<Integer> tokenIds) {
            List<String> words = new ArrayList<>();

            for (int tokenId : tokenIds) {
                if (tokenId < 0 || tokenId >= tokens.size()) {
                    throw new IllegalArgumentException(
                        "Invalid token ID."
                    );
                }

                String token = tokens.get(tokenId);

                if (SPECIAL_VALUES().contains(token)) {
                    continue;
                }

                words.add(token);
            }

            return String.join(" ", words);
        }

        private static Set<String> SPECIAL_VALUES() {
            return Arrays.stream(SpecialToken.values())
                .map(SpecialToken::value)
                .collect(Collectors.toUnmodifiableSet());
        }
    }


    // ========================================================
    // 5. MLM masking service
    // ========================================================

    static final class MaskingService {

        private final Vocabulary vocabulary;
        private final double probability;
        private final Random random;

        MaskingService(
            Vocabulary vocabulary,
            double probability,
            long seed
        ) {
            this.vocabulary = Objects.requireNonNull(vocabulary);

            if (probability < 0 || probability > 1) {
                throw new IllegalArgumentException(
                    "Invalid masking probability."
                );
            }

            this.probability = probability;
            this.random = new Random(seed);
        }

        MaskedExample mask(EncodedSequence encoded) {
            List<Integer> input = new ArrayList<>(
                encoded.inputIds()
            );

            List<Integer> labels = new ArrayList<>();

            for (int ignored : input) {
                labels.add(-100);
            }

            List<Integer> eligible = new ArrayList<>();

            for (int i = 0; i < input.size(); i++) {
                if (!vocabulary.isSpecial(input.get(i))) {
                    eligible.add(i);
                }
            }

            if (eligible.isEmpty()) {
                return new MaskedExample(
                    input,
                    encoded.attentionMask(),
                    labels
                );
            }

            List<Integer> selected = new ArrayList<>();

            for (int position : eligible) {
                if (random.nextDouble() < probability) {
                    selected.add(position);
                }
            }

            if (selected.isEmpty()) {
                selected.add(
                    eligible.get(random.nextInt(eligible.size()))
                );
            }

            for (int position : selected) {
                int original = input.get(position);

                labels.set(position, original);

                double choice = random.nextDouble();

                if (choice < 0.80) {
                    input.set(position, vocabulary.maskId());
                } else if (choice < 0.90) {
                    input.set(
                        position,
                        random.nextInt(vocabulary.size())
                    );
                }
            }

            return new MaskedExample(
                input,
                encoded.attentionMask(),
                labels
            );
        }
    }


    // ========================================================
    // 6. Matrix operations
    // ========================================================

    static final class MathOps {

        private MathOps() {}

        static double[][] randomMatrix(
            int rows,
            int columns,
            Random random,
            double scale
        ) {
            double[][] matrix = new double[rows][columns];

            for (int i = 0; i < rows; i++) {
                for (int j = 0; j < columns; j++) {
                    matrix[i][j] = random.nextGaussian() * scale;
                }
            }

            return matrix;
        }

        static double[] normalize(double[] values) {
            double mean = Arrays.stream(values).average().orElse(0);

            double variance = Arrays.stream(values)
                .map(value -> Math.pow(value - mean, 2))
                .average()
                .orElse(0);

            double[] result = new double[values.length];

            for (int i = 0; i < values.length; i++) {
                result[i] = (values[i] - mean) /
                    Math.sqrt(variance + 1e-6);
            }

            return result;
        }

        static double gelu(double value) {
            return 0.5 * value * (
                1 + Math.tanh(
                    Math.sqrt(2 / Math.PI) *
                    (value + 0.044715 * Math.pow(value, 3))
                )
            );
        }

        static double dot(double[] a, double[] b) {
            if (a.length != b.length) {
                throw new IllegalArgumentException(
                    "Vector dimension mismatch."
                );
            }

            double result = 0;

            for (int i = 0; i < a.length; i++) {
                result += a[i] * b[i];
            }

            return result;
        }

        static double[] softmax(double[] values) {
            double maximum = Arrays.stream(values)
                .max()
                .orElseThrow();

            double[] result = new double[values.length];

            double total = 0;

            for (int i = 0; i < values.length; i++) {
                result[i] = Math.exp(values[i] - maximum);
                total += result[i];
            }

            if (!Double.isFinite(total) || total <= 0) {
                throw new ArithmeticException(
                    "Softmax normalization failed."
                );
            }

            for (int i = 0; i < result.length; i++) {
                result[i] /= total;
            }

            return result;
        }

        static double[][] project(
            double[][] input,
            double[][] weights
        ) {
            double[][] output = new double[
                input.length
            ][weights[0].length];

            for (int i = 0; i < input.length; i++) {
                for (int j = 0; j < weights[0].length; j++) {
                    for (int k = 0; k < weights.length; k++) {
                        output[i][j] +=
                            input[i][k] * weights[k][j];
                    }
                }
            }

            return output;
        }
    }


    // ========================================================
    // 7. Attention result
    // ========================================================

    record AttentionResult(
        double[][] output,
        List<double[][]> attentionMaps
    ) {}


    // ========================================================
    // 8. Multi-head bidirectional attention
    // ========================================================

    static final class MultiHeadAttention {

        private final BertConfig config;

        private final double[][] query;
        private final double[][] key;
        private final double[][] value;
        private final double[][] output;

        MultiHeadAttention(
            BertConfig config,
            Random random
        ) {
            this.config = config;

            int hidden = config.hiddenSize();

            double scale = 1.0 / Math.sqrt(hidden);

            query = MathOps.randomMatrix(
                hidden, hidden, random, scale
            );

            key = MathOps.randomMatrix(
                hidden, hidden, random, scale
            );

            value = MathOps.randomMatrix(
                hidden, hidden, random, scale
            );

            output = MathOps.randomMatrix(
                hidden, hidden, random, scale
            );
        }

        AttentionResult forward(
            double[][] hidden,
            List<Integer> mask
        ) {
            if (hidden.length == 0 ||
                hidden.length != mask.size()) {
                throw new IllegalArgumentException(
                    "Invalid attention input."
                );
            }

            if (mask.stream().noneMatch(value -> value == 1)) {
                throw new IllegalArgumentException(
                    "No valid attention keys."
                );
            }

            double[][] q = MathOps.project(hidden, query);
            double[][] k = MathOps.project(hidden, key);
            double[][] v = MathOps.project(hidden, value);

            int sequence = hidden.length;
            int headSize = config.hiddenSize() /
                config.attentionHeads();

            double[][] context = new double[
                sequence
            ][config.hiddenSize()];

            List<double[][]> maps = new ArrayList<>();

            for (int head = 0;
                 head < config.attentionHeads();
                 head++) {

                int start = head * headSize;

                double[][] attention = new double[
                    sequence
                ][sequence];

                for (int i = 0; i < sequence; i++) {
                    double[] scores = new double[sequence];

                    for (int j = 0; j < sequence; j++) {
                        if (mask.get(j) == 0) {
                            scores[j] = Double.NEGATIVE_INFINITY;
                            continue;
                        }

                        double score = 0;

                        for (int d = 0; d < headSize; d++) {
                            score += q[i][start + d] *
                                k[j][start + d];
                        }

                        scores[j] = score / Math.sqrt(headSize);
                    }

                    attention[i] = MathOps.softmax(scores);

                    for (int d = 0; d < headSize; d++) {
                        for (int j = 0; j < sequence; j++) {
                            context[i][start + d] +=
                                attention[i][j] *
                                v[j][start + d];
                        }
                    }
                }

                maps.add(attention);
            }

            return new AttentionResult(
                MathOps.project(context, output),
                List.copyOf(maps)
            );
        }
    }


    // ========================================================
    // 9. Transformer encoder layer
    // ========================================================

    static final class EncoderLayer {

        private final MultiHeadAttention attention;
        private final double[][] intermediate;
        private final double[][] projection;

        EncoderLayer(
            BertConfig config,
            Random random
        ) {
            attention = new MultiHeadAttention(config, random);

            intermediate = MathOps.randomMatrix(
                config.hiddenSize(),
                config.intermediateSize(),
                random,
                1.0 / Math.sqrt(config.hiddenSize())
            );

            projection = MathOps.randomMatrix(
                config.intermediateSize(),
                config.hiddenSize(),
                random,
                1.0 / Math.sqrt(config.intermediateSize())
            );
        }

        AttentionResult forward(
            double[][] input,
            List<Integer> mask
        ) {
            AttentionResult attentionResult =
                attention.forward(input, mask);

            double[][] residual = new double[
                input.length
            ][input[0].length];

            for (int i = 0; i < input.length; i++) {
                for (int j = 0; j < input[i].length; j++) {
                    residual[i][j] =
                        input[i][j] +
                        attentionResult.output()[i][j];
                }

                residual[i] = MathOps.normalize(residual[i]);
            }

            double[][] feedForward = MathOps.project(
                residual,
                intermediate
            );

            for (int i = 0; i < feedForward.length; i++) {
                for (int j = 0; j < feedForward[i].length; j++) {
                    feedForward[i][j] =
                        MathOps.gelu(feedForward[i][j]);
                }
            }

            feedForward = MathOps.project(
                feedForward,
                projection
            );

            double[][] output = new double[
                residual.length
            ][residual[0].length];

            for (int i = 0; i < output.length; i++) {
                for (int j = 0; j < output[i].length; j++) {
                    output[i][j] =
                        residual[i][j] + feedForward[i][j];
                }

                output[i] = MathOps.normalize(output[i]);
            }

            return new AttentionResult(
                output,
                attentionResult.attentionMaps()
            );
        }
    }


    // ========================================================
    // 10. Model output
    // ========================================================

    record ModelOutput(
        double[][] hiddenStates,
        double[][] logits,
        List<List<double[][]>> attentionHistory
    ) {}


    // ========================================================
    // 11. BERT model
    // ========================================================

    static final class BertModel {

        private final BertConfig config;
        private final Random random;

        private final double[][] tokenEmbeddings;
        private final double[][] positionEmbeddings;

        private final List<EncoderLayer> layers;

        private final double[][] mlmTransform;
        private final double[] decoderBias;

        BertModel(
            BertConfig config,
            long seed
        ) {
            this.config = config;
            this.random = new Random(seed);

            tokenEmbeddings = MathOps.randomMatrix(
                config.vocabularySize(),
                config.hiddenSize(),
                random,
                0.02
            );

            positionEmbeddings = MathOps.randomMatrix(
                config.maximumPositions(),
                config.hiddenSize(),
                random,
                0.02
            );

            layers = new ArrayList<>();

            for (int i = 0; i < config.encoderLayers(); i++) {
                layers.add(
                    new EncoderLayer(config, random)
                );
            }

            mlmTransform = MathOps.randomMatrix(
                config.hiddenSize(),
                config.hiddenSize(),
                random,
                1.0 / Math.sqrt(config.hiddenSize())
            );

            decoderBias = new double[config.vocabularySize()];
        }

        ModelOutput forward(
            List<Integer> inputIds,
            List<Integer> attentionMask
        ) {
            if (inputIds.isEmpty() ||
                inputIds.size() != attentionMask.size()) {
                throw new IllegalArgumentException(
                    "Invalid model input."
                );
            }

            if (inputIds.size() > config.maximumPositions()) {
                throw new IllegalArgumentException(
                    "Sequence exceeds position limit."
                );
            }

            double[][] hidden = new double[
                inputIds.size()
            ][config.hiddenSize()];

            for (int i = 0; i < inputIds.size(); i++) {
                int tokenId = inputIds.get(i);

                if (tokenId < 0 ||
                    tokenId >= config.vocabularySize()) {
                    throw new IllegalArgumentException(
                        "Invalid token ID."
                    );
                }

                for (int j = 0; j < config.hiddenSize(); j++) {
                    hidden[i][j] =
                        tokenEmbeddings[tokenId][j] +
                        positionEmbeddings[i][j];
                }
            }

            List<List<double[][]>> attentionHistory =
                new ArrayList<>();

            for (EncoderLayer layer : layers) {
                AttentionResult result = layer.forward(
                    hidden,
                    attentionMask
                );

                hidden = result.output();

                attentionHistory.add(
                    result.attentionMaps()
                );
            }

            double[][] transformed = MathOps.project(
                hidden,
                mlmTransform
            );

            double[][] logits = new double[
                inputIds.size()
            ][config.vocabularySize()];

            for (int i = 0; i < transformed.length; i++) {
                transformed[i] = MathOps.normalize(
                    transformed[i]
                );

                for (int j = 0; j < transformed[i].length; j++) {
                    transformed[i][j] =
                        MathOps.gelu(transformed[i][j]);
                }

                // Output decoder shares input embedding weights.
                for (int token = 0;
                     token < config.vocabularySize();
                     token++) {

                    logits[i][token] =
                        MathOps.dot(
                            transformed[i],
                            tokenEmbeddings[token]
                        ) + decoderBias[token];
                }
            }

            return new ModelOutput(
                hidden,
                logits,
                List.copyOf(attentionHistory)
            );
        }
    }


    // ========================================================
    // 12. Evaluation service
    // ========================================================

    static final class EvaluationService {

        Metrics evaluate(
            double[][] logits,
            List<Integer> labels
        ) {
            if (logits.length != labels.size()) {
                throw new IllegalArgumentException(
                    "Evaluation dimensions differ."
                );
            }

            double totalLoss = 0;
            int correct = 0;
            int targets = 0;

            for (int i = 0; i < labels.size(); i++) {
                int label = labels.get(i);

                if (label == -100) {
                    continue;
                }

                if (label < 0 || label >= logits[i].length) {
                    throw new IllegalArgumentException(
                        "Invalid MLM label."
                    );
                }

                double[] probabilities = MathOps.softmax(
                    logits[i]
                );

                totalLoss -= Math.log(
                    Math.max(probabilities[label], 1e-12)
                );

                int prediction = 0;

                for (int j = 1; j < logits[i].length; j++) {
                    if (logits[i][j] > logits[i][prediction]) {
                        prediction = j;
                    }
                }

                if (prediction == label) {
                    correct++;
                }

                targets++;
            }

            if (targets == 0) {
                throw new IllegalStateException(
                    "No masked targets available."
                );
            }

            return new Metrics(
                totalLoss / targets,
                (double) correct / targets,
                targets
            );
        }
    }


    // ========================================================
    // 13. Enterprise pretraining service
    // ========================================================

    static final class PretrainingService {

        private final Vocabulary vocabulary;
        private final BertModel model;
        private final MaskingService masking;
        private final EvaluationService evaluation;

        private PipelineState state = PipelineState.IDLE;

        PretrainingService(
            BertConfig config,
            Vocabulary vocabulary
        ) {
            this.vocabulary = vocabulary;
            this.model = new BertModel(config, 42);

            this.masking = new MaskingService(
                vocabulary,
                0.15,
                42
            );

            this.evaluation = new EvaluationService();
        }

        synchronized PipelineState state() {
            return state;
        }

        synchronized List<ExampleResult> execute(
            List<String> corpus,
            int maximumLength
        ) {
            if (state == PipelineState.RUNNING) {
                throw new IllegalStateException(
                    "Pretraining is already running."
                );
            }

            if (corpus == null || corpus.isEmpty()) {
                throw new IllegalArgumentException(
                    "Training corpus cannot be empty."
                );
            }

            if (maximumLength <= 0) {
                throw new IllegalArgumentException(
                    "Invalid sequence length."
                );
            }

            state = PipelineState.RUNNING;

            try {
                List<ExampleResult> results = new ArrayList<>();

                for (int i = 0; i < corpus.size(); i++) {
                    String sentence = Objects.requireNonNull(
                        corpus.get(i)
                    );

                    EncodedSequence encoded =
                        vocabulary.encodeSequence(
                            sentence,
                            maximumLength
                        );

                    MaskedExample example = masking.mask(encoded);

                    ModelOutput output = model.forward(
                        example.inputIds(),
                        example.attentionMask()
                    );

                    Metrics metrics = evaluation.evaluate(
                        output.logits(),
                        example.labels()
                    );

                    results.add(
                        new ExampleResult(i + 1, metrics)
                    );
                }

                state = PipelineState.COMPLETED;

                return List.copyOf(results);

            } catch (RuntimeException exception) {
                state = PipelineState.FAILED;
                throw exception;
            }
        }
    }


    // ========================================================
    // 14. Metadata persistence
    // ========================================================

    static void saveMetadata(
        BertConfig config,
        Vocabulary vocabulary,
        Path destination
    ) throws IOException {

        String metadata = """
            {
              "architecture": "BERT",
              "objective": "Masked Language Modeling",
              "vocabulary_size": %d,
              "hidden_size": %d,
              "attention_heads": %d,
              "encoder_layers": %d,
              "maximum_positions": %d,
              "intermediate_size": %d,
              "vocabulary": %s
            }
            """.formatted(
                config.vocabularySize(),
                config.hiddenSize(),
                config.attentionHeads(),
                config.encoderLayers(),
                config.maximumPositions(),
                config.intermediateSize(),
                vocabulary.tokens().stream()
                    .map(token -> "\"" + token
                        .replace("\\", "\\\\")
                        .replace("\"", "\\\"") + "\"")
                    .collect(Collectors.joining(", ", "[", "]"))
            );

        Files.writeString(
            destination,
            metadata,
            StandardCharsets.UTF_8
        );
    }


    // ========================================================
    // 15. Application entry point
    // ========================================================

    public static void main(String[] args) {
        List<String> corpus = List.of(
            "BERT learns contextual language representations.",
            "Transformers use bidirectional self attention.",
            "Masked language modeling predicts missing tokens.",
            "Language models learn from large text collections.",
            "Attention connects words across a sequence.",
            "BERT uses transformer encoder layers."
        );

        try {
            Vocabulary vocabulary =
                Vocabulary.fromCorpus(corpus);

            BertConfig config = new BertConfig(
                vocabulary.size(),
                32,
                4,
                2,
                32,
                64
            );

            PretrainingService service =
                new PretrainingService(config, vocabulary);

            System.out.println("BERT ENTERPRISE MODEL");
            System.out.println("=====================");
            System.out.println(
                "Vocabulary size: " + config.vocabularySize()
            );
            System.out.println(
                "Hidden dimensions: " + config.hiddenSize()
            );
            System.out.println(
                "Attention heads: " + config.attentionHeads()
            );
            System.out.println(
                "Encoder layers: " + config.encoderLayers()
            );

            List<ExampleResult> results = service.execute(
                corpus,
                24
            );

            double meanLoss = results.stream()
                .mapToDouble(result -> result.metrics().loss())
                .average()
                .orElseThrow();

            double meanAccuracy = results.stream()
                .mapToDouble(result -> result.metrics().accuracy())
                .average()
                .orElseThrow();

            System.out.println("\nEVALUATION");

            for (ExampleResult result : results) {
                System.out.printf(
                    "Example %d | Loss %.4f | Accuracy %.4f%n",
                    result.exampleNumber(),
                    result.metrics().loss(),
                    result.metrics().accuracy()
                );
            }

            System.out.printf(
                "%nMean initial loss: %.4f%n",
                meanLoss
            );

            System.out.printf(
                "Mean initial accuracy: %.4f%n",
                meanAccuracy
            );

            System.out.println(
                "Pipeline state: " + service.state()
            );

            saveMetadata(
                config,
                vocabulary,
                Path.of("bert_metadata.json")
            );

            System.out.println("Metadata persisted.");

            System.out.println(
                "Note: This implementation performs forward evaluation, "
                + "not gradient-based parameter training."
            );

        } catch (IOException | RuntimeException exception) {
            System.err.println(
                "BERT execution failed: " + exception.getMessage()
            );

            System.exit(1);
        }
    }
}
