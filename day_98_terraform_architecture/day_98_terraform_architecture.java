import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Objects;
import java.util.Random;
import java.util.stream.IntStream;

/**
 * Enterprise-oriented Transformer Architecture implementation.
 *
 * Models:
 * - Encoder and decoder layers
 * - Multi-head attention
 * - Causal masking
 * - Encoder-decoder cross-attention
 * - Residual connections
 * - Layer normalization
 * - Position-wise feed-forward networks
 * - Architecture validation and inference services
 *
 * Java version: 17
 */
public class TransformerArchitecture {

    public enum LayerType {
        ENCODER,
        DECODER
    }

    public enum AttentionMode {
        SELF_ATTENTION,
        CAUSAL_SELF_ATTENTION,
        CROSS_ATTENTION
    }

    public record ModelConfig(
            int vocabularySize,
            int dModel,
            int numHeads,
            int dFF,
            int encoderLayers,
            int decoderLayers,
            int maximumSequenceLength,
            double epsilon,
            long seed
    ) {
        public ModelConfig {
            if (vocabularySize < 2 ||
                    dModel <= 0 ||
                    numHeads <= 0 ||
                    dFF < dModel ||
                    encoderLayers <= 0 ||
                    decoderLayers <= 0 ||
                    maximumSequenceLength <= 0) {
                throw new IllegalArgumentException(
                        "Invalid transformer dimensions."
                );
            }

            if (dModel % numHeads != 0) {
                throw new IllegalArgumentException(
                        "dModel must be divisible by numHeads."
                );
            }

            if (!Double.isFinite(epsilon) || epsilon <= 0) {
                throw new IllegalArgumentException(
                        "Invalid normalization epsilon."
                );
            }
        }

        public static ModelConfig standard() {
            return new ModelConfig(
                    16, 8, 2, 16,
                    2, 2, 64,
                    1e-5, 42
            );
        }
    }

    public record InferenceResult(
            List<List<Double>> logits,
            List<Integer> predictions,
            long executionTimeNanos
    ) {
        public InferenceResult {
            logits = logits.stream()
                    .map(List::copyOf)
                    .toList();

            predictions = List.copyOf(predictions);
        }
    }

    public static final class Matrix {
        private final double[][] values;

        public Matrix(double[][] values) {
            Objects.requireNonNull(values, "Matrix cannot be null.");

            if (values.length == 0 || values[0].length == 0) {
                throw new IllegalArgumentException(
                        "Matrix cannot be empty."
                );
            }

            int columns = values[0].length;
            this.values = new double[values.length][columns];

            for (int i = 0; i < values.length; i++) {
                if (values[i].length != columns) {
                    throw new IllegalArgumentException(
                            "Matrix must be rectangular."
                    );
                }

                for (int j = 0; j < columns; j++) {
                    if (!Double.isFinite(values[i][j])) {
                        throw new IllegalArgumentException(
                                "Matrix contains non-finite values."
                        );
                    }

                    this.values[i][j] = values[i][j];
                }
            }
        }

        public int rows() {
            return values.length;
        }

        public int columns() {
            return values[0].length;
        }

        public double get(int row, int column) {
            return values[row][column];
        }

        public double[][] copyValues() {
            double[][] copy = new double[rows()][columns()];

            for (int i = 0; i < rows(); i++) {
                copy[i] = values[i].clone();
            }

            return copy;
        }

        public static Matrix zeros(int rows, int columns) {
            return new Matrix(new double[rows][columns]);
        }

        public Matrix add(Matrix other) {
            requireSameDimensions(this, other);

            double[][] result = new double[rows()][columns()];

            for (int i = 0; i < rows(); i++) {
                for (int j = 0; j < columns(); j++) {
                    result[i][j] = values[i][j] + other.values[i][j];
                }
            }

            return new Matrix(result);
        }

        public Matrix multiply(Matrix other) {
            if (columns() != other.rows()) {
                throw new IllegalArgumentException(
                        "Matrix multiplication dimension mismatch."
                );
            }

            double[][] result =
                    new double[rows()][other.columns()];

            for (int i = 0; i < rows(); i++) {
                for (int k = 0; k < columns(); k++) {
                    for (int j = 0; j < other.columns(); j++) {
                        result[i][j] +=
                                values[i][k] * other.values[k][j];
                    }
                }
            }

            return new Matrix(result);
        }

        private static void requireSameDimensions(
                Matrix first,
                Matrix second
        ) {
            if (first.rows() != second.rows() ||
                    first.columns() != second.columns()) {
                throw new IllegalArgumentException(
                        "Residual connection dimensions differ."
                );
            }
        }
    }

    public static final class ParameterInitializer {
        private final Random random;

        public ParameterInitializer(long seed) {
            random = new Random(seed);
        }

        public Matrix matrix(int rows, int columns) {
            double limit = Math.sqrt(
                    6.0 / (rows + columns)
            );

            double[][] values = new double[rows][columns];

            for (int i = 0; i < rows; i++) {
                for (int j = 0; j < columns; j++) {
                    values[i][j] =
                            random.nextDouble() * 2 * limit - limit;
                }
            }

            return new Matrix(values);
        }

        public double[] vector(int size, double initialValue) {
            double[] result = new double[size];
            Arrays.fill(result, initialValue);
            return result;
        }
    }

    public static final class LinearLayer {
        private final Matrix weights;
        private final double[] bias;

        public LinearLayer(
                int inputSize,
                int outputSize,
                ParameterInitializer initializer
        ) {
            weights = initializer.matrix(inputSize, outputSize);
            bias = initializer.vector(outputSize, 0.0);
        }

        public Matrix forward(Matrix input) {
            Matrix projected = input.multiply(weights);
            double[][] result = projected.copyValues();

            for (int i = 0; i < projected.rows(); i++) {
                for (int j = 0; j < projected.columns(); j++) {
                    result[i][j] += bias[j];
                }
            }

            return new Matrix(result);
        }
    }

    public static final class LayerNormalization {
        private final double[] gamma;
        private final double[] beta;
        private final double epsilon;

        public LayerNormalization(int dimensions, double epsilon) {
            this.gamma = new double[dimensions];
            this.beta = new double[dimensions];

            Arrays.fill(gamma, 1.0);
            this.epsilon = epsilon;
        }

        public Matrix forward(Matrix input) {
            if (input.columns() != gamma.length) {
                throw new IllegalArgumentException(
                        "Layer normalization dimension mismatch."
                );
            }

            double[][] output = new double[
                    input.rows()
            ][input.columns()];

            for (int i = 0; i < input.rows(); i++) {
                double mean = 0.0;

                for (int j = 0; j < input.columns(); j++) {
                    mean += input.get(i, j);
                }

                mean /= input.columns();

                double variance = 0.0;

                for (int j = 0; j < input.columns(); j++) {
                    double difference = input.get(i, j) - mean;
                    variance += difference * difference;
                }

                variance /= input.columns();

                double inverseStd =
                        1.0 / Math.sqrt(variance + epsilon);

                for (int j = 0; j < input.columns(); j++) {
                    output[i][j] =
                            (input.get(i, j) - mean)
                                    * inverseStd
                                    * gamma[j]
                                    + beta[j];
                }
            }

            return new Matrix(output);
        }
    }

    public static final class MultiHeadAttention {
        private final int numberOfHeads;
        private final int headDimension;
        private final double scale;

        private final LinearLayer queryProjection;
        private final LinearLayer keyProjection;
        private final LinearLayer valueProjection;
        private final LinearLayer outputProjection;

        public MultiHeadAttention(
                ModelConfig config,
                ParameterInitializer initializer
        ) {
            numberOfHeads = config.numHeads();
            headDimension = config.dModel() / numberOfHeads;
            scale = Math.sqrt(headDimension);

            queryProjection = new LinearLayer(
                    config.dModel(), config.dModel(), initializer
            );

            keyProjection = new LinearLayer(
                    config.dModel(), config.dModel(), initializer
            );

            valueProjection = new LinearLayer(
                    config.dModel(), config.dModel(), initializer
            );

            outputProjection = new LinearLayer(
                    config.dModel(), config.dModel(), initializer
            );
        }

        private List<Matrix> split(Matrix input) {
            List<Matrix> heads = new ArrayList<>();

            for (int h = 0; h < numberOfHeads; h++) {
                double[][] values =
                        new double[input.rows()][headDimension];

                for (int i = 0; i < input.rows(); i++) {
                    for (int j = 0; j < headDimension; j++) {
                        values[i][j] =
                                input.get(
                                        i,
                                        h * headDimension + j
                                );
                    }
                }

                heads.add(new Matrix(values));
            }

            return heads;
        }

        private Matrix merge(List<Matrix> heads) {
            double[][] result =
                    new double[heads.get(0).rows()]
                            [numberOfHeads * headDimension];

            for (int h = 0; h < numberOfHeads; h++) {
                Matrix current = heads.get(h);

                for (int i = 0; i < current.rows(); i++) {
                    for (int j = 0; j < headDimension; j++) {
                        result[i][h * headDimension + j] =
                                current.get(i, j);
                    }
                }
            }

            return new Matrix(result);
        }

        private double[] softmax(double[] scores) {
            double maximum = Arrays.stream(scores)
                    .max()
                    .orElseThrow();

            double[] result = new double[scores.length];
            double total = 0.0;

            for (int i = 0; i < scores.length; i++) {
                result[i] = Math.exp(scores[i] - maximum);
                total += result[i];
            }

            for (int i = 0; i < result.length; i++) {
                result[i] /= total;
            }

            return result;
        }

        public Matrix forward(
                Matrix queryInput,
                Matrix keyInput,
                Matrix valueInput,
                AttentionMode mode,
                boolean[] paddingMask
        ) {
            if (keyInput.rows() != valueInput.rows()) {
                throw new IllegalArgumentException(
                        "Key and value sequence lengths differ."
                );
            }

            if (paddingMask != null &&
                    paddingMask.length != keyInput.rows()) {
                throw new IllegalArgumentException(
                        "Invalid padding mask."
                );
            }

            List<Matrix> queries =
                    split(queryProjection.forward(queryInput));

            List<Matrix> keys =
                    split(keyProjection.forward(keyInput));

            List<Matrix> values =
                    split(valueProjection.forward(valueInput));

            List<Matrix> results = new ArrayList<>();

            for (int h = 0; h < numberOfHeads; h++) {
                double[][] output =
                        new double[queryInput.rows()][headDimension];

                for (int i = 0; i < queryInput.rows(); i++) {
                    double[] scores = new double[keyInput.rows()];

                    for (int j = 0; j < keyInput.rows(); j++) {
                        double dot = 0.0;

                        for (int d = 0; d < headDimension; d++) {
                            dot += queries.get(h).get(i, d)
                                    * keys.get(h).get(j, d);
                        }

                        boolean future =
                                mode == AttentionMode.CAUSAL_SELF_ATTENTION
                                        && j > i;

                        boolean padding =
                                paddingMask != null && !paddingMask[j];

                        scores[j] = future || padding
                                ? -1e30
                                : dot / scale;
                    }

                    double[] probabilities = softmax(scores);

                    for (int j = 0; j < values.get(h).rows(); j++) {
                        for (int d = 0; d < headDimension; d++) {
                            output[i][d] +=
                                    probabilities[j]
                                            * values.get(h).get(j, d);
                        }
                    }
                }

                results.add(new Matrix(output));
            }

            return outputProjection.forward(merge(results));
        }
    }

    public static final class FeedForwardNetwork {
        private final LinearLayer first;
        private final LinearLayer second;

        public FeedForwardNetwork(
                ModelConfig config,
                ParameterInitializer initializer
        ) {
            first = new LinearLayer(
                    config.dModel(), config.dFF(), initializer
            );

            second = new LinearLayer(
                    config.dFF(), config.dModel(), initializer
            );
        }

        public Matrix forward(Matrix input) {
            Matrix hidden = first.forward(input);
            double[][] activated = hidden.copyValues();

            for (int i = 0; i < hidden.rows(); i++) {
                for (int j = 0; j < hidden.columns(); j++) {
                    activated[i][j] =
                            Math.max(0.0, activated[i][j]);
                }
            }

            return second.forward(new Matrix(activated));
        }
    }

    public static final class EncoderLayer {
        private final MultiHeadAttention attention;
        private final FeedForwardNetwork feedForward;
        private final LayerNormalization norm1;
        private final LayerNormalization norm2;

        public EncoderLayer(
                ModelConfig config,
                ParameterInitializer initializer
        ) {
            attention = new MultiHeadAttention(config, initializer);
            feedForward = new FeedForwardNetwork(config, initializer);

            norm1 = new LayerNormalization(
                    config.dModel(), config.epsilon()
            );

            norm2 = new LayerNormalization(
                    config.dModel(), config.epsilon()
            );
        }

        public Matrix forward(Matrix input, boolean[] sourceMask) {
            Matrix attentionOutput = attention.forward(
                    input,
                    input,
                    input,
                    AttentionMode.SELF_ATTENTION,
                    sourceMask
            );

            Matrix state = norm1.forward(
                    input.add(attentionOutput)
            );

            Matrix feedForwardOutput = feedForward.forward(state);

            return norm2.forward(
                    state.add(feedForwardOutput)
            );
        }
    }

    public static final class DecoderLayer {
        private final MultiHeadAttention selfAttention;
        private final MultiHeadAttention crossAttention;
        private final FeedForwardNetwork feedForward;

        private final LayerNormalization norm1;
        private final LayerNormalization norm2;
        private final LayerNormalization norm3;

        public DecoderLayer(
                ModelConfig config,
                ParameterInitializer initializer
        ) {
            selfAttention = new MultiHeadAttention(config, initializer);
            crossAttention = new MultiHeadAttention(config, initializer);
            feedForward = new FeedForwardNetwork(config, initializer);

            norm1 = new LayerNormalization(
                    config.dModel(), config.epsilon()
            );

            norm2 = new LayerNormalization(
                    config.dModel(), config.epsilon()
            );

            norm3 = new LayerNormalization(
                    config.dModel(), config.epsilon()
            );
        }

        public Matrix forward(
                Matrix input,
                Matrix encoderOutput,
                boolean[] sourceMask
        ) {
            Matrix selfOutput = selfAttention.forward(
                    input,
                    input,
                    input,
                    AttentionMode.CAUSAL_SELF_ATTENTION,
                    null
            );

            Matrix state = norm1.forward(
                    input.add(selfOutput)
            );

            Matrix crossOutput = crossAttention.forward(
                    state,
                    encoderOutput,
                    encoderOutput,
                    AttentionMode.CROSS_ATTENTION,
                    sourceMask
            );

            state = norm2.forward(
                    state.add(crossOutput)
            );

            Matrix feedOutput = feedForward.forward(state);

            return norm3.forward(
                    state.add(feedOutput)
            );
        }
    }

    public static final class TransformerService {
        private final ModelConfig config;
        private final Matrix embedding;

        private final List<EncoderLayer> encoder;
        private final List<DecoderLayer> decoder;

        private final LinearLayer outputProjection;

        public TransformerService(ModelConfig config) {
            this.config = Objects.requireNonNull(config);

            ParameterInitializer initializer =
                    new ParameterInitializer(config.seed());

            embedding = initializer.matrix(
                    config.vocabularySize(),
                    config.dModel()
            );

            encoder = IntStream.range(
                    0, config.encoderLayers()
            ).mapToObj(
                    ignored -> new EncoderLayer(config, initializer)
            ).toList();

            decoder = IntStream.range(
                    0, config.decoderLayers()
            ).mapToObj(
                    ignored -> new DecoderLayer(config, initializer)
            ).toList();

            outputProjection = new LinearLayer(
                    config.dModel(),
                    config.vocabularySize(),
                    initializer
            );
        }

        private double positionalEncoding(int position, int dimension) {
            double exponent =
                    2.0 * (dimension / 2) / config.dModel();

            double angle = position / Math.pow(10000.0, exponent);

            return dimension % 2 == 0
                    ? Math.sin(angle)
                    : Math.cos(angle);
        }

        private Matrix embed(List<Integer> tokens) {
            if (tokens == null ||
                    tokens.isEmpty() ||
                    tokens.size() > config.maximumSequenceLength()) {
                throw new IllegalArgumentException(
                        "Invalid token sequence length."
                );
            }

            double[][] result =
                    new double[tokens.size()][config.dModel()];

            for (int i = 0; i < tokens.size(); i++) {
                Integer token = tokens.get(i);

                if (token == null ||
                        token < 0 ||
                        token >= config.vocabularySize()) {
                    throw new IllegalArgumentException(
                            "Token outside vocabulary."
                    );
                }

                for (int j = 0; j < config.dModel(); j++) {
                    result[i][j] =
                            embedding.get(token, j)
                                    + positionalEncoding(i, j);
                }
            }

            return new Matrix(result);
        }

        public Matrix encode(
                List<Integer> source,
                boolean[] sourceMask
        ) {
            if (sourceMask != null &&
                    sourceMask.length != source.size()) {
                throw new IllegalArgumentException(
                        "Source mask length mismatch."
                );
            }

            Matrix state = embed(source);

            for (EncoderLayer layer : encoder) {
                state = layer.forward(state, sourceMask);
            }

            return state;
        }

        public Matrix decode(
                List<Integer> target,
                Matrix encoderOutput,
                boolean[] sourceMask
        ) {
            Matrix state = embed(target);

            for (DecoderLayer layer : decoder) {
                state = layer.forward(
                        state,
                        encoderOutput,
                        sourceMask
                );
            }

            return state;
        }

        public InferenceResult infer(
                List<Integer> source,
                List<Integer> target
        ) {
            long started = System.nanoTime();

            Matrix encoderOutput = encode(source, null);

            Matrix decoderOutput = decode(
                    target,
                    encoderOutput,
                    null
            );

            Matrix logits = outputProjection.forward(decoderOutput);

            List<Integer> predictions = new ArrayList<>();

            for (int i = 0; i < logits.rows(); i++) {
                int bestIndex = 0;

                for (int j = 1; j < logits.columns(); j++) {
                    if (logits.get(i, j) > logits.get(i, bestIndex)) {
                        bestIndex = j;
                    }
                }

                predictions.add(bestIndex);
            }

            List<List<Double>> output = new ArrayList<>();

            for (int i = 0; i < logits.rows(); i++) {
                List<Double> row = new ArrayList<>();

                for (int j = 0; j < logits.columns(); j++) {
                    row.add(logits.get(i, j));
                }

                output.add(Collections.unmodifiableList(row));
            }

            return new InferenceResult(
                    output,
                    predictions,
                    System.nanoTime() - started
            );
        }
    }

    public static void main(String[] args) {
        try {
            ModelConfig config = ModelConfig.standard();

            TransformerService service =
                    new TransformerService(config);

            List<Integer> source = List.of(1, 2, 3, 4);
            List<Integer> target = List.of(1, 5, 6);

            InferenceResult result = service.infer(source, target);

            if (result.logits().size() != target.size()) {
                throw new AssertionError("Incorrect output sequence length.");
            }

            if (result.predictions().size() != target.size()) {
                throw new AssertionError("Incorrect prediction count.");
            }

            if (result.logits().get(0).size() != config.vocabularySize()) {
                throw new AssertionError("Incorrect vocabulary projection.");
            }

            for (List<Double> row : result.logits()) {
                for (double value : row) {
                    if (!Double.isFinite(value)) {
                        throw new AssertionError("Non-finite output detected.");
                    }
                }
            }

            // Test invalid configuration.
            boolean invalidConfigurationRejected = false;

            try {
                new ModelConfig(
                        16, 7, 2, 16,
                        2, 2, 64, 1e-5, 42
                );
            } catch (IllegalArgumentException expected) {
                invalidConfigurationRejected = true;
            }

            if (!invalidConfigurationRejected) {
                throw new AssertionError(
                        "Invalid configuration was accepted."
                );
            }

            // Test invalid token rejection.
            boolean invalidTokenRejected = false;

            try {
                service.infer(
                        List.of(1, 999),
                        List.of(1)
                );
            } catch (IllegalArgumentException expected) {
                invalidTokenRejected = true;
            }

            if (!invalidTokenRejected) {
                throw new AssertionError(
                        "Invalid token was accepted."
                );
            }

            System.out.println("Enterprise Transformer Service");
            System.out.println("--------------------------------");
            System.out.println("Encoder layers: " + config.encoderLayers());
            System.out.println("Decoder layers: " + config.decoderLayers());
            System.out.println("Model dimension: " + config.dModel());
            System.out.println("Attention heads: " + config.numHeads());
            System.out.println("Feed-forward dimension: " + config.dFF());
            System.out.println("Predictions: " + result.predictions());

            System.out.printf(
                    "Execution time: %.3f ms%n",
                    result.executionTimeNanos() / 1_000_000.0
            );

            System.out.println("All Java 17 tests passed.");

        } catch (Exception exception) {
            System.err.println(
                    "Transformer service failure: "
                            + exception.getMessage()
            );

            System.exit(1);
        }
    }
}
