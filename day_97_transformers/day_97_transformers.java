import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.HashMap;
import java.util.Objects;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CompletionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicLong;
import java.util.logging.Level;
import java.util.logging.Logger;

/**
 * Enterprise Transformer Inference and Attention Governance.
 *
 * Java 17 implementation covering:
 * - Domain-specific model configuration
 * - Sinusoidal positional encoding
 * - Scaled dot-product attention
 * - Multi-head attention
 * - Transformer encoder layers
 * - Residual connections and normalization
 * - Asynchronous inference service
 * - Request limits, metrics and lifecycle management
 *
 * No external dependencies.
 */
public class TransformerEnterprise {

    private static final Logger LOGGER =
        Logger.getLogger(TransformerEnterprise.class.getName());

    private TransformerEnterprise() {}

    public static class ModelException extends RuntimeException {
        public ModelException(String message) {
            super(message);
        }
    }

    public static class DimensionException extends ModelException {
        public DimensionException(String message) {
            super(message);
        }
    }

    public enum Activation {
        RELU,
        GELU
    }

    public enum AttentionMode {
        BIDIRECTIONAL,
        CAUSAL
    }

    public enum ModelStatus {
        INITIALIZING,
        READY,
        DRAINING,
        STOPPED,
        FAILED
    }

    public record ModelConfig(
        int dModel,
        int heads,
        int layers,
        int maxSequenceLength,
        long seed,
        Activation activation
    ) {
        public ModelConfig {
            if (dModel <= 0 || heads <= 0 || layers <= 0) {
                throw new ModelException(
                    "Model dimensions must be positive"
                );
            }

            if (dModel % heads != 0) {
                throw new ModelException(
                    "Model dimension must be divisible by heads"
                );
            }

            if (layers > 32 || maxSequenceLength <= 0) {
                throw new ModelException(
                    "Invalid model capacity"
                );
            }

            Objects.requireNonNull(activation);
        }

        public int headDimension() {
            return dModel / heads;
        }
    }

    public record InferenceRequest(
        String requestId,
        List<List<Double>> embeddings,
        AttentionMode mode
    ) {
        public InferenceRequest {
            if (
                requestId == null ||
                requestId.isBlank() ||
                requestId.length() > 128
            ) {
                throw new ModelException("Invalid request identifier");
            }

            Objects.requireNonNull(embeddings);
            Objects.requireNonNull(mode);

            // Defensive copies prevent caller mutation during inference.
            embeddings = immutableMatrix(embeddings);
        }
    }

    public record InferenceResult(
        String requestId,
        List<List<Double>> output,
        List<List<List<List<Double>>>> attentionWeights,
        long processingTimeNanos
    ) {}

    public interface InferenceListener {
        void onCompleted(InferenceResult result);

        void onFailed(String requestId, Throwable error);
    }

    public static final class MatrixOps {

        private MatrixOps() {}

        public static void validate(
            List<List<Double>> matrix,
            String name
        ) {
            if (matrix == null || matrix.isEmpty()) {
                throw new ModelException(name + " cannot be empty");
            }

            if (matrix.get(0) == null || matrix.get(0).isEmpty()) {
                throw new ModelException(name + " has empty rows");
            }

            int columns = matrix.get(0).size();

            for (List<Double> row : matrix) {
                if (row == null || row.size() != columns) {
                    throw new DimensionException(
                        name + " must be rectangular"
                    );
                }

                for (Double value : row) {
                    if (
                        value == null ||
                        !Double.isFinite(value)
                    ) {
                        throw new ModelException(
                            name + " contains invalid values"
                        );
                    }
                }
            }
        }

        public static List<List<Double>> immutableMatrix(
            List<List<Double>> matrix
        ) {
            validate(matrix, "matrix");

            List<List<Double>> result = new ArrayList<>();

            for (List<Double> row : matrix) {
                result.add(List.copyOf(row));
            }

            return List.copyOf(result);
        }

        public static List<List<Double>> transpose(
            List<List<Double>> matrix
        ) {
            validate(matrix, "matrix");

            int columns = matrix.get(0).size();
            List<List<Double>> result = new ArrayList<>();

            for (int j = 0; j < columns; j++) {
                List<Double> row = new ArrayList<>();

                for (List<Double> values : matrix) {
                    row.add(values.get(j));
                }

                result.add(row);
            }

            return result;
        }

        public static List<List<Double>> multiply(
            List<List<Double>> a,
            List<List<Double>> b
        ) {
            validate(a, "left matrix");
            validate(b, "right matrix");

            int rows = a.size();
            int inner = a.get(0).size();
            int otherInner = b.size();
            int columns = b.get(0).size();

            if (inner != otherInner) {
                throw new DimensionException(
                    "Matrix multiplication mismatch"
                );
            }

            List<List<Double>> result = new ArrayList<>();

            for (int i = 0; i < rows; i++) {
                List<Double> row = new ArrayList<>(
                    Collections.nCopies(columns, 0.0)
                );

                result.add(row);
            }

            for (int i = 0; i < rows; i++) {
                for (int k = 0; k < inner; k++) {
                    for (int j = 0; j < columns; j++) {
                        result.get(i).set(
                            j,
                            result.get(i).get(j)
                                + a.get(i).get(k) * b.get(k).get(j)
                        );
                    }
                }
            }

            return result;
        }

        public static List<List<Double>> add(
            List<List<Double>> a,
            List<List<Double>> b
        ) {
            validate(a, "first matrix");
            validate(b, "second matrix");

            if (
                a.size() != b.size() ||
                a.get(0).size() != b.get(0).size()
            ) {
                throw new DimensionException("Matrix shapes differ");
            }

            List<List<Double>> result = new ArrayList<>();

            for (int i = 0; i < a.size(); i++) {
                List<Double> row = new ArrayList<>();

                for (int j = 0; j < a.get(i).size(); j++) {
                    row.add(a.get(i).get(j) + b.get(i).get(j));
                }

                result.add(row);
            }

            return result;
        }

        public static List<Double> softmax(List<Double> values) {
            if (values.isEmpty()) {
                throw new ModelException("Empty softmax input");
            }

            double maximum = values.stream()
                .mapToDouble(Double::doubleValue)
                .max()
                .orElseThrow();

            if (!Double.isFinite(maximum)) {
                throw new ModelException("Invalid attention scores");
            }

            List<Double> exponentials = values.stream()
                .map(value -> Math.exp(value - maximum))
                .toList();

            double sum = exponentials.stream()
                .mapToDouble(Double::doubleValue)
                .sum();

            if (!(sum > 0.0) || !Double.isFinite(sum)) {
                throw new ModelException("Softmax normalization failed");
            }

            return exponentials.stream()
                .map(value -> value / sum)
                .toList();
        }

        public static List<List<Double>> layerNorm(
            List<List<Double>> matrix
        ) {
            validate(matrix, "layer normalization");

            List<List<Double>> result = new ArrayList<>();

            for (List<Double> row : matrix) {
                double mean = row.stream()
                    .mapToDouble(Double::doubleValue)
                    .average()
                    .orElseThrow();

                double variance = row.stream()
                    .mapToDouble(value ->
                        Math.pow(value - mean, 2)
                    )
                    .average()
                    .orElseThrow();

                double finalVariance = variance;

                result.add(row.stream()
                    .map(value ->
                        (value - mean)
                            / Math.sqrt(finalVariance + 1e-6)
                    )
                    .toList());
            }

            return result;
        }
    }

    public static final class PositionalEncoding {

        private final List<List<Double>> encoding;

        public PositionalEncoding(
            int maximumLength,
            int dimensions
        ) {
            if (maximumLength <= 0 || dimensions <= 0) {
                throw new ModelException(
                    "Invalid positional encoding dimensions"
                );
            }

            List<List<Double>> generated = new ArrayList<>();

            for (int position = 0; position < maximumLength; position++) {
                List<Double> row = new ArrayList<>();

                for (int dimension = 0; dimension < dimensions; dimension++) {
                    double exponent =
                        2.0 * (dimension / 2) / dimensions;

                    double angle = position
                        / Math.pow(10000.0, exponent);

                    row.add(
                        dimension % 2 == 0
                            ? Math.sin(angle)
                            : Math.cos(angle)
                    );
                }

                generated.add(List.copyOf(row));
            }

            encoding = List.copyOf(generated);
        }

        public List<List<Double>> apply(
            List<List<Double>> embeddings
        ) {
            MatrixOps.validate(embeddings, "embeddings");

            if (
                embeddings.size() > encoding.size() ||
                embeddings.get(0).size() != encoding.get(0).size()
            ) {
                throw new DimensionException(
                    "Positional encoding dimensions mismatch"
                );
            }

            return MatrixOps.add(
                embeddings,
                encoding.subList(0, embeddings.size())
            );
        }
    }

    public static final class DenseLayer {

        private final List<List<Double>> weights;
        private final List<Double> bias;

        public DenseLayer(
            int inputDimension,
            int outputDimension,
            long seed
        ) {
            if (inputDimension <= 0 || outputDimension <= 0) {
                throw new ModelException("Invalid dense dimensions");
            }

            java.util.Random random = new java.util.Random(seed);

            double scale = Math.sqrt(
                2.0 / (inputDimension + outputDimension)
            );

            List<List<Double>> generated = new ArrayList<>();

            for (int i = 0; i < inputDimension; i++) {
                List<Double> row = new ArrayList<>();

                for (int j = 0; j < outputDimension; j++) {
                    row.add(random.nextGaussian() * scale);
                }

                generated.add(List.copyOf(row));
            }

            weights = List.copyOf(generated);
            bias = List.copyOf(
                Collections.nCopies(outputDimension, 0.0)
            );
        }

        public List<List<Double>> forward(
            List<List<Double>> inputs
        ) {
            List<List<Double>> result = MatrixOps.multiply(
                inputs, weights
            );

            List<List<Double>> output = new ArrayList<>();

            for (List<Double> row : result) {
                List<Double> values = new ArrayList<>();

                for (int j = 0; j < row.size(); j++) {
                    values.add(row.get(j) + bias.get(j));
                }

                output.add(List.copyOf(values));
            }

            return List.copyOf(output);
        }
    }

    public static final class AttentionService {

        public record AttentionOutput(
            List<List<Double>> output,
            List<List<Double>> weights
        ) {}

        public AttentionOutput compute(
            List<List<Double>> query,
            List<List<Double>> key,
            List<List<Double>> value,
            List<List<Integer>> mask
        ) {
            MatrixOps.validate(query, "query");
            MatrixOps.validate(key, "key");
            MatrixOps.validate(value, "value");

            if (
                query.get(0).size() != key.get(0).size() ||
                key.size() != value.size()
            ) {
                throw new DimensionException(
                    "Attention dimensions mismatch"
                );
            }

            List<List<Double>> scores = MatrixOps.multiply(
                query,
                MatrixOps.transpose(key)
            );

            double scale = Math.sqrt(query.get(0).size());

            List<List<Double>> probabilities = new ArrayList<>();

            for (int i = 0; i < scores.size(); i++) {
                List<Double> adjusted = new ArrayList<>();

                for (int j = 0; j < scores.get(i).size(); j++) {
                    double score = scores.get(i).get(j) / scale;

                    if (mask != null) {
                        if (
                            mask.size() != query.size() ||
                            mask.get(i).size() != key.size()
                        ) {
                            throw new DimensionException(
                                "Attention mask dimensions mismatch"
                            );
                        }

                        int maskValue = mask.get(i).get(j);

                        if (maskValue != 0 && maskValue != 1) {
                            throw new ModelException(
                                "Mask values must be zero or one"
                            );
                        }

                        if (maskValue == 0) {
                            score = Double.NEGATIVE_INFINITY;
                        }
                    }

                    adjusted.add(score);
                }

                if (adjusted.stream().allMatch(
                    x -> x == Double.NEGATIVE_INFINITY
                )) {
                    throw new ModelException(
                        "Fully masked attention row"
                    );
                }

                probabilities.add(MatrixOps.softmax(adjusted));
            }

            return new AttentionOutput(
                MatrixOps.multiply(probabilities, value),
                List.copyOf(probabilities)
            );
        }
    }

    public static final class MultiHeadAttention {

        public record Result(
            List<List<Double>> output,
            List<List<List<Double>>> weights
        ) {}

        private final ModelConfig config;
        private final DenseLayer query;
        private final DenseLayer key;
        private final DenseLayer value;
        private final DenseLayer output;
        private final AttentionService attention = new AttentionService();

        public MultiHeadAttention(ModelConfig config) {
            this.config = config;

            query = new DenseLayer(
                config.dModel(), config.dModel(), config.seed()
            );

            key = new DenseLayer(
                config.dModel(), config.dModel(), config.seed() + 1
            );

            value = new DenseLayer(
                config.dModel(), config.dModel(), config.seed() + 2
            );

            output = new DenseLayer(
                config.dModel(), config.dModel(), config.seed() + 3
            );
        }

        private List<List<List<Double>>> split(
            List<List<Double>> matrix
        ) {
            List<List<List<Double>>> heads = new ArrayList<>();

            int headDimension = config.headDimension();

            for (int head = 0; head < config.heads(); head++) {
                List<List<Double>> part = new ArrayList<>();

                for (List<Double> row : matrix) {
                    part.add(List.copyOf(
                        row.subList(
                            head * headDimension,
                            (head + 1) * headDimension
                        )
                    ));
                }

                heads.add(List.copyOf(part));
            }

            return List.copyOf(heads);
        }

        public Result forward(
            List<List<Double>> inputs,
            List<List<Integer>> mask
        ) {
            List<List<List<Double>>> q = split(query.forward(inputs));
            List<List<List<Double>>> k = split(key.forward(inputs));
            List<List<List<Double>>> v = split(value.forward(inputs));

            List<List<List<Double>>> outputs = new ArrayList<>();
            List<List<List<Double>>> weights = new ArrayList<>();

            for (int head = 0; head < config.heads(); head++) {
                AttentionService.AttentionOutput result =
                    attention.compute(q.get(head), k.get(head),
                                      v.get(head), mask);

                outputs.add(result.output());
                weights.add(result.weights());
            }

            List<List<Double>> combined = new ArrayList<>();

            for (int position = 0; position < inputs.size(); position++) {
                List<Double> row = new ArrayList<>();

                for (List<List<Double>> head : outputs) {
                    row.addAll(head.get(position));
                }

                combined.add(List.copyOf(row));
            }

            return new Result(
                output.forward(combined),
                List.copyOf(weights)
            );
        }
    }

    public static final class EncoderLayer {

        private final MultiHeadAttention attention;
        private final DenseLayer first;
        private final DenseLayer second;
        private final Activation activation;

        public EncoderLayer(ModelConfig config) {
            attention = new MultiHeadAttention(config);

            first = new DenseLayer(
                config.dModel(),
                config.dModel() * 4,
                config.seed() + 10
            );

            second = new DenseLayer(
                config.dModel() * 4,
                config.dModel(),
                config.seed() + 11
            );

            activation = config.activation();
        }

        public MultiHeadAttention.Result forward(
            List<List<Double>> inputs,
            List<List<Integer>> mask
        ) {
            MultiHeadAttention.Result attentionResult =
                attention.forward(inputs, mask);

            List<List<Double>> residual = MatrixOps.layerNorm(
                MatrixOps.add(inputs, attentionResult.output())
            );

            List<List<Double>> hidden = first.forward(residual);

            List<List<Double>> activated = new ArrayList<>();

            for (List<Double> row : hidden) {
                activated.add(row.stream()
                    .map(value -> activation == Activation.RELU
                        ? Math.max(0.0, value)
                        : 0.5 * value * (
                            1.0 + Math.tanh(
                                Math.sqrt(2.0 / Math.PI)
                                    * (value + 0.044715
                                        * Math.pow(value, 3))
                            )
                        )
                    )
                    .toList());
            }

            List<List<Double>> feedForward = second.forward(activated);

            return new MultiHeadAttention.Result(
                MatrixOps.layerNorm(
                    MatrixOps.add(residual, feedForward)
                ),
                attentionResult.weights()
            );
        }
    }

    public static final class TransformerModel {

        private final ModelConfig config;
        private final PositionalEncoding positionalEncoding;
        private final List<EncoderLayer> layers;

        public TransformerModel(ModelConfig config) {
            this.config = config;

            positionalEncoding = new PositionalEncoding(
                config.maxSequenceLength(),
                config.dModel()
            );

            List<EncoderLayer> generated = new ArrayList<>();

            for (int i = 0; i < config.layers(); i++) {
                ModelConfig layerConfig = new ModelConfig(
                    config.dModel(),
                    config.heads(),
                    config.layers(),
                    config.maxSequenceLength(),
                    config.seed() + i * 100,
                    config.activation()
                );

                generated.add(new EncoderLayer(layerConfig));
            }

            layers = List.copyOf(generated);
        }

        public InferenceResult forward(InferenceRequest request) {
            long start = System.nanoTime();

            MatrixOps.validate(request.embeddings(), "request embeddings");

            if (
                request.embeddings().size()
                    > config.maxSequenceLength() ||
                request.embeddings().get(0).size() != config.dModel()
            ) {
                throw new ModelException(
                    "Request exceeds model dimensions"
                );
            }

            List<List<Integer>> mask = null;

            if (request.mode() == AttentionMode.CAUSAL) {
                int length = request.embeddings().size();

                List<List<Integer>> generated = new ArrayList<>();

                for (int i = 0; i < length; i++) {
                    List<Integer> row = new ArrayList<>();

                    for (int j = 0; j < length; j++) {
                        row.add(j <= i ? 1 : 0);
                    }

                    generated.add(List.copyOf(row));
                }

                mask = List.copyOf(generated);
            }

            List<List<Double>> hidden =
                positionalEncoding.apply(request.embeddings());

            List<List<List<List<Double>>>> allWeights =
                new ArrayList<>();

            for (EncoderLayer layer : layers) {
                MultiHeadAttention.Result result =
                    layer.forward(hidden, mask);

                hidden = result.output();

                allWeights.add(result.weights());
            }

            return new InferenceResult(
                request.requestId(),
                MatrixOps.immutableMatrix(hidden),
                List.copyOf(allWeights),
                System.nanoTime() - start
            );
        }
    }

    public static final class InferenceMetrics {
        private final AtomicLong accepted = new AtomicLong();
        private final AtomicLong completed = new AtomicLong();
        private final AtomicLong failed = new AtomicLong();

        public Map<String, Long> snapshot() {
            Map<String, Long> result = new HashMap<>();

            result.put("accepted", accepted.get());
            result.put("completed", completed.get());
            result.put("failed", failed.get());

            return Map.copyOf(result);
        }
    }

    public static final class InferenceService
        implements AutoCloseable {

        private final TransformerModel model;
        private final ExecutorService executor;
        private final InferenceMetrics metrics = new InferenceMetrics();
        private final InferenceListener listener;

        private volatile ModelStatus status = ModelStatus.INITIALIZING;

        public InferenceService(
            TransformerModel model,
            int workerCount,
            InferenceListener listener
        ) {
            if (workerCount <= 0 || workerCount > 64) {
                throw new ModelException("Invalid worker count");
            }

            this.model = model;
            this.listener = listener;

            executor = Executors.newFixedThreadPool(workerCount);
            status = ModelStatus.READY;
        }

        public CompletableFuture<InferenceResult> submit(
            InferenceRequest request
        ) {
            if (status != ModelStatus.READY) {
                throw new ModelException(
                    "Inference service is not accepting requests"
                );
            }

            metrics.accepted.incrementAndGet();

            return CompletableFuture.supplyAsync(() -> {
                try {
                    InferenceResult result = model.forward(request);

                    metrics.completed.incrementAndGet();

                    if (listener != null) {
                        listener.onCompleted(result);
                    }

                    return result;

                } catch (RuntimeException error) {
                    metrics.failed.incrementAndGet();

                    if (listener != null) {
                        listener.onFailed(
                            request.requestId(),
                            error
                        );
                    }

                    throw error;
                }
            }, executor);
        }

        public ModelStatus status() {
            return status;
        }

        public Map<String, Long> metrics() {
            return metrics.snapshot();
        }

        @Override
        public void close() {
            status = ModelStatus.DRAINING;
            executor.shutdown();

            try {
                if (!executor.awaitTermination(30, TimeUnit.SECONDS)) {
                    executor.shutdownNow();
                }

                status = ModelStatus.STOPPED;

            } catch (InterruptedException error) {
                executor.shutdownNow();
                Thread.currentThread().interrupt();
                status = ModelStatus.FAILED;
            }
        }
    }

    private static void printMatrix(
        String title,
        List<List<Double>> matrix
    ) {
        System.out.println("\n" + title);

        for (List<Double> row : matrix) {
            for (double value : row) {
                System.out.printf("%10.5f", value);
            }

            System.out.println();
        }
    }

    private static void runTests() {
        List<Double> probabilities =
            MatrixOps.softmax(List.of(1000.0, 1001.0));

        double sum = probabilities.stream()
            .mapToDouble(Double::doubleValue)
            .sum();

        if (Math.abs(sum - 1.0) > 1e-9) {
            throw new ModelException("Softmax validation failed");
        }

        boolean rejected = false;

        try {
            MatrixOps.multiply(
                List.of(List.of(1.0, 2.0)),
                List.of(List.of(1.0))
            );
        } catch (DimensionException error) {
            rejected = true;
        }

        if (!rejected) {
            throw new ModelException("Dimension validation failed");
        }

        System.out.println("All validation tests passed.");
    }

    public static void main(String[] args) {
        runTests();

        ModelConfig config = new ModelConfig(
            8,
            2,
            2,
            64,
            42,
            Activation.GELU
        );

        TransformerModel model = new TransformerModel(config);

        List<List<Double>> embeddings = List.of(
            List.of(0.2, 0.1, 0.4, 0.3, 0.5, 0.2, 0.1, 0.6),
            List.of(0.4, 0.3, 0.2, 0.7, 0.1, 0.5, 0.3, 0.2),
            List.of(0.6, 0.2, 0.5, 0.1, 0.4, 0.3, 0.7, 0.2),
            List.of(0.1, 0.5, 0.3, 0.2, 0.6, 0.4, 0.2, 0.5)
        );

        InferenceListener listener = new InferenceListener() {
            @Override
            public void onCompleted(InferenceResult result) {
                LOGGER.info(
                    "Completed request: " + result.requestId()
                );
            }

            @Override
            public void onFailed(String requestId, Throwable error) {
                LOGGER.log(
                    Level.SEVERE,
                    "Request failed: " + requestId,
                    error
                );
            }
        };

        try (
            InferenceService service =
                new InferenceService(model, 2, listener)
        ) {
            InferenceRequest request = new InferenceRequest(
                "request-001",
                embeddings,
                AttentionMode.BIDIRECTIONAL
            );

            InferenceResult result = service.submit(request).join();

            printMatrix("Transformer output:", result.output());

            System.out.println("\nRequest ID: " + result.requestId());
            System.out.println(
                "Processing time (ns): " + result.processingTimeNanos()
            );

            System.out.println("\nAttention head count: "
                + result.attentionWeights().get(0).size());

            System.out.println("\nService metrics:");
            System.out.println(service.metrics());

            InferenceRequest causalRequest = new InferenceRequest(
                "request-002",
                embeddings,
                AttentionMode.CAUSAL
            );

            InferenceResult causalResult =
                service.submit(causalRequest).join();

            printMatrix(
                "Causal transformer output:",
                causalResult.output()
            );

            System.out.println("\nService state: " + service.status());
        } catch (CompletionException error) {
            LOGGER.log(Level.SEVERE, "Inference failed", error);
            System.exitCode = 1;
        }
    }
}
