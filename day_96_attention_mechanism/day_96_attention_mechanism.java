import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Objects;

/*
 * Attention Mechanism: Enterprise-oriented computational model.
 *
 * Features:
 * - Explicit query, key and value domain objects.
 * - Scaled dot-product attention.
 * - Stable softmax.
 * - Causal and padding masks.
 * - Multi-head attention.
 * - Immutable result records.
 * - Validation and custom exceptions.
 * - Execution service and metrics.
 *
 * Java version: 17
 * Dependencies: None.
 */

public class AttentionMechanism {

    public static class AttentionException extends RuntimeException {
        public AttentionException(String message) {
            super(message);
        }
    }

    public record Vector(List<Double> values) {
        public Vector {
            Objects.requireNonNull(values, "Vector values cannot be null.");

            if (values.isEmpty()) {
                throw new AttentionException("Vector cannot be empty.");
            }

            values = List.copyOf(values);

            for (double value : values) {
                if (!Double.isFinite(value)) {
                    throw new AttentionException(
                        "Vector contains a non-finite value."
                    );
                }
            }
        }

        public int dimension() {
            return values.size();
        }

        public double get(int index) {
            return values.get(index);
        }
    }

    public record Sequence(List<Vector> vectors) {
        public Sequence {
            Objects.requireNonNull(vectors);

            if (vectors.isEmpty()) {
                throw new AttentionException("Sequence cannot be empty.");
            }

            vectors = List.copyOf(vectors);

            int dimension = vectors.get(0).dimension();

            for (Vector vector : vectors) {
                if (vector.dimension() != dimension) {
                    throw new AttentionException(
                        "Sequence vectors must have equal dimensions."
                    );
                }
            }
        }

        public int length() {
            return vectors.size();
        }

        public int dimension() {
            return vectors.get(0).dimension();
        }
    }

    public record AttentionRequest(
        Sequence query,
        Sequence key,
        Sequence value,
        AttentionMask mask
    ) {
        public AttentionRequest {
            Objects.requireNonNull(query);
            Objects.requireNonNull(key);
            Objects.requireNonNull(value);

            if (query.dimension() != key.dimension()) {
                throw new AttentionException(
                    "Query and key dimensions differ."
                );
            }

            if (key.length() != value.length()) {
                throw new AttentionException(
                    "Key and value lengths differ."
                );
            }

            if (mask != null) {
                if (
                    mask.queryLength() != query.length() ||
                    mask.keyLength() != key.length()
                ) {
                    throw new AttentionException(
                        "Mask dimensions are incompatible."
                    );
                }
            }
        }
    }

    public record AttentionResult(
        List<List<Double>> scores,
        List<List<Double>> weights,
        Sequence representations
    ) {
        public AttentionResult {
            scores = deepImmutable(scores);
            weights = deepImmutable(weights);
            Objects.requireNonNull(representations);
        }
    }

    private static List<List<Double>> deepImmutable(
        List<List<Double>> matrix
    ) {
        List<List<Double>> copy = new ArrayList<>();

        for (List<Double> row : matrix) {
            copy.add(List.copyOf(row));
        }

        return Collections.unmodifiableList(copy);
    }

    public static final class AttentionMask {
        private final boolean[][] allowed;

        private AttentionMask(boolean[][] allowed) {
            this.allowed = new boolean[allowed.length][];

            for (int i = 0; i < allowed.length; i++) {
                this.allowed[i] = allowed[i].clone();
            }
        }

        public static AttentionMask causal(int length) {
            if (length <= 0) {
                throw new AttentionException(
                    "Sequence length must be positive."
                );
            }

            boolean[][] values = new boolean[length][length];

            for (int i = 0; i < length; i++) {
                for (int j = 0; j < length; j++) {
                    values[i][j] = j <= i;
                }
            }

            return new AttentionMask(values);
        }

        public static AttentionMask padding(
            boolean[] validKeys,
            int queryLength
        ) {
            if (
                validKeys == null ||
                validKeys.length == 0 ||
                queryLength <= 0
            ) {
                throw new AttentionException("Invalid padding mask.");
            }

            boolean[][] values = new boolean[queryLength][validKeys.length];

            for (int i = 0; i < queryLength; i++) {
                values[i] = validKeys.clone();
            }

            return new AttentionMask(values);
        }

        public static AttentionMask combine(
            AttentionMask first,
            AttentionMask second
        ) {
            Objects.requireNonNull(first);
            Objects.requireNonNull(second);

            if (
                first.queryLength() != second.queryLength() ||
                first.keyLength() != second.keyLength()
            ) {
                throw new AttentionException(
                    "Cannot combine incompatible masks."
                );
            }

            boolean[][] combined = new boolean[first.queryLength()][];

            for (int i = 0; i < first.queryLength(); i++) {
                combined[i] = new boolean[first.keyLength()];

                for (int j = 0; j < first.keyLength(); j++) {
                    combined[i][j] =
                        first.allowed[i][j] && second.allowed[i][j];
                }
            }

            return new AttentionMask(combined);
        }

        public int queryLength() {
            return allowed.length;
        }

        public int keyLength() {
            return allowed[0].length;
        }

        public boolean permits(int query, int key) {
            return allowed[query][key];
        }
    }

    public static final class Softmax {

        public static List<Double> calculate(List<Double> scores) {
            if (scores == null || scores.isEmpty()) {
                throw new AttentionException(
                    "Softmax input cannot be empty."
                );
            }

            double maximum = Double.NEGATIVE_INFINITY;

            for (double score : scores) {
                if (!Double.isFinite(score)) {
                    throw new AttentionException(
                        "Softmax scores must be finite."
                    );
                }

                maximum = Math.max(maximum, score);
            }

            List<Double> exponentials = new ArrayList<>();
            double denominator = 0.0;

            for (double score : scores) {
                double exponential = Math.exp(score - maximum);
                exponentials.add(exponential);
                denominator += exponential;
            }

            if (
                !(denominator > 0.0) ||
                !Double.isFinite(denominator)
            ) {
                throw new AttentionException(
                    "Softmax normalization failed."
                );
            }

            List<Double> probabilities = new ArrayList<>();

            for (double exponential : exponentials) {
                probabilities.add(exponential / denominator);
            }

            return List.copyOf(probabilities);
        }
    }

    public interface AttentionEngine {
        AttentionResult compute(AttentionRequest request);
    }

    public static final class ScaledDotProductEngine
        implements AttentionEngine {

        @Override
        public AttentionResult compute(AttentionRequest request) {
            Objects.requireNonNull(request);

            int queryLength = request.query().length();
            int keyLength = request.key().length();

            int dimension = request.query().dimension();

            double scale = Math.sqrt(dimension);

            List<List<Double>> scores = new ArrayList<>();
            List<List<Double>> weights = new ArrayList<>();
            List<Vector> representations = new ArrayList<>();

            for (int i = 0; i < queryLength; i++) {
                List<Double> scoreRow = new ArrayList<>();
                List<Integer> permitted = new ArrayList<>();

                Vector q = request.query().vectors().get(i);

                for (int j = 0; j < keyLength; j++) {
                    Vector k = request.key().vectors().get(j);

                    double score = dot(q, k) / scale;

                    scoreRow.add(score);

                    if (
                        request.mask() == null ||
                        request.mask().permits(i, j)
                    ) {
                        permitted.add(j);
                    }
                }

                if (permitted.isEmpty()) {
                    throw new AttentionException(
                        "Query position " + i + " has no valid keys."
                    );
                }

                scores.add(scoreRow);

                List<Double> permittedScores = permitted.stream()
                    .map(scoreRow::get)
                    .toList();

                List<Double> probabilities =
                    Softmax.calculate(permittedScores);

                List<Double> weightRow = new ArrayList<>(
                    Collections.nCopies(keyLength, 0.0)
                );

                for (int j = 0; j < permitted.size(); j++) {
                    weightRow.set(permitted.get(j), probabilities.get(j));
                }

                weights.add(weightRow);

                // Weighted sum of value vectors.
                List<Double> output = new ArrayList<>(
                    Collections.nCopies(request.value().dimension(), 0.0)
                );

                for (int j = 0; j < keyLength; j++) {
                    Vector value = request.value().vectors().get(j);

                    for (int d = 0; d < value.dimension(); d++) {
                        output.set(
                            d,
                            output.get(d) + weightRow.get(j) * value.get(d)
                        );
                    }
                }

                representations.add(new Vector(output));
            }

            return new AttentionResult(
                scores,
                weights,
                new Sequence(representations)
            );
        }

        private static double dot(Vector a, Vector b) {
            if (a.dimension() != b.dimension()) {
                throw new AttentionException(
                    "Dot product dimensions differ."
                );
            }

            double result = 0.0;

            for (int i = 0; i < a.dimension(); i++) {
                result += a.get(i) * b.get(i);
            }

            return result;
        }
    }

    public record HeadConfiguration(
        int modelDimension,
        int numberOfHeads
    ) {
        public HeadConfiguration {
            if (
                modelDimension <= 0 ||
                numberOfHeads <= 0 ||
                modelDimension % numberOfHeads != 0
            ) {
                throw new AttentionException(
                    "Invalid multi-head configuration."
                );
            }
        }

        public int headDimension() {
            return modelDimension / numberOfHeads;
        }
    }

    public static final class MultiHeadAttention {
        private final HeadConfiguration configuration;
        private final ScaledDotProductEngine engine;

        public MultiHeadAttention(
            HeadConfiguration configuration
        ) {
            this.configuration = configuration;
            this.engine = new ScaledDotProductEngine();
        }

        /*
         * Each head receives an independent dimension slice.
         * This method demonstrates head aggregation with explicit
         * feature partitions. It is not a trainable Q/K/V projection layer.
         */
        public Sequence forward(
            Sequence input,
            AttentionMask mask
        ) {
            if (input.dimension() != configuration.modelDimension()) {
                throw new AttentionException(
                    "Input dimension does not match model dimension."
                );
            }

            int heads = configuration.numberOfHeads();
            int headDimension = configuration.headDimension();

            List<List<Vector>> headOutputs = new ArrayList<>();

            for (int h = 0; h < heads; h++) {
                final int start = h * headDimension;
                final int end = start + headDimension;

                Sequence sliced = new Sequence(
                    input.vectors().stream()
                        .map(vector -> new Vector(
                            vector.values().subList(start, end)
                        ))
                        .toList()
                );

                AttentionResult result = engine.compute(
                    new AttentionRequest(sliced, sliced, sliced, mask)
                );

                headOutputs.add(result.representations().vectors());
            }

            List<Vector> combined = new ArrayList<>();

            for (int position = 0; position < input.length(); position++) {
                List<Double> values = new ArrayList<>();

                for (int h = 0; h < heads; h++) {
                    values.addAll(
                        headOutputs.get(h).get(position).values()
                    );
                }

                combined.add(new Vector(values));
            }

            return new Sequence(combined);
        }
    }

    public static final class AttentionService {
        private final AttentionEngine engine;
        private long successfulRequests;
        private long failedRequests;

        public AttentionService(AttentionEngine engine) {
            this.engine = Objects.requireNonNull(engine);
        }

        public synchronized AttentionResult execute(
            AttentionRequest request
        ) {
            try {
                AttentionResult result = engine.compute(request);
                successfulRequests++;
                return result;
            } catch (RuntimeException error) {
                failedRequests++;
                throw error;
            }
        }

        public synchronized String metrics() {
            return "Successful=" + successfulRequests +
                   ", Failed=" + failedRequests;
        }
    }

    private static Sequence sequence(double[][] values) {
        List<Vector> vectors = new ArrayList<>();

        for (double[] row : values) {
            List<Double> numbers = new ArrayList<>();

            for (double value : row) {
                numbers.add(value);
            }

            vectors.add(new Vector(numbers));
        }

        return new Sequence(vectors);
    }

    private static void printMatrix(
        String title,
        List<List<Double>> matrix
    ) {
        System.out.println("\n" + title);

        for (List<Double> row : matrix) {
            System.out.println(
                row.stream()
                    .map(value -> String.format("%.4f", value))
                    .toList()
            );
        }
    }

    private static void runTests() {
        ScaledDotProductEngine engine = new ScaledDotProductEngine();

        Sequence q = sequence(new double[][] {
            {1, 0},
            {0, 1}
        });

        Sequence k = sequence(new double[][] {
            {1, 0},
            {0, 1},
            {1, 1}
        });

        Sequence v = sequence(new double[][] {
            {10, 0},
            {0, 10},
            {5, 5}
        });

        AttentionResult result = engine.compute(
            new AttentionRequest(q, k, v, null)
        );

        for (List<Double> row : result.weights()) {
            double total = row.stream()
                .mapToDouble(Double::doubleValue)
                .sum();

            if (Math.abs(total - 1.0) > 1e-9) {
                throw new AttentionException(
                    "Probability normalization failed."
                );
            }
        }

        AttentionMask causal = AttentionMask.causal(3);

        Sequence q3 = sequence(new double[][] {
            {1, 0},
            {0, 1},
            {1, 1}
        });

        AttentionResult causalResult = engine.compute(
            new AttentionRequest(q3, k, v, causal)
        );

        if (
            causalResult.weights().get(0).get(1) != 0.0 ||
            causalResult.weights().get(0).get(2) != 0.0
        ) {
            throw new AttentionException("Causal mask failed.");
        }

        HeadConfiguration configuration =
            new HeadConfiguration(4, 2);

        MultiHeadAttention multiHead =
            new MultiHeadAttention(configuration);

        Sequence multiInput = sequence(new double[][] {
            {1, 0, 0.5, 0.2},
            {0, 1, 0.2, 0.7},
            {0.5, 0.5, 0.3, 0.4}
        });

        Sequence output = multiHead.forward(multiInput, null);

        if (output.dimension() != 4 || output.length() != 3) {
            throw new AttentionException(
                "Multi-head output validation failed."
            );
        }

        boolean rejected = false;

        try {
            new HeadConfiguration(5, 2);
        } catch (AttentionException error) {
            rejected = true;
        }

        if (!rejected) {
            throw new AttentionException(
                "Invalid head configuration was accepted."
            );
        }

        System.out.println("\nAll Java 17 tests passed.");
    }

    public static void main(String[] args) {
        try {
            System.out.println("ATTENTION MECHANISM");
            System.out.println("===================");

            Sequence query = sequence(new double[][] {
                {1, 0},
                {0, 1}
            });

            Sequence key = sequence(new double[][] {
                {1, 0},
                {0, 1},
                {1, 1}
            });

            Sequence value = sequence(new double[][] {
                {10, 0},
                {0, 10},
                {5, 5}
            });

            ScaledDotProductEngine engine =
                new ScaledDotProductEngine();

            AttentionService service =
                new AttentionService(engine);

            AttentionRequest request =
                new AttentionRequest(query, key, value, null);

            AttentionResult result = service.execute(request);

            printMatrix("1. Attention scores", result.scores());
            printMatrix("2. Attention weights", result.weights());

            List<List<Double>> representations =
                result.representations().vectors()
                    .stream()
                    .map(Vector::values)
                    .toList();

            printMatrix(
                "3. Weighted representations",
                representations
            );

            Sequence causalQuery = sequence(new double[][] {
                {1, 0},
                {0, 1},
                {1, 1}
            });

            AttentionResult causal = service.execute(
                new AttentionRequest(
                    causalQuery,
                    key,
                    value,
                    AttentionMask.causal(3)
                )
            );

            printMatrix(
                "4. Causal attention",
                causal.weights()
            );

            Sequence paddedResult = service.execute(
                new AttentionRequest(
                    query,
                    key,
                    value,
                    AttentionMask.padding(
                        new boolean[] {true, true, false},
                        2
                    )
                )
            );

            printMatrix(
                "5. Padding attention",
                paddedResult.weights()
            );

            MultiHeadAttention multiHead = new MultiHeadAttention(
                new HeadConfiguration(4, 2)
            );

            Sequence input = sequence(new double[][] {
                {1, 0, 0.5, 0.2},
                {0, 1, 0.2, 0.7},
                {0.5, 0.5, 0.3, 0.4}
            });

            Sequence multiOutput = multiHead.forward(input, null);

            printMatrix(
                "6. Multi-head output",
                multiOutput.vectors().stream()
                    .map(Vector::values)
                    .toList()
            );

            runTests();

            System.out.println("\n" + service.metrics());

        } catch (AttentionException error) {
            System.err.println("Attention failure: " + error.getMessage());
            System.exit(1);
        }
    }
}
