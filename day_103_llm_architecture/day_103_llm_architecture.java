import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;

/**
 * LLM Architecture Simulator
 *
 * Java 17 implementation of a miniature decoder-only Transformer.
 *
 * Architecture:
 * 1. Tokenization
 * 2. Token and positional embeddings
 * 3. Causal self-attention
 * 4. Residual connections
 * 5. Layer normalization
 * 6. MLP feed-forward network
 * 7. Output logits and next-token prediction
 */
public class Main {

    private static final String[] VOCAB = {
        "the", "model", "learns", "language",
        "data", "ai", "transformer", "token"
    };

    private static final int VOCAB_SIZE = VOCAB.length;
    private static final int D_MODEL = 4;
    private static final int MAX_SEQUENCE_LENGTH = 32;
    private static final double EPSILON = 1e-5;

    private Main() {
    }

    private static int[] tokenize(String text) {
        if (text == null || text.isBlank()) {
            throw new IllegalArgumentException(
                "Input text cannot be empty."
            );
        }

        String[] words = text.toLowerCase(Locale.ROOT)
                             .trim()
                             .split("\\s+");

        if (words.length > MAX_SEQUENCE_LENGTH) {
            throw new IllegalArgumentException(
                "Maximum sequence length exceeded."
            );
        }

        int[] tokens = new int[words.length];

        for (int i = 0; i < words.length; i++) {
            int tokenId = Arrays.asList(VOCAB).indexOf(words[i]);

            if (tokenId < 0) {
                throw new IllegalArgumentException(
                    "Unknown token: " + words[i]
                );
            }

            tokens[i] = tokenId;
        }

        return tokens;
    }

    private static double[] embedding(
        int tokenId,
        int position
    ) {
        if (tokenId < 0 || tokenId >= VOCAB_SIZE ||
            position < 0 || position >= MAX_SEQUENCE_LENGTH) {
            throw new IllegalArgumentException(
                "Invalid embedding index."
            );
        }

        double[] result = new double[D_MODEL];

        for (int d = 0; d < D_MODEL; d++) {
            double tokenValue =
                (((tokenId + 1) * (d + 2)) % 7 - 3) * 0.1;

            double positionValue =
                (((position + 2) * (d + 1)) % 5 - 2) * 0.05;

            result[d] = tokenValue + positionValue;
        }

        return result;
    }

    private static double dot(double[] a, double[] b) {
        double result = 0.0;

        for (int i = 0; i < D_MODEL; i++) {
            result += a[i] * b[i];
        }

        return result;
    }

    private static double[] softmax(double[] values) {
        if (values.length == 0) {
            throw new IllegalArgumentException(
                "Softmax input cannot be empty."
            );
        }

        double maximum = Arrays.stream(values)
                               .max()
                               .orElseThrow();

        double[] result = new double[values.length];
        double total = 0.0;

        for (int i = 0; i < values.length; i++) {
            result[i] = Math.exp(values[i] - maximum);
            total += result[i];
        }

        if (!Double.isFinite(total) || total <= 0.0) {
            throw new ArithmeticException(
                "Invalid softmax normalization."
            );
        }

        for (int i = 0; i < result.length; i++) {
            result[i] /= total;
        }

        return result;
    }

    private static double[] layerNorm(double[] input) {
        double mean = 0.0;

        for (double value : input) {
            mean += value;
        }

        mean /= D_MODEL;

        double variance = 0.0;

        for (double value : input) {
            variance += Math.pow(value - mean, 2);
        }

        variance /= D_MODEL;

        double scale = Math.sqrt(variance + EPSILON);
        double[] result = new double[D_MODEL];

        for (int i = 0; i < D_MODEL; i++) {
            result[i] = (input[i] - mean) / scale;
        }

        return result;
    }

    private static List<double[]> causalAttention(
        List<double[]> vectors
    ) {
        List<double[]> output = new ArrayList<>();

        for (int i = 0; i < vectors.size(); i++) {
            double[] scores = new double[i + 1];

            for (int j = 0; j <= i; j++) {
                scores[j] = dot(vectors.get(i), vectors.get(j))
                    / Math.sqrt(D_MODEL);
            }

            double[] weights = softmax(scores);
            double[] context = new double[D_MODEL];

            for (int j = 0; j <= i; j++) {
                for (int d = 0; d < D_MODEL; d++) {
                    context[d] += weights[j] *
                        vectors.get(j)[d];
                }
            }

            output.add(context);
        }

        return output;
    }

    private static double[] mlp(double[] input) {
        double[] hidden = new double[D_MODEL];
        double[] output = new double[D_MODEL];

        // First dense layer with ReLU.
        for (int h = 0; h < D_MODEL; h++) {
            for (int d = 0; d < D_MODEL; d++) {
                double weight =
                    (((d + 1) * (h + 2)) % 5 - 2) * 0.1;

                hidden[h] += input[d] * weight;
            }

            hidden[h] = Math.max(0.0, hidden[h]);
        }

        // Second dense layer.
        for (int d = 0; d < D_MODEL; d++) {
            for (int h = 0; h < D_MODEL; h++) {
                double weight =
                    (((h + 2) * (d + 1)) % 5 - 2) * 0.1;

                output[d] += hidden[h] * weight;
            }
        }

        return output;
    }

    private static List<double[]> transformerBlock(
        List<double[]> vectors
    ) {
        List<double[]> attention = causalAttention(vectors);
        List<double[]> normalized = new ArrayList<>();

        // Attention residual connection and normalization.
        for (int i = 0; i < vectors.size(); i++) {
            double[] residual = new double[D_MODEL];

            for (int d = 0; d < D_MODEL; d++) {
                residual[d] =
                    vectors.get(i)[d] + attention.get(i)[d];
            }

            normalized.add(layerNorm(residual));
        }

        // MLP residual connection and normalization.
        List<double[]> output = new ArrayList<>();

        for (double[] vector : normalized) {
            double[] feedForward = mlp(vector);
            double[] residual = new double[D_MODEL];

            for (int d = 0; d < D_MODEL; d++) {
                residual[d] = vector[d] + feedForward[d];
            }

            output.add(layerNorm(residual));
        }

        return output;
    }

    private static double[] calculateLogits(double[] vector) {
        double[] logits = new double[VOCAB_SIZE];

        for (int token = 0; token < VOCAB_SIZE; token++) {
            logits[token] = dot(
                vector,
                embedding(token, 0)
            );
        }

        return logits;
    }

    private static void runTransformer(String text) {
        int[] tokenIds = tokenize(text);

        List<double[]> vectors = new ArrayList<>();

        for (int position = 0; position < tokenIds.length; position++) {
            vectors.add(
                embedding(tokenIds[position], position)
            );
        }

        List<double[]> encoded = transformerBlock(vectors);

        double[] logits = calculateLogits(
            encoded.get(encoded.size() - 1)
        );

        int predictedId = 0;

        for (int i = 1; i < logits.length; i++) {
            if (logits[i] > logits[predictedId]) {
                predictedId = i;
            }
        }

        System.out.println("LLM ARCHITECTURE SIMULATOR");
        System.out.println("----------------------------------------");
        System.out.println("Input: " + text);
        System.out.println("Token IDs: " + Arrays.toString(tokenIds));
        System.out.println("Embedding dimension: " + D_MODEL);
        System.out.println("Transformer blocks: 1");
        System.out.println("Attention heads: 1");
        System.out.println("MLP hidden dimension: " + D_MODEL);
        System.out.println("Causal attention: Enabled");
        System.out.println("Residual connections: Enabled");
        System.out.println("Layer normalization: Enabled");

        System.out.print("Output logits: ");

        System.out.println(
            Arrays.toString(
                Arrays.stream(logits)
                      .map(value -> Math.round(value * 1_000_000.0)
                          / 1_000_000.0)
                      .toArray()
            )
        );

        System.out.println(
            "Predicted next token: " + VOCAB[predictedId]
        );
    }

    public static void main(String[] args) {
        try {
            String input = args.length == 0
                ? "the model learns language"
                : String.join(" ", args);

            runTransformer(input);

        } catch (IllegalArgumentException |
                 ArithmeticException exception) {
            System.err.println("Error: " + exception.getMessage());
            System.exit(1);
        }
    }
}
