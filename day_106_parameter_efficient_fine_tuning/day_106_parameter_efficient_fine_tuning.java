import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

/**
 * Parameter-Efficient Fine-Tuning Resource Estimator.
 *
 * Java 17 implementation.
 *
 * Supports:
 * 1. Full Fine-Tuning
 * 2. LoRA
 * 3. Adapter-Based Fine-Tuning
 * 4. QLoRA
 */
public class PEFTResourceEstimator {

    record ModelConfig(
        long inputDim,
        long outputDim,
        long rank,
        long adapterDim
    ) {
        ModelConfig {
            if (
                inputDim <= 0 ||
                outputDim <= 0 ||
                rank <= 0 ||
                adapterDim <= 0
            ) {
                throw new IllegalArgumentException(
                    "All dimensions must be positive."
                );
            }

            if (rank > Math.min(inputDim, outputDim)) {
                throw new IllegalArgumentException(
                    "LoRA rank exceeds the smaller model dimension."
                );
            }

            if (adapterDim > outputDim) {
                throw new IllegalArgumentException(
                    "Adapter dimension exceeds output dimension."
                );
            }
        }
    }

    record PEFTResult(
        String method,
        long totalParameters,
        long trainableParameters,
        long frozenParameters,
        int basePrecisionBits,
        long baseMemoryBytes,
        long trainableMemoryBytes,
        long gradientMemoryBytes,
        long optimizerMemoryBytes,
        long totalMemoryBytes,
        double reductionPercentage
    ) {}

    static class PEFTEstimator {

        private final ModelConfig config;
        private final long baseParameters;

        PEFTEstimator(ModelConfig config) {
            this.config = config;

            this.baseParameters = Math.multiplyExact(
                config.inputDim(),
                config.outputDim()
            );
        }

        PEFTResult estimate(String method) {
            String normalized = method.toLowerCase(Locale.ROOT);

            long trainable;
            int basePrecision = 32;

            long input = config.inputDim();
            long output = config.outputDim();

            switch (normalized) {
                case "full":
                    trainable = baseParameters;
                    break;

                case "lora":
                    trainable = Math.multiplyExact(
                        config.rank(),
                        Math.addExact(input, output)
                    );
                    break;

                case "qlora":
                    trainable = Math.multiplyExact(
                        config.rank(),
                        Math.addExact(input, output)
                    );
                    basePrecision = 4;
                    break;

                case "adapter":
                    long bottleneck = config.adapterDim();

                    long down = Math.multiplyExact(input, bottleneck);
                    long up = Math.multiplyExact(bottleneck, output);

                    trainable = Math.addExact(
                        Math.addExact(down, up),
                        Math.addExact(bottleneck, output)
                    );
                    break;

                default:
                    throw new IllegalArgumentException(
                        "Unsupported PEFT method: " + method
                    );
            }

            if (trainable > baseParameters) {
                throw new IllegalArgumentException(
                    "Trainable parameters exceed base parameters."
                );
            }

            long frozen = baseParameters - trainable;

            long baseMemory = Math.multiplyExact(
                frozen,
                basePrecision
            ) / 8;

            long trainableMemory = Math.multiplyExact(trainable, 4);
            long gradientMemory = Math.multiplyExact(trainable, 4);
            long optimizerMemory = Math.multiplyExact(trainable, 8);

            long totalMemory = Math.addExact(
                Math.addExact(baseMemory, trainableMemory),
                Math.addExact(gradientMemory, optimizerMemory)
            );

            double reduction = (
                1.0 - (double) trainable / baseParameters
            ) * 100.0;

            return new PEFTResult(
                normalized.toUpperCase(Locale.ROOT),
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
            );
        }

        List<PEFTResult> compare() {
            String[] methods = {
                "full",
                "lora",
                "adapter",
                "qlora"
            };

            List<PEFTResult> results = new ArrayList<>();

            for (String method : methods) {
                try {
                    results.add(estimate(method));
                } catch (IllegalArgumentException error) {
                    System.err.println(
                        "Skipping " + method + ": " + error.getMessage()
                    );
                }
            }

            return results;
        }
    }

    static String formatBytes(long bytes) {
        String[] units = {"B", "KB", "MB", "GB", "TB"};

        double size = bytes;

        for (String unit : units) {
            if (size < 1024 || unit.equals("TB")) {
                return String.format(
                    Locale.ROOT,
                    "%.2f %s",
                    size,
                    unit
                );
            }

            size /= 1024;
        }

        return "Overflow";
    }

    static void displayResults(List<PEFTResult> results) {
        if (results.isEmpty()) {
            System.out.println("No valid configurations available.");
            return;
        }

        System.out.println(
            "\nPARAMETER-EFFICIENT FINE-TUNING COMPARISON"
        );

        System.out.println("=".repeat(95));

        System.out.printf(
            "%-12s%15s%15s%14s%20s%n",
            "METHOD",
            "TRAINABLE",
            "FROZEN",
            "REDUCTION",
            "EST. MEMORY"
        );

        System.out.println("-".repeat(95));

        for (PEFTResult result : results) {
            System.out.printf(
                Locale.ROOT,
                "%-12s%,15d%,15d%13.2f%%%20s%n",
                result.method(),
                result.trainableParameters(),
                result.frozenParameters(),
                result.reductionPercentage(),
                formatBytes(result.totalMemoryBytes())
            );
        }

        System.out.println("=".repeat(95));

        for (PEFTResult result : results) {
            System.out.println("\n" + result.method());

            System.out.println(
                "  Base weights:      " +
                formatBytes(result.baseMemoryBytes())
            );

            System.out.println(
                "  Trainable weights: " +
                formatBytes(result.trainableMemoryBytes())
            );

            System.out.println(
                "  Gradients:         " +
                formatBytes(result.gradientMemoryBytes())
            );

            System.out.println(
                "  Adam states:       " +
                formatBytes(result.optimizerMemoryBytes())
            );

            System.out.println(
                "  Total:             " +
                formatBytes(result.totalMemoryBytes())
            );
        }
    }

    static ModelConfig parseArguments(String[] args) {
        long inputDim = 4096;
        long outputDim = 4096;
        long rank = 8;
        long adapterDim = 64;

        for (int i = 0; i < args.length; i++) {
            if (i + 1 >= args.length) {
                throw new IllegalArgumentException(
                    "Missing value for " + args[i]
                );
            }

            String key = args[i];
            String rawValue = args[++i];

            if (!rawValue.matches("[1-9][0-9]*")) {
                throw new IllegalArgumentException(
                    "Invalid positive integer: " + rawValue
                );
            }

            long value;

            try {
                value = Long.parseLong(rawValue);
            } catch (NumberFormatException error) {
                throw new IllegalArgumentException(
                    "Numeric value exceeds supported range."
                );
            }

            switch (key) {
                case "--input-dim":
                    inputDim = value;
                    break;

                case "--output-dim":
                    outputDim = value;
                    break;

                case "--rank":
                    rank = value;
                    break;

                case "--adapter-dim":
                    adapterDim = value;
                    break;

                default:
                    throw new IllegalArgumentException(
                        "Unknown argument: " + key
                    );
            }
        }

        return new ModelConfig(
            inputDim,
            outputDim,
            rank,
            adapterDim
        );
    }

    public static void main(String[] args) {
        try {
            ModelConfig config = parseArguments(args);

            PEFTEstimator estimator = new PEFTEstimator(config);

            displayResults(estimator.compare());

        } catch (IllegalArgumentException | ArithmeticException error) {
            System.err.println(
                "Configuration error: " + error.getMessage()
            );

            System.exit(1);
        }
    }
}
