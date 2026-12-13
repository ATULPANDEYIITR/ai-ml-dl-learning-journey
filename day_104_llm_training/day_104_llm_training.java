import java.util.LinkedHashMap;
import java.util.Map;

/**
 * LLM Pretraining Compute Estimator
 *
 * Java 17
 *
 * Estimates training tokens, next-token targets, optimization
 * steps, FLOPs, wall-clock time and total GPU-hours.
 */
public class LLMPretrainingEstimator {

    public record TrainingConfig(
        long datasetTokens,
        long modelParameters,
        long sequenceLength,
        long batchSequences,
        long epochs,
        double peakGpuTflops,
        double utilization,
        long gpuCount
    ) {}

    public record TrainingEstimate(
        double trainingTokens,
        double sequencesPerEpoch,
        double totalSequences,
        double nextTokenTargets,
        double optimizationSteps,
        double estimatedFlops,
        double wallClockSeconds,
        double wallClockHours,
        double totalGpuHours
    ) {}

    private static void validate(TrainingConfig config) {

        if (config.datasetTokens() <= 0
                || config.modelParameters() <= 0
                || config.sequenceLength() <= 0
                || config.batchSequences() <= 0
                || config.epochs() <= 0
                || config.gpuCount() <= 0) {

            throw new IllegalArgumentException(
                "All integer configuration values must be positive."
            );
        }

        if (config.datasetTokens() < config.sequenceLength()) {
            throw new IllegalArgumentException(
                "Dataset must contain at least one complete sequence."
            );
        }

        if (!Double.isFinite(config.peakGpuTflops())
                || config.peakGpuTflops() <= 0) {

            throw new IllegalArgumentException(
                "GPU TFLOPS must be positive and finite."
            );
        }

        if (!Double.isFinite(config.utilization())
                || config.utilization() <= 0
                || config.utilization() > 1) {

            throw new IllegalArgumentException(
                "GPU utilization must be between 0 and 1."
            );
        }
    }

    private static double ceilDivide(long a, long b) {
        return Math.ceil((double) a / b);
    }

    public static TrainingEstimate estimate(
            TrainingConfig config) {

        validate(config);

        double sequencesPerEpoch = ceilDivide(
            config.datasetTokens(),
            config.sequenceLength()
        );

        double totalSequences =
            sequencesPerEpoch * config.epochs();

        double trainingTokens =
            (double) config.datasetTokens() * config.epochs();

        double nextTokenTargets =
            (
                (double) config.datasetTokens()
                - sequencesPerEpoch
            ) * config.epochs();

        double optimizationSteps = Math.ceil(
            totalSequences / config.batchSequences()
        );

        // Approximate dense-transformer training FLOPs.
        double estimatedFlops =
            6.0 *
            config.modelParameters() *
            trainingTokens;

        double effectiveClusterFlops =
            config.peakGpuTflops() *
            1.0e12 *
            config.utilization() *
            config.gpuCount();

        double wallClockSeconds =
            estimatedFlops / effectiveClusterFlops;

        double wallClockHours =
            wallClockSeconds / 3600.0;

        double totalGpuHours =
            wallClockHours * config.gpuCount();

        double[] results = {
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

        for (double result : results) {
            if (!Double.isFinite(result) || result < 0) {
                throw new ArithmeticException(
                    "Calculated result is outside the supported range."
                );
            }
        }

        return new TrainingEstimate(
            trainingTokens,
            sequencesPerEpoch,
            totalSequences,
            nextTokenTargets,
            optimizationSteps,
            estimatedFlops,
            wallClockSeconds,
            wallClockHours,
            totalGpuHours
        );
    }

    private static String format(double value) {
        return String.format("%,.4f", value);
    }

    private static void printReport(
            TrainingConfig config,
            TrainingEstimate result) {

        System.out.println("\n" + "=".repeat(65));
        System.out.println("             LLM PRETRAINING COMPUTE REPORT");
        System.out.println("=".repeat(65));

        System.out.println("\nMODEL CONFIGURATION");

        System.out.println(
            "Model parameters       : " + config.modelParameters()
        );

        System.out.println(
            "Dataset tokens         : " + config.datasetTokens()
        );

        System.out.println(
            "Sequence length        : " + config.sequenceLength()
        );

        System.out.println(
            "Sequences per batch    : " + config.batchSequences()
        );

        System.out.println(
            "Training epochs        : " + config.epochs()
        );

        System.out.println(
            "GPU count              : " + config.gpuCount()
        );

        System.out.println(
            "Peak GPU TFLOPS        : " + config.peakGpuTflops()
        );

        System.out.printf(
            "GPU utilization        : %.2f%%%n",
            config.utilization() * 100
        );

        System.out.println("\nDATASET AND TRAINING");

        System.out.println(
            "Total training tokens  : " +
            format(result.trainingTokens())
        );

        System.out.println(
            "Sequences per epoch    : " +
            format(result.sequencesPerEpoch())
        );

        System.out.println(
            "Total sequences        : " +
            format(result.totalSequences())
        );

        System.out.println(
            "Next-token targets     : " +
            format(result.nextTokenTargets())
        );

        System.out.println(
            "Optimization steps     : " +
            format(result.optimizationSteps())
        );

        System.out.println("\nCOMPUTE REQUIREMENTS");

        System.out.printf(
            "Estimated FLOPs        : %.4e%n",
            result.estimatedFlops()
        );

        System.out.println(
            "Wall-clock seconds     : " +
            format(result.wallClockSeconds())
        );

        System.out.println(
            "Wall-clock hours       : " +
            format(result.wallClockHours())
        );

        System.out.println(
            "Total GPU-hours        : " +
            format(result.totalGpuHours())
        );

        System.out.println("\nASSUMPTIONS");

        System.out.println(
            "- Dense-transformer training approximation: 6 * P * D."
        );

        System.out.println(
            "- Sequences are independently padded or truncated."
        );

        System.out.println(
            "- GPU utilization represents effective hardware performance."
        );

        System.out.println(
            "- Communication and data-loading overhead are excluded."
        );

        System.out.println("=".repeat(65));
    }

    private static TrainingConfig parseArguments(String[] args) {

        Map<String, String> values = new LinkedHashMap<>();

        values.put("--dataset-tokens", "1000000000");
        values.put("--parameters", "7000000000");
        values.put("--sequence-length", "2048");
        values.put("--batch-sequences", "512");
        values.put("--epochs", "1");
        values.put("--gpu-tflops", "312.0");
        values.put("--utilization", "0.45");
        values.put("--gpus", "8");

        if (args.length % 2 != 0) {
            throw new IllegalArgumentException(
                "Arguments must be supplied as key-value pairs."
            );
        }

        for (int i = 0; i < args.length; i += 2) {

            String key = args[i];

            if (!values.containsKey(key)) {
                throw new IllegalArgumentException(
                    "Unknown argument: " + key
                );
            }

            values.put(key, args[i + 1]);
        }

        try {
            return new TrainingConfig(
                Long.parseLong(values.get("--dataset-tokens")),
                Long.parseLong(values.get("--parameters")),
                Long.parseLong(values.get("--sequence-length")),
                Long.parseLong(values.get("--batch-sequences")),
                Long.parseLong(values.get("--epochs")),
                Double.parseDouble(values.get("--gpu-tflops")),
                Double.parseDouble(values.get("--utilization")),
                Long.parseLong(values.get("--gpus"))
            );

        } catch (NumberFormatException exception) {
            throw new IllegalArgumentException(
                "Invalid numeric configuration value."
            );
        }
    }

    public static void main(String[] args) {

        try {
            TrainingConfig config = parseArguments(args);

            TrainingEstimate result = estimate(config);

            printReport(config, result);

        } catch (IllegalArgumentException
                 | ArithmeticException exception) {

            System.err.println(
                "Configuration error: " + exception.getMessage()
            );

            System.exit(1);
        }
    }
}
