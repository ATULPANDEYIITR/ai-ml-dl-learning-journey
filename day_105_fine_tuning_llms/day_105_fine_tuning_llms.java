import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.nio.file.StandardOpenOption;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Set;

/**
 * LLM Fine-Tuning Readiness Analyzer
 *
 * Java 17, standard library only.
 *
 * Modes:
 *   full
 *   instruction
 *   sft
 *
 * Input: UTF-8 TSV with instruction, input, output columns.
 */
public class FineTuningAnalyzer {

    private static final long MAX_FILE_SIZE = 500L * 1024 * 1024;
    private static final int MAX_FIELD_LENGTH = 100000;

    private record Config(
        Path dataset,
        String mode,
        long parameters,
        long epochs,
        long batchSize,
        long sequenceLength,
        double validationPercent,
        Path report
    ) {}

    private record Record(
        String instruction,
        String input,
        String output,
        int line
    ) {}

    private record Rejection(int line, String reason) {}

    private static final class Result {
        long totalTokens;
        long instructionTokens;
        long outputTokens;
        long duplicates;

        final List<Long> tokens = new ArrayList<>();
        final List<Rejection> rejected = new ArrayList<>();
    }

    private static long positiveLong(String value) {
        long number = Long.parseLong(value);

        if (number <= 0) {
            throw new IllegalArgumentException(
                "Values must be positive."
            );
        }

        return number;
    }

    private static Config parseArguments(String[] args) {
        if (args.length < 1) {
            throw new IllegalArgumentException(
                "Usage: java FineTuningAnalyzer dataset.tsv " +
                "[--mode sft]"
            );
        }

        Path dataset = Paths.get(args[0]);
        String mode = "sft";
        long parameters = 7_000_000_000L;
        long epochs = 3;
        long batchSize = 4;
        long sequenceLength = 2048;
        double validationPercent = 20;
        Path report = null;

        for (int i = 1; i < args.length; i++) {
            String option = args[i];

            if (i + 1 >= args.length) {
                throw new IllegalArgumentException(
                    "Missing value for " + option
                );
            }

            String value = args[++i];

            switch (option) {
                case "--mode" -> mode = value;
                case "--parameters" ->
                    parameters = positiveLong(value);
                case "--epochs" -> epochs = positiveLong(value);
                case "--batch-size" ->
                    batchSize = positiveLong(value);
                case "--sequence-length" ->
                    sequenceLength = positiveLong(value);
                case "--validation-percent" ->
                    validationPercent = Double.parseDouble(value);
                case "--report" -> report = Paths.get(value);
                default ->
                    throw new IllegalArgumentException(
                        "Unknown option: " + option
                    );
            }
        }

        if (!Set.of("full", "instruction", "sft").contains(mode)) {
            throw new IllegalArgumentException("Invalid fine-tuning mode.");
        }

        if (!Double.isFinite(validationPercent) ||
            validationPercent < 1 ||
            validationPercent > 49) {
            throw new IllegalArgumentException(
                "Validation percentage must be between 1 and 49."
            );
        }

        return new Config(
            dataset.toAbsolutePath().normalize(),
            mode,
            parameters,
            epochs,
            batchSize,
            sequenceLength,
            validationPercent,
            report == null ? null : report.toAbsolutePath().normalize()
        );
    }

    private static long estimateTokens(String text) {
        long bytes = text.getBytes(StandardCharsets.UTF_8).length;

        return Math.max(1, (bytes + 3) / 4);
    }

    private static String fingerprint(Record record) {
        try {
            MessageDigest digest = MessageDigest.getInstance("SHA-256");

            String content = record.instruction() + "\u001f" +
                record.input() + "\u001f" +
                record.output();

            byte[] hash = digest.digest(
                content.getBytes(StandardCharsets.UTF_8)
            );

            StringBuilder result = new StringBuilder();

            for (byte value : hash) {
                result.append(String.format("%02x", value & 0xff));
            }

            return result.toString();

        } catch (NoSuchAlgorithmException error) {
            throw new IllegalStateException(
                "SHA-256 is unavailable.", error
            );
        }
    }

    private static String[] parseTSV(String line) {
        return line.split("\t", -1);
    }

    private static Result analyze(Config config) throws IOException {
        if (!Files.isRegularFile(config.dataset())) {
            throw new IOException("Dataset must be a regular file.");
        }

        long size = Files.size(config.dataset());

        if (size > MAX_FILE_SIZE) {
            throw new IOException("Dataset exceeds 500 MB.");
        }

        Result result = new Result();
        Set<String> seen = new HashSet<>();

        try (BufferedReader reader = Files.newBufferedReader(
            config.dataset(), StandardCharsets.UTF_8
        )) {
            String header = reader.readLine();

            if (header == null) {
                throw new IOException("Dataset is empty.");
            }

            if (header.startsWith("\uFEFF")) {
                header = header.substring(1);
            }

            String[] headers = parseTSV(header);

            int instructionIndex = findColumn(headers, "instruction");
            int inputIndex = findColumn(headers, "input");
            int outputIndex = findColumn(headers, "output");

            String line;
            int lineNumber = 1;

            while ((line = reader.readLine()) != null) {
                lineNumber++;

                if (line.isEmpty()) {
                    continue;
                }

                String[] columns = parseTSV(line);

                if (columns.length != headers.length) {
                    result.rejected.add(new Rejection(
                        lineNumber, "Incorrect TSV column count"
                    ));
                    continue;
                }

                Record record = new Record(
                    columns[instructionIndex].strip(),
                    columns[inputIndex].strip(),
                    columns[outputIndex].strip(),
                    lineNumber
                );

                if (record.instruction().isEmpty() ||
                    record.output().isEmpty()) {
                    result.rejected.add(new Rejection(
                        lineNumber, "Missing instruction or output"
                    ));
                    continue;
                }

                if (record.instruction().length() > MAX_FIELD_LENGTH ||
                    record.input().length() > MAX_FIELD_LENGTH ||
                    record.output().length() > MAX_FIELD_LENGTH) {
                    result.rejected.add(new Rejection(
                        lineNumber, "Field exceeds maximum length"
                    ));
                    continue;
                }

                if (!seen.add(fingerprint(record))) {
                    result.duplicates++;
                    continue;
                }

                String prompt = record.input().isEmpty()
                    ? record.instruction()
                    : record.instruction() + "\n" + record.input();

                String trainingText = config.mode().equals("instruction")
                    ? prompt
                    : prompt + "\n" + record.output();

                long tokens = estimateTokens(trainingText);

                if (tokens > config.sequenceLength()) {
                    result.rejected.add(new Rejection(
                        lineNumber,
                        "Estimated sequence length exceeds configured limit"
                    ));
                    continue;
                }

                result.tokens.add(tokens);
                result.totalTokens += tokens;
                result.instructionTokens += estimateTokens(
                    record.instruction()
                );
                result.outputTokens += estimateTokens(record.output());
            }
        }

        if (result.tokens.size() < 2) {
            throw new IOException(
                "At least two unique valid records are required."
            );
        }

        return result;
    }

    private static int findColumn(String[] headers, String name) {
        for (int i = 0; i < headers.length; i++) {
            if (headers[i].equals(name)) {
                return i;
            }
        }

        throw new IllegalArgumentException(
            "Missing required column: " + name
        );
    }

    private static String escapeJSON(String value) {
        StringBuilder output = new StringBuilder();

        for (char c : value.toCharArray()) {
            switch (c) {
                case '"' -> output.append("\\\"");
                case '\\' -> output.append("\\\\");
                case '\n' -> output.append("\\n");
                case '\r' -> output.append("\\r");
                case '\t' -> output.append("\\t");
                default -> {
                    if (c < 32) {
                        output.append(String.format("\\u%04x", (int) c));
                    } else {
                        output.append(c);
                    }
                }
            }
        }

        return output.toString();
    }

    private static String createReport(Config config, Result result) {
        long total = result.tokens.size();

        long validation = Math.max(
            1,
            Math.round(total * config.validationPercent() / 100.0)
        );

        if (validation >= total) {
            throw new IllegalArgumentException(
                "Validation split leaves no training records."
            );
        }

        long training = total - validation;

        long stepsPerEpoch =
            (training + config.batchSize() - 1) / config.batchSize();

        double average =
            (double) result.totalTokens / total;

        double parameterGB = config.parameters() * 4.0 / 1e9;
        double memoryGB = config.parameters() * 16.0 / 1e9;

        StringBuilder json = new StringBuilder();

        json.append("{\n")
            .append("  \"project\": \"LLM Fine-Tuning Readiness Analyzer\",\n")
            .append("  \"mode\": \"")
            .append(config.mode()).append("\",\n")
            .append("  \"dataset\": \"")
            .append(escapeJSON(config.dataset().toString()))
            .append("\",\n")
            .append("  \"datasetAnalysis\": {\n")
            .append("    \"uniqueValidRecords\": ").append(total).append(",\n")
            .append("    \"trainingRecords\": ").append(training).append(",\n")
            .append("    \"validationRecords\": ").append(validation).append(",\n")
            .append("    \"rejectedRecords\": ")
            .append(result.rejected.size()).append(",\n")
            .append("    \"duplicateRecords\": ")
            .append(result.duplicates).append(",\n")
            .append("    \"rejectionDetails\": [");

        for (int i = 0; i < result.rejected.size(); i++) {
            Rejection rejection = result.rejected.get(i);

            if (i > 0) json.append(",");

            json.append("\n      {\"line\": ")
                .append(rejection.line())
                .append(", \"reason\": \"")
                .append(escapeJSON(rejection.reason()))
                .append("\"}");
        }

        json.append("\n    ]\n  },\n")
            .append("  \"tokenAnalysis\": {\n")
            .append("    \"estimatedTotalTokens\": ")
            .append(result.totalTokens).append(",\n")
            .append("    \"instructionTokens\": ")
            .append(result.instructionTokens).append(",\n")
            .append("    \"outputTokens\": ")
            .append(result.outputTokens).append(",\n")
            .append("    \"averageTokensPerRecord\": ")
            .append(String.format("%.2f", average)).append("\n")
            .append("  },\n")
            .append("  \"trainingPlan\": {\n")
            .append("    \"epochs\": ").append(config.epochs()).append(",\n")
            .append("    \"batchSize\": ").append(config.batchSize()).append(",\n")
            .append("    \"sequenceLength\": ")
            .append(config.sequenceLength()).append(",\n")
            .append("    \"stepsPerEpoch\": ").append(stepsPerEpoch).append(",\n")
            .append("    \"totalOptimizerSteps\": ")
            .append(stepsPerEpoch * config.epochs()).append(",\n")
            .append("    \"parameters\": ").append(config.parameters()).append(",\n")
            .append("    \"parameterStorageGB\": ")
            .append(String.format("%.3f", parameterGB)).append(",\n")
            .append("    \"estimatedTrainingMemoryGB\": ")
            .append(String.format("%.3f", memoryGB)).append(",\n")
            .append("    \"memoryNote\": \"FP32 Adam estimate; excludes activations, ")
            .append("temporary buffers and framework overhead.\"\n")
            .append("  },\n")
            .append("  \"recommendations\": [\n")
            .append("    \"Full fine-tuning updates all model parameters.\",\n")
            .append("    \"Instruction tuning improves instruction following.\",\n")
            .append("    \"SFT uses labeled input-output demonstrations.\",\n")
            .append("    \"Consider LoRA or QLoRA for limited GPU memory.\",\n")
            .append("    \"Monitor validation loss for overfitting.\"\n")
            .append("  ]\n")
            .append("}\n");

        return json.toString();
    }

    public static void main(String[] args) {
        try {
            Config config = parseArguments(args);
            Result result = analyze(config);

            String report = createReport(config, result);

            if (config.report() != null) {
                try (BufferedWriter writer = Files.newBufferedWriter(
                    config.report(),
                    StandardCharsets.UTF_8,
                    StandardOpenOption.CREATE_NEW,
                    StandardOpenOption.WRITE
                )) {
                    writer.write(report);
                }
            }

            System.out.print(report);

        } catch (Exception error) {
            System.err.println("ERROR: " + error.getMessage());
            System.exit(1);
        }
    }
}
