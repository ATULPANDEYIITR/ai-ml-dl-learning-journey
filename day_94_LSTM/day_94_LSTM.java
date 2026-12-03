import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import java.util.Random;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;

/*
 * LSTM Cell State and Gate Mechanisms
 *
 * Java 17 enterprise-oriented implementation.
 *
 * Domain components:
 * - Immutable configuration
 * - Explicit gate representation
 * - Cell and hidden state management
 * - LSTM computation service
 * - Sequence processing service
 * - Classification service
 * - Validation and exception handling
 * - Asynchronous inference
 */

public class LSTMEnterprise {

    // ---------------------------------------------------
    // 1. Domain types
    // ---------------------------------------------------

    enum GateType {
        FORGET,
        INPUT,
        CANDIDATE,
        OUTPUT
    }

    record Configuration(
        int inputSize,
        int hiddenSize,
        int maximumSequenceLength
    ) {
        Configuration {
            if (inputSize <= 0 || hiddenSize <= 0) {
                throw new IllegalArgumentException(
                    "Layer dimensions must be positive"
                );
            }

            if (maximumSequenceLength <= 0) {
                throw new IllegalArgumentException(
                    "Maximum sequence length must be positive"
                );
            }
        }
    }

    record State(
        List<Double> hidden,
        List<Double> cell
    ) {
        State {
            hidden = List.copyOf(hidden);
            cell = List.copyOf(cell);
        }
    }

    record GateSnapshot(
        List<Double> forget,
        List<Double> input,
        List<Double> candidate,
        List<Double> output
    ) {
        GateSnapshot {
            forget = List.copyOf(forget);
            input = List.copyOf(input);
            candidate = List.copyOf(candidate);
            output = List.copyOf(output);
        }
    }

    record StepResult(
        State state,
        GateSnapshot gates
    ) {}

    record Classification(
        double probability,
        int predictedClass
    ) {}

    record SequenceResult(
        State finalState,
        List<StepResult> history,
        Classification classification
    ) {
        SequenceResult {
            history = List.copyOf(history);
        }
    }

    // ---------------------------------------------------
    // 2. Custom exceptions
    // ---------------------------------------------------

    static class ModelException extends RuntimeException {
        ModelException(String message) {
            super(message);
        }
    }

    static class SequenceException extends RuntimeException {
        SequenceException(String message) {
            super(message);
        }
    }

    // ---------------------------------------------------
    // 3. Numerical utilities
    // ---------------------------------------------------

    static final class MathOperations {

        private MathOperations() {}

        static double sigmoid(double value) {
            if (!Double.isFinite(value)) {
                throw new IllegalArgumentException(
                    "Non-finite sigmoid input"
                );
            }

            if (value >= 0) {
                return 1.0 / (
                    1.0 + Math.exp(-Math.min(value, 709))
                );
            }

            double exponential = Math.exp(
                Math.max(value, -709)
            );

            return exponential / (1.0 + exponential);
        }

        static double tanh(double value) {
            if (!Double.isFinite(value)) {
                throw new IllegalArgumentException(
                    "Non-finite tanh input"
                );
            }

            return Math.tanh(value);
        }

        static void validateVector(
            List<Double> vector,
            int expected,
            String name
        ) {
            if (vector == null || vector.size() != expected) {
                throw new IllegalArgumentException(
                    name + " dimension mismatch"
                );
            }

            for (Double value : vector) {
                if (
                    value == null ||
                    !Double.isFinite(value)
                ) {
                    throw new IllegalArgumentException(
                        name + " contains an invalid value"
                    );
                }
            }
        }

        static List<Double> zeros(int size) {
            return new ArrayList<>(
                java.util.Collections.nCopies(size, 0.0)
            );
        }

        static List<Double> concatenate(
            List<Double> first,
            List<Double> second
        ) {
            List<Double> result = new ArrayList<>(first);

            result.addAll(second);

            return result;
        }

        static List<Double> transform(
            List<List<Double>> matrix,
            List<Double> vector,
            List<Double> bias,
            boolean useTanh
        ) {
            List<Double> result = new ArrayList<>();

            for (int i = 0; i < matrix.size(); i++) {
                double sum = bias.get(i);

                for (int j = 0; j < vector.size(); j++) {
                    sum += matrix.get(i).get(j) * vector.get(j);
                }

                result.add(
                    useTanh ? tanh(sum) : sigmoid(sum)
                );
            }

            return result;
        }

        static List<Double> multiply(
            List<Double> first,
            List<Double> second
        ) {
            List<Double> result = new ArrayList<>();

            for (int i = 0; i < first.size(); i++) {
                result.add(first.get(i) * second.get(i));
            }

            return result;
        }

        static List<Double> add(
            List<Double> first,
            List<Double> second
        ) {
            List<Double> result = new ArrayList<>();

            for (int i = 0; i < first.size(); i++) {
                result.add(first.get(i) + second.get(i));
            }

            return result;
        }
    }

    // ---------------------------------------------------
    // 4. Model parameters
    // ---------------------------------------------------

    static final class ModelParameters {

        private final List<List<Double>> forgetWeights;
        private final List<List<Double>> inputWeights;
        private final List<List<Double>> candidateWeights;
        private final List<List<Double>> outputWeights;

        private final List<Double> forgetBias;
        private final List<Double> inputBias;
        private final List<Double> candidateBias;
        private final List<Double> outputBias;

        ModelParameters(Configuration configuration, long seed) {
            int rows = configuration.hiddenSize();

            int columns =
                configuration.inputSize() +
                configuration.hiddenSize();

            Random random = new Random(seed);

            double scale = Math.sqrt(
                2.0 / (columns + rows)
            );

            forgetWeights = matrix(rows, columns, random, scale);
            inputWeights = matrix(rows, columns, random, scale);
            candidateWeights = matrix(rows, columns, random, scale);
            outputWeights = matrix(rows, columns, random, scale);

            forgetBias = new ArrayList<>(
                java.util.Collections.nCopies(rows, 1.0)
            );

            inputBias = MathOperations.zeros(rows);
            candidateBias = MathOperations.zeros(rows);
            outputBias = MathOperations.zeros(rows);
        }

        private static List<List<Double>> matrix(
            int rows,
            int columns,
            Random random,
            double scale
        ) {
            List<List<Double>> result = new ArrayList<>();

            for (int i = 0; i < rows; i++) {
                List<Double> row = new ArrayList<>();

                for (int j = 0; j < columns; j++) {
                    row.add(
                        random.nextDouble() * 2 * scale - scale
                    );
                }

                result.add(List.copyOf(row));
            }

            return List.copyOf(result);
        }
    }

    // ---------------------------------------------------
    // 5. LSTM computation service
    // ---------------------------------------------------

    static final class LSTMService {

        private final Configuration configuration;
        private final ModelParameters parameters;

        LSTMService(Configuration configuration, long seed) {
            this.configuration = Objects.requireNonNull(configuration);
            this.parameters = new ModelParameters(configuration, seed);
        }

        State initialState() {
            return new State(
                MathOperations.zeros(configuration.hiddenSize()),
                MathOperations.zeros(configuration.hiddenSize())
            );
        }

        StepResult execute(
            List<Double> input,
            State previousState
        ) {
            MathOperations.validateVector(
                input,
                configuration.inputSize(),
                "Input"
            );

            MathOperations.validateVector(
                previousState.hidden(),
                configuration.hiddenSize(),
                "Hidden state"
            );

            MathOperations.validateVector(
                previousState.cell(),
                configuration.hiddenSize(),
                "Cell state"
            );

            List<Double> combined =
                MathOperations.concatenate(
                    input,
                    previousState.hidden()
                );

            // Forget gate.
            List<Double> forget =
                MathOperations.transform(
                    parameters.forgetWeights,
                    combined,
                    parameters.forgetBias,
                    false
                );

            // Input gate.
            List<Double> inputGate =
                MathOperations.transform(
                    parameters.inputWeights,
                    combined,
                    parameters.inputBias,
                    false
                );

            // Candidate information.
            List<Double> candidate =
                MathOperations.transform(
                    parameters.candidateWeights,
                    combined,
                    parameters.candidateBias,
                    true
                );

            // Cell state update.
            List<Double> retained =
                MathOperations.multiply(
                    forget,
                    previousState.cell()
                );

            List<Double> introduced =
                MathOperations.multiply(
                    inputGate,
                    candidate
                );

            List<Double> newCell =
                MathOperations.add(retained, introduced);

            // Output gate.
            List<Double> output =
                MathOperations.transform(
                    parameters.outputWeights,
                    combined,
                    parameters.outputBias,
                    false
                );

            List<Double> activatedCell = newCell.stream()
                .map(MathOperations::tanh)
                .toList();

            List<Double> newHidden =
                MathOperations.multiply(
                    output,
                    activatedCell
                );

            State nextState = new State(
                newHidden,
                newCell
            );

            GateSnapshot snapshot = new GateSnapshot(
                forget,
                inputGate,
                candidate,
                output
            );

            return new StepResult(nextState, snapshot);
        }
    }

    // ---------------------------------------------------
    // 6. Classification policy
    // ---------------------------------------------------

    static final class ClassificationService {

        private final List<Double> weights;
        private final double bias;

        ClassificationService(int hiddenSize, long seed) {
            if (hiddenSize <= 0) {
                throw new IllegalArgumentException(
                    "Invalid classifier dimension"
                );
            }

            Random random = new Random(seed);

            List<Double> values = new ArrayList<>();

            for (int i = 0; i < hiddenSize; i++) {
                values.add(random.nextDouble() - 0.5);
            }

            weights = List.copyOf(values);
            bias = 0.0;
        }

        Classification classify(List<Double> hidden) {
            MathOperations.validateVector(
                hidden,
                weights.size(),
                "Classifier input"
            );

            double score = bias;

            for (int i = 0; i < weights.size(); i++) {
                score += weights.get(i) * hidden.get(i);
            }

            double probability =
                MathOperations.sigmoid(score);

            return new Classification(
                probability,
                probability >= 0.5 ? 1 : 0
            );
        }
    }

    // ---------------------------------------------------
    // 7. Sequence orchestration
    // ---------------------------------------------------

    static final class SequenceProcessingService {

        private final Configuration configuration;
        private final LSTMService lstmService;
        private final ClassificationService classifier;

        SequenceProcessingService(
            Configuration configuration,
            LSTMService lstmService,
            ClassificationService classifier
        ) {
            this.configuration = configuration;
            this.lstmService = lstmService;
            this.classifier = classifier;
        }

        SequenceResult process(
            List<List<Double>> sequence
        ) {
            if (sequence == null || sequence.isEmpty()) {
                throw new SequenceException(
                    "Sequence cannot be empty"
                );
            }

            if (
                sequence.size() >
                configuration.maximumSequenceLength()
            ) {
                throw new SequenceException(
                    "Sequence exceeds configured limit"
                );
            }

            State current = lstmService.initialState();

            List<StepResult> history = new ArrayList<>();

            for (int index = 0; index < sequence.size(); index++) {
                try {
                    StepResult result = lstmService.execute(
                        sequence.get(index),
                        current
                    );

                    current = result.state();

                    history.add(result);

                } catch (RuntimeException exception) {
                    throw new SequenceException(
                        "Processing failed at timestep " +
                        (index + 1) + ": " +
                        exception.getMessage()
                    );
                }
            }

            Classification prediction =
                classifier.classify(current.hidden());

            return new SequenceResult(
                current,
                history,
                prediction
            );
        }
    }

    // ---------------------------------------------------
    // 8. Asynchronous inference
    // ---------------------------------------------------

    static final class AsyncInferenceService
        implements AutoCloseable {

        private final ExecutorService executor =
            Executors.newFixedThreadPool(2);

        private final SequenceProcessingService service;

        AsyncInferenceService(
            SequenceProcessingService service
        ) {
            this.service = service;
        }

        CompletableFuture<SequenceResult> submit(
            List<List<Double>> sequence
        ) {
            // Copy incoming sequence to prevent external mutation.
            List<List<Double>> safeSequence = sequence.stream()
                .map(List::copyOf)
                .toList();

            return CompletableFuture.supplyAsync(
                () -> service.process(safeSequence),
                executor
            );
        }

        @Override
        public void close() {
            executor.shutdown();

            try {
                if (!executor.awaitTermination(5, TimeUnit.SECONDS)) {
                    executor.shutdownNow();
                }
            } catch (InterruptedException exception) {
                executor.shutdownNow();
                Thread.currentThread().interrupt();
            }
        }
    }

    // ---------------------------------------------------
    // 9. Reporting
    // ---------------------------------------------------

    static void printVector(
        String name,
        List<Double> values
    ) {
        System.out.printf("%-18s %s%n", name, values);
    }

    static void printResults(SequenceResult result) {
        for (int i = 0; i < result.history().size(); i++) {
            StepResult step = result.history().get(i);

            System.out.println(
                "\nTIMESTEP " + (i + 1)
            );

            printVector(
                "Forget gate",
                step.gates().forget()
            );

            printVector(
                "Input gate",
                step.gates().input()
            );

            printVector(
                "Candidate",
                step.gates().candidate()
            );

            printVector(
                "Output gate",
                step.gates().output()
            );

            printVector(
                "Cell state",
                step.state().cell()
            );

            printVector(
                "Hidden state",
                step.state().hidden()
            );
        }
    }

    // ---------------------------------------------------
    // 10. Verification
    // ---------------------------------------------------

    static void runTests() {
        if (Math.abs(MathOperations.sigmoid(0) - 0.5) > 1e-9) {
            throw new AssertionError("Sigmoid test failed");
        }

        if (Math.abs(MathOperations.tanh(0)) > 1e-9) {
            throw new AssertionError("Tanh test failed");
        }

        Configuration configuration =
            new Configuration(2, 3, 100);

        LSTMService service =
            new LSTMService(configuration, 42);

        StepResult result = service.execute(
            List.of(0.2, 0.4),
            service.initialState()
        );

        if (result.state().cell().size() != 3) {
            throw new AssertionError("Cell dimension test failed");
        }

        for (double value : result.gates().forget()) {
            if (value < 0 || value > 1) {
                throw new AssertionError("Invalid forget gate");
            }
        }
    }

    // ---------------------------------------------------
    // 11. Application entry point
    // ---------------------------------------------------

    public static void main(String[] args) {

        runTests();

        Configuration configuration =
            new Configuration(2, 4, 1000);

        LSTMService lstm =
            new LSTMService(configuration, 42);

        ClassificationService classifier =
            new ClassificationService(4, 100);

        SequenceProcessingService processor =
            new SequenceProcessingService(
                configuration,
                lstm,
                classifier
            );

        List<List<Double>> sequence = List.of(
            List.of(0.2, 0.8),
            List.of(0.4, 0.6),
            List.of(0.7, 0.3),
            List.of(0.9, 0.1),
            List.of(0.5, 0.5)
        );

        try (AsyncInferenceService async =
                 new AsyncInferenceService(processor)) {

            SequenceResult result = async
                .submit(sequence)
                .join();

            System.out.println(
                "LSTM ENTERPRISE SEQUENCE PROCESSOR"
            );

            System.out.println(
                "==================================="
            );

            printResults(result);

            System.out.println("\nFINAL STATE");

            printVector(
                "Cell state",
                result.finalState().cell()
            );

            printVector(
                "Hidden state",
                result.finalState().hidden()
            );

            System.out.println("\nCLASSIFICATION");

            System.out.printf(
                "Probability: %.4f%n",
                result.classification().probability()
            );

            System.out.println(
                "Predicted class: " +
                result.classification().predictedClass()
            );

            System.out.println(
                "\nAll validation checks passed."
            );

        } catch (RuntimeException exception) {
            System.err.println(
                "Inference failure: " +
                exception.getMessage()
            );

            System.exitCode = 1;
        }
    }
}
