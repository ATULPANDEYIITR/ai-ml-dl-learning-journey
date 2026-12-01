import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicBoolean;

/*
 * Recurrent Neural Network Enterprise Processing System
 *
 * Java 17.
 *
 * Features:
 * - Explicit RNN domain types
 * - Immutable configuration and model parameters
 * - Hidden-state transitions
 * - Sequence processing
 * - Stateful inference sessions
 * - Independent stream management
 * - Enterprise validation
 * - Concurrency-aware session registry
 * - Operational event reporting
 */

public class RNNEnterpriseSystem {

    // ========================================================
    // 1. Domain exceptions
    // ========================================================

    static class RNNException extends RuntimeException {
        public RNNException(String message) {
            super(message);
        }
    }

    static class ValidationException extends RNNException {
        public ValidationException(String message) {
            super(message);
        }
    }

    static class SessionException extends RNNException {
        public SessionException(String message) {
            super(message);
        }
    }

    // ========================================================
    // 2. Domain configuration
    // ========================================================

    public record RNNConfig(
        int inputSize,
        int hiddenSize,
        int outputSize,
        int maximumSequenceLength,
        double gradientClip
    ) {
        public RNNConfig {
            if (
                inputSize <= 0 ||
                hiddenSize <= 0 ||
                outputSize <= 0 ||
                maximumSequenceLength <= 0
            ) {
                throw new ValidationException(
                    "Network dimensions and limits must be positive"
                );
            }

            if (!Double.isFinite(gradientClip) || gradientClip <= 0) {
                throw new ValidationException(
                    "Invalid gradient clipping threshold"
                );
            }
        }
    }

    public enum SessionStatus {
        ACTIVE,
        RESET,
        CLOSED
    }

    public enum ProcessingStatus {
        SUCCESS,
        VALIDATION_FAILED,
        CAPACITY_EXCEEDED,
        SESSION_UNAVAILABLE
    }

    // ========================================================
    // 3. Numerical operations
    // ========================================================

    static final class TensorOperations {

        private TensorOperations() {}

        static void validateVector(
            double[] vector,
            int expectedSize,
            String name
        ) {
            if (vector == null || vector.length != expectedSize) {
                throw new ValidationException(
                    name + " dimension mismatch"
                );
            }

            for (double value : vector) {
                if (!Double.isFinite(value)) {
                    throw new ValidationException(
                        name + " contains a non-finite value"
                    );
                }
            }
        }

        static void validateMatrix(
            double[][] matrix,
            int rows,
            int columns,
            String name
        ) {
            if (matrix == null || matrix.length != rows) {
                throw new ValidationException(
                    name + " row dimension mismatch"
                );
            }

            for (double[] row : matrix) {
                validateVector(row, columns, name);
            }
        }

        static double dot(double[] a, double[] b) {
            if (a.length != b.length) {
                throw new ValidationException(
                    "Dot product dimension mismatch"
                );
            }

            double sum = 0;

            for (int i = 0; i < a.length; i++) {
                sum += a[i] * b[i];
            }

            return sum;
        }

        static double sigmoid(double value) {
            value = Math.max(-500, Math.min(500, value));
            return 1.0 / (1.0 + Math.exp(-value));
        }

        static double[] multiply(
            double[][] matrix,
            double[] vector
        ) {
            double[] result = new double[matrix.length];

            for (int i = 0; i < matrix.length; i++) {
                result[i] = dot(matrix[i], vector);
            }

            return result;
        }

        static double[] zeros(int size) {
            return new double[size];
        }
    }

    // ========================================================
    // 4. Immutable model parameters
    // ========================================================

    public static final class RNNParameters {

        private final double[][] Wxh;
        private final double[][] Whh;
        private final double[][] Why;

        private final double[] bh;
        private final double[] by;

        public RNNParameters(
            double[][] Wxh,
            double[][] Whh,
            double[][] Why,
            double[] bh,
            double[] by,
            RNNConfig config
        ) {
            this.Wxh = copyMatrix(Wxh);
            this.Whh = copyMatrix(Whh);
            this.Why = copyMatrix(Why);

            this.bh = bh.clone();
            this.by = by.clone();

            TensorOperations.validateMatrix(
                this.Wxh,
                config.hiddenSize(),
                config.inputSize(),
                "Wxh"
            );

            TensorOperations.validateMatrix(
                this.Whh,
                config.hiddenSize(),
                config.hiddenSize(),
                "Whh"
            );

            TensorOperations.validateMatrix(
                this.Why,
                config.outputSize(),
                config.hiddenSize(),
                "Why"
            );

            TensorOperations.validateVector(
                this.bh, config.hiddenSize(), "bh"
            );

            TensorOperations.validateVector(
                this.by, config.outputSize(), "by"
            );
        }

        private static double[][] copyMatrix(double[][] matrix) {
            Objects.requireNonNull(matrix);

            return Arrays.stream(matrix)
                .map(double[]::clone)
                .toArray(double[][]::new);
        }

        double[][] Wxh() {
            return copyMatrix(Wxh);
        }

        double[][] Whh() {
            return copyMatrix(Whh);
        }

        double[][] Why() {
            return copyMatrix(Why);
        }

        double[] bh() {
            return bh.clone();
        }

        double[] by() {
            return by.clone();
        }
    }

    // ========================================================
    // 5. Recurrent network service
    // ========================================================

    public static final class RNNModel {

        private final RNNConfig config;
        private final RNNParameters parameters;

        public RNNModel(
            RNNConfig config,
            RNNParameters parameters
        ) {
            this.config = Objects.requireNonNull(config);
            this.parameters = Objects.requireNonNull(parameters);
        }

        public double[] initialState() {
            return TensorOperations.zeros(config.hiddenSize());
        }

        public StepOutput forwardStep(
            double[] input,
            double[] previousState
        ) {
            TensorOperations.validateVector(
                input, config.inputSize(), "Input"
            );

            TensorOperations.validateVector(
                previousState, config.hiddenSize(), "Hidden state"
            );

            double[][] Wxh = parameters.Wxh();
            double[][] Whh = parameters.Whh();
            double[][] Why = parameters.Why();

            double[] bh = parameters.bh();
            double[] by = parameters.by();

            double[] inputPart = TensorOperations.multiply(Wxh, input);
            double[] recurrentPart = TensorOperations.multiply(
                Whh, previousState
            );

            double[] hidden = new double[config.hiddenSize()];

            for (int i = 0; i < hidden.length; i++) {
                hidden[i] = Math.tanh(
                    inputPart[i] + recurrentPart[i] + bh[i]
                );
            }

            double[] logits = TensorOperations.multiply(Why, hidden);
            double[] output = new double[config.outputSize()];

            for (int i = 0; i < output.length; i++) {
                output[i] = TensorOperations.sigmoid(logits[i] + by[i]);
            }

            return new StepOutput(hidden, output);
        }

        public SequenceOutput processSequence(
            List<double[]> sequence,
            double[] initialState
        ) {
            if (sequence == null || sequence.isEmpty()) {
                throw new ValidationException(
                    "Sequence cannot be empty"
                );
            }

            if (sequence.size() > config.maximumSequenceLength()) {
                throw new ValidationException(
                    "Maximum sequence length exceeded"
                );
            }

            TensorOperations.validateVector(
                initialState, config.hiddenSize(), "Initial state"
            );

            double[] hidden = initialState.clone();

            List<double[]> states = new ArrayList<>();
            List<double[]> outputs = new ArrayList<>();

            states.add(hidden.clone());

            for (double[] input : sequence) {
                StepOutput step = forwardStep(input, hidden);

                hidden = step.hidden();

                states.add(hidden.clone());
                outputs.add(step.output());
            }

            return new SequenceOutput(states, outputs, hidden);
        }

        public SequenceOutput processSequence(
            List<double[]> sequence
        ) {
            return processSequence(sequence, initialState());
        }

        public RNNConfig config() {
            return config;
        }
    }

    // ========================================================
    // 6. Processing records
    // ========================================================

    public record StepOutput(
        double[] hidden,
        double[] output
    ) {
        public StepOutput {
            hidden = hidden.clone();
            output = output.clone();
        }

        @Override
        public double[] hidden() {
            return hidden.clone();
        }

        @Override
        public double[] output() {
            return output.clone();
        }
    }

    public record SequenceOutput(
        List<double[]> hiddenStates,
        List<double[]> outputs,
        double[] finalState
    ) {
        public SequenceOutput {
            hiddenStates = immutableVectors(hiddenStates);
            outputs = immutableVectors(outputs);
            finalState = finalState.clone();
        }

        private static List<double[]> immutableVectors(
            List<double[]> source
        ) {
            List<double[]> copy = new ArrayList<>();

            for (double[] vector : source) {
                copy.add(vector.clone());
            }

            return Collections.unmodifiableList(copy);
        }

        @Override
        public double[] finalState() {
            return finalState.clone();
        }
    }

    public record ProcessingEvent(
        String sessionId,
        int timestep,
        ProcessingStatus status,
        double[] output
    ) {
        public ProcessingEvent {
            output = output == null ? new double[0] : output.clone();
        }

        @Override
        public double[] output() {
            return output.clone();
        }
    }

    // ========================================================
    // 7. Enterprise inference session
    // ========================================================

    public static final class InferenceSession {

        private final String id;
        private final RNNModel model;
        private final int maximumLength;

        private double[] hiddenState;
        private int timestep;

        private SessionStatus status;

        private final AtomicBoolean processing =
            new AtomicBoolean(false);

        public InferenceSession(
            String id,
            RNNModel model
        ) {
            if (id == null || id.isBlank()) {
                throw new ValidationException("Invalid session ID");
            }

            this.id = id;
            this.model = Objects.requireNonNull(model);
            this.maximumLength =
                model.config().maximumSequenceLength();

            this.hiddenState = model.initialState();
            this.timestep = 0;
            this.status = SessionStatus.ACTIVE;
        }

        public synchronized ProcessingEvent process(
            double[] input
        ) {
            if (status == SessionStatus.CLOSED) {
                throw new SessionException("Session is closed");
            }

            if (!processing.compareAndSet(false, true)) {
                throw new SessionException(
                    "Concurrent processing is not permitted"
                );
            }

            try {
                if (timestep >= maximumLength) {
                    throw new SessionException(
                        "Session capacity exceeded"
                    );
                }

                // State mutation occurs after successful forward computation.
                StepOutput result = model.forwardStep(
                    input, hiddenState
                );

                hiddenState = result.hidden();
                timestep++;

                status = SessionStatus.ACTIVE;

                return new ProcessingEvent(
                    id,
                    timestep,
                    ProcessingStatus.SUCCESS,
                    result.output()
                );

            } catch (ValidationException error) {
                return new ProcessingEvent(
                    id,
                    timestep,
                    ProcessingStatus.VALIDATION_FAILED,
                    null
                );

            } finally {
                processing.set(false);
            }
        }

        public synchronized void reset() {
            if (status == SessionStatus.CLOSED) {
                throw new SessionException(
                    "Closed sessions cannot be reset"
                );
            }

            hiddenState = model.initialState();
            timestep = 0;
            status = SessionStatus.RESET;
        }

        public synchronized void close() {
            Arrays.fill(hiddenState, 0.0);
            status = SessionStatus.CLOSED;
        }

        public synchronized SessionStatus status() {
            return status;
        }

        public synchronized int timestep() {
            return timestep;
        }

        public String id() {
            return id;
        }
    }

    // ========================================================
    // 8. Enterprise session registry
    // ========================================================

    public static final class InferenceRegistry {

        private final RNNModel model;
        private final int maximumSessions;

        private final Map<String, InferenceSession> sessions =
            new ConcurrentHashMap<>();

        public InferenceRegistry(
            RNNModel model,
            int maximumSessions
        ) {
            this.model = Objects.requireNonNull(model);

            if (maximumSessions <= 0) {
                throw new ValidationException(
                    "Session capacity must be positive"
                );
            }

            this.maximumSessions = maximumSessions;
        }

        public synchronized InferenceSession create(String id) {
            if (sessions.containsKey(id)) {
                throw new SessionException(
                    "Session already exists"
                );
            }

            if (sessions.size() >= maximumSessions) {
                throw new SessionException(
                    "Enterprise session capacity reached"
                );
            }

            InferenceSession session = new InferenceSession(id, model);

            sessions.put(id, session);

            return session;
        }

        public ProcessingEvent process(
            String id,
            double[] input
        ) {
            InferenceSession session = sessions.get(id);

            if (session == null) {
                throw new SessionException(
                    "Unknown inference session"
                );
            }

            return session.process(input);
        }

        public synchronized void remove(String id) {
            InferenceSession session = sessions.remove(id);

            if (session != null) {
                session.close();
            }
        }

        public int activeSessions() {
            return sessions.size();
        }

        public synchronized void shutdown() {
            for (InferenceSession session : sessions.values()) {
                session.close();
            }

            sessions.clear();
        }
    }

    // ========================================================
    // 9. Application entry point
    // ========================================================

    public static void main(String[] args) {

        RNNConfig config = new RNNConfig(
            2,
            3,
            1,
            1000,
            5.0
        );

        RNNParameters parameters = new RNNParameters(
            new double[][] {
                {0.2, -0.1},
                {0.4, 0.3},
                {-0.2, 0.5}
            },

            new double[][] {
                {0.1, 0.2, -0.1},
                {-0.2, 0.1, 0.3},
                {0.2, -0.3, 0.1}
            },

            new double[][] {
                {0.5, -0.4, 0.3}
            },

            new double[] {0, 0, 0},
            new double[] {0},
            config
        );

        RNNModel model = new RNNModel(config, parameters);

        List<double[]> sequence = List.of(
            new double[] {0.5, 0.2},
            new double[] {0.1, 0.8},
            new double[] {0.7, 0.4},
            new double[] {0.3, 0.9}
        );

        System.out.println("RNN sequence processing");

        SequenceOutput result = model.processSequence(sequence);

        for (int i = 0; i < result.outputs().size(); i++) {
            System.out.printf(
                "Timestep %d | Output: %.6f | Hidden: %s%n",
                i + 1,
                result.outputs().get(i)[0],
                Arrays.toString(result.hiddenStates().get(i + 1))
            );
        }

        System.out.println("\nEnterprise inference sessions");

        InferenceRegistry registry = new InferenceRegistry(
            model, 100
        );

        registry.create("sensor-001");
        registry.create("sensor-002");

        ProcessingEvent event = registry.process(
            "sensor-001",
            new double[] {0.2, 0.6}
        );

        System.out.println(
            "Session: " + event.sessionId()
            + " | Status: " + event.status()
            + " | Output: " + Arrays.toString(event.output())
        );

        registry.process(
            "sensor-002",
            new double[] {0.8, 0.3}
        );

        System.out.println(
            "Active sessions: " + registry.activeSessions()
        );

        registry.remove("sensor-002");

        registry.shutdown();

        System.out.println(
            "Remaining sessions: " + registry.activeSessions()
        );

        try {
            model.processSequence(List.of());
        } catch (ValidationException error) {
            System.out.println(
                "Expected validation: " + error.getMessage()
            );
        }
    }
}
