import java.util.ArrayList;
import java.util.EnumMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.UUID;

/*
 * GRU and LSTM Enterprise Experiment Management System
 *
 * Java 17 implementation covering:
 * - Recurrent architecture definitions
 * - GRU reset and update gate semantics
 * - LSTM gate configuration
 * - Experiment registration
 * - Immutable experiment metadata
 * - Training lifecycle
 * - Metric validation
 * - Model comparison
 * - Approval of experiment results
 * - Failure handling
 *
 * Compile:
 * javac GRULSTMEnterprise.java
 *
 * Run:
 * java GRULSTMEnterprise
 */

public class GRULSTMEnterprise {

    // ========================================================
    // 1. Domain enumerations
    // ========================================================

    enum Architecture {
        GRU,
        LSTM
    }

    enum ExperimentStatus {
        CREATED,
        VALIDATED,
        RUNNING,
        COMPLETED,
        FAILED,
        APPROVED
    }

    enum MetricType {
        ACCURACY,
        LOSS,
        PRECISION,
        RECALL,
        F1_SCORE
    }

    enum GateType {
        RESET,
        UPDATE,
        FORGET,
        INPUT,
        OUTPUT,
        CANDIDATE
    }

    // ========================================================
    // 2. Immutable architecture configuration
    // ========================================================

    record ModelConfiguration(
        Architecture architecture,
        int inputSize,
        int hiddenSize,
        int layers,
        double learningRate,
        int sequenceLength,
        int batchSize
    ) {

        ModelConfiguration {

            Objects.requireNonNull(
                architecture,
                "Architecture is required."
            );

            if (inputSize <= 0 || hiddenSize <= 0 || layers <= 0) {
                throw new IllegalArgumentException(
                    "Model dimensions must be positive."
                );
            }

            if (
                !Double.isFinite(learningRate) ||
                learningRate <= 0 ||
                learningRate >= 1
            ) {
                throw new IllegalArgumentException(
                    "Learning rate must be between zero and one."
                );
            }

            if (sequenceLength <= 0 || batchSize <= 0) {
                throw new IllegalArgumentException(
                    "Sequence length and batch size must be positive."
                );
            }
        }

        int gateCount() {
            return architecture == Architecture.GRU ? 3 : 4;
        }

        long recurrentParameterCount() {

            long h = hiddenSize;
            long input = inputSize;

            // Three or four sets of input weights,
            // recurrent weights, and biases.
            return gateCount() * (h * input + h * h + h);
        }
    }

    // ========================================================
    // 3. Gate metadata
    // ========================================================

    record GateDefinition(
        GateType gate,
        String mathematicalRole,
        String activation
    ) {

        GateDefinition {
            Objects.requireNonNull(gate);
            Objects.requireNonNull(mathematicalRole);
            Objects.requireNonNull(activation);
        }
    }

    static Map<GateType, GateDefinition> gateDefinitions(
        Architecture architecture
    ) {

        Map<GateType, GateDefinition> definitions =
            new EnumMap<>(GateType.class);

        if (architecture == Architecture.GRU) {

            definitions.put(
                GateType.RESET,
                new GateDefinition(
                    GateType.RESET,
                    "Controls previous-state contribution to the candidate.",
                    "Sigmoid"
                )
            );

            definitions.put(
                GateType.UPDATE,
                new GateDefinition(
                    GateType.UPDATE,
                    "Controls interpolation between old and candidate states.",
                    "Sigmoid"
                )
            );

            definitions.put(
                GateType.CANDIDATE,
                new GateDefinition(
                    GateType.CANDIDATE,
                    "Creates the candidate hidden representation.",
                    "Tanh"
                )
            );

        } else {

            definitions.put(
                GateType.FORGET,
                new GateDefinition(
                    GateType.FORGET,
                    "Controls retained previous cell information.",
                    "Sigmoid"
                )
            );

            definitions.put(
                GateType.INPUT,
                new GateDefinition(
                    GateType.INPUT,
                    "Controls candidate information entering cell state.",
                    "Sigmoid"
                )
            );

            definitions.put(
                GateType.OUTPUT,
                new GateDefinition(
                    GateType.OUTPUT,
                    "Controls information exposed as hidden state.",
                    "Sigmoid"
                )
            );

            definitions.put(
                GateType.CANDIDATE,
                new GateDefinition(
                    GateType.CANDIDATE,
                    "Creates new candidate cell information.",
                    "Tanh"
                )
            );
        }

        return Map.copyOf(definitions);
    }

    // ========================================================
    // 4. Experiment metrics
    // ========================================================

    record ExperimentMetrics(
        double accuracy,
        double loss,
        double precision,
        double recall,
        double f1Score
    ) {

        ExperimentMetrics {

            validateRange(accuracy, "Accuracy");
            validateRange(precision, "Precision");
            validateRange(recall, "Recall");
            validateRange(f1Score, "F1 score");

            if (!Double.isFinite(loss) || loss < 0) {
                throw new IllegalArgumentException(
                    "Loss must be finite and non-negative."
                );
            }
        }

        private static void validateRange(
            double value,
            String name
        ) {

            if (
                !Double.isFinite(value) ||
                value < 0 ||
                value > 1
            ) {
                throw new IllegalArgumentException(
                    name + " must be between zero and one."
                );
            }
        }
    }

    // ========================================================
    // 5. Experiment aggregate
    // ========================================================

    static final class Experiment {

        private final String id;
        private final String owner;
        private final String dataset;
        private final ModelConfiguration configuration;

        private ExperimentStatus status;
        private ExperimentMetrics metrics;
        private String failureReason;

        private final List<String> auditLog = new ArrayList<>();

        Experiment(
            String owner,
            String dataset,
            ModelConfiguration configuration
        ) {

            if (owner == null || owner.isBlank()) {
                throw new IllegalArgumentException(
                    "Experiment owner is required."
                );
            }

            if (dataset == null || dataset.isBlank()) {
                throw new IllegalArgumentException(
                    "Dataset identifier is required."
                );
            }

            this.id = UUID.randomUUID().toString();
            this.owner = owner;
            this.dataset = dataset;
            this.configuration = Objects.requireNonNull(configuration);

            this.status = ExperimentStatus.CREATED;

            record("Experiment created.");
        }

        private void record(String message) {

            auditLog.add(
                java.time.Instant.now() + " | " + message
            );
        }

        void validate() {

            requireStatus(ExperimentStatus.CREATED);

            if (configuration.hiddenSize() < 2) {
                throw new IllegalStateException(
                    "Hidden size is insufficient for this experiment."
                );
            }

            record("Configuration validated.");
            status = ExperimentStatus.VALIDATED;
        }

        void start() {

            requireStatus(ExperimentStatus.VALIDATED);

            status = ExperimentStatus.RUNNING;

            record("Training started.");
        }

        void complete(ExperimentMetrics result) {

            requireStatus(ExperimentStatus.RUNNING);

            metrics = Objects.requireNonNull(result);

            status = ExperimentStatus.COMPLETED;

            record("Training completed and metrics registered.");
        }

        void fail(String reason) {

            if (
                status == ExperimentStatus.COMPLETED ||
                status == ExperimentStatus.APPROVED ||
                status == ExperimentStatus.FAILED
            ) {
                throw new IllegalStateException(
                    "This experiment cannot transition to FAILED."
                );
            }

            if (reason == null || reason.isBlank()) {
                throw new IllegalArgumentException(
                    "Failure reason is required."
                );
            }

            failureReason = reason;
            status = ExperimentStatus.FAILED;

            record("Experiment failed: " + reason);
        }

        void approve() {

            requireStatus(ExperimentStatus.COMPLETED);

            if (metrics.accuracy() < 0.70) {
                throw new IllegalStateException(
                    "Accuracy does not meet the approval threshold."
                );
            }

            if (metrics.loss() > 1.0) {
                throw new IllegalStateException(
                    "Loss exceeds the approval threshold."
                );
            }

            status = ExperimentStatus.APPROVED;

            record("Experiment approved.");
        }

        private void requireStatus(ExperimentStatus expected) {

            if (status != expected) {
                throw new IllegalStateException(
                    "Expected " + expected + " but found " + status
                );
            }
        }

        String id() {
            return id;
        }

        String owner() {
            return owner;
        }

        String dataset() {
            return dataset;
        }

        ModelConfiguration configuration() {
            return configuration;
        }

        ExperimentStatus status() {
            return status;
        }

        ExperimentMetrics metrics() {
            return metrics;
        }

        String failureReason() {
            return failureReason;
        }

        List<String> auditLog() {
            return List.copyOf(auditLog);
        }
    }

    // ========================================================
    // 6. Experiment management service
    // ========================================================

    static final class ExperimentService {

        private final Map<String, Experiment> experiments =
            new java.util.LinkedHashMap<>();

        Experiment register(Experiment experiment) {

            Objects.requireNonNull(experiment);

            if (experiments.containsKey(experiment.id())) {
                throw new IllegalArgumentException(
                    "Duplicate experiment identifier."
                );
            }

            experiments.put(experiment.id(), experiment);

            return experiment;
        }

        Experiment find(String id) {

            Experiment experiment = experiments.get(id);

            if (experiment == null) {
                throw new IllegalArgumentException(
                    "Experiment not found."
                );
            }

            return experiment;
        }

        List<Experiment> completedExperiments() {

            return experiments.values()
                .stream()
                .filter(
                    experiment ->
                        experiment.status() == ExperimentStatus.COMPLETED ||
                        experiment.status() == ExperimentStatus.APPROVED
                )
                .toList();
        }

        List<Experiment> approvedExperiments() {

            return experiments.values()
                .stream()
                .filter(
                    experiment ->
                        experiment.status() == ExperimentStatus.APPROVED
                )
                .toList();
        }

        Experiment bestAccuracy(Architecture architecture) {

            return completedExperiments()
                .stream()
                .filter(
                    experiment ->
                        experiment.configuration().architecture()
                            == architecture
                )
                .max(
                    java.util.Comparator.comparingDouble(
                        experiment -> experiment.metrics().accuracy()
                    )
                )
                .orElseThrow(
                    () -> new IllegalStateException(
                        "No completed experiments for " + architecture
                    )
                );
        }

        long totalExperiments() {
            return experiments.size();
        }
    }

    // ========================================================
    // 7. Experiment reporting
    // ========================================================

    static void printExperiment(Experiment experiment) {

        ModelConfiguration config = experiment.configuration();

        System.out.println("\nExperiment ID: " + experiment.id());
        System.out.println("Owner: " + experiment.owner());
        System.out.println("Dataset: " + experiment.dataset());

        System.out.println(
            "Architecture: " + config.architecture()
        );

        System.out.println(
            "Hidden size: " + config.hiddenSize()
        );

        System.out.println(
            "Gate count: " + config.gateCount()
        );

        System.out.println(
            "Recurrent parameters: "
                + config.recurrentParameterCount()
        );

        System.out.println(
            "Status: " + experiment.status()
        );

        if (experiment.metrics() != null) {

            ExperimentMetrics metrics = experiment.metrics();

            System.out.printf(
                "Accuracy: %.4f | Loss: %.4f | F1: %.4f%n",
                metrics.accuracy(),
                metrics.loss(),
                metrics.f1Score()
            );
        }

        if (experiment.failureReason() != null) {
            System.out.println(
                "Failure: " + experiment.failureReason()
            );
        }
    }

    // ========================================================
    // 8. Demonstration
    // ========================================================

    public static void main(String[] args) {

        ExperimentService service = new ExperimentService();

        ModelConfiguration gruConfiguration =
            new ModelConfiguration(
                Architecture.GRU,
                8,
                32,
                1,
                0.001,
                100,
                64
            );

        ModelConfiguration lstmConfiguration =
            new ModelConfiguration(
                Architecture.LSTM,
                8,
                32,
                1,
                0.001,
                100,
                64
            );

        Experiment gruExperiment = service.register(
            new Experiment(
                "Research Team A",
                "sequence_dataset_v1",
                gruConfiguration
            )
        );

        Experiment lstmExperiment = service.register(
            new Experiment(
                "Research Team B",
                "sequence_dataset_v1",
                lstmConfiguration
            )
        );

        // GRU lifecycle.

        gruExperiment.validate();
        gruExperiment.start();

        gruExperiment.complete(
            new ExperimentMetrics(
                0.89,
                0.31,
                0.88,
                0.90,
                0.89
            )
        );

        gruExperiment.approve();

        // LSTM lifecycle.

        lstmExperiment.validate();
        lstmExperiment.start();

        lstmExperiment.complete(
            new ExperimentMetrics(
                0.92,
                0.26,
                0.91,
                0.93,
                0.92
            )
        );

        lstmExperiment.approve();

        // Register a failed experiment.

        Experiment failedExperiment = service.register(
            new Experiment(
                "Research Team C",
                "sequence_dataset_v1",
                gruConfiguration
            )
        );

        failedExperiment.validate();
        failedExperiment.start();

        failedExperiment.fail(
            "Training interrupted by a numerical instability."
        );

        System.out.println(
            "GRU gates: " + gateDefinitions(Architecture.GRU)
        );

        System.out.println(
            "\nLSTM gates: " + gateDefinitions(Architecture.LSTM)
        );

        printExperiment(gruExperiment);
        printExperiment(lstmExperiment);
        printExperiment(failedExperiment);

        System.out.println("\nEXPERIMENT COMPARISON");

        Experiment bestGRU = service.bestAccuracy(Architecture.GRU);
        Experiment bestLSTM = service.bestAccuracy(Architecture.LSTM);

        System.out.printf(
            "Best GRU accuracy: %.2f%%%n",
            bestGRU.metrics().accuracy() * 100
        );

        System.out.printf(
            "Best LSTM accuracy: %.2f%%%n",
            bestLSTM.metrics().accuracy() * 100
        );

        System.out.println(
            "Registered experiments: " + service.totalExperiments()
        );

        System.out.println(
            "Approved experiments: " +
            service.approvedExperiments().size()
        );

        // Invalid state transition test.

        try {

            gruExperiment.start();

        } catch (IllegalStateException error) {

            System.out.println(
                "\nExpected lifecycle error: " + error.getMessage()
            );
        }

        // Invalid metric test.

        try {

            new ExperimentMetrics(
                1.5,
                0.2,
                0.9,
                0.9,
                0.9
            );

        } catch (IllegalArgumentException error) {

            System.out.println(
                "Expected metric validation error: " +
                error.getMessage()
            );
        }
    }
}
